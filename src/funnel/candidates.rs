//! Fuses the retrieval lists of every signal into one candidate order.
//!
//! One rule: a document scores `weight / (RRF_K + place)` for every list that holds it, places
//! counted from 1, and the documents are ordered by the sum. Only places are compared, because the
//! signals' own scores (a cosine, a BM25 score) have no common scale. The sum is what makes
//! agreement count: place 40 in ten lists beats place 39 in one.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use uuid::Uuid;

use super::{Candidate, Degraded, RankedList, Signal, SignalRank};
use crate::error::{Result, StrataError};
use crate::search::RRF_K;

/// What all rewrites of the question weigh together in one signal by default; the question itself
/// weighs one. The rewrites share it, so asking more of them never gives a signal more say, and
/// they can support what the question found but not outvote it. The wording of a rewrite can
/// change between calls, so a smaller share keeps the candidate order steadier: replayed on saved
/// traces, a quarter left every gold document at the same cuts while far fewer candidate places
/// moved between runs.
pub const DEFAULT_REWRITES_WEIGHT: f32 = 0.25;

/// The largest rewrite weight [`fuse`] takes: above it, the rewrites together would outweigh the
/// question itself.
pub const MAX_REWRITES_WEIGHT: f32 = 1.0;

/// The platform's packs together are sure of one place in this many, and get more only where the
/// caller has too few documents. No score says beforehand which group holds the answer, so every
/// place a pack is sure of may cost the caller the document that stands last in its own order.
/// With 600 places a pack still has its best 60 read, more than the judge compares, and the caller
/// loses the 60 it ranked lowest and not half.
const PACKS_SHARE: usize = 10;

/// The largest weight of the word search, at which [`fuse`] still keeps what one signal found.
pub const MAX_LEXICAL_WEIGHT: f32 = 4.0;

/// A signal's say. The signals that find a document by its own content count equally: no saved
/// measurement supports a finer split. Three of them compare vectors and one compares words, so
/// `lexical`, 1 by default, can give the words a larger part. A leaf vouches for its neighbourhood
/// and not for the document, so it counts half.
fn signal_weight(signal: Signal, lexical: f32) -> f32 {
    match signal {
        Signal::Lexical => lexical,
        Signal::Chunk | Signal::Title | Signal::Profile => 1.0,
        Signal::Leaf => 0.5,
    }
}

/// Orders the documents of every list and keeps the best `keep`.
///
/// `searches` holds one entry per search that was started, so a failed one is an `Err` that names
/// the loss. It comes back in the second value next to the candidates. An error when no search
/// answered; a search that answered with no hits did answer.
///
/// `rewrites_weight` is what all rewrites of one signal weigh together; one rewrite list gets an
/// equal share of it, and the question's own list always weighs one.
///
/// The result does not depend on the order of `searches`. A document counts once per signal and
/// variant, at its best place.
///
/// Each group of leaves is fused by itself. Its place in a list says how a document compares with
/// its own neighbours only, and scores do not help across groups: every owner's BM25 index has its
/// own word statistics, and every embedding model its own range of cosines. [`cut`] then gives each
/// group its share; `platform` holds the documents of the platform's packs.
///
/// `keep` needs no share per signal. The places of a list add up slowly (at most about 5.3 for
/// 12,000 hits), and at the default weights (`lexical_weight` 3, `rewrites_weight` 0.25) all lists
/// weigh 8.0 together, so fewer than 2,800 documents can ever stand above one that a single
/// content signal put fifth for the question itself. At [`MAX_LEXICAL_WEIGHT`] and
/// [`MAX_REWRITES_WEIGHT`] they weigh 14.5 and it is fewer than 5,000.
pub fn fuse(
    searches: Vec<std::result::Result<RankedList, Degraded>>,
    keep: usize,
    platform: &HashSet<Uuid>,
    lexical_weight: f32,
    rewrites_weight: f32,
) -> Result<(Vec<Candidate>, Vec<Degraded>)> {
    let mut lists = Vec::new();
    let mut degraded = Vec::new();
    for search in searches {
        match search {
            Ok(list) => lists.push(list),
            Err(lost) => degraded.push(lost),
        }
    }
    degraded.sort_by(|a, b| a.reason.cmp(&b.reason));
    if lists.is_empty() {
        let reasons: Vec<&str> = degraded.iter().map(|d| d.reason.as_str()).collect();
        return Err(StrataError::Upstream {
            service: "retrieval",
            message: format!("no search answered: [{}]", reasons.join("; ")),
        });
    }

    let mut groups: BTreeMap<usize, Vec<RankedList>> = BTreeMap::new();
    for list in lists {
        groups.entry(list.group).or_default().push(list);
    }
    let mut candidates = Vec::new();
    for (group, lists) in groups {
        candidates.extend(fuse_group(group, &lists, lexical_weight, rewrites_weight));
    }
    cut(&mut candidates, keep, platform);
    Ok((candidates, degraded))
}

/// The documents of one group's lists, best first.
fn fuse_group(
    group: usize,
    lists: &[RankedList],
    lexical_weight: f32,
    rewrites_weight: f32,
) -> Vec<Candidate> {
    let variants: BTreeSet<(Signal, usize)> = lists.iter().map(|l| (l.signal, l.variant)).collect();
    let weight = |signal: Signal, variant: usize| {
        let share = if variant == 0 {
            1.0
        } else {
            let rewrites = variants.iter().filter(|v| v.0 == signal && v.1 > 0).count();
            rewrites_weight / rewrites as f32
        };
        signal_weight(signal, lexical_weight) * share
    };
    let weights: HashMap<(Signal, usize), f32> = variants
        .iter()
        .map(|&(s, v)| ((s, v), weight(s, v)))
        .collect();

    let mut found: HashMap<Uuid, Found> = HashMap::new();
    for list in lists {
        for (rank, hit) in list.hits.iter().enumerate() {
            let entry = found.entry(hit.document).or_default();
            entry.ranks.push(SignalRank {
                signal: list.signal,
                variant: list.variant,
                rank,
            });
            if let Some(chunk) = hit.chunk {
                let named = (rank, list.variant, list.signal, chunk);
                entry.chunk = Some(entry.chunk.map_or(named, |best| best.min(named)));
            }
        }
    }

    let mut candidates: Vec<Candidate> = found
        .into_iter()
        .map(|(document, Found { mut ranks, chunk })| {
            // sorted before the sum: float addition depends on its order
            ranks.sort_unstable_by_key(|r| (r.signal, r.variant, r.rank));
            ranks.dedup_by_key(|r| (r.signal, r.variant));
            let retrieval = ranks
                .iter()
                .map(|r| weights[&(r.signal, r.variant)] / (RRF_K + (r.rank + 1) as f32))
                .sum();
            Candidate {
                document,
                group,
                retrieval,
                ranks,
                chunk: chunk.map(|c| c.3),
            }
        })
        .collect();
    candidates.sort_unstable_by(|a, b| {
        b.retrieval
            .total_cmp(&a.retrieval)
            .then(a.document.cmp(&b.document))
    });
    candidates
}

/// Keeps `keep` of `candidates`, which are in order within each group. With one group these are the
/// first `keep`.
///
/// The groups of `platform` documents get what [`PACKS_SHARE`] says and the caller's all the rest.
/// Groups of the same side share equally. What one leaves goes to the others, so no place stays
/// empty. Each group is then spread evenly over the result, so a pack of five neither leads because
/// its lists are short nor falls behind a large corpus: its documents are read by the
/// cross-encoder, which decides.
pub fn cut(candidates: &mut Vec<Candidate>, keep: usize, platform: &HashSet<Uuid>) {
    let mut groups: BTreeMap<usize, Vec<Candidate>> = BTreeMap::new();
    for candidate in candidates.drain(..) {
        groups.entry(candidate.group).or_default().push(candidate);
    }
    // documents related to an answer are one group, whoever owns them; that one is not a pack
    let (packs, own): (Vec<_>, Vec<_>) = groups
        .into_values()
        .partition(|group| group.iter().all(|c| platform.contains(&c.document)));
    let size = |groups: &[Vec<Candidate>]| groups.iter().map(Vec::len).sum::<usize>();
    let sure = size(&packs).min(keep.div_ceil(PACKS_SHARE));
    let for_own = size(&own).min(keep - sure);
    // the caller's first, so its documents win equal places
    let groups = share(own, for_own)
        .into_iter()
        .chain(share(packs, keep - for_own));

    let mut placed: Vec<(f64, Candidate)> = Vec::new();
    for group in groups {
        let size = group.len() as f64;
        let place = |(i, candidate): (usize, Candidate)| ((i + 1) as f64 / size, candidate);
        placed.extend(group.into_iter().enumerate().map(place));
    }
    // stable, so a group keeps its order; on one side equal places go to the smaller group
    placed.sort_by(|a, b| a.0.total_cmp(&b.0));
    candidates.extend(placed.into_iter().map(|(_, candidate)| candidate));
}

/// Shortens `groups` to `keep` documents in all, the smallest first in the result. Each gets an
/// equal share, and what a small one leaves goes to the others.
fn share(mut groups: Vec<Vec<Candidate>>, keep: usize) -> Vec<Vec<Candidate>> {
    groups.sort_by_key(Vec::len); // so that what is left over is known when it is given out
    let (mut left, mut waiting) = (keep, groups.len());
    for group in &mut groups {
        group.truncate(left / waiting);
        left -= group.len();
        waiting -= 1;
    }
    groups
}

/// What the lists say about one document.
#[derive(Default)]
struct Found {
    ranks: Vec<SignalRank>,
    /// The chunk of the hit with the best place in any list, as (place, variant, signal, chunk).
    /// Places and not similarities, which differ in scale per question form. On equal places the
    /// question comes before a rewrite, then the signal and the chunk id decide.
    chunk: Option<(usize, usize, Signal, Uuid)>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::funnel::{DocumentHit, Passage, Stage};

    const CONTENT: [Signal; 4] = [
        Signal::Chunk,
        Signal::Title,
        Signal::Profile,
        Signal::Lexical,
    ];

    fn id(n: usize) -> Uuid {
        Uuid::from_u128(n as u128)
    }

    /// The platform's documents where there are none.
    fn none() -> HashSet<Uuid> {
        HashSet::new()
    }

    fn hit(document: usize) -> DocumentHit {
        DocumentHit {
            document: id(document),
            chunk: None,
            score: 0.5,
        }
    }

    fn chunk_hit(document: usize, chunk: usize) -> DocumentHit {
        DocumentHit {
            chunk: Some(id(chunk)),
            ..hit(document)
        }
    }

    fn list(signal: Signal, variant: usize, hits: Vec<DocumentHit>) -> RankedList {
        RankedList {
            signal,
            variant,
            group: 0,
            hits,
        }
    }

    fn docs(signal: Signal, variant: usize, documents: &[usize]) -> RankedList {
        list(signal, variant, documents.iter().map(|&d| hit(d)).collect())
    }

    fn lost(reason: &str) -> Degraded {
        Degraded {
            stage: Stage::Candidates,
            reason: reason.to_string(),
        }
    }

    fn fused(lists: Vec<RankedList>) -> Vec<Candidate> {
        let (candidates, degraded) = fuse(
            lists.into_iter().map(Ok).collect(),
            usize::MAX,
            &none(),
            1.0,
            DEFAULT_REWRITES_WEIGHT,
        )
        .unwrap();
        assert!(degraded.is_empty());
        candidates
    }

    fn order(candidates: &[Candidate]) -> Vec<Uuid> {
        candidates.iter().map(|c| c.document).collect()
    }

    #[test]
    fn agreement_of_ten_lists_beats_one_slightly_better_place() {
        let (agreed, single) = (1, 2);
        let mut lists = Vec::new();
        for signal in CONTENT.into_iter().chain([Signal::Leaf]) {
            for variant in 0..2 {
                // 40 documents that no other list holds, then the agreed one at place 40
                let base = 1_000 * (lists.len() + 1);
                let mut documents: Vec<usize> = (base..base + 40).collect();
                documents.push(agreed);
                lists.push(docs(signal, variant, &documents));
            }
        }
        assert_eq!(lists.len(), 10);
        lists[0].hits[39] = hit(single);
        let got = order(&fused(lists));
        let place = |d| got.iter().position(|x| *x == id(d)).unwrap();
        assert!(place(agreed) < place(single));
    }

    #[test]
    fn a_document_of_one_signal_survives_the_cut() {
        // all five signals agree on 5,000 documents; only BM25 finds document 9,999, at place 5
        let agreed: Vec<usize> = (1..=5_000).collect();
        let mut lexical = agreed.clone();
        lexical.insert(5, 9_999);
        let lists = vec![
            Ok(docs(Signal::Chunk, 0, &agreed)),
            Ok(docs(Signal::Title, 0, &agreed)),
            Ok(docs(Signal::Profile, 0, &agreed)),
            Ok(docs(Signal::Leaf, 0, &agreed)),
            Ok(docs(Signal::Lexical, 0, &lexical)),
        ];
        let (kept, _) = fuse(lists, 600, &none(), 1.0, DEFAULT_REWRITES_WEIGHT).unwrap();
        assert_eq!(kept.len(), 600);
        assert!(order(&kept).contains(&id(9_999)));
    }

    #[test]
    fn many_rewrites_of_one_signal_do_not_drown_the_others() {
        let mut lists: Vec<RankedList> = (0..10).map(|v| docs(Signal::Chunk, v, &[1])).collect();
        lists.push(docs(Signal::Title, 0, &[2]));
        lists.push(docs(Signal::Lexical, 0, &[2]));
        assert_eq!(order(&fused(lists)), vec![id(2), id(1)]);
    }

    #[test]
    fn the_question_weighs_more_than_all_its_rewrites() {
        let mut lists: Vec<RankedList> = (1..10).map(|v| docs(Signal::Chunk, v, &[1])).collect();
        lists.push(docs(Signal::Chunk, 0, &[2]));
        assert_eq!(order(&fused(lists)), vec![id(2), id(1)]);
    }

    #[test]
    fn the_rewrite_weight_scales_what_the_rewrites_together_say() {
        // two signals' rewrites hold document 1 at their first place; document 2 is first for the
        // question in the title signal
        let ranked = |rewrites_weight: f32| {
            let lists: Vec<std::result::Result<RankedList, Degraded>> = (1..=2)
                .flat_map(|variant| {
                    [
                        docs(Signal::Chunk, variant, &[1]),
                        docs(Signal::Title, variant, &[1]),
                    ]
                })
                .chain([docs(Signal::Title, 0, &[2])])
                .map(Ok)
                .collect();
            let (got, _) = fuse(lists, 10, &none(), 1.0, rewrites_weight).unwrap();
            order(&got)
        };
        // at the default the two signals' rewrites together weigh half of the question's single
        // first place, so its own place wins; at three quarters they would weigh half as much
        // again as that place
        assert_eq!(ranked(DEFAULT_REWRITES_WEIGHT), vec![id(2), id(1)]);
        assert_eq!(ranked(0.75), vec![id(1), id(2)]);
        // with no weight the rewrites add nothing, but keep their documents at the end
        assert_eq!(ranked(0.0), vec![id(2), id(1)]);
    }

    #[test]
    fn the_weight_of_the_word_search_counts_for_the_question_and_its_rewrites() {
        // two vector signals agree on document 1, only the words find document 2
        let lists = |variant: usize| -> Vec<std::result::Result<RankedList, Degraded>> {
            vec![
                Ok(docs(Signal::Chunk, variant, &[1])),
                Ok(docs(Signal::Title, variant, &[1])),
                Ok(docs(Signal::Lexical, variant, &[2])),
            ]
        };
        for variant in [0, 1] {
            let first = |weight: f32| {
                let (got, _) =
                    fuse(lists(variant), 10, &none(), weight, DEFAULT_REWRITES_WEIGHT).unwrap();
                assert_eq!(got.len(), 2, "no weight drops a document");
                got[0].document
            };
            assert_eq!(first(0.0), id(1));
            assert_eq!(first(1.0), id(1));
            assert_eq!(first(3.0), id(2));
        }
    }

    #[test]
    fn a_document_counts_once_per_list_at_its_best_place() {
        let twice = fused(vec![docs(Signal::Chunk, 0, &[1, 2, 1, 1])]);
        assert_eq!(order(&twice), vec![id(1), id(2)]);
        assert_eq!(
            twice[0].ranks,
            vec![SignalRank {
                signal: Signal::Chunk,
                variant: 0,
                rank: 0
            }]
        );
        assert_eq!(twice[0].retrieval, 1.0 / (RRF_K + 1.0));
        // the same list handed in twice is still one voice
        let again = fused(vec![
            docs(Signal::Chunk, 0, &[1, 2]),
            docs(Signal::Chunk, 0, &[1, 2]),
        ]);
        assert_eq!(again[0].retrieval, twice[0].retrieval);
    }

    /// Every content signal for a group of `documents`, whose scores lie around `scale`.
    fn group(at: usize, documents: std::ops::Range<usize>, scale: f32) -> Vec<RankedList> {
        let hits = |documents: std::ops::Range<usize>| -> Vec<DocumentHit> {
            let scored = |(i, d): (usize, usize)| DocumentHit {
                score: scale / (i + 1) as f32,
                ..hit(d)
            };
            documents.enumerate().map(scored).collect()
        };
        let list = |signal| RankedList {
            group: at,
            ..list(signal, 0, hits(documents.clone()))
        };
        CONTENT.into_iter().map(list).collect()
    }

    /// Whichever of the two is the caller's, and whatever the scale of its scores: a BM25 index of
    /// its own and an embedding model of its own both come down to that.
    #[test]
    fn five_documents_beside_two_thousand_neither_lead_nor_sink() {
        let large = 0..2_000;
        let small = 9_000..9_005;
        let mut seen: Option<Vec<Uuid>> = None;
        for (large_at, small_at) in [(0, 1), (1, 0)] {
            for scale in [0.001, 1.0, 1_000.0] {
                let mut lists = group(large_at, large.clone(), 1.0);
                lists.extend(group(small_at, small.clone(), scale));
                let mut candidates = fused(lists);
                assert_eq!(candidates.len(), 2_005);
                cut(&mut candidates, 600, &none());
                let got = order(&candidates);
                assert_eq!(got.len(), 600);
                let place = |d| got.iter().position(|x| *x == id(d));
                for d in small.clone() {
                    let place = place(d).expect("the cross-encoder reads all five");
                    assert!(place >= 100, "{d} leads at {place}");
                }
                assert_eq!(place(0), Some(0));
                assert_eq!(seen.get_or_insert_with(|| got.clone()), &got);

                // then the text decides: one of the five answers, the others are the worst
                let score = |c: &Candidate| match c.document {
                    d if d == id(9_004) => 0.99,
                    d if small.clone().any(|s| d == id(s)) => 0.0,
                    _ => 0.5 / (1.0 + c.retrieval.recip()),
                };
                let passages: Vec<(Passage, f32)> = candidates
                    .iter()
                    .map(|c| {
                        let passage = Passage {
                            document: c.document,
                            chunk: c.document,
                            at: 0..0,
                            text: String::new(),
                        };
                        (passage, score(c))
                    })
                    .collect();
                let scores: Vec<(&Passage, f32)> = passages.iter().map(|(p, s)| (p, *s)).collect();
                let ranked = crate::funnel::score::order(&candidates, &scores);
                let place = |d| ranked.iter().position(|s| s.document == id(d)).unwrap();
                assert!(place(9_004) < 40, "the judge does not see it");
                for weak in 9_000..9_004 {
                    assert!(place(weak) >= 100, "{weak} at {}", place(weak));
                }
            }
        }
    }

    #[test]
    fn large_groups_share_the_cut_and_one_group_is_only_shortened() {
        let mut lists = group(0, 0..500, 1.0);
        lists.extend(group(1, 1_000..1_500, 1.0));
        let mut both = fused(lists);
        cut(&mut both, 100, &none());
        assert_eq!(both.iter().filter(|c| c.group == 0).count(), 50);
        assert_eq!(both.len(), 100);

        let one = fused(group(0, 0..500, 1.0));
        let mut shortened = one.clone();
        cut(&mut shortened, 100, &none());
        assert_eq!(shortened, one[..100]);
    }

    /// How many of the caller's `own` documents and of each pack's survive the cut to 600, by the
    /// real path: a cut to 4,000 and then the one for the cross-encoder. Every group is checked to
    /// be its own best documents in their order.
    fn kept(own: usize, packs: &[usize]) -> (usize, Vec<usize>) {
        let mut lists = Vec::new();
        let mut platform = HashSet::new();
        // the caller's group is not always the first one
        for (at, size) in packs.iter().enumerate() {
            let documents = 100_000 * (at + 1)..100_000 * (at + 1) + size;
            platform.extend(documents.clone().map(id));
            lists.extend(group(at, documents, 1_000.0));
        }
        lists.extend(group(packs.len(), 0..own, 1.0));
        let lists = lists.into_iter().map(Ok).collect();
        let (mut candidates, _) =
            fuse(lists, 4_000, &platform, 1.0, DEFAULT_REWRITES_WEIGHT).unwrap();
        cut(&mut candidates, 600, &platform);
        let of = |at: usize, first: usize| {
            let documents: Vec<Uuid> = candidates
                .iter()
                .filter(|c| c.group == at)
                .map(|c| c.document)
                .collect();
            let best: Vec<Uuid> = (first..first + documents.len()).map(id).collect();
            assert_eq!(documents, best);
            documents.len()
        };
        let of_packs = (0..packs.len()).map(|at| of(at, 100_000 * (at + 1)));
        (of(packs.len(), 0), of_packs.collect())
    }

    #[test]
    fn packs_take_no_more_than_a_tenth_from_the_caller() {
        assert_eq!(kept(5_000, &[]), (600, vec![]));
        // place 540 of the caller's own order is read, whatever number of packs there is
        assert_eq!(kept(5_000, &[5_000]), (540, vec![60]));
        assert_eq!(kept(5_000, &[5_000, 5_000, 5_000]), (540, vec![20, 20, 20]));
        assert_eq!(kept(5_000, &[5, 5_000]), (540, vec![5, 55]));
        // a small pack takes what it needs
        assert_eq!(kept(5_000, &[5]), (595, vec![5]));
    }

    #[test]
    fn packs_get_every_place_the_caller_cannot_fill() {
        assert_eq!(kept(100, &[5_000]), (100, vec![500]));
        assert_eq!(kept(560, &[5_000]), (540, vec![60]));
        assert_eq!(kept(0, &[5_000]), (0, vec![600]));
        assert_eq!(kept(100, &[200]), (100, vec![200]));
    }

    #[test]
    fn the_best_of_a_large_pack_is_read_early_and_can_win() {
        let mut lists = group(0, 0..5_000, 1.0);
        lists.extend(group(1, 9_000..14_000, 1.0));
        let platform: HashSet<Uuid> = (9_000..14_000).map(id).collect();
        let mut candidates = fused(lists);
        cut(&mut candidates, 600, &platform);
        let got = order(&candidates);
        assert_eq!(got[0], id(0), "the caller's own wins the first place");
        let place = got.iter().position(|d| *d == id(9_000)).unwrap();
        assert!(place < 15, "{place}");
        // even a small cut has a place for it
        let mut few = fused(group(0, 0..50, 1.0));
        few.extend(fused(group(1, 9_000..9_050, 1.0)));
        cut(&mut few, 5, &platform);
        assert_eq!(few.iter().filter(|c| c.group == 1).count(), 1);
    }

    #[test]
    fn one_group_with_documents_of_both_is_only_shortened() {
        let both = fused(group(0, 0..500, 1.0));
        for platform in [250..500, 0..500] {
            let platform: HashSet<Uuid> = platform.map(id).collect();
            let mut shortened = both.clone();
            cut(&mut shortened, 100, &platform);
            assert_eq!(shortened, both[..100]);
        }
    }

    #[test]
    fn the_chunk_is_the_one_with_the_best_place_and_the_question_wins_ties() {
        let got = fused(vec![
            list(Signal::Lexical, 0, vec![hit(1), hit(2)]),
            list(Signal::Chunk, 2, vec![chunk_hit(2, 22), chunk_hit(1, 12)]),
            list(
                Signal::Chunk,
                0,
                vec![chunk_hit(3, 30), chunk_hit(1, 10), chunk_hit(2, 20)],
            ),
        ]);
        let chunk = |d| got.iter().find(|c| c.document == id(d)).unwrap().chunk;
        assert_eq!(chunk(1), Some(id(10)), "equal places: the question's chunk");
        assert_eq!(chunk(2), Some(id(22)), "place 0 in a rewrite beats place 2");
        let without = fused(vec![docs(Signal::Title, 0, &[4])]);
        assert_eq!(without[0].chunk, None, "no list named a chunk");
    }

    #[test]
    fn the_order_of_the_lists_changes_nothing() {
        let mut lists = vec![
            Ok(list(
                Signal::Chunk,
                0,
                (0..50).map(|i| chunk_hit(i * 7 % 50, 100 + i)).collect(),
            )),
            Ok(list(
                Signal::Chunk,
                1,
                (0..50).map(|i| chunk_hit(i * 11 % 50, 200 + i)).collect(),
            )),
            Err(lost("title search timed out")),
            Err(lost("leaf search failed")),
        ];
        for (i, signal) in CONTENT.into_iter().skip(1).enumerate() {
            let documents: Vec<usize> = (0..50).map(|n| n * (3 + 10 * i) % 50).collect();
            lists.push(Ok(docs(signal, 0, &documents)));
        }
        let expected = fuse(lists.clone(), 30, &none(), 1.0, DEFAULT_REWRITES_WEIGHT).unwrap();
        for _ in 0..lists.len() {
            lists.rotate_left(1);
            assert_eq!(
                fuse(lists.clone(), 30, &none(), 1.0, DEFAULT_REWRITES_WEIGHT).unwrap(),
                expected
            );
        }
        lists.reverse();
        assert_eq!(
            fuse(lists, 30, &none(), 1.0, DEFAULT_REWRITES_WEIGHT).unwrap(),
            expected
        );
    }

    #[test]
    fn equal_scores_end_in_the_document_id() {
        let got = fused(vec![
            docs(Signal::Title, 0, &[9]),
            docs(Signal::Chunk, 0, &[5]),
            docs(Signal::Lexical, 0, &[7]),
        ]);
        assert_eq!(order(&got), vec![id(5), id(7), id(9)]);
    }

    #[test]
    fn a_failed_search_is_handed_back_and_the_rest_still_counts() {
        let (got, degraded) = fuse(
            vec![
                Err(lost("BM25 index is not loaded")),
                Ok(docs(Signal::Chunk, 0, &[1])),
            ],
            10,
            &none(),
            1.0,
            DEFAULT_REWRITES_WEIGHT,
        )
        .unwrap();
        assert_eq!(order(&got), vec![id(1)]);
        assert_eq!(degraded, vec![lost("BM25 index is not loaded")]);
    }

    #[test]
    fn no_answer_at_all_is_an_error_but_an_empty_answer_is_not() {
        let err = fuse(
            vec![Err(lost("b timed out")), Err(lost("a refused"))],
            10,
            &none(),
            1.0,
            DEFAULT_REWRITES_WEIGHT,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("[a refused; b timed out]"),
            "{err}"
        );
        assert!(fuse(Vec::new(), 10, &none(), 1.0, DEFAULT_REWRITES_WEIGHT).is_err());
        let (got, _) = fuse(
            vec![Ok(docs(Signal::Chunk, 0, &[]))],
            10,
            &none(),
            1.0,
            DEFAULT_REWRITES_WEIGHT,
        )
        .unwrap();
        assert!(got.is_empty());
    }
}
