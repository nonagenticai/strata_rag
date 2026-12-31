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

/// What all rewrites of the question weigh together in one signal; the question itself weighs one.
/// The rewrites share it, so asking more of them never gives a signal more say, and they can
/// support what the question found but not outvote it.
const REWRITES_WEIGHT: f32 = 0.5;

/// A signal's say. The signals that find a document by its own content count equally: no saved
/// measurement supports a finer split. A leaf vouches for its neighbourhood and not for the
/// document, so it counts half.
fn signal_weight(signal: Signal) -> f32 {
    match signal {
        Signal::Chunk | Signal::Title | Signal::Profile | Signal::Lexical => 1.0,
        Signal::Leaf => 0.5,
    }
}

/// Orders the documents of every list and keeps the best `keep`.
///
/// `searches` holds one entry per search that was started, so a failed one is an `Err` that names
/// the loss. It comes back in the second value next to the candidates. An error when no search
/// answered; a search that answered with no hits did answer.
///
/// The result does not depend on the order of `searches`. Lists of the same signal and variant are
/// parts of one list, one for each group of leaves, and are merged by the hits' own scores before
/// places are counted: the best of five documents must not stand beside the best of a million just
/// because its list is short. The scores of two groups come from the same formula; that their
/// embedding models or word statistics may differ makes the merge rough, not one-sided by size. A
/// document counts once in a list, at its best place.
///
/// `keep` needs no share per signal. The places of a list add up slowly (at most about 5.3 for
/// 12,000 hits), and the weights of all lists add up to at most 6.75, so fewer than 2,400 documents
/// can ever stand above one that a single content signal put fifth for the question itself.
pub fn fuse(
    searches: Vec<std::result::Result<RankedList, Degraded>>,
    keep: usize,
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

    let lists = merge_groups(lists);
    let variants: BTreeSet<(Signal, usize)> = lists.iter().map(|l| (l.signal, l.variant)).collect();
    let weight = |signal: Signal, variant: usize| {
        let share = if variant == 0 {
            1.0
        } else {
            let rewrites = variants.iter().filter(|v| v.0 == signal && v.1 > 0).count();
            REWRITES_WEIGHT / rewrites as f32
        };
        signal_weight(signal) * share
    };
    let weights: HashMap<(Signal, usize), f32> = variants
        .iter()
        .map(|&(s, v)| ((s, v), weight(s, v)))
        .collect();

    let mut found: HashMap<Uuid, Found> = HashMap::new();
    for list in &lists {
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
    candidates.truncate(keep);
    Ok((candidates, degraded))
}

/// One list per signal and variant. Every list keeps its own order; between lists the better score
/// goes first.
fn merge_groups(lists: Vec<RankedList>) -> Vec<RankedList> {
    let mut parts: BTreeMap<(Signal, usize), Vec<RankedList>> = BTreeMap::new();
    for list in lists {
        let key = (list.signal, list.variant);
        parts.entry(key).or_default().push(list);
    }
    let merge = |((signal, variant), parts): ((Signal, usize), Vec<RankedList>)| {
        let mut parts: Vec<_> = parts
            .into_iter()
            .map(|list| list.hits.into_iter().peekable())
            .collect();
        let mut seen = HashSet::new();
        let mut hits = Vec::new();
        loop {
            // ties end in the ids, so the order of the lists does not show
            let next = parts
                .iter_mut()
                .enumerate()
                .filter_map(|(at, part)| Some((*part.peek()?, at)))
                .min_by(|(a, _), (b, _)| {
                    b.score
                        .total_cmp(&a.score)
                        .then(a.document.cmp(&b.document))
                        .then(a.chunk.cmp(&b.chunk))
                });
            let Some((hit, at)) = next else { break };
            parts[at].next();
            if seen.insert(hit.document) {
                hits.push(hit);
            }
        }
        RankedList {
            signal,
            variant,
            hits,
        }
    };
    parts.into_iter().map(merge).collect()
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
    use crate::funnel::{DocumentHit, Stage};

    const CONTENT: [Signal; 4] = [
        Signal::Chunk,
        Signal::Title,
        Signal::Profile,
        Signal::Lexical,
    ];

    fn id(n: usize) -> Uuid {
        Uuid::from_u128(n as u128)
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
        let (candidates, degraded) = fuse(lists.into_iter().map(Ok).collect(), usize::MAX).unwrap();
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
        let (kept, _) = fuse(lists, 600).unwrap();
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

    #[test]
    fn a_small_pack_does_not_rank_high_because_its_lists_are_short() {
        let scored = |document: usize, score: f32| DocumentHit {
            score,
            ..hit(document)
        };
        // 2,000 documents of the caller from 0.9 down, and a pack of five around 0.6, one of
        // which fits the question better than anything the caller has
        let mut lists = Vec::new();
        for signal in CONTENT {
            let own = (0..2_000).map(|d| scored(d, 0.9 - d as f32 / 4_000.0));
            lists.push(list(signal, 0, own.collect()));
            let mut pack = vec![scored(9_000, 0.95)];
            pack.extend((1..5).map(|d| scored(9_000 + d, 0.6 - d as f32 / 1_000.0)));
            lists.push(list(signal, 0, pack));
        }
        let got = order(&fused(lists));
        let place = |d| got.iter().position(|x| *x == id(d)).unwrap();
        assert_eq!(place(9_000), 0);
        for weak in 9_001..9_005 {
            assert!(place(weak) > 1_000, "{weak} at {}", place(weak));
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
        let expected = fuse(lists.clone(), 30).unwrap();
        for _ in 0..lists.len() {
            lists.rotate_left(1);
            assert_eq!(fuse(lists.clone(), 30).unwrap(), expected);
        }
        lists.reverse();
        assert_eq!(fuse(lists, 30).unwrap(), expected);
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
        )
        .unwrap();
        assert_eq!(order(&got), vec![id(1)]);
        assert_eq!(degraded, vec![lost("BM25 index is not loaded")]);
    }

    #[test]
    fn no_answer_at_all_is_an_error_but_an_empty_answer_is_not() {
        let err = fuse(vec![Err(lost("b timed out")), Err(lost("a refused"))], 10).unwrap_err();
        assert!(
            err.to_string().contains("[a refused; b timed out]"),
            "{err}"
        );
        assert!(fuse(Vec::new(), 10).is_err());
        let (got, _) = fuse(vec![Ok(docs(Signal::Chunk, 0, &[]))], 10).unwrap();
        assert!(got.is_empty());
    }
}
