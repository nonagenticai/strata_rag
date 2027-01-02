//! Scores passages once and orders the documents.
//!
//! The cross-encoder reads text and is the better judge, but it reads only a passage or two per
//! document. So its order is fused with the retrieval order instead of replacing it: one bad passage
//! does not throw out a document that retrieval put near the top.

use std::collections::{HashMap, HashSet};
use std::time::Duration;

use futures_util::stream::{FuturesUnordered, StreamExt};
use tokio::time::{Instant, timeout_at};
use uuid::Uuid;

use super::{Candidate, Degraded, Passage, Scored, Signal, Stage};
use crate::inference::InferenceHandle;

/// The constant of the reciprocal-rank fusion of the two orders. Far below the usual 60, because
/// the judge reads only about 40 documents and the first few of either order must be among them.
/// When the two orders agree on everything else, a document fifth in one and last in the other
/// lands around place 20; with 60 it would land past place 50.
const FUSION_K: f32 = 10.0;

/// The constant of the word search's vote. Words are a sparse signal: unlike the two orders above,
/// one list's high place is not sure of much next to a vector match, so the vote falls away
/// slower and weighs less.
const WORD_K: f32 = 60.0;

/// What a place in the question's own word-search list adds to a document's fused score. On
/// saved run traces it lifted gold documents into the judge's top without losing one.
const WORD_WEIGHT: f32 = 0.75;

/// Passages in one provider call. Every call has a fixed cost, and a provider that serves one call
/// at a time gains nothing from more of them. To be settled on the deployed reranker: passages a
/// second at 20, 32, 64 and 128 passages of 60 tokens, with one call in flight.
pub const BATCH: usize = 64;

/// Passages sorted by length together. The blocks follow the retrieval order, so what the deadline
/// cuts off are the documents retrieval put last.
const BLOCK: usize = BATCH * 8;

/// What [`score`] brings back.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Scoring {
    /// In the order of [`order`].
    pub documents: Vec<Scored>,
    /// The cross-encoder's score of every passage, in the order the passages were handed in. `None`
    /// for one without a score.
    pub passages: Vec<Option<f32>>,
    /// Everything that went unscored.
    pub degraded: Vec<Degraded>,
}

/// Scores `candidates`' passages and orders the documents by [`order`].
///
/// Passages are read in rounds: first the first passage of every document, then each further
/// passage only for the leading `rescore_share` of the documents the order so far puts first
/// ([`reach_after`]). The order is rebuilt from the cross-encoder scores that came in before each
/// round and no other signal takes part in the choice. `concurrency` is the number of provider
/// calls in flight. After `deadline` the scores that came in are used and the rest is given up.
///
/// Never fails: without any score the documents come back in retrieval order.
pub async fn score(
    inf: &InferenceHandle,
    question: &str,
    candidates: &[Candidate],
    passages: &[Passage],
    concurrency: usize,
    rescore_share: f32,
    deadline: Duration,
) -> Scoring {
    let wanted: HashMap<Uuid, usize> = candidates
        .iter()
        .enumerate()
        .map(|(rank, c)| (c.document, rank))
        .collect();
    let mut by_passage = vec![None; passages.len()];
    // the candidates' passages, by candidate rank; within a document the order handed in
    let mut ordered: Vec<(usize, &Passage)> = passages
        .iter()
        .enumerate()
        .filter(|(_, p)| wanted.contains_key(&p.document))
        .collect();
    ordered.sort_by_key(|(_, p)| wanted.get(&p.document));
    let mut degraded = Vec::new();
    let mut degrade = |reason: String| {
        degraded.push(Degraded {
            stage: Stage::Score,
            reason,
        });
    };

    let covered: HashSet<Uuid> = ordered.iter().map(|(_, p)| p.document).collect();
    if covered.len() < wanted.len() {
        degrade(format!(
            "{} of {} documents had no passage to score",
            wanted.len() - covered.len(),
            wanted.len()
        ));
    }

    // each candidate's passages as positions in `ordered`
    let mut by_rank: Vec<Vec<usize>> = vec![Vec::new(); candidates.len()];
    for (at, (_, p)) in ordered.iter().enumerate() {
        if let Some(rank) = wanted.get(&p.document) {
            by_rank[*rank].push(at);
        }
    }
    let deepest = by_rank.iter().map(Vec::len).max().unwrap_or(0);

    // The passages round `phase` reads: every document's first passage, then the `phase`th passage
    // of the leading `reach` documents of the order built from the scores so far. They are taken in
    // candidate order, so a deadline still cuts off the documents retrieval put last.
    let picks = |phase: usize, reach: usize, scores: &[Option<f32>]| -> Vec<usize> {
        let ranks: Vec<usize> = if phase == 0 {
            (0..candidates.len()).collect()
        } else {
            let scored: Vec<(&Passage, f32)> = ordered
                .iter()
                .enumerate()
                .filter_map(|(at, (_, p))| Some((*p, scores[at]?)))
                .collect();
            let mut ranks: Vec<usize> = order(candidates, &scored)
                .into_iter()
                .take(reach)
                .map(|s| s.retrieval_rank)
                .collect();
            ranks.sort_unstable();
            ranks
        };
        ranks
            .into_iter()
            .filter_map(|rank| by_rank.get(rank)?.get(phase).copied())
            .collect()
    };

    let started = Instant::now();
    let mut scores: Vec<Option<f32>> = vec![None; ordered.len()];
    let mut attempted = 0usize;
    let mut reach = candidates.len();
    let mut phase = 0usize;
    let mut timed_out = false;
    let mut cut_short = false;
    while phase < deepest {
        let chosen = picks(phase, reach, &scores);
        if chosen.is_empty() {
            break;
        }
        let left = deadline.saturating_sub(started.elapsed());
        if left.is_zero() {
            cut_short = true;
            break;
        }
        let texts: Vec<&str> = chosen
            .iter()
            .map(|&at| ordered[at].1.text.as_str())
            .collect();
        let (got, in_time) = score_texts(inf, question, &texts, concurrency, left).await;
        attempted += chosen.len();
        for (&at, score) in chosen.iter().zip(got) {
            scores[at] = score;
        }
        if !in_time {
            timed_out = true;
            cut_short = true;
            break;
        }
        reach = reach_after(reach, rescore_share);
        phase += 1;
    }

    let scored_count = scores.iter().filter(|s| s.is_some()).count();
    if cut_short {
        // the passages the rounds that did not run would have read, from the scores that did come in
        let mut planned = attempted;
        let mut next = phase + usize::from(timed_out);
        let mut next_reach = if timed_out {
            reach_after(reach, rescore_share)
        } else {
            reach
        };
        while next < deepest {
            planned += picks(next, next_reach, &scores).len();
            next_reach = reach_after(next_reach, rescore_share);
            next += 1;
        }
        degrade(format!(
            "the cross-encoder scored {scored_count} of {planned} passages in {} s",
            deadline.as_secs()
        ));
    } else if scored_count < attempted {
        degrade(format!(
            "the cross-encoder scored {scored_count} of {attempted} passages"
        ));
    }

    let scored: Vec<(&Passage, f32)> = ordered
        .iter()
        .enumerate()
        .filter_map(|(at, (_, p))| Some((*p, scores[at]?)))
        .collect();
    for ((at, _), score) in ordered.iter().zip(&scores) {
        by_passage[*at] = *score;
    }
    Scoring {
        documents: order(candidates, &scored),
        passages: by_passage,
        degraded,
    }
}

/// How many documents read their next passage: the leading `share` of `reach` documents.
///
/// A share of 0.7 takes the default 600 scored documents from 600 first passages to 420 second
/// and 294 third passages (1314 instead of 1800). A share of 1 reads every passage of every
/// document, 0 only one passage of each.
fn reach_after(reach: usize, share: f32) -> usize {
    let share = if share.is_finite() {
        f64::from(share.clamp(0.0, 1.0))
    } else {
        1.0
    };
    ((reach as f64 * share).ceil() as usize).min(reach)
}

/// One score per text, in input order, and whether all calls ended before the deadline. `None` for
/// a text whose batch failed or was not reached.
async fn score_texts(
    inf: &InferenceHandle,
    question: &str,
    texts: &[&str],
    concurrency: usize,
    deadline: Duration,
) -> (Vec<Option<f32>>, bool) {
    let until = Instant::now() + deadline;
    // A provider pads a batch to its longest text, so texts of similar length go together.
    let mut order: Vec<usize> = (0..texts.len()).collect();
    for block in order.chunks_mut(BLOCK) {
        block.sort_by_key(|&i| texts[i].len());
    }
    let mut waiting = order.chunks(BATCH).map(<[usize]>::to_vec);
    let mut calls = FuturesUnordered::new();
    for batch in waiting.by_ref().take(concurrency.max(1)) {
        calls.push(score_batch(inf, question, texts, batch));
    }
    let mut out = vec![None; texts.len()];
    loop {
        let (batch, scores) = match timeout_at(until, calls.next()).await {
            Ok(Some(done)) => done,
            Ok(None) => return (out, true),
            Err(_) => return (out, false),
        };
        for (i, score) in batch.into_iter().zip(scores) {
            out[i] = score.is_finite().then_some(score);
        }
        if let Some(batch) = waiting.next() {
            calls.push(score_batch(inf, question, texts, batch));
        }
    }
}

/// The scores of one batch, tried twice; none when both calls failed.
async fn score_batch(
    inf: &InferenceHandle,
    question: &str,
    texts: &[&str],
    batch: Vec<usize>,
) -> (Vec<usize>, Vec<f32>) {
    let passages: Vec<String> = batch.iter().map(|&i| texts[i].to_string()).collect();
    for _ in 0..2 {
        match inf.rerank(question.to_string(), passages.clone()).await {
            Ok(scores) => return (batch, scores),
            // the provider's own message goes to the log only: `reason` reaches the client
            Err(err) => tracing::warn!(error = %err, "a batch of passages was not scored"),
        }
    }
    (batch, Vec::new())
}

/// Orders `candidates` (best first) by the scores of their passages.
///
/// A document's score is the highest of its passages. The documents with a score are ordered by
/// `1 / (FUSION_K + place)` in the cross-encoder order plus the same in the retrieval order, places
/// counted from 1, plus [`word_vote`] when the question's own word-search list named it. On a tie
/// the cross-encoder's order holds, and its own ties (its scores saturate) follow the retrieval
/// order, which ends in the document id.
///
/// A document without a score is not moved: it stays at its retrieval place and the scored ones
/// fill the places around it. Its `fused` repeats that of the scored document ahead of it, so
/// `fused` never rises along the result.
pub fn order(candidates: &[Candidate], scores: &[(&Passage, f32)]) -> Vec<Scored> {
    let mut best: HashMap<Uuid, (Uuid, f32)> = HashMap::new();
    for &(passage, score) in scores {
        let entry = best
            .entry(passage.document)
            .or_insert((passage.chunk, score));
        // equal scores: the lower chunk id, so the order of the passages does not matter
        if score > entry.1 || (score == entry.1 && passage.chunk < entry.0) {
            *entry = (passage.chunk, score);
        }
    }

    // every sort below is stable, so ties keep the order they arrive in
    let mut read: Vec<(usize, Uuid, (Uuid, f32))> = candidates
        .iter()
        .enumerate()
        .filter_map(|(rank, c)| Some((rank, c.document, *best.get(&c.document)?)))
        .collect();
    read.sort_by(|a, b| b.2.1.total_cmp(&a.2.1));
    let mut read: Vec<Scored> = read
        .into_iter()
        .enumerate()
        .map(|(place, (retrieval_rank, document, best))| Scored {
            document,
            best: Some(best),
            retrieval_rank,
            fused: vote(place) + vote(retrieval_rank) + word_vote(&candidates[retrieval_rank]),
        })
        .collect();
    read.sort_by(|a, b| b.fused.total_cmp(&a.fused));

    let mut ahead = read.first().map(|s| s.fused);
    let mut read = read.into_iter();
    let mut out = Vec::with_capacity(candidates.len());
    for (rank, candidate) in candidates.iter().enumerate() {
        let next = if best.contains_key(&candidate.document) {
            read.next()
        } else {
            None
        };
        let scored = next.unwrap_or(Scored {
            document: candidate.document,
            best: None,
            retrieval_rank: rank,
            fused: ahead.unwrap_or_else(|| vote(rank)),
        });
        if scored.best.is_some() {
            ahead = Some(scored.fused);
        }
        out.push(scored);
    }
    out
}

/// What a place (from 0) in one order is worth.
fn vote(place: usize) -> f32 {
    1.0 / (FUSION_K + (place + 1) as f32)
}

/// The word search's vote for one candidate: `WORD_WEIGHT / (WORD_K + place)` at its place (from
/// 0) in the question's own word-search list (variant 0, not a rewrite), and none when that list
/// did not name it. The candidate order already fuses every list the document is in; this keeps
/// the documents the words put high among them when the cross-encoder disagrees with the order.
fn word_vote(candidate: &Candidate) -> f32 {
    candidate
        .ranks
        .iter()
        .find(|r| r.signal == Signal::Lexical && r.variant == 0)
        .map_or(0.0, |r| WORD_WEIGHT / (WORD_K + (r.rank + 1) as f32))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use super::*;
    use crate::error::{Result, StrataError};
    use crate::funnel::SignalRank;
    use crate::inference::{EmbedProvider, InputType, Limits, RerankProvider};
    use crate::routing::BoxFut;

    fn id(n: usize) -> Uuid {
        Uuid::from_u128(n as u128)
    }

    /// Documents `0..n` in retrieval order.
    fn candidates(n: usize) -> Vec<Candidate> {
        (0..n)
            .map(|i| Candidate {
                group: 0,
                document: id(i),
                retrieval: 1.0 / (i + 1) as f32,
                ranks: Vec::new(),
                chunk: None,
            })
            .collect()
    }

    /// The text is its own score, see [`Server`].
    fn passage(document: usize, chunk: usize, score: f32) -> Passage {
        Passage {
            document: id(document),
            chunk: id(chunk),
            at: 0..0,
            text: format!("{score}"),
        }
    }

    fn ordered(n: usize, scored: &[(Passage, f32)]) -> Vec<Scored> {
        let scores: Vec<(&Passage, f32)> = scored.iter().map(|(p, s)| (p, *s)).collect();
        order(&candidates(n), &scores)
    }

    fn one_each(scores: &[(usize, f32)]) -> Vec<(Passage, f32)> {
        scores
            .iter()
            .map(|&(d, s)| (passage(d, 1_000 + d, s), s))
            .collect()
    }

    fn place(scored: &[Scored], document: usize) -> usize {
        scored
            .iter()
            .position(|s| s.document == id(document))
            .unwrap()
    }

    fn documents(scored: &[Scored]) -> Vec<Uuid> {
        scored.iter().map(|s| s.document).collect()
    }

    fn assert_fused_never_rises(scored: &[Scored]) {
        assert!(scored.windows(2).all(|w| w[0].fused >= w[1].fused));
    }

    #[test]
    fn a_document_takes_its_best_passage_and_that_passages_score() {
        let scored = [
            (passage(0, 10, 0.2), 0.2),
            (passage(0, 12, 0.9), 0.9),
            (passage(0, 11, 0.9), 0.9),
            (passage(1, 20, 0.5), 0.5),
        ];
        let got = ordered(2, &scored);
        assert_eq!(
            got[0].best,
            Some((id(11), 0.9)),
            "a tie goes to the lower id"
        );
        assert_eq!(got[1].best, Some((id(20), 0.5)));
        let mut reversed = scored.to_vec();
        reversed.reverse();
        assert_eq!(ordered(2, &reversed), got);
    }

    #[test]
    fn one_bad_passage_does_not_throw_out_a_well_retrieved_document() {
        // the cross-encoder agrees with retrieval on all 600 but puts document 5 last
        let scores: Vec<(usize, f32)> = (0..600)
            .map(|d| {
                (
                    d,
                    if d == 5 {
                        0.0
                    } else {
                        1.0 - d as f32 / 1_000.0
                    },
                )
            })
            .collect();
        let got = ordered(600, &one_each(&scores));
        assert!(place(&got, 5) > 5, "the bad passage still costs places");
        assert!(place(&got, 5) < 40, "place {}", place(&got, 5));
        assert_fused_never_rises(&got);
    }

    #[test]
    fn the_cross_encoders_favourite_rises_from_deep_in_retrieval() {
        let scores: Vec<(usize, f32)> = (0..600)
            .map(|d| {
                (
                    d,
                    if d == 500 {
                        1.0
                    } else {
                        0.9 - d as f32 / 1_000.0
                    },
                )
            })
            .collect();
        let got = ordered(600, &one_each(&scores));
        assert!(place(&got, 500) < 40, "place {}", place(&got, 500));
        assert_eq!(got[place(&got, 500)].retrieval_rank, 500);
    }

    #[test]
    fn saturated_scores_keep_the_retrieval_order() {
        let got = ordered(4, &one_each(&[(3, 0.99), (1, 0.99), (0, 0.99), (2, 0.99)]));
        assert_eq!(documents(&got), vec![id(0), id(1), id(2), id(3)]);
    }

    #[test]
    fn the_word_search_lifts_a_document_the_cross_encoder_ties() {
        let mut candidates = candidates(2);
        // the cross-encoder prefers document 1 and retrieval prefers document 0: equal fused
        let scored = [(passage(1, 11, 0.9), 0.9), (passage(0, 10, 0.8), 0.8)];
        let scores: Vec<(&Passage, f32)> = scored.iter().map(|(p, s)| (p, *s)).collect();
        let before = order(&candidates, &scores);
        assert_eq!(
            documents(&before),
            vec![id(1), id(0)],
            "the cross-encoder's order holds the tie"
        );
        assert_eq!(before[0].fused, before[1].fused);

        // the question's own word list puts document 0 first
        candidates[0].ranks.push(SignalRank {
            signal: Signal::Lexical,
            variant: 0,
            rank: 0,
        });
        let after = order(&candidates, &scores);
        assert_eq!(documents(&after), vec![id(0), id(1)]);
        assert_eq!(
            after[0].fused,
            before[1].fused + WORD_WEIGHT / (WORD_K + 1.0)
        );
        assert_fused_never_rises(&after);
    }

    #[test]
    fn a_rewrites_word_list_and_other_signals_do_not_vote() {
        let mut candidates = candidates(2);
        let scored = [(passage(1, 11, 0.9), 0.9), (passage(0, 10, 0.8), 0.8)];
        let scores: Vec<(&Passage, f32)> = scored.iter().map(|(p, s)| (p, *s)).collect();
        // document 0 is first in a rewrite's word list and in the chunk list, not the question's
        candidates[0].ranks.push(SignalRank {
            signal: Signal::Lexical,
            variant: 1,
            rank: 0,
        });
        candidates[0].ranks.push(SignalRank {
            signal: Signal::Chunk,
            variant: 0,
            rank: 0,
        });
        let after = order(&candidates, &scores);
        assert_eq!(
            documents(&after),
            vec![id(1), id(0)],
            "the tie is kept as it was"
        );
        assert_eq!(after[0].fused, after[1].fused);
    }

    #[test]
    fn a_document_without_a_score_stays_at_its_retrieval_place() {
        // the cross-encoder reverses the scored ones; 0, 3 and 5 were not scored
        let got = ordered(6, &one_each(&[(1, 0.1), (2, 0.2), (4, 0.9)]));
        for unscored in [0, 3, 5] {
            assert_eq!(place(&got, unscored), unscored);
            assert_eq!(got[unscored].best, None);
            assert_eq!(got[unscored].retrieval_rank, unscored);
        }
        assert_eq!(got.len(), 6);
        assert_fused_never_rises(&got);
    }

    #[test]
    fn without_any_score_the_retrieval_order_comes_back() {
        let got = ordered(3, &[]);
        assert_eq!(documents(&got), vec![id(0), id(1), id(2)]);
        assert_fused_never_rises(&got);
        assert!(got[0].fused > got[2].fused);
    }

    /// Longer than any test takes.
    const PATIENCE: Duration = Duration::from_secs(60);

    /// A rerank provider that scores a passage by the number its text starts with, fails a batch
    /// holding "FAIL", never answers one holding "HANG", and records the batches and the calls in
    /// flight.
    #[derive(Default)]
    struct Server {
        batches: Mutex<Vec<Vec<String>>>,
        in_flight: AtomicUsize,
        max_in_flight: AtomicUsize,
    }

    impl EmbedProvider for Server {
        fn embed<'a>(&'a self, _: &'a [String], _: InputType) -> BoxFut<'a, Result<Vec<Vec<f32>>>> {
            Box::pin(async { Ok(Vec::new()) })
        }
    }

    impl RerankProvider for Server {
        fn rerank<'a>(
            &'a self,
            _: &'a str,
            passages: &'a [String],
        ) -> BoxFut<'a, Result<Vec<f32>>> {
            Box::pin(async move {
                self.batches.lock().unwrap().push(passages.to_vec());
                let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                self.max_in_flight.fetch_max(now, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(5)).await;
                self.in_flight.fetch_sub(1, Ordering::SeqCst);
                if passages.iter().any(|p| p.contains("HANG")) {
                    std::future::pending::<()>().await;
                }
                if passages.iter().any(|p| p.contains("FAIL")) {
                    return Err(StrataError::Upstream {
                        service: "rerank",
                        message: "secret-host refused".into(),
                    });
                }
                Ok(passages
                    .iter()
                    .map(|p| p.split(' ').next().unwrap().parse().unwrap())
                    .collect())
            })
        }
    }

    fn handle(server: &Arc<Server>) -> InferenceHandle {
        InferenceHandle::new(server.clone(), server.clone(), Limits::default())
    }

    #[tokio::test]
    async fn every_passage_is_sent_once_in_batches_of_similar_length() {
        // short and long texts alternate; each carries its own score
        let n = BATCH * 3;
        let texts: Vec<String> = (0..n)
            .map(|i| format!("{} {}", i as f32 / 100.0, "x".repeat((i % 3) * 400)))
            .collect();
        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let server = Arc::new(Server::default());
        let (got, in_time) = score_texts(&handle(&server), "q", &refs, 1, PATIENCE).await;
        assert!(in_time);

        let expected: Vec<Option<f32>> = (0..n).map(|i| Some(i as f32 / 100.0)).collect();
        assert_eq!(got, expected, "scores come back in input order");
        let batches = server.batches.lock().unwrap();
        let mut sent: Vec<String> = batches.concat();
        let mut all = texts.clone();
        sent.sort();
        all.sort();
        assert_eq!(sent, all);
        for batch in batches.iter() {
            let lengths = batch.iter().map(String::len);
            let spread = lengths.clone().max().unwrap() - lengths.min().unwrap();
            assert!(spread < 100, "a batch mixes lengths: {spread}");
        }
    }

    #[tokio::test]
    async fn the_concurrency_is_the_callers() {
        for concurrency in [1, 3] {
            let server = Arc::new(Server::default());
            let passages: Vec<Passage> = (0..BATCH * 6).map(|d| passage(d, d, 0.5)).collect();
            let candidates = candidates(passages.len());
            let scoring = score(
                &handle(&server),
                "q",
                &candidates,
                &passages,
                concurrency,
                1.0,
                PATIENCE,
            )
            .await;
            assert!(scoring.degraded.is_empty());
            assert_eq!(server.max_in_flight.load(Ordering::SeqCst), concurrency);
        }
    }

    #[tokio::test]
    async fn a_failed_batch_leaves_its_documents_in_place_and_is_reported() {
        // the failing text is the longest, so it falls in the last batch with the 0.9 ones
        let n = BATCH * 2;
        let mut passages: Vec<Passage> = (0..n).map(|d| passage(d, d, 0.5)).collect();
        for p in &mut passages[..BATCH] {
            p.text = "0.9 with a longer text".into();
        }
        passages[0].text = "FAIL with the very longest text".into();
        let server = Arc::new(Server::default());
        let Scoring {
            documents: got,
            passages: scores,
            degraded,
        } = score(
            &handle(&server),
            "q",
            &candidates(n),
            &passages,
            1,
            1.0,
            PATIENCE,
        )
        .await;
        for (d, scored) in got.iter().take(BATCH).enumerate() {
            assert_eq!(scored.document, id(d));
            assert_eq!(scored.best, None);
        }
        assert!(got[BATCH..].iter().all(|s| s.best.is_some()));
        assert!(scores[..BATCH].iter().all(Option::is_none));
        assert!(scores[BATCH..].iter().all(|s| *s == Some(0.5)));
        assert_eq!(
            degraded,
            vec![Degraded {
                stage: Stage::Score,
                reason: "the cross-encoder scored 64 of 128 passages".into()
            }]
        );
    }

    #[tokio::test]
    async fn the_deadline_keeps_the_scores_that_came_in() {
        // the text that hangs belongs to the last document, so its block is sent last
        let n = BLOCK + 1;
        let mut passages: Vec<Passage> = (0..n).map(|d| passage(d, d, 0.5)).collect();
        passages[n - 1].text = "HANG".into();
        passages.reverse();
        let server = Arc::new(Server::default());
        let deadline = Duration::from_secs(2);
        let Scoring {
            documents: got,
            passages: scores,
            degraded,
        } = score(
            &handle(&server),
            "q",
            &candidates(n),
            &passages,
            1,
            1.0,
            deadline,
        )
        .await;
        assert!(got[..BLOCK].iter().all(|s| s.best.is_some()));
        assert_eq!(got[BLOCK].best, None);
        // the passages were handed in with the last document first
        assert_eq!(scores[0], None);
        assert!(scores[1..].iter().all(|s| *s == Some(0.5)));
        assert_eq!(
            degraded[0].reason,
            "the cross-encoder scored 512 of 513 passages in 2 s"
        );
    }

    #[tokio::test]
    async fn when_all_scoring_fails_the_retrieval_order_comes_back_degraded() {
        let mut passages: Vec<Passage> = (0..3).map(|d| passage(d, d, 0.5)).collect();
        passages[1].text = "FAIL".into();
        let server = Arc::new(Server::default());
        let Scoring {
            documents: got,
            passages: scores,
            degraded,
        } = score(
            &handle(&server),
            "q",
            &candidates(3),
            &passages,
            1,
            1.0,
            PATIENCE,
        )
        .await;
        assert_eq!(documents(&got), vec![id(0), id(1), id(2)]);
        assert!(got.iter().all(|s| s.best.is_none()));
        assert_eq!(scores, [None; 3]);
        assert_eq!(degraded.len(), 1);
        assert_eq!(
            degraded[0].reason, "the cross-encoder scored 0 of 3 passages",
            "the provider's message stays out of the reason"
        );
    }

    #[tokio::test]
    async fn a_document_without_a_passage_is_reported_and_strangers_are_not_scored() {
        let server = Arc::new(Server::default());
        let passages = [
            passage(2, 12, 0.9),
            passage(7, 17, 1.0),
            passage(0, 10, 0.1),
        ];
        let Scoring {
            documents: got,
            passages: scores,
            degraded,
        } = score(
            &handle(&server),
            "q",
            &candidates(3),
            &passages,
            1,
            1.0,
            PATIENCE,
        )
        .await;
        assert_eq!(got.len(), 3);
        assert_eq!(scores, [Some(0.9), None, Some(0.1)]);
        assert_eq!(place(&got, 1), 1);
        assert_eq!(server.batches.lock().unwrap().concat().len(), 2);
        assert_eq!(degraded.len(), 1);
        assert_eq!(
            degraded[0].reason,
            "1 of 3 documents had no passage to score"
        );
    }

    #[tokio::test]
    async fn nothing_to_score_calls_no_provider() {
        let server = Arc::new(Server::default());
        let got = score(&handle(&server), "q", &[], &[], 1, 1.0, PATIENCE).await;
        assert_eq!(got, Scoring::default());
        assert!(server.batches.lock().unwrap().is_empty());
    }

    /// A passage whose text names its document and passage number after its own score.
    fn named_passage(document: usize, which: usize, score: f32) -> Passage {
        Passage {
            document: id(document),
            chunk: id(1_000 + 10 * document + which),
            at: 0..0,
            text: format!("{score:.2} d{document:02} p{which}"),
        }
    }

    fn text_score(text: &str) -> f32 {
        text.split(' ').next().unwrap().parse().unwrap()
    }

    fn text_document(text: &str) -> usize {
        text.split(' ')
            .nth(1)
            .unwrap()
            .trim_start_matches('d')
            .parse()
            .unwrap()
    }

    fn text_passage(text: &str) -> usize {
        text.split(' ')
            .nth(2)
            .unwrap()
            .trim_start_matches('p')
            .parse()
            .unwrap()
    }

    /// `n` documents of three passages each: first passages rise with the document, second and
    /// third carry the given scores.
    fn three_passages(n: usize, second: f32, third: f32) -> Vec<Passage> {
        (0..n)
            .flat_map(|d| {
                [
                    named_passage(d, 1, 0.10 + d as f32 / 100.0),
                    named_passage(d, 2, second),
                    named_passage(d, 3, third),
                ]
            })
            .collect()
    }

    #[test]
    fn the_reach_shrinks_by_the_share_each_passage() {
        assert_eq!(reach_after(600, 0.7), 420);
        assert_eq!(reach_after(420, 0.7), 294);
        assert_eq!(reach_after(10, 0.7), 7);
        assert_eq!(reach_after(3, 0.7), 3);
        assert_eq!(reach_after(600, 1.0), 600);
        assert_eq!(reach_after(600, 0.0), 0);
        assert_eq!(reach_after(600, f32::NAN), 600, "a missing share reads all");
        assert_eq!(reach_after(600, 2.0), 600, "a share above one reads all");
    }

    #[tokio::test]
    async fn each_further_passage_is_read_for_the_leading_share_in_rounds() {
        let n = 10;
        // every document's second passage would beat its first if it were read
        let passages = three_passages(n, 0.90, 0.40);
        let candidates = candidates(n);
        let server = Arc::new(Server::default());
        let scoring = score(
            &handle(&server),
            "q",
            &candidates,
            &passages,
            1,
            0.7,
            PATIENCE,
        )
        .await;
        assert!(scoring.degraded.is_empty());

        // round one: the first passage of every document
        let first: Vec<(&Passage, f32)> = (0..n)
            .map(|d| (&passages[3 * d], text_score(&passages[3 * d].text)))
            .collect();
        let order1 = order(&candidates, &first);
        let reach1 = reach_after(n, 0.7);
        let docs2: HashSet<Uuid> = order1.iter().take(reach1).map(|s| s.document).collect();
        // round two: the second passage of those documents; then the third of their leading share
        let second: Vec<(&Passage, f32)> = passages
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 3 == 1 && docs2.contains(&id(i / 3)))
            .map(|(_, p)| (p, text_score(&p.text)))
            .collect();
        let mut so_far = first.clone();
        // the first list holds the first passage of every document; add the second passages
        so_far.extend(second.iter().copied());
        let order2 = order(&candidates, &so_far);
        let reach2 = reach_after(reach1, 0.7);
        let docs3: HashSet<Uuid> = order2.iter().take(reach2).map(|s| s.document).collect();

        let batches = server.batches.lock().unwrap();
        assert_eq!(batches.len(), 3, "one round per passage");
        let mut sent: Vec<Vec<usize>> = batches
            .iter()
            .map(|batch| {
                let mut docs: Vec<usize> = batch.iter().map(|t| text_document(t)).collect();
                docs.sort_unstable();
                docs
            })
            .collect();
        let mut expected2: Vec<usize> = docs2.iter().map(|d| d.as_u128() as usize).collect();
        expected2.sort_unstable();
        let mut expected3: Vec<usize> = docs3.iter().map(|d| d.as_u128() as usize).collect();
        expected3.sort_unstable();
        assert_eq!(sent.remove(0), (0..n).collect::<Vec<_>>());
        assert!(batches[0].iter().all(|t| text_passage(t) == 1));
        assert_eq!(sent.remove(0), expected2);
        assert!(batches[1].iter().all(|t| text_passage(t) == 2));
        assert_eq!(sent.remove(0), expected3);
        assert!(batches[2].iter().all(|t| text_passage(t) == 3));
        assert_eq!(reach1, 7);
        assert_eq!(reach2, 5);
        drop(batches);

        // only the scored passages carry a score; the rest are left unread
        for (i, text) in passages.iter().enumerate() {
            let (d, which) = (i / 3, i % 3 + 1);
            let read = which == 1
                || (which == 2 && docs2.contains(&id(d)))
                || (which == 3 && docs3.contains(&id(d)));
            assert_eq!(scoring.passages[i].is_some(), read, "passage {i}");
            if read {
                assert_eq!(scoring.passages[i], Some(text_score(&text.text)));
            }
        }
        // a document outside the share keeps its first-passage best, not the unread 0.90
        let left_out = (0..n)
            .find(|d| !docs2.contains(&id(*d)))
            .expect("a document was left out");
        let scored = scoring
            .documents
            .iter()
            .find(|s| s.document == id(left_out))
            .unwrap();
        assert_eq!(
            scored.best,
            Some((
                passages[3 * left_out].chunk,
                text_score(&passages[3 * left_out].text)
            ))
        );
        // the order is the one rule over the passages that were read
        let read: Vec<(&Passage, f32)> = passages
            .iter()
            .enumerate()
            .filter(|(i, _)| scoring.passages[*i].is_some())
            .map(|(_, p)| (p, text_score(&p.text)))
            .collect();
        assert_eq!(scoring.documents, order(&candidates, &read));
    }

    #[tokio::test]
    async fn a_share_of_one_reads_every_passage_and_zero_reads_only_the_first() {
        let n = 10;
        let passages = three_passages(n, 0.50, 0.40);
        for (share, texts) in [(1.0, 30), (0.0, 10)] {
            let server = Arc::new(Server::default());
            let scoring = score(
                &handle(&server),
                "q",
                &candidates(n),
                &passages,
                1,
                share,
                PATIENCE,
            )
            .await;
            assert!(scoring.degraded.is_empty(), "{share}");
            assert_eq!(server.batches.lock().unwrap().concat().len(), texts);
            assert_eq!(
                scoring.passages.iter().filter(|s| s.is_some()).count(),
                texts
            );
        }
    }

    #[tokio::test]
    async fn equal_first_passages_break_by_candidate_order_and_a_second_run_is_the_same() {
        let n = 4;
        let passages: Vec<Passage> = (0..n)
            .flat_map(|d| {
                [
                    named_passage(d, 1, 0.50),
                    named_passage(d, 2, 0.90),
                    named_passage(d, 3, 0.40),
                ]
            })
            .collect();
        let earlier = Arc::new(Server::default());
        let first = score(
            &handle(&earlier),
            "q",
            &candidates(n),
            &passages,
            1,
            0.5,
            PATIENCE,
        )
        .await;
        let server = Arc::new(Server::default());
        let second = score(
            &handle(&server),
            "q",
            &candidates(n),
            &passages,
            1,
            0.5,
            PATIENCE,
        )
        .await;
        assert_eq!(first, second, "equal input gives equal output");
        // reach_after(4, 0.5) = 2: the two earlier candidates read their second passage
        assert!(first.passages[1].is_some() && first.passages[4].is_some());
        assert!(first.passages[7].is_none() && first.passages[10].is_none());
        // reach_after(2, 0.5) = 1: only the first candidate reads its third passage
        assert!(first.passages[2].is_some());
        assert!(first.passages[5].is_none());
        let batches = server.batches.lock().unwrap();
        let mut sent2: Vec<usize> = batches[1].iter().map(|t| text_document(t)).collect();
        sent2.sort_unstable();
        assert_eq!(sent2, [0, 1]);
    }

    #[tokio::test]
    async fn a_deadline_that_stops_a_later_round_is_reported() {
        // 20 documents, share 0.7: 20 first, 14 second and 10 third passages would be read
        let n = 20;
        let mut passages: Vec<Passage> = (0..n)
            .flat_map(|d| {
                [
                    named_passage(d, 1, 0.99 - d as f32 / 100.0),
                    named_passage(d, 2, 0.50),
                    named_passage(d, 3, 0.40),
                ]
            })
            .collect();
        // the first selected document's second passage hangs, so the second round never ends
        passages[1].text = "HANG".into();
        let server = Arc::new(Server::default());
        let deadline = Duration::from_secs(1);
        let scoring = score(
            &handle(&server),
            "q",
            &candidates(n),
            &passages,
            1,
            0.7,
            deadline,
        )
        .await;
        assert_eq!(
            scoring.degraded,
            vec![Degraded {
                stage: Stage::Score,
                reason: "the cross-encoder scored 20 of 44 passages in 1 s".into(),
            }]
        );
        // the first round was scored; nothing after it
        for d in 0..n {
            assert!(scoring.passages[3 * d].is_some(), "document {d}");
            assert!(scoring.passages[3 * d + 1].is_none(), "document {d}");
            assert!(scoring.passages[3 * d + 2].is_none(), "document {d}");
        }
        let sent = server.batches.lock().unwrap().concat();
        assert_eq!(sent.len(), 20 + 14, "the third round was never sent");
        assert!(sent.iter().all(|t| !t.ends_with(" p3")));
    }

    #[tokio::test]
    async fn a_failed_later_round_is_reported_and_the_last_round_still_runs() {
        // 10 documents, share 0.7: 10 first, 7 second and 5 third passages are tried
        let n = 10;
        let mut passages: Vec<Passage> = (0..n)
            .flat_map(|d| {
                [
                    named_passage(d, 1, 0.90 - d as f32 / 100.0),
                    named_passage(d, 2, 0.50),
                    named_passage(d, 3, 0.40),
                ]
            })
            .collect();
        // the second round fails as a batch; the third round still runs on the first round's order
        passages[1].text = "FAIL".into();
        let server = Arc::new(Server::default());
        let scoring = score(
            &handle(&server),
            "q",
            &candidates(n),
            &passages,
            1,
            0.7,
            PATIENCE,
        )
        .await;
        assert_eq!(
            scoring.degraded,
            vec![Degraded {
                stage: Stage::Score,
                reason: "the cross-encoder scored 15 of 22 passages".into(),
            }]
        );
        assert!(
            scoring.passages[1].is_none(),
            "the failed passage stays unscored"
        );
        let first = scoring
            .documents
            .iter()
            .find(|s| s.document == id(0))
            .unwrap();
        assert_eq!(
            first.best,
            Some((passages[0].chunk, text_score(&passages[0].text)))
        );
        for d in 0..5 {
            assert!(
                scoring.passages[3 * d + 2].is_some(),
                "round three, document {d}"
            );
        }
        for d in 5..n {
            assert!(scoring.passages[3 * d + 2].is_none(), "document {d}");
        }
        assert_eq!(
            documents(&scoring.documents),
            (0..n).map(id).collect::<Vec<_>>()
        );
    }
}
