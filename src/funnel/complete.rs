//! Stage 6: one more round when the judge shows that something is missing.
//!
//! It searches for the parts of the question no document covers, and takes the documents related
//! to the ones that answer: a thread's next message need not resemble the question. When nothing
//! answers and there is no part to search for, the judge reads the next documents instead. The new
//! documents are judged once. There is never a second extra round.

use std::collections::HashSet;

use futures_util::future::join_all;
use uuid::Uuid;

use super::judge::{Asked, Judgement};
use super::retrieve::{Reader, Searched};
use super::run::{Found, Options, judged, out_of_time, score};
use super::trace::Tracer;
use super::{Candidate, Degraded, Passage, Scored, Stage, candidates};
use crate::inference::InferenceHandle;

/// Documents scored in this round, over all its searches.
const DOCUMENTS: usize = 80;
/// Related documents taken for each document that answers.
const RELATED: usize = 10;

/// The parts to search for again, as positions in [`Asked::parts`]. `None`: no round is needed. A
/// judge that failed is no reason for one, because it does not say that anything is missing.
pub fn missing(judgement: &Judgement) -> Option<Vec<usize>> {
    match &judgement.uncovered {
        Some(parts) if !parts.is_empty() => Some(parts.clone()),
        _ => {
            let none_answers = judgement.degraded.is_none()
                && !judgement.documents.is_empty()
                && judgement.documents.iter().all(|d| d.verdict.is_none());
            none_answers.then(Vec::new)
        }
    }
}

/// One search of this round and the documents it brought.
struct Line {
    question: String,
    /// The vector of `question`, per group of the reader.
    vectors: Vec<Vec<Vec<f32>>>,
    candidates: Vec<Candidate>,
}

/// What the first round leaves to this one.
pub struct Before<'a> {
    /// [`missing`]
    pub parts: Vec<usize>,
    /// The documents the judge has read.
    pub shown: HashSet<Uuid>,
    /// The vectors of the question, per group of the reader.
    pub question: &'a [Vec<Vec<f32>>],
    /// The first unused variant number, for the trace.
    pub variant: usize,
}

/// Runs the round and adds what it finds to `found`.
pub async fn round(
    reader: &Reader<'_>,
    inf: &InferenceHandle,
    asked: Asked<'_>,
    before: Before<'_>,
    options: &Options,
    found: &mut Found,
    tracer: &mut Tracer,
) {
    let mut degraded = Vec::new();
    let lines = search(
        reader,
        asked,
        &before,
        options.lexical_weight,
        options.rewrites_weight,
        found,
        &mut degraded,
        tracer,
    )
    .await;
    tracer.candidates(
        lines
            .iter()
            .flat_map(|l| l.candidates.iter().map(|c| c.document)),
    );
    tracer.lap(Stage::Candidates);

    let (scored, passages) = if lines.is_empty() {
        let next: Vec<Scored> = found
            .scored
            .iter()
            .filter(|s| !before.shown.contains(&s.document))
            .take(options.limits.judge)
            .cloned()
            .collect();
        let documents: HashSet<Uuid> = next.iter().map(|s| s.document).collect();
        let passages = found
            .passages
            .iter()
            .filter(|p| documents.contains(&p.document))
            .cloned()
            .collect();
        (next, passages)
    } else {
        score_lines(reader, inf, &lines, options, found, &mut degraded, tracer).await
    };

    if !scored.is_empty() {
        let limits = options.limits;
        let judgement = judged(reader, inf, asked, &scored, &passages, limits, tracer).await;
        found.add(scored, passages, judgement);
    }
    found.degraded.append(&mut degraded);
    tracer.lap(Stage::Judge);
}

/// The new documents of every search: one for each missing part, and the related documents.
async fn search(
    reader: &Reader<'_>,
    asked: Asked<'_>,
    before: &Before<'_>,
    lexical_weight: f32,
    rewrites_weight: f32,
    found: &mut Found,
    degraded: &mut Vec<Degraded>,
    tracer: &mut Tracer,
) -> Vec<Line> {
    let parts: Vec<String> = before
        .parts
        .iter()
        .filter_map(|&part| asked.parts.get(part).cloned())
        .collect();
    let answering: Vec<Uuid> = found
        .ranked
        .iter()
        .filter(|d| d.verdict.is_some())
        .map(|d| d.document)
        .collect();
    // each search may find first what the judge has read already
    let depth = before.shown.len() + DOCUMENTS;
    let (searched, related) = tokio::join!(
        reader.search(&parts, before.variant, depth),
        reader.related(&answering, RELATED),
    );

    let Searched {
        searches,
        vectors,
        platform,
    } = searched;
    found.platform.extend(platform);
    let mut lists = Vec::new();
    for search in searches {
        match search {
            Ok(list) => {
                tracer.signal(
                    list.signal,
                    list.variant,
                    list.hits.iter().map(|h| (h.document, h.score)),
                );
                lists.push(list);
            }
            Err(lost) => degraded.push(lost),
        }
    }
    let mut lines = Vec::new();
    for (i, part) in parts.into_iter().enumerate() {
        // each part is a question of its own here
        let own: Vec<_> = lists
            .iter()
            .filter(|list| list.variant == before.variant + i)
            .cloned()
            .map(|mut list| {
                list.variant = 0;
                Ok(list)
            })
            .collect();
        let Ok((mut candidates, _)) =
            candidates::fuse(own, depth, &found.platform, lexical_weight, rewrites_weight)
        else {
            continue; // every search for it failed and is in `degraded`
        };
        candidates.retain(|c| !before.shown.contains(&c.document));
        lines.push(Line {
            question: part,
            vectors: vectors
                .iter()
                .map(|of_group| of_group.get(i).cloned().into_iter().collect())
                .collect(),
            candidates,
        });
    }

    match related {
        Ok(related) => {
            // a related document belongs to the owner of the one it is related to
            for sibling in &related {
                if found.platform.contains(&sibling.of) {
                    found.platform.insert(sibling.document);
                }
            }
            // the nearest relation of every answering document first
            let by_document: Vec<Vec<Uuid>> = answering
                .iter()
                .map(|&of| {
                    let own = related.iter().filter(|s| s.of == of);
                    own.map(|s| s.document).collect()
                })
                .collect();
            let candidates: Vec<Candidate> = take_turns(by_document, |document| *document)
                .into_iter()
                .filter(|document| !before.shown.contains(document))
                .enumerate()
                .map(|(place, document)| Candidate {
                    group: 0, // one list already, whatever leaves they are in
                    document,
                    retrieval: 1.0 / (place + 1) as f32,
                    ranks: Vec::new(),
                    chunk: None,
                })
                .collect();
            if !candidates.is_empty() {
                lines.push(Line {
                    question: asked.question.to_string(),
                    vectors: before.question.to_vec(),
                    candidates,
                });
            }
        }
        Err(lost) => degraded.push(lost),
    }
    let share = DOCUMENTS / lines.len().max(1);
    for line in &mut lines {
        candidates::cut(&mut line.candidates, share, &found.platform);
    }
    lines
}

/// Scores each line's documents against its own question. The results take turns, because scores
/// for different questions do not compare.
async fn score_lines(
    reader: &Reader<'_>,
    inf: &InferenceHandle,
    lines: &[Line],
    options: &Options,
    found: &Found,
    degraded: &mut Vec<Degraded>,
    tracer: &mut Tracer,
) -> (Vec<Scored>, Vec<Passage>) {
    let platform = &found.platform;

    // one after the other: each reads over all connections of the question
    let mut selections = Vec::with_capacity(lines.len());
    for l in lines {
        let selection = reader
            .passages(
                &l.question,
                &[],
                &l.vectors,
                &l.candidates,
                options.limits.passages,
            )
            .await;
        selections.push(selection.unwrap_or_else(out_of_time));
    }
    tracer.lap(Stage::Passages);

    let results = join_all(lines.iter().zip(&selections).map(|(line, selection)| {
        score(
            inf,
            &line.question,
            &line.candidates,
            &selection.passages,
            platform,
            options,
            reader.budget.scoring_again(),
        )
    }))
    .await;
    let mut lists = Vec::with_capacity(results.len());
    for (scoring, selection) in results.into_iter().zip(&selections) {
        tracer.passages(selection.passages.iter().zip(scoring.passages));
        lists.push(scoring.documents);
        degraded.extend(scoring.degraded);
    }
    let scored = take_turns(lists, |s| s.document);
    tracer.scored(scored.iter().map(|s| (s.document, s.best, s.fused)));
    tracer.lap(Stage::Score);

    let mut passages: Vec<Passage> = Vec::new();
    for selection in selections {
        degraded.extend(selection.degraded);
        for passage in selection.passages {
            if !passages.contains(&passage) {
                passages.push(passage);
            }
        }
    }
    (scored, passages)
}

/// The first of every list, then the second of every list, and so on; a document counts once.
fn take_turns<T>(lists: Vec<Vec<T>>, document: impl Fn(&T) -> Uuid) -> Vec<T> {
    let mut seen = HashSet::new();
    let mut lists: Vec<_> = lists.into_iter().map(Vec::into_iter).collect();
    let mut out = Vec::new();
    loop {
        let before = lists.iter().map(ExactSizeIterator::len).sum::<usize>();
        if before == 0 {
            return out;
        }
        for list in &mut lists {
            if let Some(item) = list.next()
                && seen.insert(document(&item))
            {
                out.push(item);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::judge::{Judged, Verdict};
    use super::*;

    fn id(n: u128) -> Uuid {
        Uuid::from_u128(n)
    }

    fn judgement(verdicts: &[Option<Verdict>], uncovered: Option<Vec<usize>>) -> Judgement {
        Judgement {
            documents: verdicts
                .iter()
                .zip(1..)
                .map(|(verdict, n)| Judged {
                    document: id(n),
                    verdict: *verdict,
                    parts: Vec::new(),
                })
                .collect(),
            uncovered,
            ..Judgement::default()
        }
    }

    #[test]
    fn a_round_is_needed_for_uncovered_parts_and_when_nothing_answers() {
        let full = Some(Verdict::Full);
        assert_eq!(missing(&judgement(&[full], None)), None);
        assert_eq!(missing(&judgement(&[full], Some(vec![]))), None);
        assert_eq!(missing(&judgement(&[full], Some(vec![2]))), Some(vec![2]));
        assert_eq!(missing(&judgement(&[None, None], None)), Some(vec![]));
        assert_eq!(missing(&judgement(&[], None)), None, "nothing was found");
    }

    #[test]
    fn a_failed_judge_does_not_start_a_round() {
        let mut failed = judgement(&[None], None);
        failed.degraded = Some(Degraded {
            stage: Stage::Judge,
            reason: "the chat call failed".to_string(),
        });
        assert_eq!(missing(&failed), None);
    }

    #[test]
    fn lists_take_turns_and_a_document_counts_once() {
        let lists = vec![
            vec![id(1), id(2), id(3)],
            vec![],
            vec![id(4), id(1), id(5), id(6)],
        ];
        let got = take_turns(lists, |d| *d);
        assert_eq!(got, [1, 4, 2, 3, 5, 6].map(id));
    }
}
