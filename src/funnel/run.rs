//! One question through the whole funnel, up to the documents and their order. What becomes of
//! them is the caller's choice: rows of a query, or with [`Found::context`] the sources of an
//! answer.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use uuid::Uuid;

use super::complete::{self, Before};
use super::context::{self, Context, Shown};
use super::judge::{Asked, Judged, Judgement, judge};
use super::retrieve::Reader;
use super::trace::{Placement, Tracer};
use super::understand::understand;
use super::{Candidate, Degraded, Intent, Limits, Passage, Scored, Stage, candidates};
use crate::db::search::fetch_chunks;
use crate::error::Result;
use crate::inference::InferenceHandle;
use crate::precedence::{self, DEFAULT_DEDUP_JACCARD, Layer, PrecedenceOpts, Ranked};
use crate::query::Timings;
use crate::search::elapsed_ms;

/// Time for all calls to the cross-encoder in the first round. The scores that came in by then are
/// used.
const SCORE_DEADLINE: Duration = Duration::from_secs(45);
/// Documents that go into the prompt behind those with a verdict.
const UNJUDGED: usize = 5;
/// Documents that go into the prompt when the judge gave no verdict.
const WITHOUT_VERDICT: usize = 30;
/// An answer put together from several documents needs more of them.
const SET_CONTEXT: usize = 2;

/// What a request and the settings decide.
#[derive(Debug, Clone)]
pub struct Options {
    pub limits: Limits,
    /// Calls to the cross-encoder in flight.
    pub concurrency: usize,
    /// Scored documents below this are dropped; 0 drops none.
    pub min_score: f32,
    /// Subtracted from the score of a platform document, so the caller's own win near-ties.
    pub platform_penalty: f32,
    /// Platform documents below this after the penalty are dropped.
    pub platform_min_score: Option<f32>,
    /// Rows the caller will show.
    pub rows: usize,
}

/// The documents found for one question, best first, and what is known about them.
#[derive(Debug, Default)]
pub struct Found {
    pub intent: Intent,
    /// Every document left after scoring: those with a verdict, then the others by score.
    pub ranked: Vec<Judged>,
    pub scored: Vec<Scored>,
    pub passages: Vec<Passage>,
    /// Those of the scored documents that belong to the platform owner.
    pub platform: HashSet<Uuid>,
    /// The chunk that brought a document here, for one that was not scored.
    nearest: HashMap<Uuid, Uuid>,
    pub degraded: Vec<Degraded>,
    /// `embed`: until the question was understood, `search`: until the passages were chosen,
    /// `rerank`: scoring, judging and the extra round. `total` is the caller's.
    pub timings: Timings,
}

/// Runs the stages. An error only when no search answered or the database is gone; anything less
/// is in [`Found::degraded`].
pub async fn run(
    reader: &Reader<'_>,
    inf: &InferenceHandle,
    question: &str,
    options: &Options,
    tracer: &mut Tracer,
) -> Result<Found> {
    let started = Instant::now();
    let limits = options.limits;
    let mut found = Found::default();

    // The question's own searches do not wait for the chat call.
    let texts = [question.to_string()];
    let (own, (understood, others, embed)) =
        tokio::join!(reader.search(&texts, 0, limits.retrieve), async {
            let (understood, lost) = understand(inf, question).await;
            found.degraded.extend(lost);
            tracer.intent(understood.intent);
            tracer.lap(Stage::Understand);
            let embed = elapsed_ms(started);
            let others = reader
                .search(&understood.rewrites, 1, limits.retrieve)
                .await;
            (understood, others, embed)
        });
    found.intent = understood.intent;
    found.timings.embed = embed;

    let mut searches = own.searches;
    searches.extend(others.searches);
    for list in searches.iter().flatten() {
        tracer.signal(
            list.signal,
            list.variant,
            list.hits.iter().map(|h| h.document),
        );
    }
    let (mut candidates, lost) = candidates::fuse(searches, limits.retrieve)?;
    found.degraded.extend(lost);
    tracer.candidates(candidates.iter().map(|c| c.document));
    candidates.truncate(limits.score);
    found.nearest = candidates
        .iter()
        .filter_map(|c| Some((c.document, c.chunk?)))
        .collect();
    let documents: Vec<Uuid> = candidates.iter().map(|c| c.document).collect();
    found.platform = reader.platform(&documents).await?;
    tracer.lap(Stage::Candidates);

    // The question's vector leads in every group. A group without one gets none at all, or a
    // rewrite would pass for the question.
    let vectors: Vec<Vec<Vec<f32>>> = own
        .vectors
        .iter()
        .zip(others.vectors)
        .map(|(own, others)| {
            let others = others.into_iter().filter(|_| !own.is_empty());
            own.iter().cloned().chain(others).collect()
        })
        .collect();
    let selection = reader
        .passages(question, &understood.rewrites, &vectors, &candidates)
        .await;
    found.passages = selection.passages;
    found.degraded.extend(selection.degraded);
    tracer.passages(found.passages.iter().map(|p| (p.document, p.chunk)));
    tracer.lap(Stage::Passages);
    found.timings.search = elapsed_ms(started).saturating_sub(embed);

    let (scored, lost) = score(
        inf,
        question,
        &candidates,
        &found.passages,
        &found.platform,
        options,
        SCORE_DEADLINE,
    )
    .await;
    found.degraded.extend(lost);
    tracer.scored(scored.iter().map(|s| (s.document, s.best, s.fused)));
    tracer.lap(Stage::Score);

    let asked = Asked {
        question,
        intent: understood.intent,
        parts: &understood.parts,
    };
    let judgement = judge(
        inf,
        reader.pool(),
        reader.owners,
        asked,
        &scored,
        &found.passages,
        limits.judge,
    )
    .await;
    let shown: HashSet<Uuid> = scored
        .iter()
        .take(limits.judge)
        .map(|s| s.document)
        .collect();
    tracer.judged(
        scored.iter().take(limits.judge).map(|s| s.document),
        judgement
            .documents
            .iter()
            .filter(|d| d.verdict.is_some())
            .map(|d| d.document),
    );
    tracer.lap(Stage::Judge);
    let missing = complete::missing(&judgement);
    found.scored = scored;
    found.ranked = judgement.documents;
    found.degraded.extend(judgement.degraded);

    if let Some(parts) = missing {
        let before = Before {
            parts,
            shown,
            question: &own.vectors,
            variant: 1 + understood.rewrites.len(),
        };
        if let Err(err) =
            complete::round(reader, inf, asked, before, options, &mut found, tracer).await
        {
            tracing::warn!(error = %err, "the extra round failed; keeping the first");
            found.degraded.push(Degraded {
                stage: Stage::Judge,
                reason: "the search for what was missing failed".to_string(),
            });
        }
    }
    found.drop_copies(reader, options.rows).await?;

    // one failure may be met by several searches
    let mut told = HashSet::new();
    found
        .degraded
        .retain(|d| told.insert((d.stage, d.reason.clone())));
    for lost in &found.degraded {
        tracer.degraded(lost);
    }
    found.timings.rerank = elapsed_ms(started)
        .saturating_sub(embed)
        .saturating_sub(found.timings.search);
    Ok(found)
}

/// [`super::score::score`], then the rules on scores: the cut-offs, and the caller's own knowledge
/// before the platform's.
pub(super) async fn score(
    inf: &InferenceHandle,
    question: &str,
    candidates: &[Candidate],
    passages: &[Passage],
    platform: &HashSet<Uuid>,
    options: &Options,
    deadline: Duration,
) -> (Vec<Scored>, Vec<Degraded>) {
    let (scored, degraded) = super::score::score(
        inf,
        question,
        candidates,
        passages,
        options.concurrency,
        deadline,
    )
    .await;
    (apply_rules(candidates, scored, platform, options), degraded)
}

fn apply_rules(
    candidates: &[Candidate],
    mut scored: Vec<Scored>,
    platform: &HashSet<Uuid>,
    options: &Options,
) -> Vec<Scored> {
    if options.min_score > 0.0 {
        // a document that could not be scored is not known to be poor
        scored.retain(|s| s.best.is_none_or(|(_, score)| score >= options.min_score));
    }
    if !scored.iter().any(|s| platform.contains(&s.document)) {
        return scored;
    }
    for s in &mut scored {
        if platform.contains(&s.document)
            && let Some((_, score)) = &mut s.best
        {
            *score -= options.platform_penalty;
        }
    }
    if let Some(min) = options.platform_min_score {
        scored.retain(|s| {
            !platform.contains(&s.document) || s.best.is_none_or(|(_, score)| score >= min)
        });
    }
    // the penalty changed the scores, so the order is made again from them
    let kept: HashSet<Uuid> = scored.iter().map(|s| s.document).collect();
    let candidates: Vec<Candidate> = candidates
        .iter()
        .filter(|c| kept.contains(&c.document))
        .cloned()
        .collect();
    let best: Vec<(Passage, f32)> = scored
        .iter()
        .filter_map(|s| {
            let (chunk, score) = s.best?;
            let passage = Passage {
                document: s.document,
                chunk,
                text: String::new(),
            };
            Some((passage, score))
        })
        .collect();
    let best: Vec<(&Passage, f32)> = best.iter().map(|(p, score)| (p, *score)).collect();
    super::score::order(&candidates, &best)
}

impl Found {
    /// Adds the documents of the extra round. The first round's come first among equal verdicts.
    pub(super) fn add(
        &mut self,
        scored: Vec<Scored>,
        passages: Vec<Passage>,
        judgement: Judgement,
    ) {
        let new: HashSet<Uuid> = scored.iter().map(|s| s.document).collect();
        self.scored.retain(|s| !new.contains(&s.document));
        self.passages.retain(|p| !new.contains(&p.document));
        self.scored.extend(scored);
        self.passages.extend(passages);
        for judged in judgement.documents {
            match self
                .ranked
                .iter_mut()
                .find(|d| d.document == judged.document)
            {
                Some(known) => *known = judged,
                None => self.ranked.push(judged),
            }
        }
        // stable; no verdict sorts last
        self.ranked
            .sort_by_key(|d| (d.verdict.is_none(), d.verdict));
        self.degraded.extend(judgement.degraded);
    }

    /// Drops a platform document whose best chunk repeats one of the caller's own, within the part
    /// of the ranking that is used.
    async fn drop_copies(&mut self, reader: &Reader<'_>, rows: usize) -> Result<()> {
        let used = rows.max(self.for_prompt().len());
        let head: Vec<Uuid> = self.ranked.iter().take(used).map(|d| d.document).collect();
        if !head.iter().any(|d| self.platform.contains(d)) {
            return Ok(());
        }
        let chunks: Vec<Uuid> = head.iter().filter_map(|&d| self.best_chunk(d).0).collect();
        let mut texts: HashMap<Uuid, String> = fetch_chunks(reader.pool(), reader.owners, &chunks)
            .await?
            .into_iter()
            .map(|chunk| (chunk.document_id, chunk.text))
            .collect();
        let rows: Vec<Row> = head
            .iter()
            .enumerate()
            .filter_map(|(place, document)| {
                Some(Row {
                    document: *document,
                    layer: if self.platform.contains(document) {
                        Layer::Platform
                    } else {
                        Layer::Tenant
                    },
                    // the order stands; only copies go
                    score: -(place as f32),
                    text: texts.remove(document)?,
                })
            })
            .collect();
        let compared: HashSet<Uuid> = rows.iter().map(|r| r.document).collect();
        let only_copies = PrecedenceOpts {
            platform_penalty: 0.0,
            platform_min_score: None,
            dedup_jaccard: DEFAULT_DEDUP_JACCARD,
        };
        let kept: HashSet<Uuid> = precedence::apply(rows, &only_copies, used)
            .into_iter()
            .map(|r| r.document)
            .collect();
        self.ranked
            .retain(|d| !compared.contains(&d.document) || kept.contains(&d.document));
        Ok(())
    }

    /// The chunk that speaks for `document`, and its score when it was scored.
    pub fn best_chunk(&self, document: Uuid) -> (Option<Uuid>, Option<f32>) {
        let best = self
            .scored
            .iter()
            .find(|s| s.document == document)
            .and_then(|s| s.best);
        if let Some((chunk, score)) = best {
            return (Some(chunk), Some(score));
        }
        let first = self.passages.iter().find(|p| p.document == document);
        let chunk = first
            .map(|p| p.chunk)
            .or_else(|| self.nearest.get(&document).copied());
        (chunk, None)
    }

    /// The documents for the answer prompt: those with a verdict and a few behind them, or without
    /// any verdict the first [`WITHOUT_VERDICT`].
    pub fn for_prompt(&self) -> Vec<Uuid> {
        let judged = self.ranked.iter().filter(|d| d.verdict.is_some()).count();
        let take = if judged == 0 {
            WITHOUT_VERDICT
        } else {
            judged + UNJUDGED
        };
        self.ranked.iter().take(take).map(|d| d.document).collect()
    }

    /// Reads the documents of [`Self::for_prompt`] into the sources of the answer prompt.
    pub async fn context(
        &self,
        pool: &sqlx::PgPool,
        owners: crate::db::search::Owners,
        limits: Limits,
        tracer: &mut Tracer,
    ) -> Context {
        let max_chars = match self.intent {
            Intent::Single => limits.context_chars,
            Intent::Set => limits.context_chars * SET_CONTEXT,
        };
        let passages = context::best_passages(&self.scored, &self.passages);
        let context = context::build(pool, owners, &self.for_prompt(), &passages, max_chars).await;
        let shown = context.documents.iter().map(|d| {
            let placement = match d.shown {
                Shown::Whole => Placement::Whole,
                Shown::Reduced { .. } => Placement::Reduced,
            };
            (d.chunk.document_id, placement, d.chunk.text.chars().count())
        });
        let left_out = context
            .left_out
            .iter()
            .map(|(document, _)| (*document, Placement::LeftOut, 0));
        tracer.prompt(shown.chain(left_out));
        if let Some(lost) = &context.degraded {
            tracer.degraded(lost);
        }
        tracer.lap(Stage::Context);
        context
    }
}

/// A document in the comparison of [`Found::drop_copies`].
struct Row {
    document: Uuid,
    layer: Layer,
    score: f32,
    text: String,
}

impl Ranked for Row {
    fn layer(&self) -> Layer {
        self.layer
    }
    fn score(&self) -> f32 {
        self.score
    }
    fn set_score(&mut self, score: f32) {
        self.score = score;
    }
    fn text(&self) -> &str {
        &self.text
    }
}

#[cfg(test)]
mod tests {
    use super::super::judge::Verdict;
    use super::*;

    fn id(n: usize) -> Uuid {
        Uuid::from_u128(n as u128)
    }

    fn candidates(n: usize) -> Vec<Candidate> {
        (0..n)
            .map(|i| Candidate {
                document: id(i),
                retrieval: 1.0 / (i + 1) as f32,
                ranks: Vec::new(),
                chunk: None,
            })
            .collect()
    }

    fn scored(scores: &[f32]) -> Vec<Scored> {
        scores
            .iter()
            .enumerate()
            .map(|(rank, score)| Scored {
                document: id(rank),
                best: Some((id(100 + rank), *score)),
                retrieval_rank: rank,
                fused: 1.0 / (rank + 1) as f32,
            })
            .collect()
    }

    fn options() -> Options {
        Options {
            limits: Limits::default(),
            concurrency: 1,
            min_score: 0.0,
            platform_penalty: 0.05,
            platform_min_score: None,
            rows: 8,
        }
    }

    fn judged(n: usize, verdict: Option<Verdict>) -> Judged {
        Judged {
            document: id(n),
            verdict,
            parts: Vec::new(),
        }
    }

    fn documents(scored: &[Scored]) -> Vec<Uuid> {
        scored.iter().map(|s| s.document).collect()
    }

    #[test]
    fn the_callers_own_document_wins_a_near_tie_with_the_platform() {
        let platform = HashSet::from([id(0)]);
        let got = apply_rules(&candidates(2), scored(&[0.90, 0.88]), &platform, &options());
        assert_eq!(documents(&got), [id(1), id(0)]);
        let got = apply_rules(&candidates(2), scored(&[0.99, 0.88]), &platform, &options());
        assert_eq!(
            documents(&got),
            [id(0), id(1)],
            "it still wins by a clear margin"
        );
    }

    #[test]
    fn the_cut_offs_drop_only_scored_documents() {
        let mut all = scored(&[0.9, 0.2, 0.5]);
        all[2].best = None;
        let cut = Options {
            min_score: 0.3,
            ..options()
        };
        let got = apply_rules(&candidates(3), all, &HashSet::new(), &cut);
        assert_eq!(documents(&got), [id(0), id(2)]);

        let cut = Options {
            platform_min_score: Some(0.3),
            ..options()
        };
        let platform = HashSet::from([id(1)]);
        let got = apply_rules(&candidates(3), scored(&[0.9, 0.32, 0.1]), &platform, &cut);
        assert_eq!(documents(&got), [id(0), id(2)], "0.32 less the penalty");
    }

    #[test]
    fn the_prompt_takes_the_judged_and_a_few_more() {
        let mut found = Found {
            ranked: (0..50).map(|n| judged(n, None)).collect(),
            ..Found::default()
        };
        assert_eq!(found.for_prompt().len(), WITHOUT_VERDICT);
        found.ranked[0].verdict = Some(Verdict::Part);
        assert_eq!(found.for_prompt().len(), 1 + UNJUDGED);
    }

    #[test]
    fn the_extra_round_joins_by_verdict_behind_the_first() {
        let mut found = Found {
            ranked: vec![
                judged(1, Some(Verdict::Full)),
                judged(2, Some(Verdict::Part)),
                judged(3, None),
            ],
            ..Found::default()
        };
        let judgement = Judgement {
            documents: vec![
                judged(4, Some(Verdict::Full)),
                judged(3, Some(Verdict::Part)),
            ],
            uncovered: None,
            degraded: None,
        };
        found.add(Vec::new(), Vec::new(), judgement);
        let order: Vec<Uuid> = found.ranked.iter().map(|d| d.document).collect();
        assert_eq!(order, [id(1), id(4), id(2), id(3)]);
    }
}
