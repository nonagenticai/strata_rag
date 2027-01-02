//! One question through the whole funnel, up to the documents and their order. What becomes of
//! them is the caller's choice: rows of a query, or with [`Found::context`] the sources of an
//! answer.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use uuid::Uuid;

use super::budget::skipped;
use super::complete::{self, Before};
use super::context::{self, Context, Shown};
use super::judge::{Asked, Judged, Judgement, Verdict, judge};
use super::listing::{self, ListingSpec, Plan};
use super::passages::Selection;
use super::retrieve::{Reader, Searched, Vectors};
use super::score::Scoring;
use super::trace::{Answers, Placement, Tracer};
use super::understand::{Understood, understand};
use super::{Candidate, Degraded, Intent, Limits, Passage, Scored, Stage, candidates};
use crate::error::Result;
use crate::inference::InferenceHandle;
use crate::query::Timings;
use crate::search::elapsed_ms;

/// The extra round is a search, a scoring and a judge call. With less time than this it would be
/// cut off before its documents are judged.
const ROUND_MIN: Duration = Duration::from_secs(15);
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
    /// The say of the word search among the signals, 1 for as much as one of the others.
    pub lexical_weight: f32,
    /// Calls to the cross-encoder in flight.
    pub concurrency: usize,
    /// Subtracted from the score of a platform document, so the caller's own win near-ties.
    pub platform_penalty: f32,
    /// Platform documents below this after the penalty are dropped.
    pub platform_min_score: Option<f32>,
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

/// Runs the stages within the reader's budget. A stage for which no time is left is skipped and the
/// ranking stays as the stages before it left it. An error only when no search answered; anything
/// less is in [`Found::degraded`].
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

    tracer.budget(reader.budget.total());

    // BM25 for the question does not wait for the chat call. The vectors do: one scan for all
    // wordings costs hardly more than one for the question alone, and a second would double it.
    let texts = [question.to_string()];
    let (own, (understood, others, embed)) =
        tokio::join!(reader.by_words(&texts, 0, limits.retrieve), async {
            let time = reader.budget.understanding();
            let understood = match time {
                Some(time) => understand(inf, question, time).await,
                None => {
                    tracer.skipped("understand");
                    let lost = skipped(Stage::Understand, "understanding the question");
                    Understood {
                        degraded: Some(lost),
                        ..Understood::default()
                    }
                }
            };
            found.degraded.extend(understood.degraded);
            for reply in &understood.unread {
                tracer.unread(Stage::Understand, reply);
            }
            let understood = understood.understanding;
            tracer.understood(&understood);
            tracer.lap(Stage::Understand);
            let embed = elapsed_ms(started);
            let rewrites = &understood.rewrites;
            let all: Vec<String> = [question.to_string()]
                .into_iter()
                .chain(rewrites.iter().cloned())
                .collect();
            let (words, mut others) = tokio::join!(
                reader.by_words(rewrites, 1, limits.retrieve),
                reader.by_vectors(&all, 0, limits.retrieve),
            );
            others.add(words);
            (understood, others, embed)
        });
    found.intent = understood.intent;
    found.timings.embed = embed;

    // A question that counts or lists a whole class of documents cannot be answered by ranking:
    // the class is spread over the corpus and most of it is far down any list. When the reply
    // named such a class and it is small enough to read in one call, the enumerated documents are
    // the candidates of the question instead of the ranked ones.
    let listing_docs = match (understood.intent, understood.listing.as_ref()) {
        (Intent::Set, Some(spec)) => {
            listing_round(reader, spec, limits, tracer, &mut found.degraded).await
        }
        _ => None,
    };
    let listed = listing_docs.is_some();
    let mut vectors: Vectors = Vec::new();
    let asked = Asked {
        question,
        intent: understood.intent,
        parts: &understood.parts,
    };

    let (scored, judgement) = if let Some(documents) = listing_docs {
        let scored = listed_scored(&documents);
        found.timings.search = elapsed_ms(started).saturating_sub(embed);
        tracer.scored(scored.iter().map(|s| (s.document, s.best, s.fused)));
        let judgement = judged(reader, inf, asked, &scored, &found.passages, limits, tracer).await;
        tracer.lap(Stage::Judge);
        (scored, judgement)
    } else {
        let Searched {
            mut searches,
            vectors: found_vectors,
            platform,
        } = others;
        searches.extend(own.searches);
        found.platform = platform;
        found.platform.extend(own.platform);
        for list in searches.iter().flatten() {
            tracer.signal(
                list.signal,
                list.variant,
                list.hits.iter().map(|h| (h.document, h.score)),
            );
        }
        let (mut candidates, lost) = candidates::fuse(
            searches,
            limits.retrieve,
            &found.platform,
            options.lexical_weight,
        )?;
        found.degraded.extend(lost);
        tracer.candidates(candidates.iter().map(|c| c.document));
        candidates::cut(&mut candidates, limits.score, &found.platform);
        found.nearest = candidates
            .iter()
            .filter_map(|c| Some((c.document, c.chunk?)))
            .collect();
        tracer.lap(Stage::Candidates);

        let selection = reader
            .passages(
                question,
                &understood.rewrites,
                &found_vectors,
                &candidates,
                limits.passages,
            )
            .await
            .unwrap_or_else(|| {
                tracer.skipped("passages");
                out_of_time()
            });
        found.passages = selection.passages;
        found.degraded.extend(selection.degraded);
        tracer.lap(Stage::Passages);
        found.timings.search = elapsed_ms(started).saturating_sub(embed);

        let time = reader.budget.scoring();
        if time.is_none() {
            tracer.skipped("score");
        }
        let scoring = score(
            inf,
            question,
            &candidates,
            &found.passages,
            &found.platform,
            options,
            time,
        )
        .await;
        found.degraded.extend(scoring.degraded);
        tracer.passages(found.passages.iter().zip(scoring.passages));
        let scored = scoring.documents;
        tracer.scored(scored.iter().map(|s| (s.document, s.best, s.fused)));
        tracer.lap(Stage::Score);

        let judgement = judged(reader, inf, asked, &scored, &found.passages, limits, tracer).await;
        tracer.lap(Stage::Judge);
        vectors = found_vectors;
        (scored, judgement)
    };
    let shown: HashSet<Uuid> = scored
        .iter()
        .take(limits.judge)
        .map(|s| s.document)
        .collect();
    // the listed class is complete as enumerated; there is no part to search for again
    let missing = if listed {
        None
    } else {
        complete::missing(&judgement)
    };
    found.scored = scored;
    found.ranked = judgement.documents;
    found.degraded.extend(judgement.degraded);

    if let Some(parts) = missing {
        if reader.budget.left() < ROUND_MIN {
            tracer.skipped("extra round");
            let what = "the extra round for what is missing";
            found.degraded.push(skipped(Stage::Judge, what));
        } else {
            let before = Before {
                parts,
                shown,
                question: &question_only(&vectors),
                variant: 1 + understood.rewrites.len(),
            };
            complete::round(reader, inf, asked, before, options, &mut found, tracer).await;
        }
    }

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

/// The listing stage: enumerates the class the reply named. `Some(documents)`: the class matched
/// and all of it fits the judge's one call, so these are the question's candidates. `None`: there
/// is no class to use (it matched nothing, failed, or is larger than the judge reads); the ranked
/// search answers as before and `degraded` names a failure or a cut.
async fn listing_round(
    reader: &Reader<'_>,
    spec: &ListingSpec,
    limits: Limits,
    tracer: &mut Tracer,
    degraded: &mut Vec<Degraded>,
) -> Option<Vec<Uuid>> {
    let outcome = reader.listing(spec).await;
    tracer.lap(Stage::Listing);
    let documents = match outcome {
        Ok(documents) => documents,
        Err(lost) => {
            degraded.push(Degraded {
                stage: Stage::Listing,
                reason: lost.reason,
            });
            return None;
        }
    };
    let matched = documents.len();
    let choice = listing::plan(matched, limits.judge);
    tracer.listing(
        spec,
        matched,
        documents.iter().copied(),
        choice == Plan::Small,
    );
    match choice {
        Plan::Small => Some(documents),
        Plan::Empty => None,
        Plan::TooMany => {
            degraded.push(Degraded {
                stage: Stage::Listing,
                reason: listing::too_many(matched, limits.judge),
            });
            None
        }
    }
}

/// The listed documents as scored entries: no passage was scored, and their order is the
/// enumeration's, newest first and ending in the document id.
fn listed_scored(documents: &[Uuid]) -> Vec<Scored> {
    documents
        .iter()
        .enumerate()
        .map(|(rank, &document)| Scored {
            document,
            best: None,
            retrieval_rank: rank,
            fused: 1.0 / (rank + 1) as f32,
        })
        .collect()
}

/// The question's vector in every group, without those of the rewrites.
fn question_only(vectors: &[Vec<Vec<f32>>]) -> Vec<Vec<Vec<f32>>> {
    let first = |of_group: &Vec<Vec<f32>>| of_group.iter().take(1).cloned().collect();
    vectors.iter().map(first).collect()
}

/// The passages when there was no time to choose them.
pub(super) fn out_of_time() -> Selection {
    Selection {
        passages: Vec::new(),
        degraded: vec![Degraded {
            stage: Stage::Passages,
            reason: "the passages could not be chosen in the time left".to_string(),
        }],
    }
}

/// [`judge`] in the time that is left, with its entry in the trace.
pub(super) async fn judged(
    reader: &Reader<'_>,
    inf: &InferenceHandle,
    asked: Asked<'_>,
    scored: &[Scored],
    passages: &[Passage],
    limits: Limits,
    tracer: &mut Tracer,
) -> Judgement {
    let Some(time) = reader.budget.judging() else {
        tracer.skipped("judge");
        let unread = |s: &Scored| Judged {
            document: s.document,
            verdict: None,
            parts: Vec::new(),
        };
        return Judgement {
            documents: scored.iter().map(unread).collect(),
            degraded: Some(skipped(Stage::Judge, "judging the documents")),
            ..Judgement::default()
        };
    };
    let (pool, owners) = (reader.pool(), reader.owners);
    let judgement = judge(inf, pool, owners, asked, scored, passages, limits, time).await;
    tracer.judged(
        scored.iter().take(limits.judge).map(|s| {
            let judged = judgement
                .documents
                .iter()
                .find(|d| d.document == s.document);
            match judged.and_then(|d| d.verdict) {
                Some(Verdict::Full) => (s.document, Some(Answers::Full)),
                Some(Verdict::Part) => (s.document, Some(Answers::Part)),
                None => (s.document, judgement.complete.then_some(Answers::None)),
            }
        }),
        judgement
            .documents
            .iter()
            .filter(|d| d.verdict.is_some())
            .map(|d| d.document),
    );
    for reply in &judgement.unread {
        tracer.unread(Stage::Judge, reply);
    }
    judgement
}

/// [`super::score::score`], then the platform rules: the caller's own knowledge comes before the
/// platform's. Without a `deadline` nothing is scored and the retrieval order stays. The scores of
/// the single passages stay as the cross-encoder gave them.
pub(super) async fn score(
    inf: &InferenceHandle,
    question: &str,
    candidates: &[Candidate],
    passages: &[Passage],
    platform: &HashSet<Uuid>,
    options: &Options,
    deadline: Option<Duration>,
) -> Scoring {
    let Some(deadline) = deadline else {
        let lost = skipped(Stage::Score, "scoring the passages");
        return Scoring {
            documents: super::score::order(candidates, &[]),
            passages: vec![None; passages.len()],
            degraded: vec![lost],
        };
    };
    let mut scoring = super::score::score(
        inf,
        question,
        candidates,
        passages,
        options.concurrency,
        deadline,
    )
    .await;
    scoring.documents = apply_rules(candidates, scoring.documents, platform, options);
    scoring
}

fn apply_rules(
    candidates: &[Candidate],
    mut scored: Vec<Scored>,
    platform: &HashSet<Uuid>,
    options: &Options,
) -> Vec<Scored> {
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
                at: 0..0,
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

    /// Reads the documents of [`Self::for_prompt`] into the sources of the answer prompt. An error
    /// when they cannot be read. The database stops reading after `within`.
    pub async fn context(
        &self,
        pool: &sqlx::PgPool,
        owners: crate::db::search::Owners,
        limits: Limits,
        within: Duration,
        tracer: &mut Tracer,
    ) -> Result<Context> {
        let max_chars = match self.intent {
            Intent::Single => limits.context_chars,
            Intent::Set => limits.context_chars * SET_CONTEXT,
        };
        let passages = context::best_passages(&self.scored, &self.passages);
        let chosen = self.for_prompt();
        let context = context::build(pool, owners, &chosen, &passages, max_chars, within).await?;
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
        Ok(context)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(n: usize) -> Uuid {
        Uuid::from_u128(n as u128)
    }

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
            lexical_weight: 1.0,
            concurrency: 1,
            platform_penalty: 0.05,
            platform_min_score: None,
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
    fn the_platform_cut_off_drops_only_platform_documents() {
        let cut = Options {
            platform_min_score: Some(0.3),
            ..options()
        };
        let platform = HashSet::from([id(1)]);
        let got = apply_rules(&candidates(3), scored(&[0.9, 0.32, 0.1]), &platform, &cut);
        assert_eq!(documents(&got), [id(0), id(2)], "0.32 less the penalty");
    }

    #[test]
    fn listed_documents_keep_the_enumeration_order_without_a_passage() {
        let got = listed_scored(&[id(3), id(1), id(2)]);
        assert_eq!(documents(&got), [id(3), id(1), id(2)]);
        assert!(got.iter().all(|s| s.best.is_none()));
        assert!(got[0].fused > got[1].fused && got[1].fused > got[2].fused);
        assert_eq!(
            got.iter().map(|s| s.retrieval_rank).collect::<Vec<_>>(),
            [0, 1, 2]
        );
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
            ..Judgement::default()
        };
        found.add(Vec::new(), Vec::new(), judgement);
        let order: Vec<Uuid> = found.ranked.iter().map(|d| d.document).collect();
        assert_eq!(order, [id(1), id(4), id(2), id(3)]);
    }
}
