//! What each stage of one query saw and kept, so a replay can tell where a document was lost.
//!
//! A trace holds ids, ranks, scores and times, never document text, so it is safe to store. It
//! names each document once, in [`QueryTrace::documents`], and every list refers to it by its
//! position there: the same thousands of documents appear in every list.
//!
//! A [`Tracer`] is filled stage by stage. One that was not asked for records nothing and never
//! reads the iterators it is handed, so a caller passes `list.iter().map(..)` without a check.

use std::collections::HashMap;
use std::time::Instant;

use uuid::Uuid;

use super::{Degraded, Intent, Signal, Stage};

/// The layout of [`QueryTrace`], raised when a reader of saved traces would misread the new one.
pub const TRACE_VERSION: u32 = 1;

/// Documents kept of each signal's list. Deeper than the widest scoring window under discussion
/// (1,500), so another fusion rule can be replayed from the trace alone.
pub const SIGNAL_DEPTH: usize = 2_000;

/// Documents kept of every list after fusion: the whole of it at the default limits.
pub const STAGE_DEPTH: usize = 4_000;

/// A reason names a failure. The cut keeps a provider's long error body out of the trace.
const REASON_CHARS: usize = 200;

/// Where the time of a query went: the funnel's stages, the answer, and what lies between.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Step {
    Understand,
    Candidates,
    Passages,
    Score,
    Judge,
    Context,
    Answer,
    /// Time no stage claimed.
    Other,
}

impl From<Stage> for Step {
    fn from(stage: Stage) -> Self {
        match stage {
            Stage::Understand => Self::Understand,
            Stage::Candidates => Self::Candidates,
            Stage::Passages => Self::Passages,
            Stage::Score => Self::Score,
            Stage::Judge => Self::Judge,
            Stage::Context => Self::Context,
        }
    }
}

/// How much of a chosen document reached the answer prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Placement {
    Whole,
    Reduced,
    LeftOut,
}

/// One signal's list for one form of the question; a document's place in it is its rank from 0.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SignalTrace {
    pub signal: Signal,
    pub variant: usize,
    /// How many documents the signal returned. More than `documents` holds means the list was cut
    /// at [`SIGNAL_DEPTH`], and a document missing here may still have been found.
    pub found: usize,
    pub documents: Vec<u32>,
}

/// A passage put before the cross-encoder.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct PassageTrace {
    pub document: u32,
    pub chunk: Uuid,
}

/// A document after scoring; its place in the list is its rank.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ScoreTrace {
    pub document: u32,
    /// The best passage and its own score. `None` when no passage of the document was scored.
    pub chunk: Option<Uuid>,
    pub score: Option<f32>,
    /// The score the documents are ordered by.
    pub fused: f32,
}

/// What the judge read and what it kept, both in order.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct JudgeTrace {
    pub shown: Vec<u32>,
    pub kept: Vec<u32>,
}

/// What became of one chosen document in the answer prompt.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct PromptTrace {
    pub document: u32,
    pub placement: Placement,
    /// Characters of the document in the prompt.
    pub chars: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct StepTime {
    pub step: Step,
    pub us: u64,
}

/// The trace of one query. A stage that did not run is `None`; one that ran and kept nothing is an
/// empty list. The two mean different things to whoever looks for a lost document.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
pub struct QueryTrace {
    pub version: u32,
    pub intent: Option<Intent>,
    /// Every document named below, once.
    pub documents: Vec<Uuid>,
    pub signals: Vec<SignalTrace>,
    /// Candidates in fused order.
    pub candidates: Option<Vec<u32>>,
    pub passages: Option<Vec<PassageTrace>>,
    pub scored: Option<Vec<ScoreTrace>>,
    pub judged: Option<JudgeTrace>,
    pub prompt: Option<Vec<PromptTrace>>,
    pub degraded: Vec<Degraded>,
    /// One entry per step, in the order they first ran. They add up to `total_us`.
    pub times: Vec<StepTime>,
    pub total_us: u64,
}

#[derive(Debug)]
struct Recording {
    trace: QueryTrace,
    /// Each document's place in `trace.documents`.
    places: HashMap<Uuid, u32>,
    started: Instant,
}

impl Recording {
    fn place(&mut self, document: Uuid) -> u32 {
        let documents = &mut self.trace.documents;
        *self.places.entry(document).or_insert_with(|| {
            documents.push(document);
            u32::try_from(documents.len() - 1).unwrap_or(u32::MAX)
        })
    }

    fn places(&mut self, documents: impl IntoIterator<Item = Uuid>) -> Vec<u32> {
        documents
            .into_iter()
            .take(STAGE_DEPTH)
            .map(|document| self.place(document))
            .collect()
    }

    /// Give `step` everything since the last lap. Whole microseconds, so the laps add up exactly.
    fn lap(&mut self, step: Step, now_us: u64) {
        let spent = now_us.saturating_sub(self.trace.total_us);
        self.trace.total_us += spent;
        match self.trace.times.iter_mut().find(|time| time.step == step) {
            Some(time) => time.us += spent,
            None => self.trace.times.push(StepTime { step, us: spent }),
        }
    }

    fn now_us(&self) -> u64 {
        u64::try_from(self.started.elapsed().as_micros()).unwrap_or(u64::MAX)
    }
}

/// Collects a [`QueryTrace`] while a query runs. A second round of a stage adds to its lists.
#[derive(Debug, Default)]
pub struct Tracer(Option<Box<Recording>>);

impl Tracer {
    /// The clock starts here, so make the tracer before the first stage.
    #[must_use]
    pub fn new(requested: bool) -> Self {
        Self(requested.then(|| {
            Box::new(Recording {
                trace: QueryTrace {
                    version: TRACE_VERSION,
                    ..QueryTrace::default()
                },
                places: HashMap::new(),
                started: Instant::now(),
            })
        }))
    }

    pub fn intent(&mut self, intent: Intent) {
        if let Some(recording) = &mut self.0 {
            recording.trace.intent = Some(intent);
        }
    }

    /// One signal's list for one form of the question, best first.
    pub fn signal(
        &mut self,
        signal: Signal,
        variant: usize,
        documents: impl IntoIterator<Item = Uuid>,
    ) {
        let Some(recording) = &mut self.0 else { return };
        let mut documents = documents.into_iter();
        let kept: Vec<u32> = documents
            .by_ref()
            .take(SIGNAL_DEPTH)
            .map(|document| recording.place(document))
            .collect();
        recording.trace.signals.push(SignalTrace {
            signal,
            variant,
            found: kept.len() + documents.count(),
            documents: kept,
        });
    }

    /// The candidates in fused order.
    pub fn candidates(&mut self, documents: impl IntoIterator<Item = Uuid>) {
        let Some(recording) = &mut self.0 else { return };
        let places = recording.places(documents);
        let candidates = recording.trace.candidates.get_or_insert_default();
        candidates.extend(places);
    }

    /// The `(document, chunk)` of every passage put before the cross-encoder.
    pub fn passages(&mut self, passages: impl IntoIterator<Item = (Uuid, Uuid)>) {
        let Some(recording) = &mut self.0 else { return };
        let passages: Vec<PassageTrace> = passages
            .into_iter()
            .take(STAGE_DEPTH)
            .map(|(document, chunk)| PassageTrace {
                document: recording.place(document),
                chunk,
            })
            .collect();
        let all = recording.trace.passages.get_or_insert_default();
        all.extend(passages);
    }

    /// `(document, best passage and its score, fused score)` in the order scoring gave.
    pub fn scored(
        &mut self,
        documents: impl IntoIterator<Item = (Uuid, Option<(Uuid, f32)>, f32)>,
    ) {
        let Some(recording) = &mut self.0 else { return };
        let scored: Vec<ScoreTrace> = documents
            .into_iter()
            .take(STAGE_DEPTH)
            .map(|(document, best, fused)| ScoreTrace {
                document: recording.place(document),
                chunk: best.map(|(chunk, _)| chunk),
                score: best.map(|(_, score)| score),
                fused,
            })
            .collect();
        let all = recording.trace.scored.get_or_insert_default();
        all.extend(scored);
    }

    /// The documents the judge read, and those it kept.
    pub fn judged(
        &mut self,
        shown: impl IntoIterator<Item = Uuid>,
        kept: impl IntoIterator<Item = Uuid>,
    ) {
        let Some(recording) = &mut self.0 else { return };
        let shown = recording.places(shown);
        let kept = recording.places(kept);
        let judged = recording.trace.judged.get_or_insert_default();
        judged.shown.extend(shown);
        judged.kept.extend(kept);
    }

    /// Every chosen document with its place in the answer prompt and its characters there,
    /// including the ones left out.
    pub fn prompt(&mut self, documents: impl IntoIterator<Item = (Uuid, Placement, usize)>) {
        let Some(recording) = &mut self.0 else { return };
        let placed: Vec<PromptTrace> = documents
            .into_iter()
            .take(STAGE_DEPTH)
            .map(|(document, placement, chars)| PromptTrace {
                document: recording.place(document),
                placement,
                chars,
            })
            .collect();
        let all = recording.trace.prompt.get_or_insert_default();
        all.extend(placed);
    }

    pub fn degraded(&mut self, degraded: &Degraded) {
        if let Some(recording) = &mut self.0 {
            recording.trace.degraded.push(Degraded {
                stage: degraded.stage,
                reason: degraded.reason.chars().take(REASON_CHARS).collect(),
            });
        }
    }

    /// `step` ends now: it gets all time since the previous lap. Call it once after each step.
    /// Steps that overlap share one clock, so the time goes to the step that ends last.
    pub fn lap(&mut self, step: impl Into<Step>) {
        if let Some(recording) = &mut self.0 {
            let now = recording.now_us();
            recording.lap(step.into(), now);
        }
    }

    /// The finished trace, or `None` when it was not asked for. Time since the last lap goes to
    /// [`Step::Other`].
    #[must_use]
    pub fn finish(mut self) -> Option<QueryTrace> {
        self.lap(Step::Other);
        self.0.map(|recording| recording.trace)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(n: u128) -> Uuid {
        Uuid::from_u128(n)
    }

    #[test]
    fn a_trace_that_was_not_requested_reads_nothing_and_yields_nothing() {
        let mut tracer = Tracer::new(false);
        let untouched = std::iter::from_fn(|| -> Option<Uuid> { panic!("read while off") });
        tracer.signal(Signal::Chunk, 0, untouched);
        let untouched = std::iter::from_fn(|| -> Option<Uuid> { panic!("read while off") });
        tracer.candidates(untouched);
        tracer.lap(Stage::Candidates);
        assert_eq!(tracer.finish(), None);
    }

    #[test]
    fn every_list_names_a_document_by_its_one_place_in_the_table() {
        let mut tracer = Tracer::new(true);
        tracer.intent(Intent::Set);
        tracer.signal(Signal::Chunk, 0, [id(7), id(8)]);
        tracer.signal(Signal::Lexical, 1, [id(8), id(9)]);
        tracer.candidates([id(8), id(7), id(9)]);
        tracer.passages([(id(8), id(80)), (id(7), id(70))]);
        tracer.scored([(id(7), Some((id(70), 0.5)), 0.25), (id(8), None, 0.125)]);
        tracer.judged([id(7), id(8)], [id(8)]);
        tracer.prompt([
            (id(8), Placement::Whole, 900),
            (id(7), Placement::LeftOut, 0),
        ]);
        tracer.degraded(&Degraded {
            stage: Stage::Judge,
            reason: "x".repeat(REASON_CHARS + 1),
        });
        let mut trace = tracer.finish().expect("requested");
        trace.times.clear();
        trace.total_us = 0;

        assert_eq!(
            serde_json::to_value(&trace).expect("serialises"),
            serde_json::json!({
                "version": 1,
                "intent": "set",
                "documents": [id(7), id(8), id(9)],
                "signals": [
                    {"signal": "chunk", "variant": 0, "found": 2, "documents": [0, 1]},
                    {"signal": "lexical", "variant": 1, "found": 2, "documents": [1, 2]},
                ],
                "candidates": [1, 0, 2],
                "passages": [
                    {"document": 1, "chunk": id(80)},
                    {"document": 0, "chunk": id(70)},
                ],
                "scored": [
                    {"document": 0, "chunk": id(70), "score": 0.5, "fused": 0.25},
                    {"document": 1, "chunk": null, "score": null, "fused": 0.125},
                ],
                "judged": {"shown": [0, 1], "kept": [1]},
                "prompt": [
                    {"document": 1, "placement": "whole", "chars": 900},
                    {"document": 0, "placement": "left_out", "chars": 0},
                ],
                "degraded": [{"stage": "judge", "reason": "x".repeat(REASON_CHARS)}],
                "times": [],
                "total_us": 0,
            })
        );
    }

    #[test]
    fn a_long_list_is_cut_and_still_says_how_much_was_found() {
        let found = SIGNAL_DEPTH + 5;
        let mut tracer = Tracer::new(true);
        tracer.signal(Signal::Title, 0, (0..found).map(|n| id(n as u128)));
        let trace = tracer.finish().expect("requested");
        assert_eq!(trace.signals[0].found, found);
        assert_eq!(trace.signals[0].documents.len(), SIGNAL_DEPTH);
        assert_eq!(trace.documents.len(), SIGNAL_DEPTH);
    }

    #[test]
    fn a_stage_that_kept_nothing_differs_from_one_that_did_not_run() {
        let mut tracer = Tracer::new(true);
        tracer.candidates([]);
        let trace = tracer.finish().expect("requested");
        assert_eq!(trace.candidates, Some(Vec::new()));
        assert_eq!(trace.scored, None);
    }

    #[test]
    fn step_times_add_up_to_the_total_over_repeated_steps() {
        let mut tracer = Tracer::new(true);
        let recording = tracer.0.as_mut().expect("requested");
        recording.lap(Step::Score, 40);
        recording.lap(Step::Judge, 100);
        recording.lap(Step::Score, 107);
        assert_eq!(
            recording.trace.times,
            [
                StepTime {
                    step: Step::Score,
                    us: 47
                },
                StepTime {
                    step: Step::Judge,
                    us: 60
                },
            ]
        );
        let trace = tracer.finish().expect("requested");
        let sum: u64 = trace.times.iter().map(|time| time.us).sum();
        assert_eq!(sum, trace.total_us);
        assert!(trace.times.iter().any(|time| time.step == Step::Other));
    }
}
