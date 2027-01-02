//! What each stage of one query saw and kept, so a replay can tell where a document was lost.
//!
//! A trace holds ids, ranks, scores and times, never document text. What the chat model wrote is
//! in it: the rewrites and parts of the question, and a reply that could not be read. So whoever
//! stores a trace stores something of the question. It names each document once, in
//! [`QueryTrace::documents`], and every list refers to it by its position there: the same thousands
//! of documents appear in every list.
//!
//! A [`Tracer`] is filled stage by stage. One that was not asked for records nothing and never
//! reads the iterators it is handed, so a caller passes `list.iter().map(..)` without a check.

use std::collections::HashMap;
use std::ops::Range;
use std::time::Instant;

use uuid::Uuid;

use super::listing::ListingSpec;
use super::passages::MAX_PER_DOCUMENT;
use super::understand::Understanding;
use super::{Degraded, Intent, Passage, Signal, Stage};

/// The layout of [`QueryTrace`], raised when a reader of saved traces would misread the new one.
pub const TRACE_VERSION: u32 = 1;

/// Documents kept of each signal's list. Deeper than the widest scoring window under discussion
/// (1,500), so another fusion rule can be replayed from the trace alone.
pub const SIGNAL_DEPTH: usize = 2_000;

/// Documents kept of every list after fusion: the whole of it at the default limits.
pub const STAGE_DEPTH: usize = 4_000;

/// Passages kept: all of the documents [`STAGE_DEPTH`] keeps.
const PASSAGE_DEPTH: usize = STAGE_DEPTH * MAX_PER_DOCUMENT;

/// Characters kept of a reply that could not be read: a whole one at its usual length.
const REPLY_CHARS: usize = 2_000;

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
    Listing,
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
            Stage::Listing => Self::Listing,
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

/// What the judge said of a document it was shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Answers {
    Full,
    Part,
    None,
}

/// One signal's list for one form of the question; a document's place in it is its rank from 0.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct SignalTrace {
    pub signal: Signal,
    pub variant: usize,
    /// How many documents the signal returned. More than `documents` holds means the list was cut
    /// at [`SIGNAL_DEPTH`], and a document missing here may still have been found.
    pub found: usize,
    pub documents: Vec<u32>,
    /// The signal's own score of each of `documents`, to five decimals. Scores of different signals
    /// have no common scale.
    pub scores: Vec<f64>,
}

/// A passage put before the cross-encoder.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct PassageTrace {
    pub document: u32,
    pub chunk: Uuid,
    /// Where it starts and ends in the chunk's stored text, in characters.
    pub start: usize,
    pub end: usize,
    /// What the cross-encoder gave it, before any rule for platform documents. `None` when it was
    /// not scored.
    pub score: Option<f32>,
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
    /// What it said of each of `shown`. `None`, null in JSON, when that is not known: the reply was
    /// not read in full and has no verdict on the document.
    pub verdicts: Vec<Option<Answers>>,
    pub kept: Vec<u32>,
}

/// The class a listing question enumerated, before any judgement.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ListingTrace {
    /// The selector the understanding reply gave for the class.
    pub spec: ListingSpec,
    /// How many documents the enumeration returned (at most the hard cap, one more to say it
    /// was reached).
    pub found: usize,
    /// Those documents, in enumeration order, as positions in [`QueryTrace::documents`].
    pub documents: Vec<u32>,
    /// Whether the list was handed to the judge as the candidates of the question.
    pub used: bool,
}

/// A reply of the chat model that could not be read, or not in full.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ReplyTrace {
    pub stage: Stage,
    /// As the model wrote it, cut at [`REPLY_CHARS`].
    pub text: String,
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
    /// The other wordings of the question: the rewrite at 0 is variant 1 of the signals.
    pub rewrites: Vec<String>,
    pub parts: Vec<String>,
    /// Every document named below, once.
    pub documents: Vec<Uuid>,
    pub signals: Vec<SignalTrace>,
    /// Candidates in fused order.
    pub candidates: Option<Vec<u32>>,
    pub passages: Option<Vec<PassageTrace>>,
    pub scored: Option<Vec<ScoreTrace>>,
    pub judged: Option<JudgeTrace>,
    /// The class a listing question enumerated. Absent when the reply gave no listing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub listing: Option<ListingTrace>,
    pub prompt: Option<Vec<PromptTrace>>,
    pub degraded: Vec<Degraded>,
    /// One for every call that had to be asked again or was used only in part.
    pub replies: Vec<ReplyTrace>,
    /// The time the funnel had, and what it did not start because that was used up. A stage that
    /// was cut short is in `degraded`.
    pub budget_ms: u64,
    pub skipped: Vec<&'static str>,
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

    pub fn budget(&mut self, total: std::time::Duration) {
        if let Some(recording) = &mut self.0 {
            recording.trace.budget_ms = u64::try_from(total.as_millis()).unwrap_or(u64::MAX);
        }
    }

    pub fn skipped(&mut self, what: &'static str) {
        if let Some(recording) = &mut self.0 {
            recording.trace.skipped.push(what);
        }
    }

    pub fn understood(&mut self, understanding: &Understanding) {
        if let Some(recording) = &mut self.0 {
            recording.trace.intent = Some(understanding.intent);
            recording.trace.rewrites.clone_from(&understanding.rewrites);
            recording.trace.parts.clone_from(&understanding.parts);
        }
    }

    /// A reply of the chat model that could not be read, or not in full.
    pub fn unread(&mut self, stage: Stage, reply: &str) {
        if let Some(recording) = &mut self.0 {
            recording.trace.replies.push(ReplyTrace {
                stage,
                text: reply.chars().take(REPLY_CHARS).collect(),
            });
        }
    }

    /// One signal's list for one form of the question, best first, each document with its score.
    pub fn signal(
        &mut self,
        signal: Signal,
        variant: usize,
        documents: impl IntoIterator<Item = (Uuid, f32)>,
    ) {
        let Some(recording) = &mut self.0 else { return };
        let mut documents = documents.into_iter();
        let (kept, scores): (Vec<u32>, Vec<f64>) = documents
            .by_ref()
            .take(SIGNAL_DEPTH)
            .map(|(document, score)| (recording.place(document), five_decimals(score)))
            .unzip();
        recording.trace.signals.push(SignalTrace {
            signal,
            variant,
            found: kept.len() + documents.count(),
            documents: kept,
            scores,
        });
    }

    /// The candidates in fused order.
    pub fn candidates(&mut self, documents: impl IntoIterator<Item = Uuid>) {
        let Some(recording) = &mut self.0 else { return };
        let places = recording.places(documents);
        let candidates = recording.trace.candidates.get_or_insert_default();
        candidates.extend(places);
    }

    /// Every passage chosen for the cross-encoder, with its score.
    pub fn passages<'a>(&mut self, passages: impl IntoIterator<Item = (&'a Passage, Option<f32>)>) {
        let Some(recording) = &mut self.0 else { return };
        let passages: Vec<PassageTrace> = passages
            .into_iter()
            .take(PASSAGE_DEPTH)
            .map(|(passage, score)| {
                let Range { start, end } = passage.at;
                PassageTrace {
                    document: recording.place(passage.document),
                    chunk: passage.chunk,
                    start,
                    end,
                    score,
                }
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

    /// The documents the judge read with what it said of each, and those it kept.
    pub fn judged(
        &mut self,
        shown: impl IntoIterator<Item = (Uuid, Option<Answers>)>,
        kept: impl IntoIterator<Item = Uuid>,
    ) {
        let Some(recording) = &mut self.0 else { return };
        let (shown, verdicts): (Vec<Uuid>, Vec<Option<Answers>>) =
            shown.into_iter().take(STAGE_DEPTH).unzip();
        let shown = recording.places(shown);
        let kept = recording.places(kept);
        let judged = recording.trace.judged.get_or_insert_default();
        judged.shown.extend(shown);
        judged.verdicts.extend(verdicts);
        judged.kept.extend(kept);
    }

    /// The documents a listing question's class enumerated, and whether the judge read them.
    pub fn listing(
        &mut self,
        spec: &ListingSpec,
        found: usize,
        documents: impl IntoIterator<Item = Uuid>,
        used: bool,
    ) {
        let Some(recording) = &mut self.0 else { return };
        let documents = recording.places(documents);
        recording.trace.listing = Some(ListingTrace {
            spec: spec.clone(),
            found,
            documents,
            used,
        });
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

/// Enough to tell the scores of a list apart, and a fraction of the digits an `f32` is written with.
fn five_decimals(score: f32) -> f64 {
    (f64::from(score) * 1e5).round() / 1e5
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
        let untouched = std::iter::from_fn(|| -> Option<(Uuid, f32)> { panic!("read while off") });
        tracer.signal(Signal::Chunk, 0, untouched);
        let untouched = std::iter::from_fn(|| -> Option<Uuid> { panic!("read while off") });
        tracer.candidates(untouched);
        tracer.lap(Stage::Candidates);
        assert_eq!(tracer.finish(), None);
    }

    /// The benchmark harness reads the same file, so neither side can change the layout alone.
    #[test]
    fn a_trace_serialises_to_the_layout_the_harness_reads() {
        let mut tracer = Tracer::new(true);
        tracer.budget(std::time::Duration::from_secs(90));
        tracer.skipped("extra round");
        tracer.understood(&Understanding {
            intent: Intent::Set,
            rewrites: vec!["crane order approval".to_string()],
            parts: vec!["who approved it".to_string(), "when".to_string()],
            listing: None,
        });
        tracer.unread(Stage::Understand, "Sure, I can help.");
        tracer.signal(Signal::Chunk, 0, [(id(7), 0.75), (id(8), 0.1)]);
        tracer.signal(Signal::Lexical, 1, [(id(8), 12.345_678), (id(9), 3.0)]);
        tracer.candidates([id(8), id(7), id(9)]);
        let passage = |document, chunk, at| Passage {
            document: id(document),
            chunk: id(chunk),
            at,
            text: "never in a trace".to_string(),
        };
        let passages = [passage(8, 0x80, 0..40), passage(7, 0x70, 120..310)];
        tracer.passages(passages.iter().zip([None, Some(0.5)]));
        tracer.scored([(id(7), Some((id(0x70), 0.5)), 0.25), (id(8), None, 0.125)]);
        tracer.judged(
            [(id(7), Some(Answers::Part)), (id(8), Some(Answers::Full))],
            [id(8), id(7)],
        );
        tracer.prompt([
            (id(8), Placement::Whole, 900),
            (id(7), Placement::LeftOut, 0),
        ]);
        tracer.degraded(&Degraded {
            stage: Stage::Judge,
            reason: "reply cut short".to_string(),
        });
        let mut recording = tracer.0.expect("requested");
        recording.lap(Stage::Candidates.into(), 2_000);
        recording.lap(Step::Answer, 6_000);

        let expected: serde_json::Value = serde_json::from_str(include_str!(
            "../../eval/enterpriserag/tests/fixtures/query_trace.json"
        ))
        .expect("valid JSON");
        assert_eq!(
            serde_json::to_value(&recording.trace).expect("serialises"),
            expected
        );
    }

    #[test]
    fn a_long_reason_is_cut() {
        let mut tracer = Tracer::new(true);
        tracer.degraded(&Degraded {
            stage: Stage::Score,
            reason: "é".repeat(REASON_CHARS + 1),
        });
        let trace = tracer.finish().expect("requested");
        assert_eq!(trace.degraded[0].reason, "é".repeat(REASON_CHARS));
    }

    #[test]
    fn a_document_the_judge_left_out_differs_from_one_it_may_have_named() {
        let mut tracer = Tracer::new(true);
        tracer.judged([(id(1), Some(Answers::None)), (id(2), None)], []);
        let trace = serde_json::to_value(tracer.finish()).expect("serialises");
        assert_eq!(
            trace["judged"]["verdicts"],
            serde_json::json!(["none", null])
        );
    }

    #[test]
    fn a_long_reply_is_cut() {
        let mut tracer = Tracer::new(true);
        tracer.unread(Stage::Judge, &"é".repeat(REPLY_CHARS + 1));
        let trace = tracer.finish().expect("requested");
        assert_eq!(trace.replies[0].text, "é".repeat(REPLY_CHARS));
    }

    #[test]
    fn a_long_list_is_cut_and_still_says_how_much_was_found() {
        let found = SIGNAL_DEPTH + 5;
        let mut tracer = Tracer::new(true);
        tracer.signal(Signal::Title, 0, (0..found).map(|n| (id(n as u128), 0.5)));
        let trace = tracer.finish().expect("requested");
        assert_eq!(trace.signals[0].found, found);
        assert_eq!(trace.signals[0].documents.len(), SIGNAL_DEPTH);
        assert_eq!(trace.signals[0].scores.len(), SIGNAL_DEPTH);
        assert_eq!(trace.documents.len(), SIGNAL_DEPTH);
    }

    #[test]
    fn a_listing_trace_holds_its_spec_and_documents_and_is_absent_without_one() {
        let spec = ListingSpec {
            source: Some("wiki".to_string()),
            title_contains: Some("postmortem".to_string()),
            terms: None,
            check: Some("which team got the most?".to_string()),
        };
        let mut tracer = Tracer::new(true);
        tracer.listing(&spec, 2, [id(7), id(8)], true);
        let trace = serde_json::to_value(tracer.finish()).expect("serialises");
        assert_eq!(trace["listing"]["spec"]["source"], "wiki");
        assert_eq!(trace["listing"]["spec"]["title_contains"], "postmortem");
        assert_eq!(trace["listing"]["found"], 2);
        assert_eq!(trace["listing"]["documents"], serde_json::json!([0, 1]));
        assert_eq!(trace["listing"]["used"], true);
        assert_eq!(trace["documents"].as_array().map(Vec::len), Some(2));

        let plain = serde_json::to_value(Tracer::new(true).finish()).expect("serialises");
        assert!(plain.get("listing").is_none(), "{plain}");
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
