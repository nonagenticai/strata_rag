//! The document funnel: find documents with every signal at once, score short passages of the best
//! ones, let the chat model pick the few that answer, and hand those over whole.
//!
//! Rules every stage keeps:
//! - The document is the unit until the context is assembled; a passage only speaks for one.
//! - Each stage has one ordering rule, and no signal enters after the cut it should influence.
//! - Leaves give scope, exact passage search and the unit of update. They never decide what can be
//!   found: a document found globally is not dropped for the leaf it sits in.
//! - Equal input gives equal output: every ordering ends in the document id.
//! - A stage that failed or stopped early says so in [`Degraded`]; it never passes as a full one.

pub mod budget;
pub mod candidates;
pub mod complete;
pub mod context;
pub mod judge;
pub mod listing;
pub mod passages;
pub mod retrieve;
pub mod run;
pub mod score;
pub mod trace;
pub mod understand;

use uuid::Uuid;

/// How a list found its documents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Signal {
    /// Nearest chunks, rolled up to their documents.
    Chunk,
    Title,
    Profile,
    /// Whole-document BM25.
    Lexical,
    /// Documents of the leaves nearest the question.
    Leaf,
}

/// One document in a retrieval list, best first.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DocumentHit {
    pub document: Uuid,
    /// The chunk that found it, when the signal reads chunks.
    pub chunk: Option<Uuid>,
    pub score: f32,
}

/// The answer of one signal to one form of the question. `variant` 0 is the question itself.
#[derive(Debug, Clone, PartialEq)]
pub struct RankedList {
    pub signal: Signal,
    pub variant: usize,
    /// The group of leaves it searched, by position in [`retrieve::Reader::groups`].
    pub group: usize,
    pub hits: Vec<DocumentHit>,
}

/// A document's place (from 0) in one [`RankedList`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct SignalRank {
    pub signal: Signal,
    pub variant: usize,
    pub rank: usize,
}

/// A document in the running, with the evidence that brought it here.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub document: Uuid,
    /// The group of the lists that found it. Only the cross-encoder and the judge can say which of
    /// two documents of different groups is the better one.
    pub group: usize,
    /// The fused retrieval score that orders the candidates of its group.
    pub retrieval: f32,
    pub ranks: Vec<SignalRank>,
    /// The nearest chunk any list named.
    pub chunk: Option<Uuid>,
}

/// A short piece of a document for the cross-encoder. `text` starts with the title.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Passage {
    pub document: Uuid,
    pub chunk: Uuid,
    /// Where it was cut from the chunk's stored text, in characters.
    pub at: std::ops::Range<usize>,
    pub text: String,
}

/// A candidate after the cross-encoder.
#[derive(Debug, Clone, PartialEq)]
pub struct Scored {
    pub document: Uuid,
    /// The document's best passage and that passage's own score. `None` when none was scored.
    pub best: Option<(Uuid, f32)>,
    /// Place (from 0) in the candidate order.
    pub retrieval_rank: usize,
    /// The score the documents are ordered by.
    pub fused: f32,
}

/// Whether one document answers the question or several must be combined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Intent {
    #[default]
    Single,
    Set,
}

/// The funnel stage a [`Degraded`] speaks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Understand,
    Candidates,
    Passages,
    Score,
    Judge,
    Context,
    /// Enumerating a class of documents instead of ranking them.
    Listing,
}

/// A stage that did less than it was asked to.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Degraded {
    pub stage: Stage,
    pub reason: String,
}

/// How much each cut keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Documents kept from retrieval.
    pub retrieve: usize,
    /// Documents the cross-encoder scores.
    pub score: usize,
    /// Passages it reads of each, at most.
    pub passages: usize,
    /// Documents the chat model compares.
    pub judge: usize,
    /// Characters of each of them that it is shown; 1,200 are about 300 tokens.
    pub excerpt_chars: usize,
    /// Characters of document text in the answer prompt.
    pub context_chars: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            retrieve: 4_000,
            score: 600,
            passages: 3,
            judge: 100,
            excerpt_chars: 2_400,
            context_chars: 90_000,
        }
    }
}
