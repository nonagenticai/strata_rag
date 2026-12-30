//! Per-document answer grading (`STRATA_LLM_RERANK_GRADE_DOCS`, default 0 = off): the chat model
//! reads the question and ONE candidate document at a time and grades whether that document
//! itself answers the question; the cross-encoder ranking is then stably re-ordered by grade. The
//! cross-encoder scores one or two chunks against the question, so a near-duplicate about another
//! case can outrank the answering document; the grader sees the whole record.
//!
//! Fail-soft: a failed, slow or unparseable grade keeps its document's place among the best grade,
//! and too few grades keep the incoming order. Each graded document costs one chat call, so the
//! stage is bounded by a document count, a concurrency and a wall-clock budget.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use uuid::Uuid;

use crate::clients::chat::ChatMessage;
use crate::db::search::{ChunkText, Owners, fetch_document_chunks};
use crate::inference::InferenceHandle;

/// Upper bound of `STRATA_LLM_RERANK_GRADE_DOCS` (one chat call per document).
pub const MAX_GRADE_DOCS: usize = 200;
/// Upper bound of `STRATA_LLM_RERANK_GRADE_CONCURRENCY`.
pub const MAX_GRADE_CONCURRENCY: usize = 16;
/// Longest document text shown to the grader, in chars.
pub const GRADE_DOC_CHARS: usize = 9_000;
/// Output budget of one grade: a single digit.
pub const GRADE_MAX_TOKENS: u32 = 8;
/// Wall-clock budget of the whole stage; documents not graded in time are ungraded.
pub const GRADE_BUDGET: Duration = Duration::from_secs(120);
/// The best grade: the document matches every detail and states the answer.
pub const TOP_GRADE: u8 = 3;

/// The grading prompt for one document. The document is data: only a leading digit of the reply
/// is ever read, so text inside it can at worst change its own grade.
pub fn build_messages(question: &str, record: &str) -> Vec<ChatMessage> {
    let content = format!(
        "Question: {}\n\nRecord:\n{record}\n\n\
Does this record itself answer the question? Check every detail the question gives (who, which \
system, customer, period, event, quantity) against the record: a record about a similar but \
different case does not count.\n\
Grade 0 = unrelated, 1 = same topic but a different case or no answer, 2 = matches the case but \
only part of the answer, 3 = matches every detail and states the answer.\n\
Reply with the grade digit only.",
        question.trim()
    );
    vec![ChatMessage::new("user", content)]
}

/// The grade in a reply: a leading digit `0..=3` that is not part of a longer number.
pub fn parse_grade(reply: &str) -> Option<u8> {
    let mut chars = reply.trim_start().chars();
    let grade = chars.next()?.to_digit(10)?;
    if grade > u32::from(TOP_GRADE) || chars.next().is_some_and(|c| c.is_ascii_digit()) {
        return None;
    }
    u8::try_from(grade).ok()
}

/// One document's text for the grader: `title (source)` and its chunks in order, capped at
/// [`GRADE_DOC_CHARS`].
fn record_text(chunks: &[&ChunkText]) -> String {
    let Some(first) = chunks.first() else {
        return String::new();
    };
    let mut text = format!(
        "{} ({})",
        first.title.as_deref().unwrap_or("").trim(),
        first.source
    );
    for chunk in chunks {
        text.push('\n');
        text.push_str(&chunk.text);
    }
    text.chars().take(GRADE_DOC_CHARS).collect()
}

/// Re-orders `ids` by grade, best first, stable by incoming position. `grades` is parallel to the
/// head of `ids`; an ungraded head document counts as [`TOP_GRADE`] (a failed call never demotes a
/// document) and documents past the graded head keep their order after it. When fewer than four
/// fifths of the head got a grade the order is returned unchanged.
pub fn order_by_grade(ids: &[Uuid], grades: &[Option<u8>]) -> Vec<Uuid> {
    let head = grades.len().min(ids.len());
    let graded = grades[..head].iter().flatten().count();
    if graded == 0 || graded * 5 < head * 4 {
        return ids.to_vec();
    }
    let mut order: Vec<usize> = (0..head).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(grades[i].unwrap_or(TOP_GRADE)));
    order
        .into_iter()
        .map(|i| ids[i])
        .chain(ids[head..].iter().copied())
        .collect()
}

/// Grades the first `docs` documents of `ids` against `question` and returns `ids` re-ordered by
/// [`order_by_grade`]. Never fails: a document fetch error keeps the incoming order.
pub async fn regrade(
    inf: &InferenceHandle,
    pool: &sqlx::PgPool,
    owners: Owners,
    question: &str,
    ids: &[Uuid],
    docs: usize,
    concurrency: usize,
) -> Vec<Uuid> {
    let head = &ids[..docs.min(ids.len())];
    if head.is_empty() {
        return ids.to_vec();
    }
    let started = Instant::now();
    let chunks = match fetch_document_chunks(pool, owners, head).await {
        Ok(chunks) => chunks,
        Err(err) => {
            tracing::warn!(error = %err, "document grading fetch failed; keeping the ranking");
            return ids.to_vec();
        }
    };
    let mut by_doc: HashMap<Uuid, Vec<&ChunkText>> = HashMap::new();
    for chunk in &chunks {
        by_doc.entry(chunk.document_id).or_default().push(chunk);
    }
    let prompts: Vec<Option<Vec<ChatMessage>>> = head
        .iter()
        .map(|id| {
            by_doc
                .get(id)
                .map(|c| build_messages(question, &record_text(c)))
        })
        .collect();
    let mut grades: Vec<Option<u8>> = Vec::with_capacity(head.len());
    for wave in prompts.chunks(concurrency.max(1)) {
        let left = GRADE_BUDGET.saturating_sub(started.elapsed());
        if left.is_zero() {
            break;
        }
        let results = futures_util::future::join_all(wave.iter().map(|messages| async move {
            let messages = messages.as_ref()?;
            match tokio::time::timeout(left, inf.chat(messages, GRADE_MAX_TOKENS)).await {
                Ok(Ok(reply)) => parse_grade(&reply),
                Ok(Err(err)) => {
                    tracing::debug!(error = %err, "document grade call failed");
                    None
                }
                Err(_) => None,
            }
        }))
        .await;
        grades.extend(results);
    }
    // documents the budget did not reach are ungraded, so they count against the four fifths
    grades.resize(head.len(), None);
    let ordered = order_by_grade(ids, &grades);
    tracing::debug!(
        target: "strata::selector",
        question = %question,
        graded = grades.iter().flatten().count(),
        docs = head.len(),
        ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        grades = ?grades,
        "document grades"
    );
    ordered
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(n: u128) -> Vec<Uuid> {
        (1..=n).map(Uuid::from_u128).collect()
    }

    fn at(positions: &[u128]) -> Vec<Uuid> {
        positions.iter().copied().map(Uuid::from_u128).collect()
    }

    #[test]
    fn parse_grade_reads_only_a_leading_single_digit() {
        assert_eq!(parse_grade("3"), Some(3));
        assert_eq!(parse_grade(" 0\n"), Some(0));
        assert_eq!(parse_grade("2 - partial"), Some(2));
        for bad in ["", "4", "10", "grade 3", "-1"] {
            assert_eq!(parse_grade(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn order_is_stable_within_a_grade_and_keeps_the_ungraded_tail() {
        let order = order_by_grade(&ids(6), &[Some(1), Some(3), Some(0), Some(3), Some(2)]);
        assert_eq!(order, at(&[2, 4, 5, 1, 3, 6]));
    }

    #[test]
    fn a_failed_grade_never_demotes_its_document() {
        let order = order_by_grade(&ids(5), &[None, Some(3), Some(1), Some(3), Some(2)]);
        assert_eq!(order, at(&[1, 2, 4, 5, 3]));
    }

    #[test]
    fn too_few_grades_keep_the_incoming_order() {
        let order = order_by_grade(&ids(4), &[Some(0), None, Some(3), Some(3)]);
        assert_eq!(order, ids(4));
        assert_eq!(order_by_grade(&ids(2), &[None, None]), ids(2));
        assert_eq!(order_by_grade(&ids(2), &[]), ids(2));
        assert!(order_by_grade(&[], &[]).is_empty());
    }

    #[test]
    fn prompt_carries_question_and_record_verbatim() {
        let m = build_messages(" which limit? ", "Title (jira)\nbody {question}");
        assert_eq!(m.len(), 1);
        assert!(m[0].content.starts_with("Question: which limit?\n"));
        assert!(m[0].content.contains("Title (jira)\nbody {question}"));
    }

    #[tokio::test]
    async fn an_unreachable_database_keeps_the_order() {
        let pool = sqlx::postgres::PgPoolOptions::new()
            .acquire_timeout(Duration::from_millis(200))
            .connect_lazy("postgres://nobody:nothing@127.0.0.1:1/none")
            .expect("lazy pool");
        let owners = crate::tenant::Tenant::new(Uuid::from_u128(1))
            .unwrap()
            .into();
        let inf = InferenceHandle::fake();
        assert_eq!(
            regrade(&inf, &pool, owners, "q", &ids(3), 3, 2).await,
            ids(3)
        );
    }
}
