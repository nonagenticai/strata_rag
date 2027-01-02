//! A non-ranking path for questions that count or list a class of documents.
//!
//! A document that belongs to a whole class (every postmortem, every transcript of one source)
//! need not be near the question's words: the class is spread over the whole corpus and most of
//! it sits far down any ranked list. When the question counts or lists such a class, the
//! understanding reply names it; this stage enumerates it from the `documents` table in the
//! caller's scope.
//!
//! - The selector comes from the chat model and is never part of the statement: a spec only
//!   fills bound parameters of one fixed statement, and its title text is matched literally.
//! - Scope is the reader's: the authorised leaves and owner tenants, the request's document
//!   filters, and the documents the caller's own knowledge replaces are left out.
//! - The enumeration is bounded by [`LISTING_MAX_DOCUMENTS`] rows and ordered newest first,
//!   ending in the document id.

use std::time::Duration;

use serde_json::Value;
use sqlx::types::Json;
use uuid::Uuid;

use crate::db::begin_within;
use crate::db::search::{ChunkFilter, Owners};
use crate::error::Result;

/// Most documents a listing returns; one more row is fetched to tell that there are more.
pub const LISTING_MAX_DOCUMENTS: usize = 500;
/// Longest selector value taken from a reply, in characters.
pub const FIELD_MAX_CHARS: usize = 300;

/// The class of documents a question counts or lists, as the understanding reply gave it. At
/// least one selector is present and every selector given must match. `check` is not a selector:
/// it is the property each document of the class is then checked for.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ListingSpec {
    /// `documents.source` the class comes from, matched without case.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Text the document's title must contain, without case, matched literally.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title_contains: Option<String>,
    /// Words the document's text must contain, in the full-text index of its chunks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terms: Option<String>,
    /// The property each document is checked for, as a short question.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check: Option<String>,
}

impl ListingSpec {
    /// The spec a reply's `listing` field gives, or `None` when that is not an object or names no
    /// selector. A field of a wrong type, empty or too long is left out; a bad listing never
    /// fails the reply that carries it.
    pub fn parse(value: &Value) -> Option<Self> {
        let object = value.as_object()?;
        let field = |key: &str| {
            object
                .get(key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|text| !text.is_empty() && text.chars().count() <= FIELD_MAX_CHARS)
                .map(str::to_string)
        };
        let spec = Self {
            source: field("source"),
            title_contains: field("title_contains"),
            terms: field("terms"),
            check: field("check"),
        };
        spec.has_selector().then_some(spec)
    }

    /// Whether it names at least one way to find the class.
    pub fn has_selector(&self) -> bool {
        self.source.is_some() || self.title_contains.is_some() || self.terms.is_some()
    }
}

/// The `ILIKE` pattern that matches `text` anywhere in a title, with `%`, `_` and `\` in `text`
/// matched literally.
pub fn title_pattern(text: &str) -> String {
    let mut pattern = String::with_capacity(text.len() + 2);
    pattern.push('%');
    for c in text.chars() {
        if matches!(c, '%' | '_' | '\\') {
            pattern.push('\\');
        }
        pattern.push(c);
    }
    pattern.push('%');
    pattern
}

/// One statement for every listing. A selector the spec leaves out is `NULL` and matches every
/// row; no value from the model is ever part of the statement. `$1` the authorised leaves, `$2`
/// their owner tenants, `$3`..`$5` the request's document filters, `$6` documents the caller's own
/// knowledge replaces, `$7` source label, `$8` title pattern, `$9` full-text terms, `$10` the row
/// bound. The order ends in the document id.
pub const LISTING_SQL: &str = "SELECT d.id FROM documents d JOIN stores s ON s.id = d.store_id \
    WHERE d.store_id = ANY($1) AND s.tenant = ANY($2) \
      AND ($3::text[] IS NULL OR d.source_id = ANY($3)) \
      AND ($4::jsonb IS NULL OR d.metadata @> $4) \
      AND ($5::text[] IS NULL OR d.source = ANY($5)) \
      AND NOT (d.id = ANY($6::uuid[])) \
      AND ($7::text IS NULL OR lower(d.source) = lower($7)) \
      AND ($8::text IS NULL OR d.title ILIKE $8::text ESCAPE '\\') \
      AND ($9::text IS NULL OR EXISTS (SELECT 1 FROM chunks c \
            WHERE c.document_id = d.id \
              AND c.tsv_english @@ websearch_to_tsquery('english', $9))) \
    ORDER BY d.created_at DESC, d.id LIMIT $10";

/// The documents in `leaves` of `owners` that match `spec` and the request filter, newest first,
/// at most [`LISTING_MAX_DOCUMENTS`] of them; `replaced` are left out. One more row may come
/// back, so a caller looking at the count can tell that the cap was reached. The database stops
/// the statement after `within`.
pub async fn documents(
    pool: &sqlx::PgPool,
    owners: Owners,
    leaves: &[Uuid],
    filter: &ChunkFilter,
    replaced: &[Uuid],
    spec: &ListingSpec,
    within: Duration,
) -> Result<Vec<Uuid>> {
    let mut tx = begin_within(pool, within).await?;
    let title = spec.title_contains.as_deref().map(title_pattern);
    let rows: Vec<Uuid> = sqlx::query_scalar::<_, Uuid>(LISTING_SQL)
        .bind(leaves)
        .bind(owners.ids())
        .bind(filter.source_ids.as_deref())
        .bind(filter.metadata.as_ref().map(Json))
        .bind(filter.sources.as_deref())
        .bind(replaced)
        .bind(spec.source.as_deref())
        .bind(title.as_deref())
        .bind(spec.terms.as_deref())
        .bind(
            i64::try_from(LISTING_MAX_DOCUMENTS)
                .unwrap_or(i64::MAX)
                .saturating_add(1),
        )
        .fetch_all(&mut *tx)
        .await?;
    tx.commit().await?;
    Ok(rows)
}

/// Which way a listing of `matched` documents goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Plan {
    /// No document matched: the ranked search answers as before.
    Empty,
    /// Hand the whole list to the judge, which reads at most `judge` documents in one call.
    Small,
    /// More documents than the judge reads in one call: the ranked search answers and says so.
    TooMany,
}

/// The way a listing of `matched` documents goes when the judge reads at most `judge` of them.
pub fn plan(matched: usize, judge: usize) -> Plan {
    if matched == 0 {
        Plan::Empty
    } else if matched <= judge {
        Plan::Small
    } else {
        Plan::TooMany
    }
}

/// What `degraded` says about a listing that matched more than the judge reads in one call.
pub fn too_many(matched: usize, judge: usize) -> String {
    let count = if matched > LISTING_MAX_DOCUMENTS {
        format!("more than {LISTING_MAX_DOCUMENTS}")
    } else {
        matched.to_string()
    };
    format!(
        "the listing matched {count} documents, more than the {judge} the judge reads in one \
         call; the ranked search is used"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_title_is_matched_literally_and_its_wildcards_are_escaped() {
        assert_eq!(title_pattern("postmortem"), "%postmortem%");
        assert_eq!(title_pattern("50%_done\\now"), "%50\\%\\_done\\\\now%");
    }

    #[test]
    fn the_statement_never_carries_a_value_from_the_reply() {
        for marker in ["$7", "$8", "$9", "$10"] {
            assert!(LISTING_SQL.contains(marker), "{marker} missing");
        }
        // a hostile selector is kept as the bound value, never as statement text
        let hostile =
            ListingSpec::parse(&json!({"source": "x'; DROP TABLE documents; --"})).expect("a spec");
        assert_eq!(
            hostile.source.as_deref(),
            Some("x'; DROP TABLE documents; --")
        );
    }

    #[test]
    fn a_listing_is_read_from_an_object_with_at_least_one_selector() {
        let spec = ListingSpec::parse(&json!({
            "source": " wiki ",
            "title_contains": "postmortem",
            "terms": "data residency",
            "check": "does it state a requirement?",
        }))
        .expect("a spec");
        assert_eq!(spec.source.as_deref(), Some("wiki"));
        assert_eq!(spec.title_contains.as_deref(), Some("postmortem"));
        assert_eq!(spec.terms.as_deref(), Some("data residency"));
        assert_eq!(spec.check.as_deref(), Some("does it state a requirement?"));

        for bad in [
            json!(null),
            json!("wiki"),
            json!([]),
            json!({}),
            json!({"check": "does it?"}),
            json!({"unknown": "x"}),
            json!({"source": ""}),
            json!({"title_contains": "   "}),
            json!({"source": "x".repeat(FIELD_MAX_CHARS + 1)}),
        ] {
            assert_eq!(ListingSpec::parse(&bad), None, "{bad}");
        }

        let partial = ListingSpec::parse(&json!({
            "source": "wiki", "title_contains": 7, "terms": ""
        }))
        .expect("one good selector is enough");
        assert_eq!(partial.source.as_deref(), Some("wiki"));
        assert_eq!(partial.title_contains, None);
        assert_eq!(partial.terms, None);
    }

    #[test]
    fn a_class_is_handed_to_the_judge_only_when_it_fits() {
        assert_eq!(plan(0, 100), Plan::Empty);
        assert_eq!(plan(1, 100), Plan::Small);
        assert_eq!(plan(100, 100), Plan::Small);
        assert_eq!(plan(101, 100), Plan::TooMany);
        let reason = too_many(101, 100);
        assert!(reason.contains("101"), "{reason}");
        assert!(reason.contains("the ranked search is used"), "{reason}");
        let capped = too_many(LISTING_MAX_DOCUMENTS + 1, 100);
        assert!(capped.contains("more than 500"), "{capped}");
    }
}
