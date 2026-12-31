//! Ingest path (spec §5): leaf check → normalise → dedupe → chunk → cap
//! pre-check → embed (no locks held) → one transaction that locks the leaf,
//! re-checks dedupe and cap, writes, and recomputes the ancestors. One document and a batch take
//! the same path, so an item key means the same in both. Also the delete paths
//! (one document, or a source's stale documents) that share the leaf-first lock order.
//!
//! A delivery may name any store. Under a router a known item is updated in the leaf it is in, and
//! a new one goes to the nearest leaf; a leaf without room is split first (`crate::layout`).

use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use sqlx::PgConnection;
use sqlx::types::chrono::{DateTime, NaiveDate, Utc};
use uuid::Uuid;

use crate::db::documents::{self, DocumentRow, DocumentVectors, Origin, SourceFields};
use crate::db::stores::{self, DeliveryScope, StoreRow};
use crate::engine::Engine;
use crate::error::{Result, StrataError};
use crate::inference::InferenceHandle;
use crate::layout::{self, Room};
use crate::tenant::Tenant;
use crate::text::{Chunk, chunk_text, normalize};

/// Longest `source_id` / `source_run`, in chars (after trimming).
pub const MAX_SOURCE_FIELD_CHARS: usize = 200;
/// Longest `item_key`: a URL fits.
pub(crate) const MAX_ITEM_KEY_CHARS: usize = 2000;
/// Longest `origin.kind` / `origin.author`, in chars.
pub const MAX_ORIGIN_LABEL_CHARS: usize = 200;
/// Longest `origin.container_key` / `origin.thread_key`, in chars: at four bytes each it still
/// fits an index entry.
pub const MAX_ORIGIN_KEY_CHARS: usize = 500;
/// Largest `metadata`, serialised as compact JSON.
pub const MAX_METADATA_BYTES: usize = 64 * 1024;
/// Longest topic key (`topic_keys`, `supersedes`), in chars.
pub const MAX_TOPIC_KEY_CHARS: usize = 128;
/// Most topic keys per document, in each of `topic_keys` and `supersedes`.
pub const MAX_TOPIC_KEYS: usize = 32;
/// Longest `provenance.source_url` / `provenance.license` / `provenance.retrieved_at`, in chars.
pub const MAX_PROVENANCE_FIELD_CHARS: usize = 2048;
/// The `metadata` key provenance is stored under.
pub const PROVENANCE_KEY: &str = "provenance";

/// Longest document-title embedding text, in chars.
pub const TITLE_EMBED_MAX_CHARS: usize = 500;

/// The text embedded for `documents.title_embedding`: the title (when present) and the document's
/// source label joined by a space, trimmed and cut to `TITLE_EMBED_MAX_CHARS` characters. A blank
/// or absent title falls back to the source label alone; `None` when both are blank (no embed
/// call; the document keeps a NULL vector and the title-dense search skips it).
/// Longest document-profile embedding text, in chars. The profile gives the document-level
/// dense index the title, source label and leading content so a semantic question can find a
/// long document whose answering sentence is not in its title.
pub const PROFILE_EMBED_MAX_CHARS: usize = 1200;

/// The text embedded for `documents.profile_embedding`: title, source label and the leading
/// content joined with newlines, whitespace-collapsed and cut to [`PROFILE_EMBED_MAX_CHARS`].
/// Returns `None` when there is no title, source or content to embed.
pub fn profile_embed_text(title: Option<&str>, source: &str, content: &str) -> Option<String> {
    let body = content.split_whitespace().collect::<Vec<_>>().join(" ");
    let joined = format!(
        "{}\n{}\n{}",
        title.unwrap_or("").trim(),
        source.trim(),
        body
    );
    let trimmed = joined.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(trimmed.chars().take(PROFILE_EMBED_MAX_CHARS).collect())
}

pub fn title_embed_text(title: Option<&str>, source: &str) -> Option<String> {
    let joined = format!("{} {}", title.unwrap_or(""), source);
    let trimmed = joined.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(trimmed.chars().take(TITLE_EMBED_MAX_CHARS).collect())
}

#[derive(Debug, Clone, serde::Serialize)]
#[serde(tag = "status", rename_all = "lowercase")]
pub enum IngestOutcome {
    Created(DocumentRow),
    Existing(DocumentRow),
    /// The document already delivered under this item key, now holding the new text.
    Replaced(DocumentRow),
}

impl IngestOutcome {
    pub fn document(&self) -> &DocumentRow {
        match self {
            IngestOutcome::Created(d) | IngestOutcome::Existing(d) | IngestOutcome::Replaced(d) => {
                d
            }
        }
    }
}

/// Caller-supplied provenance of a document, as received (see `validate`).
#[derive(Debug, Clone, Default)]
pub struct SourceTag {
    pub source_id: Option<String>,
    pub source_run: Option<String>,
    /// The item's stable name at the source (a page's URL, a record's primary key). Ingesting a
    /// known key replaces that document in place.
    pub item_key: Option<String>,
    /// Must be a JSON object; absent = `{}`.
    pub metadata: Option<Value>,
    /// The document's thread, container, author and date in its own system. Like `metadata`: given
    /// it replaces the stored one as a whole, absent a re-delivery keeps it.
    pub origin: Option<Origin>,
}

impl SourceTag {
    /// Trims the ids (1..=200 chars each), requires a `source_id` for a `source_run`, and requires
    /// `metadata` to be an object of at most 64 KiB (422, or 413 when too large). Absent metadata
    /// stays `None`: a new document stores `{}`, a refreshed one keeps its own.
    pub fn validate(self) -> Result<SourceFields> {
        let source_id = source_field("source_id", self.source_id)?;
        let source_run = source_field("source_run", self.source_run)?;
        if source_run.is_some() && source_id.is_none() {
            return Err(StrataError::InvalidInput(
                "source_run is only allowed together with source_id".to_string(),
            ));
        }
        let item_key = key_field(self.item_key)?;
        if item_key.is_some() && source_id.is_none() {
            return Err(StrataError::InvalidInput(
                "item_key is only allowed together with source_id".to_string(),
            ));
        }
        let metadata = match self.metadata {
            None => None,
            Some(Value::Object(m)) => Some(m),
            Some(other) => {
                return Err(StrataError::InvalidInput(format!(
                    "metadata must be a JSON object, got {}",
                    json_type(&other)
                )));
            }
        };
        check_metadata_size(metadata.as_ref())?;
        Ok(SourceFields {
            source_id,
            source_run,
            item_key,
            metadata,
            topic_keys: None,
            supersedes: None,
        })
    }
}

impl SourceTag {
    /// [`SourceTag::validate`], with the origin beside the fields.
    fn checked(mut self) -> Result<(SourceFields, Option<Origin>)> {
        let origin = self.origin.take();
        let fields = self.validate()?;
        let origin = origin
            .map(|o| validate_origin(o, fields.source_id.as_deref()))
            .transpose()?;
        Ok((fields, origin))
    }
}

/// Trims and bounds every field of `origin` (422 when blank, too long, or not a date) and gives
/// `origin_at` in one form. A `parent_item_key` names an item of the document's own source, so it
/// needs a `source_id`.
fn validate_origin(origin: Origin, source_id: Option<&str>) -> Result<Origin> {
    let parent_item_key = bounded_field(
        "origin.parent_item_key",
        origin.parent_item_key,
        MAX_ITEM_KEY_CHARS,
    )?;
    if parent_item_key.is_some() && source_id.is_none() {
        return Err(StrataError::InvalidInput(
            "origin.parent_item_key is only allowed together with source_id".to_string(),
        ));
    }
    Ok(Origin {
        kind: bounded_field("origin.kind", origin.kind, MAX_ORIGIN_LABEL_CHARS)?,
        origin_at: origin
            .origin_at
            .map(|text| {
                origin_time(&text).ok_or_else(|| {
                    StrataError::InvalidInput(format!(
                        "origin.origin_at must be an RFC 3339 timestamp or a YYYY-MM-DD date, \
                         got `{}`",
                        text.chars().take(100).collect::<String>()
                    ))
                })
            })
            .transpose()?
            .map(origin_time_text),
        author: bounded_field("origin.author", origin.author, MAX_ORIGIN_LABEL_CHARS)?,
        container_key: bounded_field(
            "origin.container_key",
            origin.container_key,
            MAX_ORIGIN_KEY_CHARS,
        )?,
        thread_key: bounded_field("origin.thread_key", origin.thread_key, MAX_ORIGIN_KEY_CHARS)?,
        parent_item_key,
        sequence: origin.sequence,
    })
}

/// An RFC 3339 timestamp, or a date as its midnight in UTC; `None` for anything else and for a
/// year outside 1..=9999, which has no such form.
pub(crate) fn origin_time(text: &str) -> Option<DateTime<Utc>> {
    let midnight = |date: NaiveDate| Some(date.and_hms_opt(0, 0, 0)?.and_utc());
    let text = text.trim();
    let at = match DateTime::parse_from_rfc3339(text) {
        Ok(t) => t.with_timezone(&Utc),
        Err(_) => midnight(NaiveDate::parse_from_str(text, "%Y-%m-%d").ok()?)?,
    };
    let first = midnight(NaiveDate::from_ymd_opt(1, 1, 1)?)?;
    let end = midnight(NaiveDate::from_ymd_opt(10_000, 1, 1)?)?;
    (first..end).contains(&at).then_some(at)
}

/// The form an `origin_at` has everywhere: UTC with microseconds, as Postgres keeps it.
pub(crate) fn origin_time_text(at: DateTime<Utc>) -> String {
    at.format("%Y-%m-%dT%H:%M:%S%.6fZ").to_string()
}

fn check_metadata_size(metadata: Option<&Map<String, Value>>) -> Result<()> {
    let size = serde_json::to_vec(&metadata)
        .map_err(|e| StrataError::InvalidInput(format!("metadata: {e}")))?
        .len();
    if size > MAX_METADATA_BYTES {
        return Err(StrataError::PayloadTooLarge(format!(
            "metadata is {size} bytes as JSON; the limit is {MAX_METADATA_BYTES}"
        )));
    }
    Ok(())
}

/// Where a document's content came from (spec platform-knowledge §1 D4), stored as
/// `metadata.provenance`. Required, with an allow-listed licence, in a platform store.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Provenance {
    pub source_url: String,
    /// SPDX-style licence id (`CC-BY-4.0`, `public-domain`, ...).
    pub license: String,
    /// RFC 3339 timestamp of retrieval.
    pub retrieved_at: String,
}

impl Provenance {
    /// Trims each field; each must be non-blank and at most `MAX_PROVENANCE_FIELD_CHARS`, and
    /// `retrieved_at` must be RFC 3339 (422 otherwise).
    fn validate(self) -> Result<Provenance> {
        let field = |name: &str, v: String| -> Result<String> {
            let v = v.trim();
            if v.is_empty() {
                return Err(StrataError::InvalidInput(format!(
                    "provenance.{name} is required"
                )));
            }
            let chars = v.chars().count();
            if chars > MAX_PROVENANCE_FIELD_CHARS {
                return Err(StrataError::InvalidInput(format!(
                    "provenance.{name} must be at most {MAX_PROVENANCE_FIELD_CHARS} characters, \
                     got {chars}"
                )));
            }
            Ok(v.to_string())
        };
        let p = Provenance {
            source_url: field("source_url", self.source_url)?,
            license: field("license", self.license)?,
            retrieved_at: field("retrieved_at", self.retrieved_at)?,
        };
        if sqlx::types::chrono::DateTime::parse_from_rfc3339(&p.retrieved_at).is_err() {
            return Err(StrataError::InvalidInput(format!(
                "provenance.retrieved_at must be an RFC 3339 timestamp, got `{}`",
                p.retrieved_at
            )));
        }
        Ok(p)
    }
}

/// The platform-knowledge fields of one document (spec platform-knowledge §6, §8), as received.
/// `None` = not given: a new document stores none, a refreshed one keeps its own.
#[derive(Debug, Clone, Default)]
pub struct KnowledgeTag {
    pub topic_keys: Option<Vec<String>>,
    pub supersedes: Option<Vec<String>>,
    pub provenance: Option<Provenance>,
}

impl KnowledgeTag {
    /// Validates the keys and provenance and folds them into `origin`: the keys as given (sorted,
    /// deduplicated), the provenance as `metadata.provenance` (overriding a caller-supplied one).
    /// Returns the validated provenance for the licence check.
    fn apply(self, origin: &mut SourceFields) -> Result<Option<Provenance>> {
        origin.topic_keys = self
            .topic_keys
            .map(|k| topic_keys("topic_keys", k))
            .transpose()?;
        origin.supersedes = self
            .supersedes
            .map(|k| topic_keys("supersedes", k))
            .transpose()?;
        let Some(p) = self.provenance else {
            return Ok(None);
        };
        let p = p.validate()?;
        let value = serde_json::to_value(&p)
            .map_err(|e| StrataError::InvalidInput(format!("provenance: {e}")))?;
        origin
            .metadata
            .get_or_insert_with(Map::new)
            .insert(PROVENANCE_KEY.to_string(), value);
        check_metadata_size(origin.metadata.as_ref())?;
        Ok(Some(p))
    }
}

/// A topic key: 1..=`MAX_TOPIC_KEY_CHARS` of `[a-z0-9_./-]` (the pack-key charset).
pub fn valid_topic_key(k: &str) -> bool {
    !k.is_empty()
        && k.len() <= MAX_TOPIC_KEY_CHARS
        && k.bytes().all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'.' | b'/' | b'-')
        })
}

/// `name` (`topic_keys` / `supersedes`): at most `MAX_TOPIC_KEYS` valid keys; returned sorted and
/// deduplicated (422 otherwise).
fn topic_keys(name: &str, keys: Vec<String>) -> Result<Vec<String>> {
    if keys.len() > MAX_TOPIC_KEYS {
        return Err(StrataError::InvalidInput(format!(
            "{name} holds {} keys; the limit is {MAX_TOPIC_KEYS}",
            keys.len()
        )));
    }
    if let Some(bad) = keys.iter().find(|k| !valid_topic_key(k)) {
        return Err(StrataError::InvalidInput(format!(
            "{name}: `{bad}` is not a topic key (1-{MAX_TOPIC_KEY_CHARS} chars of [a-z0-9_./-])"
        )));
    }
    let mut keys = keys;
    keys.sort();
    keys.dedup();
    Ok(keys)
}

/// Licence enforcement (spec platform-knowledge §1 D4): a store owned by the platform owner takes
/// only documents with provenance whose licence is on `allowed` (case-insensitive). Any other
/// store: no requirement.
fn check_platform_license(
    platform_owner: Option<Tenant>,
    allowed: &[String],
    store_id: Uuid,
    store_tenant: Uuid,
    provenance: Option<&Provenance>,
) -> Result<()> {
    if platform_owner.map(Tenant::id) != Some(store_tenant) {
        return Ok(());
    }
    let Some(p) = provenance else {
        return Err(StrataError::InvalidInput(format!(
            "store {store_id} holds platform knowledge: provenance \
             {{source_url, license, retrieved_at}} is required"
        )));
    };
    if !allowed
        .iter()
        .any(|a| a.trim().eq_ignore_ascii_case(&p.license))
    {
        return Err(StrataError::InvalidInput(format!(
            "licence `{}` is not allowed for platform knowledge; allowed (STRATA_PLATFORM_LICENSES): \
             {}",
            p.license,
            allowed.join(", ")
        )));
    }
    Ok(())
}

fn json_type(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// An optional source identifier (`source_id`, `source_run`, `except_run`): trimmed, then
/// 1..=`MAX_SOURCE_FIELD_CHARS` chars. Absent stays absent; blank is a 422.
pub fn source_field(name: &str, value: Option<String>) -> Result<Option<String>> {
    bounded_field(name, value, MAX_SOURCE_FIELD_CHARS)
}

/// `item_key`: like a source field, but long enough for a URL.
fn key_field(value: Option<String>) -> Result<Option<String>> {
    bounded_field("item_key", value, MAX_ITEM_KEY_CHARS)
}

fn bounded_field(name: &str, value: Option<String>, max: usize) -> Result<Option<String>> {
    let Some(v) = value else { return Ok(None) };
    let v = v.trim();
    if v.is_empty() {
        return Err(StrataError::InvalidInput(format!(
            "{name} must not be blank"
        )));
    }
    let chars = v.chars().count();
    if chars > max {
        return Err(StrataError::InvalidInput(format!(
            "{name} must be at most {max} characters, got {chars}"
        )));
    }
    Ok(Some(v.to_string()))
}

/// One document of a batch ingest request (`Engine::ingest_batch`).
#[derive(Debug, Clone)]
pub struct BatchDocument {
    /// File path or caller-supplied label.
    pub source: String,
    pub title: Option<String>,
    pub text: String,
    pub tag: SourceTag,
    pub knowledge: KnowledgeTag,
}

/// Most documents one batch ingest request may carry.
pub const MAX_BATCH_DOCUMENTS: usize = 128;

/// One document to ingest (`Engine::ingest_document`).
#[derive(Debug, Clone)]
pub struct IngestRequest<'a> {
    pub store_id: Uuid,
    /// File path or caller-supplied label.
    pub source: String,
    pub title: Option<String>,
    pub text: &'a str,
    pub tag: SourceTag,
}

/// `DELETE /api/sources/{source_id}/documents` (`Engine::prune_source`).
#[derive(Debug, Clone, Default)]
pub struct PruneRequest {
    pub source_id: String,
    /// Keep the documents of this run. Exactly one of `except_run`, `all` and `item_key` is
    /// required.
    pub except_run: Option<String>,
    /// Delete every document of the source (no run kept).
    pub all: bool,
    /// Delete this one item: the origin says it is gone.
    pub item_key: Option<String>,
    /// Only the documents in this store and below it.
    pub store_id: Option<Uuid>,
    /// Prune even where none of the source's documents carries `except_run`.
    pub allow_empty: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct PruneReport {
    pub deleted: u64,
    /// The source's documents (in scope) left after the prune.
    pub kept: i64,
    /// The leaves documents were deleted from.
    pub stores: Vec<Uuid>,
    /// The stores left untouched because none of the source's documents there carries
    /// `except_run` (the empty-sync guard; never with `allow_empty`). A leaf, or the store
    /// `store_id` named; for leaves strata made, the store above them that a caller made.
    pub refused_stores: Vec<Uuid>,
}

/// What one prune transaction did.
#[derive(Debug, Clone, PartialEq, Eq)]
enum PruneOutcome {
    /// Per leaf, how many documents went.
    Deleted(Vec<(Uuid, u64)>),
    /// The empty-sync guard held: nothing deleted.
    Refused,
}

/// What one prune transaction removes.
#[derive(Debug, Clone, Copy)]
struct Prune<'a> {
    source_id: &'a str,
    except_run: Option<&'a str>,
    item_key: Option<&'a str>,
    /// Refuse when the source has documents in the store but none of run `except_run`.
    guard_empty: bool,
    /// The caller named the store: everything below it is meant, also the caller's own leaves.
    named: bool,
}

/// Leaves one write may have split before it gives up. Every split is committed, so the caller's
/// retry goes on from there.
const MAX_SPLITS_PER_WRITE: usize = 64;

fn check_cap(store_id: Uuid, current: i64, adding: i64, max: i64) -> Result<()> {
    if current + adding > max {
        return Err(StrataError::LeafFull {
            store_id,
            current,
            adding,
            max,
        });
    }
    Ok(())
}

/// A dedupe hit is the caller's own document only when both carry the same `source_id`.
fn same_source(doc: &DocumentRow, origin: &SourceFields) -> bool {
    doc.source_id.is_some() && doc.source_id == origin.source_id
}

/// One document on its way in: checked and normalised, and cut into chunks once it is known that its
/// text has to be stored.
struct Draft {
    source: String,
    title: Option<String>,
    fields: SourceFields,
    origin: Option<Origin>,
    text: String,
    hash: Vec<u8>,
    chunks: Vec<Chunk>,
    tokens: i32,
}

impl Draft {
    /// Whether both name the same item of the same source.
    fn same_item(&self, other: &Draft) -> bool {
        self.fields.item_key.is_some()
            && self.fields.item_key == other.fields.item_key
            && self.fields.source_id == other.fields.source_id
    }

    /// Whether this draft is an item delivery that takes `hash`'s text away from `doc`.
    fn replaces(&self, doc: &DocumentRow, hash: &[u8]) -> bool {
        self.fields.item_key.is_some()
            && self.fields.item_key == doc.item_key
            && self.fields.source_id == doc.source_id
            && self.hash != hash
    }

    /// Whether storing this draft on `doc` changes its title or source label, the head of the
    /// document's title and profile texts.
    fn renames(&self, doc: &DocumentRow) -> bool {
        self.source != doc.source || (self.title.is_some() && self.title != doc.title)
    }

    /// The document's own two texts to embed, were its title `title`.
    fn head_texts(&self, title: Option<&str>) -> (Option<String>, Option<String>) {
        (
            title_embed_text(title, &self.source),
            profile_embed_text(title, &self.source, &self.text),
        )
    }
}

/// The vector of every text embedded for one ingest call, by text: duplicates cost one embedding,
/// and a second attempt after a lost race costs only what the first did not have.
type Vectors = HashMap<String, Vec<f32>>;

/// `text`'s vector. Without one, the document changed between the look that decided what to embed
/// and the lock: the caller looks again.
fn vector_of(vectors: &Vectors, text: &str) -> Result<Vec<f32>> {
    vectors
        .get(text)
        .cloned()
        .ok_or_else(|| StrataError::Conflict {
            message: "the document changed while its new text was embedded; retry".to_string(),
            retryable: true,
        })
}

fn head_vectors(draft: &Draft, title: Option<&str>, vectors: &Vectors) -> Result<DocumentVectors> {
    let (title_text, profile_text) = draft.head_texts(title);
    Ok(DocumentVectors {
        title: title_text.map(|t| vector_of(vectors, &t)).transpose()?,
        profile: profile_text
            .map(|t| vector_of(vectors, &t).map(|v| (t, v)))
            .transpose()?,
    })
}

/// The draft's chunks. None yet: a stored copy made cutting it unnecessary, and is gone now.
fn cut_chunks(draft: &Draft) -> Result<&[Chunk]> {
    if draft.chunks.is_empty() {
        return Err(StrataError::Conflict {
            message: "the document's stored copy vanished during the ingest; retry".to_string(),
            retryable: true,
        });
    }
    Ok(&draft.chunks)
}

fn chunk_vectors(chunks: &[Chunk], vectors: &Vectors) -> Result<Vec<Vec<f32>>> {
    chunks.iter().map(|c| vector_of(vectors, &c.text)).collect()
}

/// The document's own vector, for choosing its leaf: the mean of its chunks'.
fn draft_vector(draft: &Draft, vectors: &Vectors) -> Result<Vec<f32>> {
    let chunks = draft
        .chunks
        .iter()
        .map(|c| vector_of(vectors, &c.text))
        .collect::<Result<Vec<_>>>()?;
    if chunks.is_empty() {
        return Err(StrataError::Conflict {
            message: "the document's stored copy vanished during the ingest; retry".to_string(),
            retryable: true,
        });
    }
    let chunks: Vec<&[f32]> = chunks.iter().map(Vec::as_slice).collect();
    Ok(crate::hierarchy::mean_normalized(&chunks))
}

/// The leaves of `scope` that already hold the draft (`documents::homes`). An item in a leaf that
/// embeds for itself is refused, because a second copy next to it would be wrong.
async fn homes_in(
    conn: &mut PgConnection,
    scope: &DeliveryScope,
    draft: &Draft,
) -> Result<Vec<Uuid>> {
    let homes = documents::homes(conn, &scope.leaves, &draft.hash, &draft.fields).await?;
    if homes.is_empty()
        && draft.fields.item_key.is_some()
        && !scope.apart.is_empty()
        && let Some(leaf) = documents::homes(conn, &scope.apart, &draft.hash, &draft.fields)
            .await?
            .first()
    {
        return Err(item_apart(*leaf));
    }
    Ok(homes)
}

fn item_apart(leaf: Uuid) -> StrataError {
    StrataError::Conflict {
        message: format!(
            "the item is in store {leaf}, which has an embedding provider or model of its own; \
             name that store"
        ),
        retryable: false,
    }
}

/// The leaves one prune covers (see [`Engine::prune_source`]). `None`: a rebuild replaced the tree
/// since the scopes were chosen, and a run says nothing about a replaced tree.
async fn prune_leaves(
    conn: &mut PgConnection,
    tenant: Tenant,
    root: Uuid,
    prune: Prune<'_>,
) -> Result<Option<Vec<Uuid>>> {
    if prune.named && prune.item_key.is_some() {
        // Where a delivery of the item would look for it, or a sync could not remove what it
        // delivered. One item cannot widen into a mass delete. For a replaced tree that is the new
        // one; the named tree's own copy goes too, because it stays searchable under its ids and
        // takes over again when the new tree is deleted.
        let target = stores::delivery_target(&mut *conn, tenant, root).await?;
        let scope = stores::delivery_scope(&mut *conn, &target).await?;
        let (source, key) = (prune.source_id, prune.item_key);
        let mut leaves = scope.leaves;
        let found =
            documents::source_prune_leaves(&mut *conn, tenant, source, Some(&leaves), None, key)
                .await?;
        if found.is_empty()
            && let Some(leaf) = documents::source_prune_leaves(
                &mut *conn,
                tenant,
                source,
                Some(&scope.apart),
                None,
                key,
            )
            .await?
            .first()
        {
            return Err(item_apart(*leaf));
        }
        if let Some((address, true)) = stores::addresses_of(&mut *conn, &[root]).await?.first() {
            let archived = stores::get_store(&mut *conn, tenant, *address).await?;
            leaves.extend(stores::leaves_below(&mut *conn, &archived).await?);
        }
        return Ok(Some(leaves));
    }
    let store = stores::get_store(&mut *conn, tenant, root).await?;
    let replaced = stores::replaced_by(&mut *conn, root).await?.is_some();
    // Deliveries to a replaced tree went elsewhere. Following them would delete in a tree the
    // caller did not name; pruning here would answer 200 while the live copies stay.
    if replaced && prune.named {
        let live = stores::delivery_target(&mut *conn, tenant, root).await?.id;
        return Err(StrataError::Conflict {
            message: format!(
                "a rebuild replaced the tree of store {root} with store {live}; name a store of \
                 the new tree to prune it"
            ),
            retryable: false,
        });
    }
    if replaced && prune.except_run.is_some() {
        return Ok(None);
    }
    Ok(Some(if prune.named {
        stores::leaves_below(&mut *conn, &store).await?
    } else {
        stores::own_leaves(&mut *conn, root).await?
    }))
}

/// A tree that a rebuild replaced is an archive: changing a document there would succeed and never
/// be found.
async fn assert_live(conn: &mut PgConnection, id: Uuid, store_id: Uuid) -> Result<()> {
    if stores::addresses_of(conn, &[store_id])
        .await?
        .iter()
        .any(|(_, superseded)| *superseded)
    {
        return Err(StrataError::Conflict {
            message: format!(
                "document {id} is in a tree that a rebuild replaced; deliver the text to store \
                 {store_id} instead, which leads to the new tree"
            ),
            retryable: false,
        });
    }
    Ok(())
}

/// Embeds the `texts` that have no vector yet, in one call.
async fn embed_missing(
    inf: &InferenceHandle,
    texts: Vec<String>,
    vectors: &mut Vectors,
) -> Result<()> {
    let mut seen = HashSet::new();
    let missing: Vec<String> = texts
        .into_iter()
        .filter(|t| !vectors.contains_key(t) && seen.insert(t.clone()))
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    let embedded = inf.embed(missing.clone()).await?;
    if embedded.len() != missing.len() {
        return Err(StrataError::Model(format!(
            "{} embeddings for {} texts",
            embedded.len(),
            missing.len()
        )));
    }
    vectors.extend(missing.into_iter().zip(embedded));
    Ok(())
}

/// The vectors document `id`'s chunks already have. Its leaf has one embedding model, so a chunk
/// whose text stays keeps its vector, and an edit costs its own chunks only.
async fn load_chunk_vectors(
    conn: &mut PgConnection,
    id: Uuid,
    vectors: &mut Vectors,
) -> Result<()> {
    let known: Vec<(String, pgvector::Vector)> =
        sqlx::query_as("SELECT text, embedding FROM chunks WHERE document_id = $1")
            .bind(id)
            .fetch_all(conn)
            .await?;
    vectors.extend(known.into_iter().map(|(text, v)| (text, v.to_vec())));
    Ok(())
}

/// A dedupe hit found under the leaf lock: the same source's document takes the request's
/// `source` label, and its run, metadata, title and origin when the request carries them (absent
/// ones are kept). A new title or label comes with new title and profile vectors; the text's own
/// are untouched. Any other document is returned as it is.
async fn refresh(
    conn: &mut PgConnection,
    tenant: Tenant,
    doc: DocumentRow,
    draft: &Draft,
    vectors: &Vectors,
) -> Result<DocumentRow> {
    if !same_source(&doc, &draft.fields) {
        return Ok(doc);
    }
    let id = doc.id;
    let title = draft.title.as_deref().or(doc.title.as_deref());
    let renamed = draft.renames(&doc);
    let head = renamed
        .then(|| head_vectors(draft, title, vectors))
        .transpose()?;
    if let Some(origin) = &draft.origin {
        documents::write_origin(conn, id, origin).await?;
    } else if renamed {
        documents::drop_origin(conn, id, true).await?;
    }
    documents::update_document_source(
        conn,
        tenant,
        id,
        &draft.source,
        title,
        &draft.fields,
        head.as_ref(),
    )
    .await?
    // the leaf lock is held, and every delete takes it first
    .ok_or_else(|| StrataError::NotFound(format!("document {id}")))
}

/// The row of a document whose text was just written.
fn written_row(
    id: Uuid,
    store_id: Uuid,
    title: Option<String>,
    fields: SourceFields,
    draft: &Draft,
    origin: Option<Origin>,
) -> DocumentRow {
    DocumentRow {
        id,
        store_id,
        source: draft.source.clone(),
        title,
        token_count: draft.tokens,
        chunk_count: draft.chunks.len() as i64,
        source_id: fields.source_id,
        source_run: fields.source_run,
        item_key: fields.item_key,
        metadata: fields.metadata.unwrap_or_default(),
        topic_keys: fields.topic_keys.unwrap_or_default(),
        supersedes: fields.supersedes.unwrap_or_default(),
        origin,
    }
}

impl Engine {
    /// `ingest_document` without source provenance.
    pub async fn ingest(
        &self,
        tenant: Tenant,
        store_id: Uuid,
        source: String,
        title: Option<String>,
        text: &str,
    ) -> Result<IngestOutcome> {
        self.ingest_document(
            tenant,
            IngestRequest {
                store_id,
                source,
                title,
                text,
                tag: SourceTag::default(),
            },
        )
        .await
    }

    /// `ingest_document_with` without platform-knowledge fields.
    pub async fn ingest_document(
        &self,
        tenant: Tenant,
        req: IngestRequest<'_>,
    ) -> Result<IngestOutcome> {
        self.ingest_document_with(tenant, req, KnowledgeTag::default())
            .await
    }

    /// Ingests into `tenant`'s store `req.store_id` (another tenant's store is 404), with the
    /// document's topic keys, supersedes and provenance. A platform store (owned by
    /// `STRATA_PLATFORM_OWNER`) requires provenance with an allow-listed licence (422), and a
    /// store inside a published pack refuses the write (409).
    pub async fn ingest_document_with(
        &self,
        tenant: Tenant,
        req: IngestRequest<'_>,
        knowledge: KnowledgeTag,
    ) -> Result<IngestOutcome> {
        self.ingest_document_inner(tenant, req, knowledge, None)
            .await
    }

    /// [`Engine::ingest_document_with`] for an async-ingest job: a **new** document's commit also
    /// finishes `job` `done`, in the same transaction, so no document can commit under a job the
    /// stale sweep already failed (the update matches no `running` row and the transaction rolls
    /// back). An `Existing` outcome creates nothing (it refreshes the provenance of a document that
    /// already existed); the supervisor's outcome write finishes the job while it is `running`, and
    /// a swept job simply stays `failed`, which is safe to retry. Public for tests.
    pub async fn ingest_document_for_job(
        &self,
        tenant: Tenant,
        req: IngestRequest<'_>,
        knowledge: KnowledgeTag,
        job: Uuid,
    ) -> Result<IngestOutcome> {
        self.ingest_document_inner(tenant, req, knowledge, Some(job))
            .await
    }

    /// Ingests several documents into one store in a single transaction (`POST
    /// /api/stores/{id}/documents/batch`). Each document gets what [`Engine::ingest_document_with`]
    /// would give it, in request order, a later one seeing the earlier ones: a known item key with
    /// new text is replaced in place, a text already in the store or earlier in the batch answers
    /// `Existing`. The whole batch is embedded in one pass and written under one lock with one
    /// ancestor roll-up; any invalid document rejects it before a row is written.
    pub async fn ingest_batch(
        &self,
        tenant: Tenant,
        store_id: Uuid,
        docs: Vec<BatchDocument>,
    ) -> Result<Vec<IngestOutcome>> {
        if docs.is_empty() {
            return Err(StrataError::InvalidInput(
                "documents must not be empty".to_string(),
            ));
        }
        if docs.len() > MAX_BATCH_DOCUMENTS {
            return Err(StrataError::InvalidInput(format!(
                "at most {MAX_BATCH_DOCUMENTS} documents per batch, got {}",
                docs.len()
            )));
        }
        let requests = docs
            .iter()
            .map(|d| {
                let request = IngestRequest {
                    store_id,
                    source: d.source.clone(),
                    title: d.title.clone(),
                    text: &d.text,
                    tag: d.tag.clone(),
                };
                (request, d.knowledge.clone())
            })
            .collect();
        self.ingest_all(tenant, store_id, requests, None).await
    }

    async fn ingest_document_inner(
        &self,
        tenant: Tenant,
        req: IngestRequest<'_>,
        knowledge: KnowledgeTag,
        job: Option<Uuid>,
    ) -> Result<IngestOutcome> {
        let store_id = req.store_id;
        self.ingest_all(tenant, store_id, vec![(req, knowledge)], job)
            .await?
            .pop()
            .ok_or_else(|| StrataError::Model("an ingest without an outcome".to_string()))
    }

    /// Ingests `docs` into the store `store_id`, in order. `job` belongs to a single document.
    async fn ingest_all(
        &self,
        tenant: Tenant,
        store_id: Uuid,
        docs: Vec<(IngestRequest<'_>, KnowledgeTag)>,
        job: Option<Uuid>,
    ) -> Result<Vec<IngestOutcome>> {
        let mut checked = Vec::with_capacity(docs.len());
        let mut provenances = Vec::with_capacity(docs.len());
        for (req, knowledge) in docs {
            let (mut fields, origin) = req.tag.checked()?;
            provenances.push(knowledge.apply(&mut fields)?);
            checked.push((req.source, req.title, req.text, fields, origin));
        }
        let (mut target, mut inf) = self.delivery(tenant, store_id, &provenances).await?;
        let mut drafts = checked
            .into_iter()
            .map(|(source, title, text, fields, origin)| {
                self.draft(source, title, text, fields, origin)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut vectors = Vectors::new();
        let mut raced = false;
        let mut splits = 0;
        loop {
            let mut room = None;
            let failed = match self
                .ingest_once(
                    tenant,
                    store_id,
                    &target,
                    &inf,
                    &mut drafts,
                    &mut vectors,
                    job,
                    &mut room,
                )
                .await
            {
                Ok(outcomes) => return Ok(outcomes),
                Err(e) => e,
            };
            if let Some(room) = room {
                if !self.cfg.split_full_leaves
                    || splits == MAX_SPLITS_PER_WRITE
                    || !self.make_room(tenant, room).await?
                {
                    return Err(failed);
                }
                splits += 1;
            } else if failed.is_retryable() && !raced {
                tracing::warn!(error = %failed, "ingest lost a concurrency race; retrying once");
                raced = true;
            } else {
                return Err(failed);
            }
            let next = self.delivery(tenant, store_id, &provenances).await?;
            if next.0.embed_model != target.embed_model {
                vectors.clear(); // a rebuild replaced the tree with one of another model
            }
            (target, inf) = next;
        }
    }

    /// The store that takes a delivery to `store_id` (`stores::delivery_target`) and the providers
    /// that embed for it: the nearest store binding's, else the tenant's. Everything here fails
    /// before embedding; what can change is checked again under the write lock.
    async fn delivery(
        &self,
        tenant: Tenant,
        store_id: Uuid,
        provenances: &[Option<Provenance>],
    ) -> Result<(StoreRow, InferenceHandle)> {
        let mut conn = self.pool.acquire().await?;
        let target = stores::delivery_target(&mut conn, tenant, store_id).await?;
        drop(conn);
        let inf = self.inference_for(tenant, Some(target.id)).await?;
        for provenance in provenances {
            check_platform_license(
                self.cfg.platform_owner,
                &self.cfg.platform_licenses,
                target.id,
                target.tenant,
                provenance.as_ref(),
            )?;
        }
        let mut conn = self.pool.acquire().await?;
        crate::db::platform::assert_writable(&mut *conn, target.id).await?;
        // the chunks' vectors land in a leaf and roll up into every ancestor
        self.check_lineage_embed_model(&mut conn, target.id, inf.embed_model_id()?)
            .await?;
        Ok((target, inf))
    }

    /// Nothing left after normalising → 422, no row written (Review Focus #1).
    fn draft(
        &self,
        source: String,
        title: Option<String>,
        text: &str,
        fields: SourceFields,
        origin: Option<Origin>,
    ) -> Result<Draft> {
        let text = normalize(text);
        if text.is_empty() {
            return Err(StrataError::InvalidInput(
                "document is empty after normalisation".to_string(),
            ));
        }
        Ok(Draft {
            source,
            title,
            fields,
            origin,
            hash: Sha256::digest(text.as_bytes()).to_vec(),
            text,
            chunks: Vec::new(),
            tokens: 0,
        })
    }

    /// Cuts the draft's text into chunks and counts its tokens, once.
    fn cut(&self, draft: &mut Draft) -> Result<()> {
        if !draft.chunks.is_empty() {
            return Ok(());
        }
        draft.chunks = chunk_text(
            &draft.text,
            self.tc.as_ref(),
            self.cfg.chunk_target,
            self.cfg.chunk_overlap,
        );
        if draft.chunks.is_empty() {
            return Err(StrataError::InvalidInput(
                "document produced no chunks".to_string(),
            ));
        }
        draft.tokens = i32::try_from(self.tc.count(&draft.text))
            .map_err(|_| StrataError::InvalidInput("document exceeds 2^31 tokens".to_string()))?;
        Ok(())
    }

    /// One attempt: look at what is stored to learn which texts need a vector, embed those with no
    /// lock held, then write everything in one transaction that looks again under the write lock. A
    /// document that changed in between can miss a vector: a retryable conflict. `target` is what
    /// `store_id` led to; `room` says what a `LeafFull` needs.
    #[allow(clippy::too_many_arguments)]
    async fn ingest_once(
        &self,
        tenant: Tenant,
        store_id: Uuid,
        target: &StoreRow,
        inf: &InferenceHandle,
        drafts: &mut [Draft],
        vectors: &mut Vectors,
        job: Option<Uuid>,
        room: &mut Option<Room>,
    ) -> Result<Vec<IngestOutcome>> {
        let mut conn = self.pool.acquire().await?;
        let scope = stores::delivery_scope(&mut conn, target).await?;
        let mut texts: Vec<String> = Vec::new();
        let mut foreign: Vec<DocumentRow> = Vec::new();
        for i in 0..drafts.len() {
            let (earlier, rest) = drafts.split_at_mut(i);
            let Some(draft) = rest.first_mut() else { break };
            // Earlier documents of this call this one may meet instead of a stored one.
            let repeats: Vec<&Draft> = earlier
                .iter()
                .filter(|e| e.hash == draft.hash || e.same_item(draft))
                .collect();
            let mut homes = homes_in(&mut conn, &scope, draft).await?;
            if homes.is_empty() {
                homes.push(target.id); // holds nothing of it: a new document
            }
            let mut writes = false;
            let mut stored_titles: Vec<Option<String>> = Vec::new();
            for home in homes {
                // A stored copy that an earlier document of this call gives new text is no copy then.
                let found = documents::find_same(&mut conn, home, &draft.hash, &draft.fields)
                    .await?
                    .filter(|doc| !earlier.iter().any(|e| e.replaces(doc, &draft.hash)));
                if repeats.is_empty()
                    && let Some(doc) = &found
                {
                    if !same_source(doc, &draft.fields) {
                        foreign.push(doc.clone());
                        continue;
                    }
                    if !draft.renames(doc) {
                        continue;
                    }
                }
                writes = true;
                if let Some(doc) = &found {
                    if !repeats.is_empty() {
                        // an earlier document of this call may claim the stored copy for its item
                        self.cut(draft)?;
                        load_chunk_vectors(&mut conn, doc.id, vectors).await?;
                    }
                    stored_titles.push(doc.title.clone());
                } else {
                    self.cut(draft)?;
                    if let (Some(source_id), Some(key)) =
                        (&draft.fields.source_id, &draft.fields.item_key)
                        && let Some(item) =
                            documents::find_item(&mut conn, home, source_id, key).await?
                    {
                        load_chunk_vectors(&mut conn, item.id, vectors).await?;
                        stored_titles.push(item.title);
                    }
                }
            }
            if !writes {
                continue;
            }
            // no split makes room for it, so it is never embedded
            check_cap(
                target.id,
                0,
                i64::from(draft.tokens),
                self.cfg.leaf_max_tokens,
            )?;
            texts.extend(draft.chunks.iter().map(|c| c.text.clone()));
            // Without a title of its own the document keeps the one of the document it meets.
            let mut titles: Vec<Option<String>> = Vec::new();
            if draft.title.is_some() {
                titles.push(draft.title.clone());
            } else {
                titles.extend(stored_titles);
                titles.extend(repeats.iter().map(|e| e.title.clone()));
                if !repeats.is_empty() || titles.is_empty() {
                    titles.push(None);
                }
            }
            for title in titles {
                let (title_text, profile_text) = draft.head_texts(title.as_deref());
                texts.extend(title_text);
                texts.extend(profile_text);
            }
        }
        drop(conn);
        if foreign.len() == drafts.len() {
            return Ok(foreign.into_iter().map(IngestOutcome::Existing).collect());
        }
        embed_missing(inf, texts, vectors).await?;

        // The tenant's write lock: no document moves and no leaf changes hands until the commit.
        // The leaf row locks serialise with a re-embed, which does not take it.
        let mut tx = self.pool.begin().await?;
        stores::lock_tenant_writes(&mut tx, tenant).await?;
        let live = stores::delivery_target(&mut tx, tenant, store_id).await?;
        if live.id != target.id {
            return Err(StrataError::Conflict {
                message: format!("the tree of store {store_id} was replaced during the ingest"),
                retryable: true,
            });
        }
        crate::db::platform::assert_writable(&mut *tx, live.id).await?;
        let mut scope = stores::delivery_scope(&mut tx, &live).await?;
        let model = inf.embed_model_id()?;
        // Every leaf this will write to is chosen and locked before the first write. A document
        // that meets an earlier one of this call goes to that one's leaf instead.
        let mut touched = Vec::new();
        let mut nearest: Vec<Option<Uuid>> = Vec::with_capacity(drafts.len());
        for draft in drafts.iter() {
            let homes = homes_in(&mut tx, &scope, draft).await?;
            let mut leaf = None;
            if homes.is_empty()
                && let Ok(v) = draft_vector(draft, vectors)
            {
                leaf = stores::nearest_leaf(&mut tx, &scope.leaves, &v).await?;
            }
            touched.extend(homes.into_iter().chain(leaf));
            nearest.push(leaf);
        }
        stores::lock_stores(&mut tx, tenant, &touched).await?;
        let mut tokens: HashMap<Uuid, i64> = HashMap::new();
        let mut outcomes = Vec::with_capacity(drafts.len());
        let mut written: Option<i64> = None;
        let mut changed: Vec<Uuid> = Vec::new();
        for (draft, nearest) in drafts.iter().zip(nearest) {
            let mut homes = homes_in(&mut tx, &scope, draft).await?;
            let mut vector = None;
            if homes.is_empty() {
                let v = draft_vector(draft, vectors)?;
                let leaf = match nearest {
                    // the tree had no leaf, but an earlier document may have opened one
                    None => stores::nearest_leaf(&mut tx, &scope.leaves, &v).await?,
                    chosen => chosen,
                };
                let leaf = match leaf {
                    Some(leaf) => leaf,
                    None => {
                        stores::get_store_for_update(&mut tx, tenant, live.id).await?;
                        self.check_lineage_embed_model(&mut tx, live.id, model)
                            .await?;
                        let leaf = layout::open_leaf(&mut tx, tenant, &live, &v).await?;
                        scope.leaves.push(leaf);
                        leaf
                    }
                };
                homes.push(leaf);
                vector = Some(v);
            }
            let mut answer: Option<IngestOutcome> = None;
            for leaf in homes {
                let mut leaf_tokens = match tokens.get(&leaf) {
                    Some(t) => *t,
                    None => {
                        let locked = stores::get_store_for_update(&mut tx, tenant, leaf).await?;
                        // a re-embed may have given the tree another model while this waited
                        // for the leaf, or for a split
                        self.check_lineage_embed_model(&mut tx, leaf, model).await?;
                        locked.token_count
                    }
                };
                let outcome = match self
                    .write_draft(&mut tx, tenant, leaf, &mut leaf_tokens, draft, vectors)
                    .await
                {
                    Err(e) => {
                        if let StrataError::LeafFull { adding, .. } = &e {
                            *room = Some(Room {
                                leaf,
                                tokens: *adding,
                                vector,
                                model: model.to_string(),
                            });
                        }
                        return Err(e);
                    }
                    Ok(outcome) => outcome,
                };
                tokens.insert(leaf, leaf_tokens);
                if !matches!(outcome, IngestOutcome::Existing(_)) {
                    written = Some(outcome.document().chunk_count);
                    changed.push(leaf);
                }
                // of several copies, one that changed answers for all
                if answer
                    .as_ref()
                    .is_none_or(|a| matches!(a, IngestOutcome::Existing(_)))
                {
                    answer = Some(outcome);
                }
            }
            outcomes.extend(answer);
        }
        if let Some(chunks) = written {
            stores::recompute_all(&mut tx, tenant, &changed, self.cfg.profile_alpha).await?;
            // The job's terminal row commits with the document: a job the stale sweep already
            // failed matches no `running` row here, the conflict rolls the whole transaction back,
            // and no document is left behind a `failed` job.
            if let Some(job) = job {
                crate::ingest_jobs::finish_job_in_tx(
                    &mut tx,
                    job,
                    tenant,
                    store_id,
                    i32::try_from(chunks).unwrap_or(i32::MAX),
                )
                .await?;
            }
        }
        tx.commit().await?;
        if written.is_some() {
            // the routing cache sees the new profile_vecs on the next query
            self.cache.invalidate(tenant).await;
        }
        Ok(outcomes)
    }

    /// Writes one draft under the leaf lock: refreshes the document that already has its text,
    /// replaces the item it names, or creates it. `leaf_tokens` follows the leaf's token count.
    async fn write_draft(
        &self,
        conn: &mut PgConnection,
        tenant: Tenant,
        store_id: Uuid,
        leaf_tokens: &mut i64,
        draft: &Draft,
        vectors: &Vectors,
    ) -> Result<IngestOutcome> {
        let fields = &draft.fields;
        if let Some(doc) = documents::find_same(conn, store_id, &draft.hash, fields).await? {
            return refresh(conn, tenant, doc, draft, vectors)
                .await
                .map(IngestOutcome::Existing);
        }
        if let (Some(source_id), Some(key)) = (&fields.source_id, &fields.item_key)
            && let Some(item) = documents::find_item(conn, store_id, source_id, key).await?
        {
            // the origin's item has new text: the same document, replaced
            let merged = SourceFields {
                source_id: fields.source_id.clone(),
                source_run: fields.source_run.clone().or(item.source_run),
                item_key: fields.item_key.clone(),
                metadata: fields.metadata.clone().or(Some(item.metadata)),
                topic_keys: fields.topic_keys.clone().or(Some(item.topic_keys)),
                supersedes: fields.supersedes.clone().or(Some(item.supersedes)),
            };
            let title = draft.title.clone().or(item.title);
            match &draft.origin {
                Some(origin) => documents::write_origin(conn, item.id, origin).await?,
                None => documents::drop_origin(conn, item.id, true).await?,
            }
            return self
                .replace_in_place(
                    conn,
                    store_id,
                    leaf_tokens,
                    item.id,
                    title,
                    merged,
                    draft,
                    vectors,
                )
                .await
                .map(IngestOutcome::Replaced);
        }
        let adding = i64::from(draft.tokens);
        let chunks = chunk_vectors(cut_chunks(draft)?, vectors)?;
        let head = head_vectors(draft, draft.title.as_deref(), vectors)?;
        check_cap(store_id, *leaf_tokens, adding, self.cfg.leaf_max_tokens)?;
        let id = documents::insert_document(
            conn,
            store_id,
            &draft.source,
            draft.title.as_deref(),
            &draft.hash,
            draft.tokens,
            &head,
            fields,
        )
        .await?;
        documents::insert_chunks(conn, id, store_id, &draft.chunks, &chunks).await?;
        if let Some(origin) = &draft.origin {
            documents::write_origin(conn, id, origin).await?;
        }
        *leaf_tokens += adding;
        let origin = documents::origin_of(conn, id).await?;
        let title = draft.title.clone();
        Ok(IngestOutcome::Created(written_row(
            id,
            store_id,
            title,
            fields.clone(),
            draft,
            origin,
        )))
    }

    /// `PUT /api/documents/{id}`: replaces a document's text in place, keeping its id. Chunking and
    /// embedding happen before the transaction (no row lock during inference); one transaction then
    /// updates the row and the chunks that differ, so a failed embed leaves the document untouched.
    /// 404 for another tenant's document; 409 (not retryable) when the new text is already another
    /// document's in the same store (the store's dedup key); 422 when the text normalises to
    /// nothing; the leaf cap applies to the token **delta**.
    #[allow(clippy::too_many_arguments)]
    pub async fn replace_document_with(
        &self,
        tenant: Tenant,
        id: Uuid,
        source: &str,
        title: Option<&str>,
        text: &str,
        tag: SourceTag,
        knowledge: KnowledgeTag,
    ) -> Result<DocumentRow> {
        let (mut fields, origin) = tag.checked()?;
        let provenance = knowledge.apply(&mut fields)?;

        // 1. the document's store (another tenant's id is 404), its providers, and every guard the
        //    ingest path applies before embedding
        let mut conn = self.pool.acquire().await?;
        let store_id = documents::document_store_id(&mut conn, tenant, id).await?;
        assert_live(&mut conn, id, store_id).await?;
        let leaf = stores::get_store(&mut conn, tenant, store_id).await?;
        let inf = self.inference_for(tenant, Some(store_id)).await?;
        check_platform_license(
            self.cfg.platform_owner,
            &self.cfg.platform_licenses,
            store_id,
            leaf.tenant,
            provenance.as_ref(),
        )?;
        crate::db::platform::assert_writable(&mut *conn, store_id).await?;
        self.check_lineage_embed_model(&mut conn, store_id, inf.embed_model_id()?)
            .await?;

        // 2. chunk + embed, all before any row lock
        let mut draft = self.draft(
            source.to_string(),
            title.map(str::to_string),
            text,
            fields,
            origin,
        )?;
        self.cut(&mut draft)?;
        check_cap(
            store_id,
            0,
            i64::from(draft.tokens),
            self.cfg.leaf_max_tokens,
        )?;
        let mut vectors = Vectors::new();
        load_chunk_vectors(&mut conn, id, &mut vectors).await?;
        drop(conn);
        let mut texts: Vec<String> = draft.chunks.iter().map(|c| c.text.clone()).collect();
        let (title_text, profile_text) = draft.head_texts(title);
        texts.extend(title_text);
        texts.extend(profile_text);
        embed_missing(&inf, texts, &mut vectors).await?;

        // 3. one transaction; retried once on a deadlock, like ingest and delete, and after each
        //    split its leaf needs before the longer text fits
        let model = inf.embed_model_id()?;
        let mut splits = 0;
        let row = loop {
            let failed = match crate::db::retry_once(|| {
                self.replace_tx(tenant, id, model, &draft, &vectors)
            })
            .await
            {
                Ok(row) => break row,
                Err(e) => e,
            };
            let StrataError::LeafFull {
                store_id: leaf,
                adding: tokens,
                ..
            } = failed
            else {
                return Err(failed);
            };
            let room = Room {
                leaf,
                tokens,
                vector: None,
                model: model.to_string(),
            };
            if !self.cfg.split_full_leaves
                || splits == MAX_SPLITS_PER_WRITE
                || !self.make_room(tenant, room).await?
            {
                return Err(failed);
            }
            splits += 1;
        };
        self.cache.invalidate(tenant).await;
        Ok(row)
    }

    /// Step 3's transaction: lock the leaf the document is in by now, then replace. The document is
    /// the request's from now on, so an origin the request does not give is gone, like its metadata.
    async fn replace_tx(
        &self,
        tenant: Tenant,
        id: Uuid,
        model: &str,
        draft: &Draft,
        vectors: &Vectors,
    ) -> Result<DocumentRow> {
        let mut tx = self.pool.begin().await?;
        stores::lock_tenant_writes(&mut tx, tenant).await?;
        let store_id = documents::document_store_id(&mut tx, tenant, id).await?;
        assert_live(&mut tx, id, store_id).await?;
        let locked = stores::get_store_for_update(&mut tx, tenant, store_id).await?;
        crate::db::platform::assert_writable(&mut *tx, store_id).await?;
        // a re-embed may have given the tree another model while this waited for the leaf
        self.check_lineage_embed_model(&mut tx, store_id, model)
            .await?;
        let mut leaf_tokens = locked.token_count;
        documents::drop_origin(&mut tx, id, false).await?;
        let mut row = self
            .replace_in_place(
                &mut tx,
                store_id,
                &mut leaf_tokens,
                id,
                draft.title.clone(),
                draft.fields.clone(),
                draft,
                vectors,
            )
            .await?;
        // after the row has its new `source_id`, which the origin copies
        if let Some(origin) = &draft.origin {
            documents::write_origin(&mut tx, id, origin).await?;
            row.origin = documents::origin_of(&mut tx, id).await?;
        }
        stores::recompute_upwards(&mut tx, tenant, store_id, self.cfg.profile_alpha).await?;
        tx.commit().await?;
        Ok(row)
    }

    /// Gives document `id` the draft's text, `title` and `fields`, under the leaf lock (`PUT`, and
    /// an ingest of a known item key): re-checks the document, dedupe and cap, then writes the
    /// row and the chunks that differ (`documents::ChunkChanges`). The migration 0020 triggers keep
    /// the leaf's token and vector rollups in step; the caller's `recompute_upwards` lifts them into
    /// the ancestors.
    #[allow(clippy::too_many_arguments)]
    async fn replace_in_place(
        &self,
        conn: &mut PgConnection,
        store_id: Uuid,
        leaf_tokens: &mut i64,
        id: Uuid,
        title: Option<String>,
        fields: SourceFields,
        draft: &Draft,
        vectors: &Vectors,
    ) -> Result<DocumentRow> {
        // it may have been deleted while we embedded
        let (old_tokens, old_source, old_key): (i32, Option<String>, Option<String>) =
            sqlx::query_as("SELECT token_count, source_id, item_key FROM documents WHERE id = $1")
                .bind(id)
                .fetch_one(&mut *conn)
                .await
                .map_err(|e| match e {
                    sqlx::Error::RowNotFound => StrataError::NotFound(format!("document {id}")),
                    other => StrataError::from(other),
                })?;
        // an item stays that item while it stays with its source
        let item_key = fields
            .item_key
            .clone()
            .or_else(|| old_key.filter(|_| old_source == fields.source_id));
        if item_key.is_none()
            && let Some(other) =
                documents::find_document_by_hash(conn, store_id, &draft.hash).await?
            && other.id != id
            && other.item_key.is_none()
        {
            return Err(StrataError::Conflict {
                message: format!(
                    "another document in store {store_id} already has this content ({}); \
                     delete it first or send different text",
                    other.id
                ),
                retryable: false,
            });
        }
        let changes = documents::chunk_changes(conn, id, cut_chunks(draft)?).await?;
        let added = chunk_vectors(&changes.added, vectors)?;
        let head = head_vectors(draft, title.as_deref(), vectors)?;
        let adding = i64::from(draft.tokens) - i64::from(old_tokens);
        check_cap(store_id, *leaf_tokens, adding, self.cfg.leaf_max_tokens)?;

        sqlx::query(
            "UPDATE documents SET source = $2, title = $3, content_hash = $4, token_count = $5, \
             source_id = $6, source_run = $7, metadata = $8, topic_keys = $9, supersedes = $10, \
             title_embedding = $11, profile_text = $12, profile_embedding = $13::vector::halfvec, \
             item_key = $14 \
             WHERE id = $1",
        )
        .bind(id)
        .bind(&draft.source)
        .bind(title.as_deref())
        .bind(&draft.hash)
        .bind(draft.tokens)
        .bind(fields.source_id.as_deref())
        .bind(fields.source_run.as_deref())
        .bind(sqlx::types::Json(
            fields.metadata.clone().unwrap_or_default(),
        ))
        .bind(fields.topic_keys.as_deref().unwrap_or_default())
        .bind(fields.supersedes.as_deref().unwrap_or_default())
        .bind(head.title.map(pgvector::Vector::from))
        .bind(head.profile.as_ref().map(|(text, _)| text.clone()))
        .bind(head.profile.map(|(_, v)| pgvector::Vector::from(v)))
        .bind(item_key.as_deref())
        .execute(&mut *conn)
        .await
        .map_err(|e| match e {
            sqlx::Error::Database(db) if db.code().as_deref() == Some("23505") => {
                StrataError::Conflict {
                    message: format!(
                        "another document in store {store_id} already has this content or item key"
                    ),
                    retryable: false,
                }
            }
            other => StrataError::from(other),
        })?;
        documents::replace_chunks(conn, id, store_id, &changes, &added).await?;
        *leaf_tokens += adding;
        let origin = documents::origin_of(conn, id).await?;
        let fields = SourceFields { item_key, ..fields };
        Ok(written_row(id, store_id, title, fields, draft, origin))
    }

    /// Deletes `tenant`'s document `id` (another tenant's is 404).
    pub async fn delete_document(&self, tenant: Tenant, id: Uuid) -> Result<()> {
        crate::db::retry_once(|| self.delete_document_tx(tenant, id)).await?;
        self.cache.invalidate(tenant).await;
        Ok(())
    }

    /// Locks the leaf BEFORE the document, ingest's order, so a delete and an ingest of the same
    /// content cannot deadlock, and ingest's locked dedupe never sees a document that a delete has
    /// already claimed.
    async fn delete_document_tx(&self, tenant: Tenant, id: Uuid) -> Result<()> {
        let mut tx = self.pool.begin().await?;
        stores::lock_tenant_writes(&mut tx, tenant).await?;
        let store_id = documents::document_store_id(&mut tx, tenant, id).await?;
        stores::get_store_for_update(&mut tx, tenant, store_id).await?;
        // a published pack's documents are frozen
        crate::db::platform::assert_writable(&mut *tx, store_id).await?;
        documents::delete_document(&mut tx, tenant, id).await?;
        stores::recompute_upwards(&mut tx, tenant, store_id, self.cfg.profile_alpha).await?;
        tx.commit().await?;
        Ok(())
    }

    /// Prunes one scope in one transaction: the store the caller `named` and everything below it, or
    /// the leaves that take the deliveries to `root` (`stores::own_leaves`). A document that moves
    /// between two leaves of it is seen exactly once. The empty-sync guard is applied under the
    /// lock, so it sees exactly the documents the prune would delete.
    async fn prune_tx(&self, tenant: Tenant, root: Uuid, prune: Prune<'_>) -> Result<PruneOutcome> {
        let mut tx = self.pool.begin().await?;
        stores::lock_tenant_writes(&mut tx, tenant).await?;
        let nothing = PruneOutcome::Deleted(Vec::new());
        let all = match prune_leaves(&mut tx, tenant, root, prune).await {
            Ok(Some(leaves)) => leaves,
            // or deleted while we waited, and its documents with it
            Ok(None) | Err(StrataError::NotFound(_)) => return Ok(nothing),
            Err(e) => return Err(e),
        };
        let leaves = documents::source_prune_leaves(
            &mut tx,
            tenant,
            prune.source_id,
            Some(&all),
            prune.except_run,
            prune.item_key,
        )
        .await?;
        if leaves.is_empty() {
            return Ok(nothing);
        }
        for leaf in &leaves {
            crate::db::platform::assert_writable(&mut *tx, *leaf).await?;
        }
        stores::lock_stores(&mut tx, tenant, &leaves).await?;
        if prune.guard_empty && prune.except_run.is_some() {
            let (_, carrying) = documents::source_counts(
                &mut tx,
                tenant,
                prune.source_id,
                Some(&all),
                prune.except_run,
            )
            .await?;
            if carrying == 0 {
                return Ok(PruneOutcome::Refused);
            }
        }
        let mut deleted = Vec::with_capacity(leaves.len());
        for leaf in &leaves {
            let n = documents::delete_source_documents(
                &mut tx,
                tenant,
                *leaf,
                prune.source_id,
                prune.except_run,
                prune.item_key,
            )
            .await?;
            deleted.push((*leaf, n));
        }
        stores::recompute_all(&mut tx, tenant, &leaves, self.cfg.profile_alpha).await?;
        tx.commit().await?;
        Ok(PruneOutcome::Deleted(deleted))
    }

    /// Deletes a source's documents except those of run `except_run` (or all of them with `all`;
    /// exactly one is required), then invalidates the routing cache once. Without `store_id`, each
    /// store a delivery can name is pruned in its own transaction: a leaf a caller made, or the
    /// whole tree strata made below one. With it, exactly that store and everything below it is one
    /// scope; unlike a delivery, it is not led to another store. Only `item_key` is: it reaches as far
    /// as a delivery of that item to the same id, and in a replaced tree also to the copy there.
    /// The empty-sync guard is per scope and decided under the lock: a scope where the source has
    /// documents but none of run `except_run` is left untouched and listed in `refused_stores`
    /// (the sync that should have delivered them likely failed there). A tree that a rebuild
    /// replaced gets no deliveries, so a run says nothing about it: only `all` and `item_key`
    /// reach it, and naming a store of it is a 409 that names the new tree. Any refused scope makes
    /// the whole call a 409 `empty_sync_run` that still carries the report, since others may have been
    /// pruned. `allow_empty` turns the guard off. A source without documents
    /// → all zero.
    /// Only `tenant`'s documents of the source are counted and deleted; `store_id` of another
    /// tenant is 404. Another tenant's documents under the same `source_id` are never touched.
    pub async fn prune_source(&self, tenant: Tenant, req: PruneRequest) -> Result<PruneReport> {
        let source_id = source_field("source_id", Some(req.source_id))?
            .ok_or_else(|| StrataError::InvalidInput("source_id is required".to_string()))?;
        let except_run = source_field("except_run", req.except_run)?;
        let item_key = key_field(req.item_key)?;
        match (&except_run, req.all) {
            (Some(_), _) | (_, true) if item_key.is_some() => {
                return Err(StrataError::InvalidInput(
                    "item_key deletes one item; it excludes except_run and all=true".to_string(),
                ));
            }
            (None, false) if item_key.is_none() => {
                return Err(StrataError::InvalidInput(
                    "give except_run=<run> to keep that run, item_key=<key> to delete one item, \
                     or all=true to delete every document of the source"
                        .to_string(),
                ));
            }
            (Some(_), true) => {
                return Err(StrataError::InvalidInput(
                    "except_run and all=true are mutually exclusive".to_string(),
                ));
            }
            _ => {}
        }
        let mut conn = self.pool.acquire().await?;
        let roots: Vec<Uuid> = match req.store_id {
            Some(id) => vec![stores::get_store(&mut conn, tenant, id).await?.id],
            None => {
                // a candidate list only: each scope is read again under the lock
                let leaves = documents::source_prune_leaves(
                    &mut conn,
                    tenant,
                    &source_id,
                    None,
                    except_run.as_deref(),
                    item_key.as_deref(),
                )
                .await?;
                stores::addresses_of(&mut conn, &leaves)
                    .await?
                    .into_iter()
                    .filter(|(_, superseded)| except_run.is_none() || !superseded)
                    .map(|(root, _)| root)
                    .collect()
            }
        };
        drop(conn);

        let prune = Prune {
            source_id: &source_id,
            except_run: except_run.as_deref(),
            item_key: item_key.as_deref(),
            guard_empty: !req.allow_empty,
            named: req.store_id.is_some(),
        };
        let mut deleted = 0_u64;
        let mut stores = Vec::new();
        let mut refused_stores = Vec::new();
        let mut failure = None;
        for &root in &roots {
            match crate::db::retry_once(|| self.prune_tx(tenant, root, prune)).await {
                Ok(PruneOutcome::Deleted(leaves)) => {
                    deleted += leaves.iter().map(|(_, n)| n).sum::<u64>();
                    stores.extend(leaves.into_iter().map(|(leaf, _)| leaf));
                }
                Ok(PruneOutcome::Refused) => refused_stores.push(root),
                Err(e) => {
                    failure = Some(e);
                    break;
                }
            }
        }
        // once, and also after a partial failure: earlier leaves did commit
        if !stores.is_empty() {
            self.cache.invalidate(tenant).await;
        }
        if let Some(e) = failure {
            return Err(e);
        }
        let mut conn = self.pool.acquire().await?;
        let scope = match req.store_id {
            Some(root) => prune_leaves(&mut conn, tenant, root, prune).await?,
            None => None,
        };
        let (kept, _) =
            documents::source_counts(&mut conn, tenant, &source_id, scope.as_deref(), None).await?;
        let report = PruneReport {
            deleted,
            kept,
            stores,
            refused_stores,
        };
        match except_run {
            Some(run) if !report.refused_stores.is_empty() => Err(StrataError::EmptySyncRun {
                source_id,
                run,
                report: Box::new(report),
            }),
            _ => Ok(report),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tag(id: Option<&str>, run: Option<&str>, metadata: Option<Value>) -> SourceTag {
        SourceTag {
            source_id: id.map(str::to_string),
            source_run: run.map(str::to_string),
            metadata,
            ..SourceTag::default()
        }
    }

    #[test]
    fn an_origin_is_trimmed_bounded_and_its_date_is_utc() {
        let given = Origin {
            kind: Some(" message ".into()),
            origin_at: Some("2026-03-05T10:00:00+02:00".into()),
            author: Some("ines".into()),
            container_key: Some("team-harbour".into()),
            thread_key: Some("t-1".into()),
            parent_item_key: Some("m-0".into()),
            sequence: Some(-3),
        };
        let o = validate_origin(given.clone(), Some("s")).unwrap();
        assert_eq!(o.kind.as_deref(), Some("message"));
        assert_eq!(o.origin_at.as_deref(), Some("2026-03-05T08:00:00.000000Z"));
        assert_eq!(validate_origin(o.clone(), Some("s")).unwrap(), o, "stable");
        assert_eq!(
            origin_time("2026-03-05").map(origin_time_text).as_deref(),
            Some("2026-03-05T00:00:00.000000Z")
        );
        let refused = |o: Origin, source: Option<&str>| {
            assert_eq!(
                validate_origin(o.clone(), source).unwrap_err().code(),
                "invalid_input",
                "{o:?}"
            );
        };
        refused(given, None); // a parent item key names an item of a source
        for at in ["", "yesterday", "2026-13-01", "2026-03-05 10:00"] {
            refused(
                Origin {
                    origin_at: Some(at.into()),
                    ..Origin::default()
                },
                None,
            );
        }
        for (label, key) in [
            (" ", "k".to_string()),
            ("x", "k".repeat(MAX_ORIGIN_KEY_CHARS + 1)),
        ] {
            refused(
                Origin {
                    kind: Some(label.into()),
                    thread_key: Some(key),
                    ..Origin::default()
                },
                None,
            );
        }
    }

    #[test]
    fn source_tag_trims_and_defaults_metadata_to_empty_object() {
        let f = tag(Some("  web-1 "), Some("r1\n"), None)
            .validate()
            .unwrap();
        assert_eq!(f.source_id.as_deref(), Some("web-1"));
        assert_eq!(f.source_run.as_deref(), Some("r1"));
        assert_eq!(f.metadata, None, "absent metadata stays absent");
        assert_eq!(
            SourceTag::default().validate().unwrap(),
            SourceFields::default()
        );
        // metadata without a source is allowed
        let f = tag(None, None, Some(serde_json::json!({"a": 1})))
            .validate()
            .unwrap();
        assert_eq!(f.metadata.unwrap()["a"], 1);
    }

    #[test]
    fn source_tag_rejects_bad_ids() {
        let code = |t: SourceTag| t.validate().unwrap_err().code();
        assert_eq!(code(tag(Some("  "), None, None)), "invalid_input");
        assert_eq!(code(tag(Some("a"), Some(""), None)), "invalid_input");
        assert_eq!(code(tag(None, Some("r"), None)), "invalid_input");
        let at_cap = "é".repeat(MAX_SOURCE_FIELD_CHARS);
        assert!(tag(Some(&at_cap), Some(&at_cap), None).validate().is_ok());
        let over = "é".repeat(MAX_SOURCE_FIELD_CHARS + 1);
        assert_eq!(code(tag(Some(&over), None, None)), "invalid_input");
        assert_eq!(code(tag(Some("a"), Some(&over), None)), "invalid_input");
    }

    #[test]
    fn source_tag_requires_an_object_of_at_most_64_kib() {
        for bad in [
            serde_json::json!([1, 2]),
            serde_json::json!("x"),
            serde_json::json!(3),
            serde_json::json!(null),
            serde_json::json!(true),
        ] {
            let err = tag(None, None, Some(bad.clone())).validate().unwrap_err();
            assert_eq!(err.code(), "invalid_input", "{bad}");
        }
        // {"k":"<v>"} is 8 bytes of framing
        let fits = serde_json::json!({"k": "x".repeat(MAX_METADATA_BYTES - 8)});
        assert_eq!(serde_json::to_vec(&fits).unwrap().len(), MAX_METADATA_BYTES);
        assert!(tag(None, None, Some(fits)).validate().is_ok());
        let over = serde_json::json!({"k": "x".repeat(MAX_METADATA_BYTES - 7)});
        let err = tag(None, None, Some(over)).validate().unwrap_err();
        assert_eq!((err.code(), err.status()), ("payload_too_large", 413));
    }

    fn prov(license: &str) -> Provenance {
        Provenance {
            source_url: " https://example.org/a ".to_string(),
            license: license.to_string(),
            retrieved_at: "2026-10-01T12:00:00Z".to_string(),
        }
    }

    #[test]
    fn topic_keys_are_validated_sorted_and_deduplicated() {
        let keys = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(
            topic_keys("topic_keys", keys(&["hr/leave", "a.b-c_9", "hr/leave"])).unwrap(),
            keys(&["a.b-c_9", "hr/leave"])
        );
        assert!(topic_keys("supersedes", Vec::new()).unwrap().is_empty());
        for bad in ["", "Upper", "sp ace", "ü", "a:b"] {
            let err = topic_keys("topic_keys", keys(&[bad])).unwrap_err();
            assert_eq!(err.code(), "invalid_input", "{bad:?}");
        }
        let at_cap = "k".repeat(MAX_TOPIC_KEY_CHARS);
        assert!(topic_keys("topic_keys", vec![at_cap.clone()]).is_ok());
        assert!(topic_keys("topic_keys", vec![format!("{at_cap}k")]).is_err());
        let many: Vec<String> = (0..=MAX_TOPIC_KEYS).map(|i| format!("k{i}")).collect();
        assert!(topic_keys("topic_keys", many[..MAX_TOPIC_KEYS].to_vec()).is_ok());
        assert!(topic_keys("topic_keys", many).is_err());
    }

    #[test]
    fn knowledge_tag_folds_provenance_into_metadata() {
        let mut origin = tag(
            None,
            None,
            Some(serde_json::json!({"a": 1, "provenance": "x"})),
        )
        .validate()
        .unwrap();
        let k = KnowledgeTag {
            topic_keys: Some(vec!["b".into(), "a".into()]),
            supersedes: None,
            provenance: Some(prov("CC-BY-4.0")),
        };
        let p = k.apply(&mut origin).unwrap().unwrap();
        assert_eq!(p.source_url, "https://example.org/a", "trimmed");
        let md = origin.metadata.unwrap();
        assert_eq!(md["a"], 1);
        assert_eq!(md[PROVENANCE_KEY]["license"], "CC-BY-4.0");
        assert_eq!(md[PROVENANCE_KEY]["retrieved_at"], "2026-10-01T12:00:00Z");
        assert_eq!(origin.topic_keys, Some(vec!["a".into(), "b".into()]));
        assert_eq!(origin.supersedes, None, "absent stays absent");

        // no metadata given: provenance alone
        let mut origin = SourceFields::default();
        KnowledgeTag {
            provenance: Some(prov("CC0-1.0")),
            ..KnowledgeTag::default()
        }
        .apply(&mut origin)
        .unwrap();
        assert_eq!(origin.metadata.unwrap().len(), 1);

        // nothing given: nothing changes
        let mut origin = SourceFields::default();
        assert!(
            KnowledgeTag::default()
                .apply(&mut origin)
                .unwrap()
                .is_none()
        );
        assert_eq!(origin, SourceFields::default());
    }

    #[test]
    fn provenance_fields_are_required_and_retrieved_at_is_rfc3339() {
        let apply = |p: Provenance| {
            KnowledgeTag {
                provenance: Some(p),
                ..KnowledgeTag::default()
            }
            .apply(&mut SourceFields::default())
        };
        assert!(apply(prov("CC0-1.0")).is_ok());
        for bad in [
            Provenance {
                source_url: "  ".into(),
                ..prov("CC0-1.0")
            },
            prov(""),
            Provenance {
                retrieved_at: "yesterday".into(),
                ..prov("CC0-1.0")
            },
            Provenance {
                source_url: "u".repeat(MAX_PROVENANCE_FIELD_CHARS + 1),
                ..prov("CC0-1.0")
            },
        ] {
            assert_eq!(
                apply(bad.clone()).unwrap_err().code(),
                "invalid_input",
                "{bad:?}"
            );
        }
    }

    #[test]
    fn platform_license_is_enforced_only_on_platform_stores() {
        let owner = Tenant::new(Uuid::from_u128(1)).unwrap();
        let allowed = vec!["CC0-1.0".to_string(), "CC-BY-4.0".to_string()];
        let check = |owner: Option<Tenant>, store_tenant: u128, p: Option<&Provenance>| {
            check_platform_license(
                owner,
                &allowed,
                Uuid::nil(),
                Uuid::from_u128(store_tenant),
                p,
            )
        };
        // tenant store: anything goes
        assert!(check(Some(owner), 2, None).is_ok());
        assert!(check(Some(owner), 2, Some(&prov("CC-BY-NC-4.0"))).is_ok());
        // platform knowledge disabled: no store is a platform store
        assert!(check(None, 1, None).is_ok());
        // platform store
        let err = check(Some(owner), 1, None).unwrap_err();
        assert_eq!(err.code(), "invalid_input");
        assert!(err.to_string().contains("provenance"), "{err}");
        let err = check(Some(owner), 1, Some(&prov("CC-BY-NC-4.0"))).unwrap_err();
        assert!(err.to_string().contains("CC-BY-NC-4.0"), "{err}");
        assert!(
            check(Some(owner), 1, Some(&prov("cc-by-4.0"))).is_ok(),
            "case-insensitive"
        );
        assert!(check(Some(owner), 1, Some(&prov("CC0-1.0"))).is_ok());
    }

    #[test]
    fn cap_allows_exactly_full() {
        assert!(check_cap(Uuid::nil(), 40, 10, 50).is_ok());
    }

    #[test]
    fn cap_rejects_one_over() {
        let err = check_cap(Uuid::nil(), 40, 11, 50).unwrap_err();
        assert!(
            matches!(
                err,
                StrataError::LeafFull {
                    current: 40,
                    adding: 11,
                    max: 50,
                    ..
                }
            ),
            "{err:?}"
        );
    }

    #[test]
    fn title_embed_text_joins_title_and_source_and_falls_back_to_source() {
        assert_eq!(
            title_embed_text(Some("Whales"), "notes/sea.md").as_deref(),
            Some("Whales notes/sea.md")
        );
        assert_eq!(
            title_embed_text(None, "notes/sea.md").as_deref(),
            Some("notes/sea.md")
        );
        assert_eq!(
            title_embed_text(Some("   "), "notes/sea.md").as_deref(),
            Some("notes/sea.md")
        );
        assert_eq!(title_embed_text(None, "   "), None);
        assert_eq!(title_embed_text(Some(""), ""), None);
        let long = format!("{} tail", "x".repeat(TITLE_EMBED_MAX_CHARS + 20));
        let got = title_embed_text(Some(&long), "s").unwrap();
        assert_eq!(got.chars().count(), TITLE_EMBED_MAX_CHARS);
        assert!(got.starts_with(&"x".repeat(10)));
    }
}
