//! Document and chunk rows.

use std::collections::{HashMap, HashSet, VecDeque};

use pgvector::Vector;
use serde_json::{Map, Value};
use sqlx::postgres::PgRow;
use sqlx::types::Json;
use sqlx::types::chrono::{DateTime, Utc};
use sqlx::{PgConnection, Postgres, QueryBuilder, Row};
use uuid::Uuid;

use crate::db::stores::map_write_err;
use crate::error::{Result, StrataError};
use crate::tenant::Tenant;
use crate::text::Chunk;

/// Rows per multi-row INSERT: 7 binds each → 7,000 binds, well under Postgres' 65,535.
const CHUNK_INSERT_BATCH: usize = 1000;

/// A document's caller-side provenance (migration 0004): the source it came from, the sync run
/// that last delivered it, and the source's mapped fields. Validated by the caller
/// (`crate::ingest::SourceTag::validate`); the schema only enforces `metadata` being an object and
/// `source_run` needing a `source_id`.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
pub struct SourceFields {
    pub source_id: Option<String>,
    pub source_run: Option<String>,
    /// The document's identity within `source_id` (migration 0039); a re-delivery replaces it.
    pub item_key: Option<String>,
    /// `None`: not given (a new document stores `{}`, a refreshed one keeps its own).
    pub metadata: Option<Map<String, Value>>,
    /// Topic keys this document covers (platform documents; migration 0022). `None` like
    /// `metadata`: a new document stores `{}`, a refreshed one keeps its own.
    pub topic_keys: Option<Vec<String>>,
    /// Topic keys this document overrides (tenant documents): platform documents carrying one of
    /// them are shadowed in the caller's queries (spec platform-knowledge §6). `None` like
    /// `topic_keys`.
    pub supersedes: Option<Vec<String>>,
}

/// Where a document sits in its own system (migration 0050): the keys that find the other documents
/// of its thread, its parent item and its container (`crate::db::siblings`). Every field is
/// optional; validated by the caller (`crate::ingest::validate_origin`).
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Origin {
    /// What it is there: `message`, `issue`, `page`, ...
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// When it was written there: RFC 3339, or a date (midnight UTC). Stored and returned in UTC.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub origin_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
    /// The channel, project, repository or folder it is in.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub container_key: Option<String>,
    /// The conversation it belongs to.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thread_key: Option<String>,
    /// The `item_key` of the item it hangs under, in the same source.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_item_key: Option<String>,
    /// Its place in the thread or container; it orders before the date.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sequence: Option<i64>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct DocumentRow {
    pub id: Uuid,
    pub store_id: Uuid,
    pub source: String,
    pub title: Option<String>,
    pub token_count: i32,
    pub chunk_count: i64,
    pub source_id: Option<String>,
    pub source_run: Option<String>,
    pub item_key: Option<String>,
    pub metadata: Map<String, Value>,
    pub topic_keys: Vec<String>,
    pub supersedes: Vec<String>,
    pub origin: Option<Origin>,
}

/// The `Origin` of the document with this id as JSON; NULL without one.
macro_rules! origin_json {
    ($id:literal) => {
        concat!(
            "(SELECT jsonb_strip_nulls(jsonb_build_object('kind', o.kind, \
              'origin_at', to_char(o.origin_at AT TIME ZONE 'UTC', \
                                   'YYYY-MM-DD\"T\"HH24:MI:SS.US\"Z\"'), \
              'author', o.author, 'container_key', o.container_key, 'thread_key', o.thread_key, \
              'parent_item_key', o.parent_item_key, 'sequence', o.sequence)) \
              FROM document_origins o WHERE o.document_id = ",
            $id,
            ") AS origin"
        )
    };
}

/// The `origin` column of a row; a caller's empty origin reads like none.
fn origin_column(r: &PgRow) -> Result<Option<Origin>> {
    let origin: Option<Json<Origin>> = r.try_get("origin")?;
    Ok(origin.map(|Json(o)| o).filter(|o| *o != Origin::default()))
}

/// A digest of what the vectors of a document, its chunks' included, are made from: its text, title
/// and source label. `$d` is the alias of `documents`.
macro_rules! made_from {
    ($d:literal) => {
        concat!(
            "md5(jsonb_build_array(encode(",
            $d,
            ".content_hash, 'hex'), ",
            $d,
            ".source, ",
            $d,
            ".title)::text)"
        )
    };
}
pub(crate) use made_from;

/// The first chunks of a document as one text, enough for a profile text
/// (`crate::ingest::profile_embed_text`). `$d` is the alias of `documents`.
macro_rules! leading_text {
    ($d:literal) => {
        concat!(
            "COALESCE((SELECT string_agg(c.text, ' ' ORDER BY c.ord) \
              FROM (SELECT text, ord FROM chunks WHERE document_id = ",
            $d,
            ".id ORDER BY ord LIMIT 4) c), '')"
        )
    };
}
pub(crate) use leading_text;

/// The `DocumentRow` columns of `documents d`, plus its chunk count. A macro so `concat!` keeps
/// the SQL a `&'static str` literal (sqlx refuses runtime-built SQL).
macro_rules! document_row_cols {
    () => {
        concat!(
            "d.id, d.store_id, d.source, d.title, d.token_count, d.source_id, d.source_run, \
             d.item_key, d.metadata, d.topic_keys, d.supersedes, \
             (SELECT count(*) FROM chunks c WHERE c.document_id = d.id) AS chunk_count, ",
            origin_json!("d.id")
        )
    };
}

fn document_row(r: &PgRow) -> Result<DocumentRow> {
    let Json(metadata): Json<Map<String, Value>> = r.try_get("metadata")?;
    Ok(DocumentRow {
        id: r.try_get("id")?,
        store_id: r.try_get("store_id")?,
        source: r.try_get("source")?,
        title: r.try_get("title")?,
        token_count: r.try_get("token_count")?,
        chunk_count: r.try_get("chunk_count")?,
        source_id: r.try_get("source_id")?,
        source_run: r.try_get("source_run")?,
        item_key: r.try_get("item_key")?,
        metadata,
        topic_keys: r.try_get("topic_keys")?,
        supersedes: r.try_get("supersedes")?,
        origin: origin_column(r)?,
    })
}

/// The document holding this text in the leaf. Several items may carry the same text; the document
/// without an item key, whose identity the text is, comes first.
pub(crate) async fn find_document_by_hash(
    conn: &mut PgConnection,
    store_id: Uuid,
    hash: &[u8],
) -> Result<Option<DocumentRow>> {
    let row = sqlx::query(concat!(
        "SELECT ",
        document_row_cols!(),
        " FROM documents d WHERE d.store_id = $1 AND d.content_hash = $2 \
          ORDER BY (d.item_key IS NOT NULL), d.id LIMIT 1"
    ))
    .bind(store_id)
    .bind(hash)
    .fetch_optional(&mut *conn)
    .await?;
    row.as_ref().map(document_row).transpose()
}

/// The document delivered in this leaf as `item_key` of `source_id`, whatever its text.
pub(crate) async fn find_item(
    conn: &mut PgConnection,
    store_id: Uuid,
    source_id: &str,
    item_key: &str,
) -> Result<Option<DocumentRow>> {
    let row = sqlx::query(concat!(
        "SELECT ",
        document_row_cols!(),
        " FROM documents d WHERE d.store_id = $1 AND d.source_id = $2 AND d.item_key = $3"
    ))
    .bind(store_id)
    .bind(source_id)
    .bind(item_key)
    .fetch_optional(&mut *conn)
    .await?;
    row.as_ref().map(document_row).transpose()
}

/// The document an ingest of this text would repeat. Without an item key: any document with the
/// text. With one: the item itself when its text is unchanged, or the same source's document with
/// this text and no key yet, which the delivery then names.
pub(crate) async fn find_same(
    conn: &mut PgConnection,
    store_id: Uuid,
    hash: &[u8],
    origin: &SourceFields,
) -> Result<Option<DocumentRow>> {
    let (Some(source_id), Some(item_key)) = (&origin.source_id, &origin.item_key) else {
        return find_document_by_hash(conn, store_id, hash).await;
    };
    let row = sqlx::query(concat!(
        "SELECT ",
        document_row_cols!(),
        " FROM documents d WHERE d.store_id = $1 AND d.content_hash = $2 AND d.source_id = $3 \
            AND (d.item_key = $4 OR (d.item_key IS NULL AND NOT EXISTS ( \
              SELECT 1 FROM documents i \
              WHERE i.store_id = $1 AND i.source_id = $3 AND i.item_key = $4)))"
    ))
    .bind(store_id)
    .bind(hash)
    .bind(source_id)
    .bind(item_key)
    .fetch_optional(&mut *conn)
    .await?;
    row.as_ref().map(document_row).transpose()
}

/// The leaves among `leaves` that already hold what is delivered: every leaf with the item, else
/// the one with a document of the same text (`find_same`'s rule). An item may lie in several leaves
/// a caller filled one by one; a delivery to their common router then renews every copy.
pub(crate) async fn homes(
    conn: &mut PgConnection,
    leaves: &[Uuid],
    hash: &[u8],
    origin: &SourceFields,
) -> Result<Vec<Uuid>> {
    let (Some(source_id), Some(item_key)) = (&origin.source_id, &origin.item_key) else {
        return Ok(sqlx::query_scalar(
            "SELECT store_id FROM documents WHERE store_id = ANY($1) AND content_hash = $2 \
             ORDER BY (item_key IS NOT NULL), id LIMIT 1",
        )
        .bind(leaves)
        .bind(hash)
        .fetch_all(&mut *conn)
        .await?);
    };
    let holders: Vec<Uuid> = sqlx::query_scalar(
        "SELECT store_id FROM documents \
         WHERE store_id = ANY($1) AND source_id = $2 AND item_key = $3 ORDER BY store_id",
    )
    .bind(leaves)
    .bind(source_id)
    .bind(item_key)
    .fetch_all(&mut *conn)
    .await?;
    if !holders.is_empty() {
        return Ok(holders);
    }
    Ok(sqlx::query_scalar(
        "SELECT store_id FROM documents WHERE store_id = ANY($1) AND content_hash = $2 \
           AND source_id = $3 AND item_key IS NULL ORDER BY id LIMIT 1",
    )
    .bind(leaves)
    .bind(hash)
    .bind(source_id)
    .fetch_all(&mut *conn)
    .await?)
}

/// A re-delivered document of the same source: takes the new `source` label, and the run,
/// metadata (replaced whole), topic keys and supersedes (each replaced whole) and title when
/// given; an absent one keeps the stored value (a re-delivery never erases a run). Content and
/// chunk vectors are untouched. `vectors` replaces the title and profile vectors; the caller gives
/// it whenever the title or the label changes, because both vectors are made from them. `None`:
/// the document is gone (deleted concurrently) or not `tenant`'s. Callers hold the leaf lock.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn update_document_source(
    conn: &mut PgConnection,
    tenant: Tenant,
    id: Uuid,
    source: &str,
    title: Option<&str>,
    origin: &SourceFields,
    vectors: Option<&DocumentVectors>,
) -> Result<Option<DocumentRow>> {
    let profile = vectors.and_then(|v| v.profile.as_ref());
    let row = sqlx::query(concat!(
        "UPDATE documents d SET source = $5, source_run = COALESCE($2, d.source_run), \
         metadata = COALESCE($3, d.metadata), title = COALESCE($4, d.title), \
         title_embedding = CASE WHEN $11 THEN $9::vector ELSE d.title_embedding END, \
         profile_text = CASE WHEN $11 THEN $12 ELSE d.profile_text END, \
         profile_embedding = CASE WHEN $11 THEN $13::vector::halfvec \
                                  ELSE d.profile_embedding END, \
         topic_keys = COALESCE($7::text[], d.topic_keys), \
         supersedes = COALESCE($8::text[], d.supersedes), \
         item_key = COALESCE($10, d.item_key) \
         FROM stores s WHERE d.id = $1 AND s.id = d.store_id AND s.tenant = $6 RETURNING ",
        document_row_cols!()
    ))
    .bind(id)
    .bind(origin.source_run.as_deref())
    .bind(origin.metadata.as_ref().map(Json))
    .bind(title)
    .bind(source)
    .bind(tenant.id())
    .bind(origin.topic_keys.as_deref())
    .bind(origin.supersedes.as_deref())
    .bind(vectors.and_then(|v| v.title.clone()).map(Vector::from))
    .bind(origin.item_key.as_deref())
    .bind(vectors.is_some())
    .bind(profile.map(|(text, _)| text.as_str()))
    .bind(profile.map(|(_, v)| Vector::from(v.clone())))
    .fetch_optional(&mut *conn)
    .await?;
    row.as_ref().map(document_row).transpose()
}

/// The document-level vectors stored on its row: they let a query find the document, and its leaf,
/// without a chunk that matches.
#[derive(Debug, Clone, Default)]
pub(crate) struct DocumentVectors {
    pub title: Option<Vec<f32>>,
    /// The profile text and its vector.
    pub profile: Option<(String, Vec<f32>)>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn insert_document(
    conn: &mut PgConnection,
    store_id: Uuid,
    source: &str,
    title: Option<&str>,
    hash: &[u8],
    token_count: i32,
    vectors: &DocumentVectors,
    origin: &SourceFields,
) -> Result<Uuid> {
    let id = Uuid::now_v7();
    sqlx::query(
        "INSERT INTO documents \
           (id, store_id, source, title, content_hash, token_count, title_embedding, source_id, \
            source_run, metadata, topic_keys, supersedes, item_key, profile_text, \
            profile_embedding) \
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, \
                 $15::vector::halfvec)",
    )
    .bind(id)
    .bind(store_id)
    .bind(source)
    .bind(title)
    .bind(hash)
    .bind(token_count)
    .bind(vectors.title.clone().map(Vector::from))
    .bind(origin.source_id.as_deref())
    .bind(origin.source_run.as_deref())
    .bind(Json(origin.metadata.clone().unwrap_or_default()))
    .bind(origin.topic_keys.as_deref().unwrap_or_default())
    .bind(origin.supersedes.as_deref().unwrap_or_default())
    .bind(origin.item_key.as_deref())
    .bind(vectors.profile.as_ref().map(|(text, _)| text.as_str()))
    .bind(
        vectors
            .profile
            .as_ref()
            .map(|(_, v)| Vector::from(v.clone())),
    )
    .execute(&mut *conn)
    .await
    .map_err(|e| {
        map_write_err(
            e,
            &format!("document with identical content in store {store_id}"),
        )
    })?;
    Ok(id)
}

/// Gives document `id` the origin its caller sent, replacing any it had. An empty one is stored
/// too: the caller says there is nothing to know, so the backfill leaves the document alone. It
/// copies the document's `source_id`, so it runs after a write that changes that.
pub(crate) async fn write_origin(conn: &mut PgConnection, id: Uuid, origin: &Origin) -> Result<()> {
    sqlx::query(
        "INSERT INTO document_origins (document_id, store_id, tenant, source_id, kind, origin_at, \
           author, container_key, thread_key, parent_item_key, sequence, inferred) \
         SELECT d.id, d.store_id, s.tenant, d.source_id, $2, $3::text::timestamptz, $4, $5, $6, \
                $7, $8, false \
         FROM documents d JOIN stores s ON s.id = d.store_id WHERE d.id = $1 \
         ON CONFLICT (document_id) DO UPDATE SET source_id = excluded.source_id, \
           kind = excluded.kind, origin_at = excluded.origin_at, author = excluded.author, \
           container_key = excluded.container_key, thread_key = excluded.thread_key, \
           parent_item_key = excluded.parent_item_key, sequence = excluded.sequence, \
           inferred = false",
    )
    .bind(id)
    .bind(origin.kind.as_deref())
    .bind(origin.origin_at.as_deref())
    .bind(origin.author.as_deref())
    .bind(origin.container_key.as_deref())
    .bind(origin.thread_key.as_deref())
    .bind(origin.parent_item_key.as_deref())
    .bind(origin.sequence)
    .execute(&mut *conn)
    .await?;
    Ok(())
}

/// Removes document `id`'s origin; with `inferred_only`, only one the backfill read from a title or
/// text that has changed since.
pub(crate) async fn drop_origin(
    conn: &mut PgConnection,
    id: Uuid,
    inferred_only: bool,
) -> Result<()> {
    sqlx::query("DELETE FROM document_origins WHERE document_id = $1 AND (inferred OR NOT $2)")
        .bind(id)
        .bind(inferred_only)
        .execute(&mut *conn)
        .await?;
    Ok(())
}

pub(crate) async fn origin_of(conn: &mut PgConnection, id: Uuid) -> Result<Option<Origin>> {
    let row = sqlx::query(concat!("SELECT ", origin_json!("$1")))
        .bind(id)
        .fetch_one(&mut *conn)
        .await?;
    origin_column(&row)
}

/// Gives document `to`, a copy of `from` in another store, the origin of `from`.
pub async fn copy_origin(conn: &mut PgConnection, from: Uuid, to: Uuid) -> Result<()> {
    sqlx::query(
        "INSERT INTO document_origins (document_id, store_id, tenant, source_id, kind, origin_at, \
           author, container_key, thread_key, parent_item_key, sequence, inferred) \
         SELECT d.id, d.store_id, s.tenant, d.source_id, o.kind, o.origin_at, o.author, \
                o.container_key, o.thread_key, o.parent_item_key, o.sequence, o.inferred \
         FROM document_origins o JOIN documents d ON d.id = $2 JOIN stores s ON s.id = d.store_id \
         WHERE o.document_id = $1",
    )
    .bind(from)
    .bind(to)
    .execute(&mut *conn)
    .await?;
    Ok(())
}

pub(crate) async fn insert_chunks(
    conn: &mut PgConnection,
    document_id: Uuid,
    store_id: Uuid,
    chunks: &[Chunk],
    embeddings: &[Vec<f32>],
) -> Result<()> {
    if chunks.len() != embeddings.len() {
        return Err(StrataError::Model(format!(
            "{} embeddings for {} chunks",
            embeddings.len(),
            chunks.len()
        )));
    }
    for (cs, es) in chunks
        .chunks(CHUNK_INSERT_BATCH)
        .zip(embeddings.chunks(CHUNK_INSERT_BATCH))
    {
        let mut qb = QueryBuilder::<Postgres>::new(
            "INSERT INTO chunks (id, document_id, store_id, ord, text, token_count, page_start, page_end, \
             embedding) ",
        );
        qb.push_values(cs.iter().zip(es.iter()), |mut b, (c, e)| {
            b.push_bind(Uuid::now_v7())
                .push_bind(document_id)
                .push_bind(store_id)
                .push_bind(c.ord)
                .push_bind(c.text.clone())
                .push_bind(c.token_count)
                .push_bind(c.page_start)
                .push_bind(c.page_end)
                .push_bind(Vector::from(e.clone()));
        });
        qb.build().execute(&mut *conn).await?;
    }
    Ok(())
}

/// A stored chunk row, without its vector.
#[derive(Debug, sqlx::FromRow)]
struct StoredChunk {
    id: Uuid,
    ord: i32,
    text: String,
    token_count: i32,
    page_start: Option<i32>,
    page_end: Option<i32>,
}

/// A stored row that stays, for the chunk it now is.
#[derive(Debug, Clone, PartialEq)]
struct KeptChunk {
    id: Uuid,
    from: i32,
    to: i32,
    token_count: i32,
    page_start: Option<i32>,
    page_end: Option<i32>,
}

/// What giving a document new chunks changes on its stored rows. A chunk is embedded from its text
/// alone, so a row whose text comes back keeps its id and its vector, and only its place moves.
#[derive(Debug, Default)]
pub(crate) struct ChunkChanges {
    gone: Vec<Uuid>,
    /// Only the rows that need a write; a row that also keeps its place is not touched.
    moved: Vec<KeptChunk>,
    /// The chunks that need a row, and so a vector.
    pub added: Vec<Chunk>,
}

/// Compares document `id`'s rows with `chunks`. Callers hold the leaf lock until the changes are
/// written (`replace_chunks`), so no other writer of the document comes in between.
pub(crate) async fn chunk_changes(
    conn: &mut PgConnection,
    id: Uuid,
    chunks: &[Chunk],
) -> Result<ChunkChanges> {
    let stored: Vec<StoredChunk> = sqlx::query_as(
        "SELECT id, ord, text, token_count, page_start, page_end FROM chunks \
         WHERE document_id = $1 ORDER BY ord",
    )
    .bind(id)
    .fetch_all(&mut *conn)
    .await?;
    Ok(compare_chunks(&stored, chunks))
}

fn compare_chunks(stored: &[StoredChunk], chunks: &[Chunk]) -> ChunkChanges {
    let mut changes = ChunkChanges::default();
    // A row that has its text at its place already is taken first: of several equal pieces, the
    // ones that need no write stay where they are.
    let in_place: HashMap<i32, &StoredChunk> = stored.iter().map(|s| (s.ord, s)).collect();
    let stays = |c: &Chunk| in_place.get(&c.ord).filter(|s| s.text == c.text).copied();
    let settled: HashSet<Uuid> = chunks.iter().filter_map(stays).map(|s| s.id).collect();
    let mut free: HashMap<&str, VecDeque<&StoredChunk>> = HashMap::new();
    for s in stored.iter().filter(|s| !settled.contains(&s.id)) {
        free.entry(&s.text).or_default().push_back(s);
    }
    for c in chunks {
        let row = stays(c).or_else(|| free.get_mut(c.text.as_str()).and_then(VecDeque::pop_front));
        let Some(s) = row else {
            changes.added.push(c.clone());
            continue;
        };
        if (s.ord, s.token_count, s.page_start, s.page_end)
            != (c.ord, c.token_count, c.page_start, c.page_end)
        {
            changes.moved.push(KeptChunk {
                id: s.id,
                from: s.ord,
                to: c.ord,
                token_count: c.token_count,
                page_start: c.page_start,
                page_end: c.page_end,
            });
        }
    }
    changes.gone = free.into_values().flatten().map(|s| s.id).collect();
    changes
}

/// A place no chunk has, where a row waits while two or more swap places.
const PARKED: i32 = -1;

/// The writes, in order, that take every row from its old place to its new one without two rows
/// ever sharing a place: `UNIQUE (document_id, ord)` is checked row by row, also inside one
/// statement. A row is written once, or twice when it has to be parked. The places in `to` are
/// distinct, and no row outside `moved` holds one.
fn placement(moved: &[KeptChunk]) -> Vec<KeptChunk> {
    let mut holder: HashMap<i32, &KeptChunk> = moved.iter().map(|m| (m.from, m)).collect();
    let mut writes = Vec::with_capacity(moved.len());
    for first in moved {
        if !holder.contains_key(&first.from) {
            continue; // written as part of an earlier chain
        }
        // Each row waits for the one that holds its new place; the last of the chain goes first.
        let mut chain = vec![first];
        let mut last = first;
        while let Some(next) = holder.get(&last.to).copied() {
            if next.id == first.id {
                if last.id != first.id {
                    writes.push(KeptChunk {
                        to: PARKED,
                        ..first.clone()
                    });
                }
                break;
            }
            chain.push(next);
            last = next;
        }
        for m in chain.into_iter().rev() {
            holder.remove(&m.from);
            writes.push(m.clone());
        }
    }
    writes
}

/// Writes `changes` to document `document_id`; `embeddings` are those of `changes.added`.
pub(crate) async fn replace_chunks(
    conn: &mut PgConnection,
    document_id: Uuid,
    store_id: Uuid,
    changes: &ChunkChanges,
    embeddings: &[Vec<f32>],
) -> Result<()> {
    if !changes.gone.is_empty() {
        sqlx::query("DELETE FROM chunks WHERE id = ANY($1)")
            .bind(&changes.gone)
            .execute(&mut *conn)
            .await?;
    }
    // One statement a row, because only separate statements have an order. Postgres enters a moved
    // row into every index of `chunks` again (`ord` is indexed), which costs far more than the
    // round trip; parking all rows first would do that twice.
    for m in placement(&changes.moved) {
        sqlx::query(
            "UPDATE chunks SET ord = $2, token_count = $3, page_start = $4, page_end = $5 \
             WHERE id = $1",
        )
        .bind(m.id)
        .bind(m.to)
        .bind(m.token_count)
        .bind(m.page_start)
        .bind(m.page_end)
        .execute(&mut *conn)
        .await?;
    }
    insert_chunks(conn, document_id, store_id, &changes.added, embeddings).await
}

/// The leaf a document of `tenant` lives in. It can move until the tenant's write lock is held
/// (`stores::lock_tenant_writes`). Another tenant's document is `NotFound`, like a missing one.
pub(crate) async fn document_store_id(
    conn: &mut PgConnection,
    tenant: Tenant,
    id: Uuid,
) -> Result<Uuid> {
    let store_id: Option<Uuid> = sqlx::query_scalar(
        "SELECT d.store_id FROM documents d JOIN stores s ON s.id = d.store_id \
         WHERE d.id = $1 AND s.tenant = $2",
    )
    .bind(id)
    .bind(tenant.id())
    .fetch_optional(&mut *conn)
    .await?;
    store_id.ok_or_else(|| StrataError::NotFound(format!("document {id}")))
}

/// The shadow set's stored half (spec platform-knowledge §6): the distinct `supersedes` keys of
/// `tenant`'s documents in `leaf_ids`, sorted. Only `tenant`'s own stores count, so a platform leaf
/// in `leaf_ids` contributes nothing for a tenant caller.
pub async fn shadow_keys<'e, E: sqlx::PgExecutor<'e>>(
    db: E,
    tenant: Tenant,
    leaf_ids: &[Uuid],
) -> Result<Vec<String>> {
    if leaf_ids.is_empty() {
        return Ok(Vec::new());
    }
    let keys: Vec<String> = sqlx::query_scalar(
        "SELECT DISTINCT k.key FROM documents d JOIN stores s ON s.id = d.store_id \
         CROSS JOIN LATERAL unnest(d.supersedes) AS k(key) \
         WHERE d.store_id = ANY($1) AND s.tenant = $2 AND d.supersedes <> '{}' \
         ORDER BY k.key",
    )
    .bind(leaf_ids)
    .bind(tenant.id())
    .fetch_all(db)
    .await?;
    Ok(keys)
}

/// Deletes `tenant`'s document (its chunks go by FK cascade). Returns its store_id; another
/// tenant's document is `NotFound` and untouched. Callers lock the leaf first
/// (`stores::get_store_for_update`), the order ingest uses.
pub(crate) async fn delete_document(
    conn: &mut PgConnection,
    tenant: Tenant,
    id: Uuid,
) -> Result<Uuid> {
    let store_id: Option<Uuid> = sqlx::query_scalar(
        "DELETE FROM documents d USING stores s \
         WHERE d.id = $1 AND s.id = d.store_id AND s.tenant = $2 RETURNING d.store_id",
    )
    .bind(id)
    .bind(tenant.id())
    .fetch_optional(&mut *conn)
    .await?;
    store_id.ok_or_else(|| StrataError::NotFound(format!("document {id}")))
}

/// `tenant`'s documents of `source_id`, optionally in some leaves only: (all of them, those whose run is
/// `run`). With `run = None` the second count is 0.
pub(crate) async fn source_counts(
    conn: &mut PgConnection,
    tenant: Tenant,
    source_id: &str,
    leaves: Option<&[Uuid]>,
    run: Option<&str>,
) -> Result<(i64, i64)> {
    let counts: (i64, i64) = sqlx::query_as(
        "SELECT count(*), count(*) FILTER (WHERE d.source_run = $3) \
         FROM documents d JOIN stores s ON s.id = d.store_id \
         WHERE d.source_id = $1 AND ($2::uuid[] IS NULL OR d.store_id = ANY($2)) \
           AND s.tenant = $4",
    )
    .bind(source_id)
    .bind(leaves)
    .bind(run)
    .bind(tenant.id())
    .fetch_one(&mut *conn)
    .await?;
    Ok(counts)
}

/// `tenant`'s leaves holding a document of `source_id` that a prune keeping only run `except_run`
/// (none when `None`) would delete, ordered by id; only those among `leaves` when given.
pub(crate) async fn source_prune_leaves(
    conn: &mut PgConnection,
    tenant: Tenant,
    source_id: &str,
    leaves: Option<&[Uuid]>,
    except_run: Option<&str>,
    item_key: Option<&str>,
) -> Result<Vec<Uuid>> {
    let found: Vec<Uuid> = sqlx::query_scalar(
        "SELECT DISTINCT d.store_id FROM documents d JOIN stores s ON s.id = d.store_id \
         WHERE d.source_id = $1 AND ($2::uuid[] IS NULL OR d.store_id = ANY($2)) \
           AND ($3::text IS NULL OR d.source_run IS DISTINCT FROM $3) \
           AND ($5::text IS NULL OR d.item_key = $5) \
           AND s.tenant = $4 \
         ORDER BY d.store_id",
    )
    .bind(source_id)
    .bind(leaves)
    .bind(except_run)
    .bind(tenant.id())
    .bind(item_key)
    .fetch_all(&mut *conn)
    .await?;
    Ok(found)
}

/// Deletes `source_id`'s documents in one leaf, except those of run `except_run` (all of them when
/// `None`); chunks go by FK cascade. Returns how many were deleted (0 when the leaf is not
/// `tenant`'s). Callers lock the leaf first.
pub(crate) async fn delete_source_documents(
    conn: &mut PgConnection,
    tenant: Tenant,
    store_id: Uuid,
    source_id: &str,
    except_run: Option<&str>,
    item_key: Option<&str>,
) -> Result<u64> {
    let done = sqlx::query(
        "DELETE FROM documents d USING stores s \
         WHERE d.store_id = $1 AND d.source_id = $2 \
           AND ($3::text IS NULL OR d.source_run IS DISTINCT FROM $3) \
           AND ($5::text IS NULL OR d.item_key = $5) \
           AND s.id = d.store_id AND s.tenant = $4",
    )
    .bind(store_id)
    .bind(source_id)
    .bind(except_run)
    .bind(tenant.id())
    .bind(item_key)
    .execute(&mut *conn)
    .await?;
    Ok(done.rows_affected())
}

/// One row of `GET /api/stores/{id}/documents`: every column of `documents` but the raw hash
/// bytes (hex instead), plus the document's chunk count.
#[derive(Debug, Clone, serde::Serialize)]
pub struct DocumentListItem {
    pub id: Uuid,
    pub store_id: Uuid,
    pub source: String,
    pub title: Option<String>,
    /// Hex sha256 of the normalised text (the store's dedup key).
    pub content_hash: String,
    pub token_count: i32,
    pub chunk_count: i64,
    pub source_id: Option<String>,
    pub source_run: Option<String>,
    pub item_key: Option<String>,
    pub metadata: Map<String, Value>,
    /// Topic keys the document covers; `[]` when unset (same as on `DocumentRow`).
    pub topic_keys: Vec<String>,
    /// Topic keys the document overrides; `[]` when unset (same as on `DocumentRow`).
    pub supersedes: Vec<String>,
    pub origin: Option<Origin>,
    /// RFC 3339, UTC, microsecond precision.
    pub created_at: String,
    #[serde(skip)]
    pub created_at_ts: DateTime<Utc>,
}

/// Keyset position: the `(created_at, id)` of the last row of the previous page.
pub type DocumentCursor = (DateTime<Utc>, Uuid);

/// A store's documents, newest first (`created_at DESC, id DESC`), strictly after `after`; only
/// `source_id`'s when given (the cursor works the same: the filter holds for every page).
/// `leaves` (`stores::own_leaves`) holds for every page, so a cursor taken from another store only
/// positions the page, it never returns that store's rows. Each leaf gives at most one page from
/// `documents_store_created_idx`, however many documents it holds.
pub(crate) async fn list_documents(
    conn: &mut PgConnection,
    leaves: &[Uuid],
    limit: i64,
    after: Option<DocumentCursor>,
    source_id: Option<&str>,
) -> Result<Vec<DocumentListItem>> {
    let (after_ts, after_id) = after.map_or((None, None), |(t, id)| (Some(t), Some(id)));
    let rows = sqlx::query(concat!(
        "WITH page AS ( \
           SELECT d.* FROM unnest($1::uuid[]) AS l(id) CROSS JOIN LATERAL ( \
             SELECT d.id, d.store_id, d.source, d.title, d.content_hash, d.token_count, \
                    d.created_at, d.source_id, d.source_run, d.item_key, d.metadata, \
                    d.topic_keys, d.supersedes \
             FROM documents d \
             WHERE d.store_id = l.id \
               AND ($5::text IS NULL OR d.source_id = $5) \
               AND ($2::timestamptz IS NULL \
                    OR (d.created_at, d.id) < ($2::timestamptz, $3::uuid)) \
             ORDER BY d.created_at DESC, d.id DESC LIMIT $4) d \
           ORDER BY d.created_at DESC, d.id DESC LIMIT $4) \
         SELECT p.*, (SELECT count(*) FROM chunks c WHERE c.document_id = p.id) AS chunk_count, ",
        origin_json!("p.id"),
        " FROM page p ORDER BY p.created_at DESC, p.id DESC"
    ))
    .bind(leaves)
    .bind(after_ts)
    .bind(after_id)
    .bind(limit)
    .bind(source_id)
    .fetch_all(&mut *conn)
    .await?;
    rows.iter()
        .map(|r| {
            let hash: Vec<u8> = r.try_get("content_hash")?;
            let created: DateTime<Utc> = r.try_get("created_at")?;
            let Json(metadata): Json<Map<String, Value>> = r.try_get("metadata")?;
            Ok(DocumentListItem {
                id: r.try_get("id")?,
                store_id: r.try_get("store_id")?,
                source: r.try_get("source")?,
                title: r.try_get("title")?,
                content_hash: hash.iter().map(|b| format!("{b:02x}")).collect(),
                token_count: r.try_get("token_count")?,
                chunk_count: r.try_get("chunk_count")?,
                source_id: r.try_get("source_id")?,
                source_run: r.try_get("source_run")?,
                item_key: r.try_get("item_key")?,
                metadata,
                topic_keys: r.try_get("topic_keys")?,
                supersedes: r.try_get("supersedes")?,
                origin: origin_column(r)?,
                created_at: created.format("%Y-%m-%dT%H:%M:%S%.6fZ").to_string(),
                created_at_ts: created,
            })
        })
        .collect()
}

/// One passage (chunk) of a document, in reading order (`ord` ascending within the document).
#[derive(Debug, Clone, serde::Serialize)]
pub struct Passage {
    pub ord: i32,
    pub text: String,
    pub token_count: i32,
    pub page_start: Option<i32>,
    pub page_end: Option<i32>,
}

/// The most passages one `GET /api/documents/{id}` returns; `truncated` names the rest.
pub const PASSAGES_MAX: i64 = 200;

/// One document's provenance plus its passages (the retrievable text: the full source text is
/// not stored, only its hash). Another tenant's document, or a deleted one, is `NotFound`.
#[derive(Debug, Clone, serde::Serialize)]
pub struct DocumentDetail {
    pub id: Uuid,
    pub store_id: Uuid,
    pub source: String,
    pub title: Option<String>,
    pub token_count: i32,
    pub chunk_count: i64,
    pub source_id: Option<String>,
    pub source_run: Option<String>,
    pub item_key: Option<String>,
    pub metadata: Map<String, Value>,
    pub topic_keys: Vec<String>,
    pub supersedes: Vec<String>,
    pub origin: Option<Origin>,
    /// RFC 3339, UTC, microsecond precision.
    pub created_at: String,
    /// `chunk_count` can exceed the returned passages; `truncated` says whether it does.
    pub truncated: bool,
    pub passages: Vec<Passage>,
}

pub(crate) async fn get_document(
    conn: &mut PgConnection,
    tenant: Tenant,
    id: Uuid,
    limit: i64,
) -> Result<DocumentDetail> {
    let head = sqlx::query(concat!(
        "SELECT d.created_at, ",
        document_row_cols!(),
        " FROM documents d JOIN stores s ON s.id = d.store_id WHERE d.id = $1 AND s.tenant = $2"
    ))
    .bind(id)
    .bind(tenant.id())
    .fetch_optional(&mut *conn)
    .await?
    .ok_or_else(|| StrataError::NotFound(format!("document {id}")))?;
    let created: DateTime<Utc> = head.try_get("created_at")?;
    let Json(metadata): Json<Map<String, Value>> = head.try_get("metadata")?;
    let chunk_count: i64 = head.try_get("chunk_count")?;
    let rows = sqlx::query(
        "SELECT ord, text, token_count, page_start, page_end FROM chunks \
         WHERE document_id = $1 ORDER BY ord LIMIT $2",
    )
    .bind(id)
    .bind(limit.clamp(1, PASSAGES_MAX))
    .fetch_all(&mut *conn)
    .await?;
    let passages: Vec<Passage> = rows
        .iter()
        .map(|r| {
            Ok(Passage {
                ord: r.try_get("ord")?,
                text: r.try_get("text")?,
                token_count: r.try_get("token_count")?,
                page_start: r.try_get("page_start")?,
                page_end: r.try_get("page_end")?,
            })
        })
        .collect::<Result<_>>()?;
    Ok(DocumentDetail {
        id: head.try_get("id")?,
        store_id: head.try_get("store_id")?,
        source: head.try_get("source")?,
        title: head.try_get("title")?,
        token_count: head.try_get("token_count")?,
        chunk_count,
        source_id: head.try_get("source_id")?,
        source_run: head.try_get("source_run")?,
        item_key: head.try_get("item_key")?,
        metadata,
        topic_keys: head.try_get("topic_keys")?,
        supersedes: head.try_get("supersedes")?,
        origin: origin_column(&head)?,
        created_at: created.format("%Y-%m-%dT%H:%M:%S%.6fZ").to_string(),
        truncated: chunk_count > passages.len() as i64,
        passages,
    })
}

/// Opaque page cursor: hex of `created_at` (µs since the epoch, big-endian i64) ‖ id (16 bytes).
pub fn encode_cursor((ts, id): DocumentCursor) -> String {
    let mut bytes = ts.timestamp_micros().to_be_bytes().to_vec();
    bytes.extend_from_slice(id.as_bytes());
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn decode_cursor(s: &str) -> Result<DocumentCursor> {
    let invalid = || StrataError::InvalidInput("invalid cursor".to_string());
    if s.len() != 48 || !s.is_ascii() {
        return Err(invalid());
    }
    let bytes = (0..24)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).map_err(|_| invalid()))
        .collect::<Result<Vec<u8>>>()?;
    let micros = i64::from_be_bytes(bytes[..8].try_into().map_err(|_| invalid())?);
    let ts = DateTime::from_timestamp_micros(micros).ok_or_else(invalid)?;
    let id = Uuid::from_slice(&bytes[8..]).map_err(|_| invalid())?;
    Ok((ts, id))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(ord: i32, text: &str) -> Chunk {
        Chunk {
            ord,
            text: text.to_string(),
            token_count: 1,
            page_start: None,
            page_end: None,
        }
    }

    /// A document's rows after `changes`, written as `replace_chunks` writes them: (id, text) by
    /// place. Panics when a write meets a taken place. An added row has the nil id.
    fn written(stored: &[StoredChunk], changes: &ChunkChanges) -> Vec<(Uuid, String)> {
        let mut places: HashMap<i32, (Uuid, String)> = stored
            .iter()
            .filter(|s| !changes.gone.contains(&s.id))
            .map(|s| (s.ord, (s.id, s.text.clone())))
            .collect();
        for m in placement(&changes.moved) {
            let from = *places.iter().find(|(_, (id, _))| *id == m.id).unwrap().0;
            let row = places.remove(&from).unwrap();
            assert!(places.insert(m.to, row).is_none(), "place {} taken", m.to);
        }
        for c in &changes.added {
            let row = (Uuid::nil(), c.text.clone());
            assert!(places.insert(c.ord, row).is_none(), "place {} taken", c.ord);
        }
        (0..places.len() as i32)
            .map(|ord| places.remove(&ord).expect("no gap"))
            .collect()
    }

    /// Every document of up to four pieces out of three texts, changed into every other: repeats,
    /// shifts both ways, swaps, longer cycles.
    #[test]
    fn a_new_text_reuses_every_row_it_can_and_no_two_rows_ever_share_a_place() {
        let mut documents: Vec<Vec<&str>> = vec![Vec::new()];
        for from in 0.. {
            let Some(doc) = documents.get(from).cloned() else {
                break;
            };
            if doc.len() < 4 {
                documents.extend(["a", "b", "c"].map(|t| [doc.clone(), vec![t]].concat()));
            }
        }
        assert_eq!(documents.len(), 1 + 3 + 9 + 27 + 81);
        for old in &documents {
            let stored: Vec<StoredChunk> = old
                .iter()
                .enumerate()
                .map(|(i, t)| StoredChunk {
                    id: Uuid::from_u128(i as u128 + 1),
                    ord: i as i32,
                    text: t.to_string(),
                    token_count: 1,
                    page_start: None,
                    page_end: None,
                })
                .collect();
            for new in &documents {
                let chunks: Vec<Chunk> = (0..).zip(new).map(|(i, t)| chunk(i, t)).collect();
                let changes = compare_chunks(&stored, &chunks);
                let rows = written(&stored, &changes);
                let texts: Vec<&str> = rows.iter().map(|(_, t)| t.as_str()).collect();
                assert_eq!(&texts, new, "from {old:?}");
                let reusable: usize = ["a", "b", "c"]
                    .iter()
                    .map(|t| {
                        let count = |d: &[&str]| d.iter().filter(|x| *x == t).count();
                        count(old).min(count(new))
                    })
                    .sum();
                assert_eq!(new.len() - changes.added.len(), reusable, "{old:?} {new:?}");
                let unmoved = old.iter().zip(new).filter(|(a, b)| a == b).count();
                assert_eq!(changes.moved.len(), reusable - unmoved, "{old:?} {new:?}");
            }
        }
    }

    #[test]
    fn cursor_round_trips_and_rejects_garbage() {
        let ts = DateTime::from_timestamp_micros(1_760_000_000_123_456).unwrap();
        let id = Uuid::now_v7();
        let c = encode_cursor((ts, id));
        assert_eq!(c.len(), 48);
        assert_eq!(decode_cursor(&c).unwrap(), (ts, id));
        for bad in [
            "",
            "zz",
            &c[..46],
            &format!("{c}00"),
            &c.replace('0', "g"),
            "é".repeat(24).as_str(),
        ] {
            let err = decode_cursor(bad).unwrap_err();
            assert_eq!(err.code(), "invalid_input", "{bad}");
        }
    }
}
