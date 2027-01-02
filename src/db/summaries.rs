//! Store summary passages (migration 0031): searchable node-level summaries kept separately from
//! the leaf chunk index. A store may own several passages; a replacement is written atomically
//! under the store row lock by the engine (`crate::summaries`).

use pgvector::Vector;
use sqlx::postgres::PgRow;
use sqlx::types::chrono::{DateTime, Utc};
use sqlx::{PgConnection, PgPool, Row};
use uuid::Uuid;

use crate::db::search::Owners;
use crate::error::Result;
use crate::tenant::Tenant;

/// One stored summary passage as API callers see it (no embedding).
#[derive(Debug, Clone, serde::Serialize)]
pub struct StoreSummary {
    pub id: Uuid,
    pub store_id: Uuid,
    pub kind: String,
    pub ord: i32,
    pub text: String,
    pub embed_model: String,
}

fn summary_row(row: &PgRow) -> Result<StoreSummary> {
    Ok(StoreSummary {
        id: row.try_get("id")?,
        store_id: row.try_get("store_id")?,
        kind: row.try_get("kind")?,
        ord: row.try_get("ord")?,
        text: row.try_get("text")?,
        embed_model: row.try_get("embed_model")?,
    })
}

/// A scored summary hit from query-time node retrieval.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SummaryHit {
    pub id: Uuid,
    pub store_id: Uuid,
    pub kind: String,
    pub ord: i32,
    pub text: String,
    pub embed_model: String,
    /// Cosine similarity (`1 - distance`).
    pub similarity: f32,
}

/// `tenant`'s summaries for `store_id`, in deterministic kind/ord order. A store of another tenant
/// yields no rows; the engine's store lookup is what turns an unknown id into 404.
pub async fn list(pool: &PgPool, tenant: Tenant, store_id: Uuid) -> Result<Vec<StoreSummary>> {
    let rows = sqlx::query(
        "SELECT ss.id, ss.store_id, ss.kind, ss.ord, ss.text, ss.embed_model \
         FROM store_summaries ss JOIN stores s ON s.id = ss.store_id \
         WHERE ss.store_id = $1 AND s.tenant = $2 ORDER BY ss.kind, ss.ord, ss.id",
    )
    .bind(store_id)
    .bind(tenant.id())
    .fetch_all(pool)
    .await?;
    rows.iter().map(summary_row).collect()
}

/// Replaces `kind`'s passages for a store the caller has already locked and authorised. `ord` is
/// assigned 0..n-1 in the input order. The caller owns the transaction, so a failure leaves the
/// previous passages untouched. `source_digest` marks generated passages, which
/// `Engine::refresh_stale_summaries` keeps current; `as_of` is when their content was read.
#[allow(clippy::too_many_arguments)]
pub async fn replace(
    conn: &mut PgConnection,
    tenant: Tenant,
    store_id: Uuid,
    kind: &str,
    texts: &[String],
    embeddings: &[Vec<f32>],
    embed_model: &str,
    source_digest: Option<&[u8]>,
    as_of: Option<DateTime<Utc>>,
) -> Result<Vec<StoreSummary>> {
    if texts.len() != embeddings.len() {
        return Err(crate::error::StrataError::Model(format!(
            "{} summaries for {} embeddings",
            texts.len(),
            embeddings.len()
        )));
    }
    // Re-check the tenant in the same statement that deletes, and make a missing store a 404
    // rather than an FK error.
    let exists: Option<Uuid> =
        sqlx::query_scalar("SELECT id FROM stores WHERE id = $1 AND tenant = $2 FOR UPDATE")
            .bind(store_id)
            .bind(tenant.id())
            .fetch_optional(&mut *conn)
            .await?;
    if exists.is_none() {
        return Err(crate::error::StrataError::NotFound(format!(
            "store {store_id}"
        )));
    }
    sqlx::query("DELETE FROM store_summaries WHERE store_id = $1 AND kind = $2")
        .bind(store_id)
        .bind(kind)
        .execute(&mut *conn)
        .await?;

    let mut out = Vec::with_capacity(texts.len());
    for (ord, (text, embedding)) in texts.iter().zip(embeddings).enumerate() {
        let id = Uuid::now_v7();
        let ord = i32::try_from(ord).unwrap_or(i32::MAX);
        sqlx::query(
            "INSERT INTO store_summaries \
             (id, store_id, kind, ord, text, embedding, embed_model, source_digest, updated_at) \
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, COALESCE($9, now()))",
        )
        .bind(id)
        .bind(store_id)
        .bind(kind)
        .bind(ord)
        .bind(text)
        .bind(Vector::from(embedding.clone()))
        .bind(embed_model)
        .bind(source_digest)
        .bind(as_of)
        .execute(&mut *conn)
        .await?;
        out.push(StoreSummary {
            id,
            store_id,
            kind: kind.to_string(),
            ord,
            text: text.clone(),
            embed_model: embed_model.to_string(),
        });
    }
    Ok(out)
}

/// A store whose generated passages no longer describe it.
#[derive(Debug, Clone, sqlx::FromRow)]
pub(crate) struct StaleStore {
    pub id: Uuid,
    pub tenant: Uuid,
    /// The digest of the passages it has; `None` when it has none yet.
    pub digest: Option<Vec<u8>>,
}

/// Up to `limit` stores that changed after their generated passages were read, or that have none
/// while their parent does (a new leaf of a summarised branch). Passages read less than
/// `min_age_s` ago wait, so a busy leaf is summarised once per interval and not once per write.
/// Caller-supplied passages (no digest) are never stale. The order is random, so that stores that
/// keep failing cannot starve the rest.
pub(crate) async fn stale(
    pool: &PgPool,
    kind: &str,
    min_age_s: f64,
    limit: i64,
) -> Result<Vec<StaleStore>> {
    let rows = sqlx::query_as(
        "SELECT s.id, s.tenant, g.digest FROM stores s \
         LEFT JOIN LATERAL ( \
           SELECT count(*) AS passages, max(ss.source_digest) AS digest, \
                  min(ss.updated_at) AS read_at \
           FROM store_summaries ss WHERE ss.store_id = s.id AND ss.kind = $1) g ON true \
         WHERE (g.digest IS NOT NULL AND s.updated_at > g.read_at \
                AND g.read_at < now() - make_interval(secs => $2)) \
            OR (g.passages = 0 AND s.chunk_count > 0 AND EXISTS ( \
                SELECT 1 FROM store_summaries p WHERE p.store_id = s.parent_id \
                  AND p.kind = $1 AND p.source_digest IS NOT NULL)) \
         ORDER BY random() LIMIT $3",
    )
    .bind(kind)
    .bind(min_age_s)
    .bind(limit)
    .fetch_all(pool)
    .await?;
    Ok(rows)
}

/// Records that a store's generated passages, read again at `as_of`, are still right.
pub(crate) async fn confirm(
    pool: &PgPool,
    store_id: Uuid,
    kind: &str,
    digest: &[u8],
    as_of: DateTime<Utc>,
) -> Result<()> {
    sqlx::query(
        "UPDATE store_summaries SET updated_at = $4 \
         WHERE store_id = $1 AND kind = $2 AND source_digest = $3",
    )
    .bind(store_id)
    .bind(kind)
    .bind(digest)
    .bind(as_of)
    .execute(pool)
    .await?;
    Ok(())
}

/// The moment a read that starts now is good for: a minute back, because a write that began
/// before it may commit after it, stamped with its own start.
pub(crate) async fn read_mark(pool: &PgPool) -> Result<DateTime<Utc>> {
    Ok(sqlx::query_scalar("SELECT now() - interval '1 minute'")
        .fetch_one(pool)
        .await?)
}

/// Deletes every summary passage of `kind` for a store the caller locked; returns the count.
pub async fn delete(
    conn: &mut PgConnection,
    tenant: Tenant,
    store_id: Uuid,
    kind: &str,
) -> Result<u64> {
    let exists: Option<Uuid> =
        sqlx::query_scalar("SELECT id FROM stores WHERE id = $1 AND tenant = $2 FOR UPDATE")
            .bind(store_id)
            .bind(tenant.id())
            .fetch_optional(&mut *conn)
            .await?;
    if exists.is_none() {
        return Err(crate::error::StrataError::NotFound(format!(
            "store {store_id}"
        )));
    }
    let res = sqlx::query("DELETE FROM store_summaries WHERE store_id = $1 AND kind = $2")
        .bind(store_id)
        .bind(kind)
        .execute(&mut *conn)
        .await?;
    Ok(res.rows_affected())
}

/// Exact top-`limit` summary passages for `store_ids` in `owners`' vector space. `store_ids` are
/// already the authorised nodes of a search plan; the owner predicate is a second guard, exactly
/// like `db::search::dense_search`'s leaf scope.
pub async fn search<'e>(
    db: impl sqlx::PgExecutor<'e>,
    owners: Owners,
    store_ids: &[Uuid],
    query: &[f32],
    embed_model: &str,
    limit: i64,
) -> Result<Vec<SummaryHit>> {
    if store_ids.is_empty() || limit <= 0 {
        return Ok(Vec::new());
    }
    let owners = owners.ids();
    let rows = sqlx::query(
        "SELECT ss.id, ss.store_id, ss.kind, ss.ord, ss.text, ss.embed_model, \
                1 - (ss.embedding <=> $1) AS similarity \
         FROM store_summaries ss JOIN stores s ON s.id = ss.store_id \
         WHERE ss.store_id = ANY($2) AND s.tenant = ANY($3) AND ss.embed_model = $4 \
         ORDER BY ss.embedding <=> $1, ss.id LIMIT $5",
    )
    .bind(Vector::from(query.to_vec()))
    .bind(store_ids)
    .bind(owners)
    .bind(embed_model)
    .bind(limit)
    .fetch_all(db)
    .await?;
    rows.iter()
        .map(|row| {
            let similarity: f64 = row.try_get("similarity")?;
            Ok(SummaryHit {
                id: row.try_get("id")?,
                store_id: row.try_get("store_id")?,
                kind: row.try_get("kind")?,
                ord: row.try_get("ord")?,
                text: row.try_get("text")?,
                embed_model: row.try_get("embed_model")?,
                similarity: similarity as f32,
            })
        })
        .collect()
}

/// One sampled chunk of a leaf: its text, document title and embedding.
#[derive(Debug, Clone)]
pub struct ChunkSample {
    pub text: String,
    pub title: Option<String>,
    pub embedding: Vec<f32>,
}

/// Up to `limit` chunks spread across `store_id` by row stride (`stride` = max(1, chunk_count /
/// limit)): deterministic and cheap even for a leaf with thousands of chunks.
pub async fn sample_leaf_chunks(
    pool: &PgPool,
    tenant: Tenant,
    store_id: Uuid,
    stride: i64,
    limit: i64,
) -> Result<Vec<ChunkSample>> {
    let rows = sqlx::query(
        "SELECT s.text, s.title, s.embedding FROM ( \
             SELECT c.text, d.title, c.embedding, row_number() OVER (ORDER BY c.id) AS rn \
             FROM chunks c JOIN documents d ON d.id = c.document_id \
             JOIN stores st ON st.id = c.store_id \
             WHERE c.store_id = $1 AND st.tenant = $2 \
         ) s WHERE (s.rn - 1) % $3 = 0 ORDER BY s.rn LIMIT $4",
    )
    .bind(store_id)
    .bind(tenant.id())
    .bind(stride.max(1))
    .bind(limit.max(1))
    .fetch_all(pool)
    .await?;
    rows.iter()
        .map(|row| {
            let embedding: Vector = row.try_get("embedding")?;
            Ok(ChunkSample {
                text: row.try_get("text")?,
                title: row.try_get("title")?,
                embedding: embedding.to_vec(),
            })
        })
        .collect()
}

/// `tenant`'s direct children of router `store_id` as (name, description), id order.
pub async fn child_descriptions(
    pool: &PgPool,
    tenant: Tenant,
    store_id: Uuid,
) -> Result<Vec<(String, String)>> {
    let rows = sqlx::query_as(
        "SELECT name, description FROM stores WHERE parent_id = $1 AND tenant = $2 ORDER BY id",
    )
    .bind(store_id)
    .bind(tenant.id())
    .fetch_all(pool)
    .await?;
    Ok(rows)
}
