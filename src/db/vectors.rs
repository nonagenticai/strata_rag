//! Exact nearest-document search, and the compact table it reads.
//!
//! One statement scores every chunk in scope against all query vectors at once and keeps each
//! document's best score. That is cheaper than a scan per vector, because reading the rows costs
//! more than the extra distances, and it needs no index, so nothing in scope can be missed. A small
//! leaf set is read through the index on `store_id` instead of a scan.
//!
//! The chunk vectors come from `chunk_vectors` (migration 0040) once [`backfill_chunk_vectors`]
//! has completed it. Until then the same statement reads `chunks`, with equal results.

use std::time::Duration;

use pgvector::Vector;
use sqlx::types::Json;
use sqlx::{PgConnection, PgPool, Postgres, QueryBuilder};
use uuid::Uuid;

use super::search::{ChunkFilter, Owners};
use crate::error::{Result, StrataError};
use crate::funnel::DocumentHit;

/// Default `--batch-size` of `strata backfill-chunk-vectors`: chunks copied per transaction. A
/// writer that wants one of these chunks waits for that transaction.
pub const DEFAULT_CHUNK_VECTOR_BATCH: usize = 2_000;

/// Passes over the leaves in a row that may copy nothing before the backfill gives up.
const MAX_IDLE_PASSES: u32 = 10;

/// The nearest documents by title and by profile vector, one list per query vector.
#[derive(Debug, Clone, PartialEq)]
pub struct TitleProfileHits {
    pub titles: Vec<Vec<DocumentHit>>,
    pub profiles: Vec<Vec<DocumentHit>>,
}

/// For each of `queries`, the `depth` documents whose best chunk is nearest to it, best first, with
/// that chunk and its cosine similarity. Exact. Equal similarities are ordered by document id.
///
/// Only documents of `owners` in `leaves` that pass `filter` count, and the depth is reached
/// whenever that many of them have a vector.
///
/// The database stops the scan after `within`, so one that nobody waits for any more does not go
/// on holding its connection.
pub async fn nearest_documents(
    pool: &PgPool,
    owners: impl Into<Owners>,
    leaves: &[Uuid],
    queries: &[Vec<f32>],
    depth: usize,
    filter: &ChunkFilter,
    within: Duration,
) -> Result<Vec<Vec<DocumentHit>>> {
    let none = vec![Vec::new(); queries.len()];
    if queries.is_empty() || depth == 0 {
        return Ok(none);
    }
    let mut tx = pool.begin().await?;
    let Some(scope) = scope(&mut tx, owners.into(), leaves, within).await? else {
        return Ok(none);
    };
    let (table, id, embedding) = if scope.compact {
        ("chunk_vectors", "v.chunk_id", "v.embedding")
    } else {
        ("chunks", "v.id", "v.embedding::halfvec(1024)")
    };

    let mut sql =
        QueryBuilder::<Postgres>::new("WITH scored AS MATERIALIZED (SELECT v.document_id");
    for (i, query) in queries.iter().enumerate() {
        sql.push(", max(nullif(");
        push_similarity(&mut sql, "v.embedding", query);
        sql.push(format!(", 'NaN')) AS s{i}"));
    }
    sql.push(if scope.compact {
        " FROM chunk_vectors v"
    } else {
        // see `nearest_titles_and_profiles` for the subquery
        " FROM (SELECT v.document_id, v.embedding::halfvec(1024) AS embedding FROM chunks v"
    });
    if filter.source_ids.is_some() || filter.sources.is_some() || filter.metadata.is_some() {
        sql.push(" JOIN documents d ON d.id = v.document_id");
    }
    sql.push(" WHERE ");
    push_scope(&mut sql, "v", &scope);
    push_document_filter(&mut sql, filter);
    push_excluded(&mut sql, id, filter);
    if !scope.compact {
        sql.push(" OFFSET 0) v");
    }
    sql.push(" GROUP BY v.document_id), top AS MATERIALIZED (");
    push_tops(&mut sql, "document_id", queries.len(), depth);
    // LATERAL ... LIMIT 1 looks the best chunk up per document. As a join it could be planned as a
    // hash of the whole table.
    sql.push(format!(
        ") SELECT t.i, t.document_id, b.id, t.sim FROM top t CROSS JOIN LATERAL \
         (SELECT {id} AS id FROM {table} v WHERE v.document_id = t.document_id"
    ));
    push_excluded(&mut sql, id, filter);
    sql.push(format!(" ORDER BY {embedding} <=> (ARRAY["));
    for (i, query) in queries.iter().enumerate() {
        if i > 0 {
            sql.push(", ");
        }
        push_half(&mut sql, query);
    }
    sql.push(format!(
        "])[t.i + 1], {id} LIMIT 1) b ORDER BY t.i, t.sim DESC, t.document_id"
    ));

    let rows: Vec<(i32, Uuid, Uuid, f64)> = sql.build_query_as().fetch_all(&mut *tx).await?;
    tx.commit().await?;
    let mut lists = none;
    for (list, document, chunk, similarity) in rows {
        lists[list as usize].push(DocumentHit {
            document,
            chunk: Some(chunk),
            score: similarity as f32,
        });
    }
    Ok(lists)
}

/// [`nearest_documents`] by the documents' own title and profile vectors, all in one scan. A
/// document without the vector is not in that list. `filter.exclude_chunks` does not apply.
pub async fn nearest_titles_and_profiles(
    pool: &PgPool,
    owners: impl Into<Owners>,
    leaves: &[Uuid],
    queries: &[Vec<f32>],
    depth: usize,
    filter: &ChunkFilter,
    within: Duration,
) -> Result<TitleProfileHits> {
    let n = queries.len();
    let mut titles = vec![Vec::new(); n];
    let mut profiles = titles.clone();
    if n == 0 || depth == 0 {
        return Ok(TitleProfileHits { titles, profiles });
    }
    let mut tx = pool.begin().await?;
    let Some(scope) = scope(&mut tx, owners.into(), leaves, within).await? else {
        return Ok(TitleProfileHits { titles, profiles });
    };

    let mut sql = QueryBuilder::<Postgres>::new("WITH scored AS MATERIALIZED (SELECT id");
    for (i, query) in queries.iter().enumerate() {
        sql.push(", nullif(1 - (title <=> ")
            .push_bind(Vector::from(query.clone()))
            .push(format!("), 'NaN') AS s{i}, nullif("));
        push_similarity(&mut sql, "profile", query);
        sql.push(format!(", 'NaN') AS s{}", n + i));
    }
    // Both vectors are stored out of line, and fetching one costs more than a distance. The two
    // function calls fetch each once per row, and OFFSET 0 keeps the subquery from being merged
    // into the distances, which would fetch it for every one of them.
    sql.push(
        " FROM (SELECT d.id, vector(d.title_embedding, 1024, false) AS title, \
         halfvec(d.profile_embedding, 1024, false) AS profile FROM documents d WHERE ",
    );
    push_scope(&mut sql, "d", &scope);
    push_document_filter(&mut sql, filter);
    sql.push(" OFFSET 0) r), top AS (");
    push_tops(&mut sql, "id", 2 * n, depth);
    sql.push(") SELECT i, id, sim FROM top ORDER BY i, sim DESC, id");

    let rows: Vec<(i32, Uuid, f64)> = sql.build_query_as().fetch_all(&mut *tx).await?;
    tx.commit().await?;
    for (list, document, similarity) in rows {
        let list = list as usize;
        let hits = if list < n {
            &mut titles[list]
        } else {
            &mut profiles[list - n]
        };
        hits.push(DocumentHit {
            document,
            chunk: None,
            score: similarity as f32,
        });
    }
    Ok(TitleProfileHits { titles, profiles })
}

/// What one search may read.
struct Scope {
    /// The searched leaves that belong to the caller.
    leaves: Vec<Uuid>,
    /// They hold at least half of all chunks: read the whole table, not the store index.
    wide: bool,
    /// `chunk_vectors` holds every chunk.
    compact: bool,
}

/// Resolves the scope and prepares the transaction for the scan. `None` when nothing is readable.
async fn scope(
    conn: &mut PgConnection,
    owners: Owners,
    leaves: &[Uuid],
    within: Duration,
) -> Result<Option<Scope>> {
    if leaves.is_empty() {
        return Ok(None);
    }
    // The planner must see the leaf ids to know whether they are few, and to test them by hash.
    // It takes a distance for a cheap operator, so with the usual costs it finds no use for
    // workers; how many it may use stays the server's setting.
    sqlx::query(
        "SELECT set_config('plan_cache_mode', 'force_custom_plan', true), \
         set_config('parallel_setup_cost', '0', true), \
         set_config('parallel_tuple_cost', '0', true), \
         set_config('statement_timeout', $1, true)",
    )
    // 0 would switch the timeout off
    .bind(within.as_millis().clamp(1, i32::MAX as u128).to_string())
    .execute(&mut *conn)
    .await?;
    let (leaves, wide, compact): (Vec<Uuid>, bool, bool) = sqlx::query_as(
        "SELECT coalesce(array_agg(id) FILTER (WHERE readable), '{}'), \
                coalesce(2 * sum(content_chunks) FILTER (WHERE readable) >= sum(content_chunks), false), \
                EXISTS (SELECT 1 FROM chunk_vectors_complete) \
         FROM (SELECT id, content_chunks, id = ANY($1) AND tenant = ANY($2) AS readable FROM stores) s",
    )
    .bind(leaves)
    .bind(owners.ids())
    .fetch_one(&mut *conn)
    .await?;
    Ok((!leaves.is_empty()).then_some(Scope {
        leaves,
        wide,
        compact,
    }))
}

fn push_half(sql: &mut QueryBuilder<Postgres>, query: &[f32]) {
    sql.push_bind(Vector::from(query.to_vec()))
        .push("::vector::halfvec(1024)");
}

/// The cosine similarity of the halfvec `column` and `query`.
fn push_similarity(sql: &mut QueryBuilder<Postgres>, column: &str, query: &[f32]) {
    sql.push(format!("1 - ({column} <=> "));
    push_half(sql, query);
    sql.push(")");
}

fn push_scope(sql: &mut QueryBuilder<Postgres>, table: &str, scope: &Scope) {
    sql.push(format!("({table}.store_id = ANY("))
        .push_bind(scope.leaves.clone())
        // an index cannot answer `IS TRUE`, so this form is always a scan
        .push(if scope.wide { ")) IS TRUE" } else { "))" });
}

/// The request's conditions on the document `d`, as in `db::search`.
fn push_document_filter(sql: &mut QueryBuilder<Postgres>, filter: &ChunkFilter) {
    if let Some(ids) = &filter.source_ids {
        sql.push(" AND d.source_id = ANY(")
            .push_bind(ids.clone())
            .push(")");
    }
    if let Some(sources) = &filter.sources {
        sql.push(" AND d.source = ANY(")
            .push_bind(sources.clone())
            .push(")");
    }
    if let Some(metadata) = &filter.metadata {
        sql.push(" AND d.metadata @> ")
            .push_bind(Json(metadata.clone()));
    }
}

fn push_excluded(sql: &mut QueryBuilder<Postgres>, id: &str, filter: &ChunkFilter) {
    if !filter.exclude_chunks.is_empty() {
        sql.push(format!(" AND {id} <> ALL("))
            .push_bind(filter.exclude_chunks.clone())
            .push(")");
    }
}

/// The best `depth` rows of `scored` by each of its columns `s0..`, as (i, `id`, sim).
fn push_tops(sql: &mut QueryBuilder<Postgres>, id: &str, columns: usize, depth: usize) {
    let depth = i64::try_from(depth).unwrap_or(i64::MAX);
    for i in 0..columns {
        if i > 0 {
            sql.push(" UNION ALL ");
        }
        sql.push(format!(
            "(SELECT {i} AS i, {id}, s{i} AS sim FROM scored WHERE s{i} IS NOT NULL \
             ORDER BY s{i} DESC, {id} LIMIT "
        ))
        .push_bind(depth)
        .push(")");
    }
}

/// What [`backfill_chunk_vectors`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkVectorReport {
    /// Vectors this run copied.
    pub copied: u64,
    /// Chunks in the database, each with its vector.
    pub chunks: i64,
}

/// Copies the vectors of all chunks that `chunk_vectors` lacks, leaf by leaf so that a leaf's
/// vectors lie together, then checks that every chunk has one and records it; from then on
/// searches read the table. `batch` chunks per transaction. A stopped run loses at most one batch
/// and the next run goes on from there.
///
/// Safe next to writers. The triggers of migration 0040 write the vector of every new or changed
/// chunk. A chunk that a writer holds is skipped and tried again in a later pass; a chunk that a
/// batch holds cannot change until its vector is there. So the backfill never waits for a writer,
/// never overwrites a newer vector, and leaves no vector behind for a deleted chunk.
///
/// `pool` must have no statement timeout: the final count and vacuum read the whole table.
pub async fn backfill_chunk_vectors(pool: &PgPool, batch: usize) -> Result<ChunkVectorReport> {
    if batch == 0 {
        return Err(StrataError::InvalidInput(
            "batch_size must be at least 1".to_string(),
        ));
    }
    let mut copied = 0;
    let mut idle = 0;
    loop {
        let pass = copy_missing(pool, batch).await?;
        copied += pass;
        if pass > 0 {
            // before the table is read for the first time, so the first search has statistics
            sqlx::query("VACUUM (ANALYZE) chunk_vectors")
                .execute(pool)
                .await?;
        }
        // One statement, so one snapshot. Every vector belongs to a chunk (the foreign key), so
        // equal counts mean that none is missing.
        let (chunks, vectors): (i64, i64) = sqlx::query_as(
            "WITH n AS MATERIALIZED (SELECT (SELECT count(*) FROM chunks) AS chunks, \
                                            (SELECT count(*) FROM chunk_vectors) AS vectors), \
             done AS (INSERT INTO chunk_vectors_complete (only_row) \
                      SELECT true FROM n WHERE chunks = vectors ON CONFLICT DO NOTHING) \
             SELECT chunks, vectors FROM n",
        )
        .fetch_one(pool)
        .await?;
        if chunks == vectors {
            return Ok(ChunkVectorReport { copied, chunks });
        }
        let missing = chunks - vectors;
        tracing::info!(missing, copied, "chunk vectors still missing; another pass");
        idle = if pass == 0 { idle + 1 } else { 0 };
        if idle == MAX_IDLE_PASSES {
            return Err(StrataError::Conflict {
                message: format!(
                    "{missing} chunks have no vector yet: other transactions hold them. \
                     Run the command again when they have finished"
                ),
                retryable: false,
            });
        }
        if pass == 0 {
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    }
}

/// One pass over all leaves. Returns the number of vectors copied.
///
/// The missing chunks of a leaf are listed once and then copied by id. Looking for the next batch
/// among the leaf's chunks each time would read and sort the whole leaf for every batch.
async fn copy_missing(pool: &PgPool, batch: usize) -> Result<u64> {
    let leaves: Vec<Uuid> =
        sqlx::query_scalar("SELECT id FROM stores WHERE content_chunks > 0 ORDER BY id")
            .fetch_all(pool)
            .await?;
    let mut copied = 0;
    for (done, leaf) in leaves.iter().enumerate() {
        // 16 bytes a chunk
        let missing: Vec<Uuid> = sqlx::query_scalar(
            "SELECT c.id FROM chunks c WHERE c.store_id = $1 \
               AND NOT EXISTS (SELECT 1 FROM chunk_vectors v WHERE v.chunk_id = c.id) \
             ORDER BY c.document_id, c.ord",
        )
        .bind(leaf)
        .fetch_all(pool)
        .await?;
        for ids in missing.chunks(batch) {
            // A chunk that a trigger or a second backfill reached meanwhile is left alone.
            copied += sqlx::query(
                "INSERT INTO chunk_vectors (chunk_id, document_id, store_id, embedding) \
                 SELECT c.id, c.document_id, c.store_id, c.embedding::halfvec(1024) FROM chunks c \
                 WHERE c.id = ANY($1) \
                 ORDER BY c.document_id, c.ord \
                 FOR SHARE OF c SKIP LOCKED \
                 ON CONFLICT (chunk_id) DO NOTHING",
            )
            .bind(ids)
            .execute(pool)
            .await?
            .rows_affected();
        }
        if (done + 1) % 100 == 0 {
            tracing::info!(
                leaves = done + 1,
                of = leaves.len(),
                copied,
                "chunk vectors"
            );
        }
    }
    Ok(copied)
}
