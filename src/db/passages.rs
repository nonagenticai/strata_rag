//! Exact search inside a given set of documents: how near every chunk is to each query vector and
//! which question terms it holds, then the text of the chunks that were chosen.
//!
//! The first statement returns numbers only, so choosing passages for thousands of documents never
//! reads the text of a chunk nobody uses. Both statements carry the same scope and filter rules as
//! [`crate::db::search`]: a document outside the caller's stores or the request's filter gives no
//! row, whoever named it.
//!
//! Cost, measured on Postgres 19 with 1,024-dimension vectors, 1,700-character chunks, five vectors
//! and twelve terms, everything in memory: 20 to 35 µs a chunk. 4,000 documents of 5 chunks are
//! under a second of database time and some 180,000 page reads; the caller splits them over a few
//! concurrent statements. Pages that must come from disk cost more; that was not measured.

use std::time::Duration;

use pgvector::Vector;
use sqlx::PgPool;
use sqlx::types::Json;
use uuid::Uuid;

use super::search::{ChunkFilter, Owners};
use crate::error::Result;

/// Chunks compared per document, in reading order. Beyond it only a chunk the caller names is
/// compared, and [`ChunkMatch::cut`] says so. It bounds a statement: 500 documents of this size are
/// 5 to 9 s of work, inside the default statement timeout.
pub const MAX_CHUNKS: i32 = 512;
/// Terms one statement can report: the bits of a non-negative `bigint`.
pub const MAX_TERMS: usize = 63;

/// The chunk vector as the comparison reads it, and the operand it is compared with. This is the
/// only place that knows the column; it works for `vector` and for `halfvec` alike. The full-length
/// `subvector` (1024 is [`crate::vecmath::DIM`]) is a copy in memory: without it every comparison
/// reads the stored vector again, which measured twice as slow with five vectors.
macro_rules! chunk_vector {
    () => {
        "subvector(c.embedding, 1, 1024)"
    };
}

/// Who may read what: `$2` stores, `$3` owners, `$4`-`$7` the request's [`ChunkFilter`].
macro_rules! in_scope {
    () => {
        "d.store_id = ANY($2) AND s.tenant = ANY($3) \
         AND ($4::text[] IS NULL OR d.source_id = ANY($4)) \
         AND ($5::jsonb IS NULL OR d.metadata @> $5) \
         AND ($6::text[] IS NULL OR d.source = ANY($6)) \
         AND NOT (c.id = ANY($7))"
    };
}

// `$8` the chunks named by the caller, `$9` MAX_CHUNKS, `$10` the query vectors, `$11` the terms.
// `OFFSET 0` keeps the planner from inlining `x`, which would undo the in-memory copies. A term is
// matched as a phrase, so an identifier Postgres splits ("PORT-4821") matches as a whole; a bare
// number also matches the signed form Postgres makes of a number behind a hyphen.
const MATCH_SQL: &str = concat!(
    "SELECT c.document_id AS document, c.id AS chunk, c.ord, \
            ARRAY(SELECT (x.embedding <=> q.v)::real \
                  FROM unnest($10::vector[]) WITH ORDINALITY AS q(v, n) ORDER BY q.n) AS distances, \
            (SELECT coalesce(bit_or(1::bigint << (t.n - 1)::int), 0) \
             FROM unnest(terms.q) WITH ORDINALITY AS t(q, n) WHERE x.words @@ t.q) AS terms, \
            (c.ord = $9 - 1 AND EXISTS (SELECT 1 FROM chunks m \
                                        WHERE m.document_id = d.id AND m.ord >= $9)) AS cut \
     FROM documents d JOIN stores s ON s.id = d.store_id \
     CROSS JOIN LATERAL ( \
         SELECT id, document_id, ord, embedding, tsv_english FROM chunks \
         WHERE document_id = d.id AND ord < $9 \
         UNION ALL \
         SELECT id, document_id, ord, embedding, tsv_english FROM chunks \
         WHERE document_id = d.id AND ord >= $9 AND id = ANY($8)) c \
     CROSS JOIN LATERAL (SELECT ",
    chunk_vector!(),
    " AS embedding, c.tsv_english || ''::tsvector AS words OFFSET 0) x \
     CROSS JOIN ( \
         SELECT array_agg(CASE WHEN t ~ '^[0-9]+$' \
                               THEN phraseto_tsquery('english', t) || phraseto_tsquery('english', '-' || t) \
                               ELSE phraseto_tsquery('english', t) END ORDER BY n) AS q \
         FROM unnest($11::text[]) WITH ORDINALITY AS u(t, n)) terms \
     WHERE d.id = ANY($1) AND ",
    in_scope!(),
    " ORDER BY c.document_id, c.ord, c.id"
);

const TEXT_SQL: &str = concat!(
    "SELECT c.id AS chunk, d.title, c.text \
     FROM chunks c JOIN documents d ON d.id = c.document_id JOIN stores s ON s.id = d.store_id \
     WHERE c.id = ANY($1) AND ",
    in_scope!()
);

/// What a caller may read. `leaves` is the authorised leaf set; `filter` only narrows it.
#[derive(Debug, Clone, Copy)]
pub struct Scope<'a> {
    pub owners: Owners,
    pub leaves: &'a [Uuid],
    pub filter: &'a ChunkFilter,
}

/// How one chunk compares with the question.
#[derive(Debug, Clone, PartialEq, sqlx::FromRow)]
pub struct ChunkMatch {
    pub document: Uuid,
    pub chunk: Uuid,
    /// Its place in the document.
    pub ord: i32,
    /// Cosine distance to each query vector, in their order.
    pub distances: Vec<f32>,
    /// Bit `i` is set when the chunk holds term `i`.
    pub terms: i64,
    /// Set on the last compared chunk of a document that has more of them.
    pub cut: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, sqlx::FromRow)]
pub struct ChunkBody {
    pub chunk: Uuid,
    /// The title of its document.
    pub title: Option<String>,
    pub text: String,
}

/// Compares the chunks of `documents` with every one of `vectors` and `terms` (at most
/// [`MAX_TERMS`]; later ones are ignored). `named` chunks are compared wherever they stand in their
/// document. A document that is out of scope, filtered out, gone or without chunks has no row. The
/// database stops the statement after `within`.
pub async fn match_chunks(
    pool: &PgPool,
    scope: Scope<'_>,
    documents: &[Uuid],
    named: &[Uuid],
    vectors: &[Vec<f32>],
    terms: &[String],
    within: Duration,
) -> Result<Vec<ChunkMatch>> {
    if documents.is_empty() || scope.leaves.is_empty() {
        return Ok(Vec::new());
    }
    let vectors: Vec<Vector> = vectors.iter().cloned().map(Vector::from).collect();
    let mut tx = super::begin_within(pool, within).await?;
    let rows = sqlx::query_as(MATCH_SQL)
        .bind(documents)
        .bind(scope.leaves)
        .bind(scope.owners.ids())
        .bind(scope.filter.source_ids.as_deref())
        .bind(scope.filter.metadata.as_ref().map(Json))
        .bind(scope.filter.sources.as_deref())
        .bind(scope.filter.exclude_chunks.as_slice())
        .bind(named)
        .bind(MAX_CHUNKS)
        .bind(vectors)
        .bind(&terms[..terms.len().min(MAX_TERMS)])
        .fetch_all(&mut *tx)
        .await?;
    tx.commit().await?;
    Ok(rows)
}

/// The text of `chunks`, in no particular order; a chunk out of scope has no row. The database stops
/// the statement after `within`.
pub async fn chunk_bodies(
    pool: &PgPool,
    scope: Scope<'_>,
    chunks: &[Uuid],
    within: Duration,
) -> Result<Vec<ChunkBody>> {
    if chunks.is_empty() || scope.leaves.is_empty() {
        return Ok(Vec::new());
    }
    let mut tx = super::begin_within(pool, within).await?;
    let rows = sqlx::query_as(TEXT_SQL)
        .bind(chunks)
        .bind(scope.leaves)
        .bind(scope.owners.ids())
        .bind(scope.filter.source_ids.as_deref())
        .bind(scope.filter.metadata.as_ref().map(Json))
        .bind(scope.filter.sources.as_deref())
        .bind(scope.filter.exclude_chunks.as_slice())
        .fetch_all(&mut *tx)
        .await?;
    tx.commit().await?;
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_copied_vector_has_every_dimension() {
        let dim = crate::vecmath::DIM;
        assert_eq!(chunk_vector!(), format!("subvector(c.embedding, 1, {dim})"));
        assert_eq!(MATCH_SQL.matches(chunk_vector!()).count(), 1);
    }
}
