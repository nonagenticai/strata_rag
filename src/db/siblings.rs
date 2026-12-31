//! Documents related to a document by origin (`document_origins`, migration 0050): its thread, its
//! parent item, its container. They need not resemble the question or each other, so no search over
//! text or vectors finds them.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use sqlx::types::Json;
use sqlx::types::chrono::{DateTime, Utc};
use uuid::Uuid;

use crate::db::search::{ChunkFilter, Owners};
use crate::error::Result;

/// How a sibling is related, closest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Relation {
    /// The same thread key.
    Thread,
    /// The document's parent item, another item of that parent, or an item of the document.
    Parent,
    /// The same container key.
    Container,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sibling {
    /// The given document this one is related to.
    pub of: Uuid,
    pub document: Uuid,
    pub relation: Relation,
    pub sequence: Option<i64>,
    pub origin_at: Option<DateTime<Utc>>,
}

// Every statement binds `$1` the given documents, `$2` the readable leaves, `$3` the owners, `$4`
// the siblings per document and `$5` / `$6` / `$7` the source_id, metadata and source filters.
//
// Siblings are the nearest ones on both sides of the document in the order (sequence, date, id),
// read by walking the index outwards from the document's own place in it: a container of 50,000
// documents costs the same as one of ten. The walk stops after 500 entries per side, which is only
// reached when the leaves or the filter reject nearly all of them.
macro_rules! base {
    () => {
        "WITH base AS (SELECT d.id, s.tenant, d.source_id, d.item_key, o.thread_key, \
           o.container_key, o.parent_item_key, o.parent_ref, \
           coalesce(o.seq_key, 9223372036854775807) AS seq_key, \
           coalesce(o.at_key, 'infinity'::timestamptz) AS at_key \
         FROM documents d JOIN stores s ON s.id = d.store_id \
         LEFT JOIN document_origins o ON o.document_id = d.id \
         WHERE d.id = ANY($1) AND d.store_id = ANY($2) AND s.tenant = ANY($3)) \
         SELECT b.id, m.document_id, o.sequence, o.origin_at FROM base b CROSS JOIN LATERAL ( \
         SELECT u.document_id, u.n FROM ("
    };
}
macro_rules! nearest {
    () => {
        ") u ORDER BY u.n, u.document_id LIMIT $4) m \
         LEFT JOIN document_origins o ON o.document_id = m.document_id ORDER BY b.id, m.n"
    };
}
macro_rules! filter {
    () => {
        " AND NOT (d.id = ANY($1)) \
         AND ($5::text[] IS NULL OR d.source_id = ANY($5)) \
         AND ($6::jsonb IS NULL OR d.metadata @> $6) \
         AND ($7::text[] IS NULL OR d.source = ANY($7))"
    };
}
/// One walk along an index: the entries matching `$same` that lie `$past` the document, in the
/// direction `$dir`. The inner limit counts index entries, the outer one readable documents; both
/// stop the scan early.
macro_rules! walk {
    ($same:literal, $past:literal, $dir:literal) => {
        concat!(
            "(SELECT o.document_id, row_number() OVER (ORDER BY o.seq_key",
            $dir,
            ", o.at_key",
            $dir,
            ", o.document_id",
            $dir,
            ") AS n FROM (SELECT o.document_id, o.store_id, o.seq_key, o.at_key \
             FROM document_origins o WHERE o.tenant = b.tenant AND ",
            $same,
            $past,
            " ORDER BY o.seq_key",
            $dir,
            ", o.at_key",
            $dir,
            ", o.document_id",
            $dir,
            " LIMIT 500) o JOIN documents d ON d.id = o.document_id \
             WHERE o.store_id = ANY($2)",
            filter!(),
            " ORDER BY o.seq_key",
            $dir,
            ", o.at_key",
            $dir,
            ", o.document_id",
            $dir,
            " LIMIT $4)"
        )
    };
}
macro_rules! both_ways {
    ($same:literal) => {
        concat!(
            walk!(
                $same,
                " AND (o.seq_key, o.at_key, o.document_id) > (b.seq_key, b.at_key, b.id)",
                ""
            ),
            " UNION ALL ",
            walk!(
                $same,
                " AND (o.seq_key, o.at_key, o.document_id) < (b.seq_key, b.at_key, b.id)",
                " DESC"
            )
        )
    };
}

const THREAD_SQL: &str = concat!(
    base!(),
    both_ways!("o.thread_key = b.thread_key"),
    nearest!()
);
const CONTAINER_SQL: &str = concat!(
    base!(),
    both_ways!("o.container_key = b.container_key"),
    nearest!()
);
// The parent item itself (found by its item key; it may have no origin of its own), the other
// items of that parent, and the items that name this document as their parent.
const PARENT_SQL: &str = concat!(
    base!(),
    "(SELECT d.id AS document_id, 0 AS n FROM documents d JOIN stores s ON s.id = d.store_id \
     WHERE d.store_id = ANY($2) AND s.tenant = b.tenant AND d.source_id = b.source_id \
       AND d.item_key = b.parent_item_key",
    filter!(),
    " LIMIT $4) UNION ALL ",
    both_ways!("o.parent_ref = b.parent_ref"),
    " UNION ALL ",
    walk!(
        "o.parent_ref = md5(b.source_id || chr(10) || b.item_key)",
        "",
        ""
    ),
    nearest!()
);

/// The given document, the related one, its sequence and its date.
type Row = (Uuid, Uuid, Option<i64>, Option<DateTime<Utc>>);

/// Up to `limit` related documents for each of `documents`: its thread first, then its parent
/// item's family, then its container, and within each the nearest in the order (sequence, date,
/// id). They are returned per given document, by relation and then in that order. The given
/// documents are never among them.
///
/// Scoped like the searches of [`crate::db::search`]: both ends lie in `leaves` and in a store of
/// one of `owners`, a sibling belongs to the same owner as its document, and it passes `filter`
/// (`exclude_chunks` names passages, not documents, and does not apply). The database stops the
/// statements after `within`.
pub async fn siblings(
    pool: &sqlx::PgPool,
    owners: impl Into<Owners>,
    leaves: &[Uuid],
    documents: &[Uuid],
    limit: usize,
    filter: &ChunkFilter,
    within: Duration,
) -> Result<Vec<Sibling>> {
    let started = Instant::now();
    let owners = owners.into().ids();
    let mut wanted: Vec<Uuid> = Vec::with_capacity(documents.len());
    for id in documents {
        if !wanted.contains(id) {
            wanted.push(*id);
        }
    }
    let mut found: HashMap<Uuid, Vec<Sibling>> = HashMap::new();
    let mut seen: HashSet<(Uuid, Uuid)> = HashSet::new();
    if wanted.is_empty() || leaves.is_empty() {
        return Ok(Vec::new());
    }
    let mut tx = pool.begin().await?;
    for (relation, sql) in [
        (Relation::Thread, THREAD_SQL),
        (Relation::Parent, PARENT_SQL),
        (Relation::Container, CONTAINER_SQL),
    ] {
        let open: Vec<Uuid> = wanted
            .iter()
            .copied()
            .filter(|d| found.get(d).map_or(0, Vec::len) < limit)
            .collect();
        if open.is_empty() {
            break;
        }
        super::stop_after(&mut tx, within.saturating_sub(started.elapsed())).await?;
        // `$1` also keeps the given documents out of the result, so all of them are bound; the
        // rows of a full one are dropped below.
        let rows: Vec<Row> = sqlx::query_as(sql)
            .bind(&wanted)
            .bind(leaves)
            .bind(&owners)
            .bind(i64::try_from(limit).unwrap_or(i64::MAX))
            .bind(filter.source_ids.as_deref())
            .bind(filter.metadata.as_ref().map(Json))
            .bind(filter.sources.as_deref())
            .fetch_all(&mut *tx)
            .await?;
        for (of, document, sequence, origin_at) in rows {
            let list = found.entry(of).or_default();
            if list.len() < limit && seen.insert((of, document)) {
                list.push(Sibling {
                    of,
                    document,
                    relation,
                    sequence,
                    origin_at,
                });
            }
        }
    }
    tx.commit().await?;
    let mut out = Vec::new();
    for id in wanted {
        let mut list = found.remove(&id).unwrap_or_default();
        list.sort_by_key(|s| {
            (
                s.relation,
                s.sequence.is_none(),
                s.sequence,
                s.origin_at.is_none(),
                s.origin_at,
                s.document,
            )
        });
        out.extend(list);
    }
    Ok(out)
}
