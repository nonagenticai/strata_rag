//! A tree changes its own layout: full leaves are split, small ones merged, and the descriptions of
//! the stores strata made follow their documents.
//!
//! **Moving.** A document moves with its id, chunks and vectors by one `UPDATE documents SET
//! store_id`; the triggers of migration 0061 carry `chunks`, `chunk_vectors`, `document_origins`
//! and the leaves' running sums along, and the change log tells the BM25 indexes. Nothing is
//! embedded. Every transaction that moves some holds the tenant's write lock and ends with a valid
//! tree and exact totals: a crash loses only the last one, and any statement of a search sees every
//! document exactly once. A search made of several statements can choose its leaves before a move and
//! read them after: [`Engine::query`] notices that by `stores.last_move`, searches once more, and
//! else says in its answer that something may be missing.
//!
//! **How long writers wait.** Each moved chunk enters the vector indexes again; a full leaf of
//! 2000 documents took 9 s in an index of 21,000 chunks. A split into neighbours therefore gives the
//! lock back every [`STEP`]: between two steps a document is in one leaf or the other, and both are
//! below the same router. A caller's leaf cannot be emptied in steps, because until it is empty it is
//! no router and its new leaves would lie outside it, where neither a search nor a delivery that
//! names it would look. That one transaction happens once in the life of such a leaf; a writer
//! that waits longer than its statement timeout gets a retryable conflict.
//!
//! **Whose store it is.** A caller holds the ids of the stores it created: it delivers to them,
//! searches them and binds providers to them. So such a leaf is split by becoming a router, with
//! its documents in new leaves below it: its id still means what it meant. The stores strata made
//! itself (`stores.managed`: those new leaves, and a built tree below its root) are split into
//! neighbours instead, which moves only the smaller part and keeps the tree flat until its router
//! has [`MAX_ROUTER_FANOUT`] children. Only those are merged and redescribed.
//!
//! **When.** A write that finds its leaf full splits it ([`Engine::make_room`], only with
//! `STRATA_SPLIT_FULL_LEAVES`), or someone asks for it. No timer does. A new document goes to the *nearest* leaf also when that one is full and
//! a farther one has room: filling the neighbours first would scatter a subject over the tree, and
//! after the split the nearest leaf does have room.
//!
//! **Where the cut goes.** Two-means over the document vectors (the mean of a document's chunk
//! vectors), then the cut nearest to it that leaves at least a quarter of the tokens on each side.
//!
//! **Descriptions.** A write only takes titles and vectors that are already there: a new leaf is
//! described by the titles nearest its centre, and its description vector is the centre itself
//! until [`Engine::refresh_descriptions`] embeds the words. That pass also renews the
//! descriptions of managed stores that changed since. No language model is called.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use pgvector::Vector;
use serde::Serialize;
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::db::stores::{self, NewStore, StoreKind, StoreRow};
use crate::engine::{Engine, desc_text};
use crate::error::{Result, StrataError};
use crate::hierarchy::{
    MAX_ROUTER_FANOUT, dot_f32, leaf_description, mean_normalized, router_description,
};
use crate::tenant::Tenant;
use crate::vecmath::DIM;

/// Documents moved per statement, so that none comes near the statement timeout: each chunk is
/// entered into the vector index again.
const MOVE_BATCH: usize = 64;
/// How many titles a leaf's description may choose from.
const DESCRIPTION_TITLES: i64 = 32;
/// Stores redescribed per pass.
const DESCRIBE_BATCH: i64 = 64;
/// How long one transaction of a split into neighbours moves documents before it commits.
const STEP: Duration = Duration::from_secs(2);
/// What one statement of a split or merge may take once it has its locks. Under the pool's limit a
/// slow disk could make every split of a full leaf, and so every write to it, fail for ever.
const MOVE_LIMIT: Duration = Duration::from_secs(600);

/// The room a write needs in `leaf`.
pub(crate) struct Room {
    pub leaf: Uuid,
    pub tokens: i64,
    /// The vector of a new document; `None` when a document of the leaf grows.
    pub vector: Option<Vec<f32>>,
    /// The embedding model of the write.
    pub model: String,
}

/// What `split_leaf` did.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SplitReport {
    /// The leaf that was split. A store a caller made is the router above the new leaves now.
    pub store_id: Uuid,
    /// The leaves that hold its documents now.
    pub leaves: Vec<Uuid>,
    /// Documents that changed leaf.
    pub moved: usize,
}

/// One merge: the documents of `from` are in `into`, and `from` is gone.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Merge {
    pub from: Uuid,
    pub into: Uuid,
    pub documents: usize,
}

enum Split {
    Done(SplitReport),
    /// Another writer changed the leaf first; the caller looks again.
    Changed,
    /// Nothing to divide.
    Whole,
}

struct DocVector {
    id: Uuid,
    tokens: i64,
    vector: Vec<f32>,
}

/// Rounds of two-means; it settles in a few.
const ROUNDS: usize = 20;

/// How much more each document belongs to one of the two subjects of a leaf than to the other. The
/// first centres are the document farthest from the middle and the one farthest from that, so the
/// same documents always give the same answer.
fn lean(docs: &[DocVector]) -> Vec<f32> {
    let all: Vec<&DocVector> = docs.iter().collect();
    let farthest = |from: &[f32]| {
        docs.iter()
            .min_by(|a, b| dot_f32(&a.vector, from).total_cmp(&dot_f32(&b.vector, from)))
            .map_or_else(Vec::new, |d| d.vector.clone())
    };
    let mut a = farthest(&centre(&all));
    let mut b = farthest(&a);
    let mut lean = Vec::new();
    for _ in 0..ROUNDS {
        let now: Vec<f32> = docs
            .iter()
            .map(|d| dot_f32(&d.vector, &a) - dot_f32(&d.vector, &b))
            .collect();
        if now == lean {
            break;
        }
        lean = now;
        let side = |first: bool| -> Vec<&DocVector> {
            let of = docs.iter().zip(&lean).filter(|(_, l)| (**l > 0.0) == first);
            of.map(|(d, _)| d).collect()
        };
        let (first, second) = (side(true), side(false));
        if first.is_empty() || second.is_empty() {
            break; // all alike
        }
        (a, b) = (centre(&first), centre(&second));
    }
    lean
}

/// For each document whether it goes to the second half. Needs at least two documents.
fn halves(docs: &[DocVector]) -> Vec<bool> {
    let lean = lean(docs);
    let mut order: Vec<usize> = (0..docs.len()).collect();
    order.sort_by(|&x, &y| lean[y].total_cmp(&lean[x]).then(x.cmp(&y)));
    // documents that are all alike lean nowhere, and are divided by size alone
    let natural = lean.iter().filter(|l| **l > 0.0).count();
    let total: i64 = docs.iter().map(|d| d.tokens).sum();
    // cutting before position k: (is the smaller side too small, distance to the best cut)
    let mut best = (true, i64::MAX, 1);
    let mut left = 0;
    for k in 1..docs.len() {
        left += docs[order[k - 1]].tokens;
        let smaller = left.min(total - left);
        let lopsided = smaller < total / 4;
        let distance = if lopsided || natural == 0 {
            total - 2 * smaller
        } else {
            k.abs_diff(natural) as i64
        };
        best = best.min((lopsided, distance, k));
    }
    let mut second = vec![false; docs.len()];
    for &i in &order[best.2..] {
        second[i] = true;
    }
    second
}

async fn document_vectors(conn: &mut PgConnection, leaf: Uuid) -> Result<Vec<DocVector>> {
    let rows: Vec<(Uuid, i32, Option<Vector>)> = sqlx::query_as(
        "SELECT d.id, d.token_count, avg(c.embedding) \
         FROM documents d LEFT JOIN chunks c ON c.document_id = d.id \
         WHERE d.store_id = $1 GROUP BY d.id, d.token_count ORDER BY d.id",
    )
    .bind(leaf)
    .fetch_all(&mut *conn)
    .await?;
    Ok(rows
        .into_iter()
        .map(|(id, tokens, mean)| {
            let mut vector = mean.map_or_else(|| vec![0.0; DIM], |v| v.to_vec());
            crate::vecmath::l2_normalize(&mut vector);
            DocVector {
                id,
                tokens: i64::from(tokens),
                vector,
            }
        })
        .collect())
}

fn centre(docs: &[&DocVector]) -> Vec<f32> {
    let vectors: Vec<&[f32]> = docs.iter().map(|d| d.vector.as_slice()).collect();
    mean_normalized(&vectors)
}

/// Moves the first documents of `ids` from one leaf to another, all of them or, with `until`, as many
/// as the time allows and at least one batch. Returns how many.
async fn move_documents(
    conn: &mut PgConnection,
    ids: &[Uuid],
    from: Uuid,
    to: Uuid,
    until: Option<Instant>,
) -> Result<usize> {
    let mut moved = 0;
    for batch in ids.chunks(MOVE_BATCH) {
        if moved > 0 && until.is_some_and(|end| Instant::now() >= end) {
            break;
        }
        sqlx::query("UPDATE documents SET store_id = $1 WHERE id = ANY($2)")
            .bind(to)
            .bind(batch)
            .execute(&mut *conn)
            .await?;
        moved += batch.len();
    }
    stores::note_origin(conn, from, to).await?;
    Ok(moved)
}

/// Goes on with a split into neighbours whose first transaction moved a part of `ids`: one
/// transaction per [`STEP`], with the tenant's other writers in between. It looks at everything
/// again each time and stops when the leaves are no longer what the split left; the tree is valid
/// wherever it stops. Returns how many documents it moved.
async fn move_rest(
    pool: &PgPool,
    tenant: Tenant,
    from: Uuid,
    to: Uuid,
    ids: &[Uuid],
    cap: i64,
    alpha: f32,
) -> Result<usize> {
    let mut moved = 0;
    loop {
        let mut tx = pool.begin().await?;
        stores::lock_tenant_writes(&mut tx, tenant).await?;
        stores::lock_stores(&mut tx, tenant, &[from, to]).await?;
        let mut leaves = Vec::new();
        for id in [from, to] {
            match stores::get_store(&mut tx, tenant, id).await {
                Ok(leaf) if leaf.kind == StoreKind::Leaf => leaves.push(leaf),
                Ok(_) | Err(StrataError::NotFound(_)) => return Ok(moved),
                Err(e) => return Err(e),
            }
        }
        if leaves[0].parent_id != leaves[1].parent_id
            || leaves[0].embed_model != leaves[1].embed_model
        {
            return Ok(moved);
        }
        crate::db::platform::assert_writable(&mut *tx, from).await?;
        crate::db::stop_after(&mut tx, MOVE_LIMIT).await?;
        let left: Vec<(Uuid, i32)> = sqlx::query_as(
            "SELECT id, token_count FROM documents WHERE id = ANY($1) AND store_id = $2 \
             ORDER BY id",
        )
        .bind(ids)
        .bind(from)
        .fetch_all(&mut *tx)
        .await?;
        // writes may have filled the new leaf in the meantime
        let mut room = cap - leaves[1].token_count;
        let fit: Vec<Uuid> = left
            .iter()
            .take_while(|(_, tokens)| {
                room -= i64::from(*tokens);
                room >= 0
            })
            .map(|(id, _)| *id)
            .collect();
        if fit.is_empty() {
            return Ok(moved);
        }
        let step = move_documents(&mut tx, &fit, from, to, Some(Instant::now() + STEP)).await?;
        finish(&mut tx, tenant, &[from, to], &[], alpha).await?;
        tx.commit().await?;
        moved += step;
        if step == left.len() {
            return Ok(moved);
        }
    }
}

/// A new, empty leaf of strata's own under `parent`, in its embedding model. `centre` stands in for
/// the vector of its description until that is embedded.
pub(crate) async fn open_leaf(
    conn: &mut PgConnection,
    tenant: Tenant,
    parent: &StoreRow,
    centre: &[f32],
) -> Result<Uuid> {
    insert_leaf(conn, tenant, Some(parent.id), &parent.embed_model, centre).await
}

async fn insert_leaf(
    conn: &mut PgConnection,
    tenant: Tenant,
    parent_id: Option<Uuid>,
    embed_model: &str,
    centre: &[f32],
) -> Result<Uuid> {
    let new = NewStore {
        parent_id,
        kind: StoreKind::Leaf,
        // names are unique among siblings; the random half of a fresh id is
        name: format!("leaf-{}", &Uuid::now_v7().simple().to_string()[16..]),
        description: String::new(),
    };
    let leaf = stores::insert_store(conn, tenant, &new, centre, embed_model).await?;
    sqlx::query("UPDATE stores SET managed = true WHERE id = $1")
        .bind(leaf.id)
        .execute(&mut *conn)
        .await?;
    Ok(leaf.id)
}

/// The words for a leaf's description: how many documents it holds, and the titles nearest its
/// `centre`.
async fn describe_leaf(conn: &mut PgConnection, leaf: Uuid, centre: &[f32]) -> Result<String> {
    let count: i64 = sqlx::query_scalar("SELECT count(*) FROM documents WHERE store_id = $1")
        .bind(leaf)
        .fetch_one(&mut *conn)
        .await?;
    // `+ 0` keeps the planner off the vector index, which finds the nearest titles of all leaves
    // and may return none of this one
    let titles: Vec<String> = sqlx::query_scalar(
        "SELECT COALESCE(title, source) FROM documents WHERE store_id = $1 \
         ORDER BY (title_embedding <=> $2) + 0 NULLS LAST, id LIMIT $3",
    )
    .bind(leaf)
    .bind(Vector::from(centre.to_vec()))
    .bind(DESCRIPTION_TITLES)
    .fetch_all(&mut *conn)
    .await?;
    Ok(leaf_description(count, &titles))
}

/// Describes a managed leaf whose documents just changed, without embedding anything:
/// `described_at` stays empty, which asks `refresh_descriptions` for the real vector.
async fn sketch_leaf(conn: &mut PgConnection, leaf: Uuid, centre: &[f32]) -> Result<()> {
    let description = describe_leaf(conn, leaf, centre).await?;
    sqlx::query(
        "UPDATE stores SET description = $2, desc_vec = $3, described_at = NULL WHERE id = $1",
    )
    .bind(leaf)
    .bind(description)
    .bind(Vector::from(centre.to_vec()))
    .execute(&mut *conn)
    .await?;
    Ok(())
}

/// A query may choose its leaves by their generated passages, so a new leaf starts with those of
/// the leaf its documents came from. They are dated long ago: the next summary pass rewrites them.
async fn copy_passages(conn: &mut PgConnection, from: Uuid, to: Uuid) -> Result<()> {
    sqlx::query(
        "INSERT INTO store_summaries \
           (id, store_id, kind, ord, text, embedding, embed_model, source_digest, updated_at) \
         SELECT uuidv7(), $2, kind, ord, text, embedding, embed_model, source_digest, \
                to_timestamp(0) \
         FROM store_summaries WHERE store_id = $1 AND source_digest IS NOT NULL",
    )
    .bind(from)
    .bind(to)
    .execute(&mut *conn)
    .await?;
    Ok(())
}

async fn split(
    pool: PgPool,
    tenant: Tenant,
    leaf_id: Uuid,
    room: Option<Room>,
    cap: i64,
    alpha: f32,
) -> Result<Split> {
    let mut tx = pool.begin().await?;
    stores::lock_tenant_writes(&mut tx, tenant).await?;
    let leaf = match stores::get_store_for_update(&mut tx, tenant, leaf_id).await {
        Ok(leaf) => leaf,
        Err(StrataError::NotFound(_)) => return Ok(Split::Changed),
        Err(e) => return Err(e),
    };
    if leaf.kind == StoreKind::Router
        || room
            .as_ref()
            // of another model by now: the write is refused, and its vector fits nowhere here
            .is_some_and(|r| leaf.token_count + r.tokens <= cap || r.model != leaf.embed_model)
    {
        return Ok(Split::Changed);
    }
    crate::db::platform::assert_writable(&mut *tx, leaf_id).await?;
    crate::db::stop_after(&mut tx, MOVE_LIMIT).await?;
    let docs = document_vectors(&mut tx, leaf_id).await?;
    // A document larger than half a leaf may fit in neither half: it gets a leaf of its own.
    let newcomer = room
        .filter(|r| docs.len() == 1 || r.tokens > cap / 2)
        .and_then(|r| r.vector);
    if docs.is_empty() || (docs.len() == 1 && newcomer.is_none()) {
        return Ok(Split::Whole);
    }
    let (docs, second) = if newcomer.is_some() {
        let none = vec![false; docs.len()];
        (docs, none)
    } else {
        // a second of arithmetic for a leaf of thousands of documents
        tokio::task::spawn_blocking(move || {
            let second = halves(&docs);
            (docs, second)
        })
        .await
        .map_err(|e| StrataError::Model(format!("the split of a leaf stopped: {e}")))?
    };
    let side = |which: bool| -> Vec<&DocVector> {
        docs.iter()
            .zip(&second)
            .filter(|(_, s)| **s == which)
            .map(|(d, _)| d)
            .collect()
    };
    let tokens = |docs: &[&DocVector]| docs.iter().map(|d| d.tokens).sum::<i64>();
    let ids = |docs: &[&DocVector]| docs.iter().map(|d| d.id).collect::<Vec<_>>();
    let (mut larger, mut smaller) = (side(false), side(true));
    if tokens(&smaller) > tokens(&larger) {
        std::mem::swap(&mut larger, &mut smaller);
    }
    let larger_centre = centre(&larger);
    let smaller_centre = newcomer.unwrap_or_else(|| centre(&smaller));
    let model = leaf.embed_model.as_str();

    let beside = match leaf.parent_id {
        Some(parent) => {
            stores::is_managed(&mut tx, leaf_id).await?
                && stores::child_count(&mut tx, parent).await? < i64::from(MAX_ROUTER_FANOUT)
        }
        None => false,
    };
    // Below the leaf: it is no router until it is empty, so its new leaves begin as its siblings.
    let kept = if beside {
        leaf_id
    } else {
        insert_leaf(&mut tx, tenant, leaf.parent_id, model, &larger_centre).await?
    };
    let opened = insert_leaf(&mut tx, tenant, leaf.parent_id, model, &smaller_centre).await?;
    let leaves = vec![kept, opened];
    let smaller = ids(&smaller);
    let until = beside.then(|| Instant::now() + STEP);
    let mut moved = move_documents(&mut tx, &smaller, leaf_id, opened, until).await?;
    copy_passages(&mut tx, leaf_id, opened).await?;
    if !beside {
        moved += move_documents(&mut tx, &ids(&larger), leaf_id, kept, None).await?;
        copy_passages(&mut tx, leaf_id, kept).await?;
        sqlx::query(
            "UPDATE stores SET kind = 'router', content_sum = NULL, content_chunks = 0, \
                    content_tokens = 0, described_at = NULL WHERE id = $1",
        )
        .bind(leaf_id)
        .execute(&mut *tx)
        .await?;
        sqlx::query("UPDATE stores SET parent_id = $1 WHERE id = ANY($2)")
            .bind(leaf_id)
            .bind(&leaves)
            .execute(&mut *tx)
            .await?;
    }
    sketch_leaf(&mut tx, kept, &larger_centre).await?;
    sketch_leaf(&mut tx, opened, &smaller_centre).await?;
    finish(&mut tx, tenant, &leaves, &[leaf_id], alpha).await?;
    tx.commit().await?;
    let rest = &smaller[moved.min(smaller.len())..];
    if !rest.is_empty() {
        match move_rest(&pool, tenant, leaf_id, opened, rest, cap, alpha).await {
            Ok(more) => moved += more,
            // what is committed is a valid, if lopsided, split
            Err(e) => {
                tracing::warn!(%tenant, store = %leaf_id, error = %e, "a split stopped early")
            }
        }
    }
    tracing::info!(%tenant, store = %leaf_id, ?leaves, moved, "leaf split");
    Ok(Split::Done(SplitReport {
        store_id: leaf_id,
        leaves,
        moved,
    }))
}

/// The end of every transaction that moved documents, into or out of `leaves` and out of `left`. The
/// triggers add and subtract; summing the chunks again leaves no rounding behind.
async fn finish(
    conn: &mut PgConnection,
    tenant: Tenant,
    leaves: &[Uuid],
    left: &[Uuid],
    alpha: f32,
) -> Result<()> {
    stores::rebuild_content_sums(conn, leaves).await?;
    stores::recompute_all(conn, tenant, leaves, alpha).await?;
    stores::count_move(conn, tenant, &[leaves, left].concat()).await
}

#[derive(sqlx::FromRow)]
struct SmallLeaf {
    id: Uuid,
    parent_id: Uuid,
    token_count: i64,
    centre: Vector,
}

/// The next two neighbours to join: the smallest leaf that has a partner, and of its partners the
/// one nearest in content. Together they stay below three quarters of a leaf, so that the next
/// writes do not split them again.
fn next_merge(
    leaves: &[SmallLeaf],
    cap: i64,
    skip: &HashSet<(Uuid, Uuid)>,
) -> Option<(Uuid, Uuid)> {
    let mut by_size: Vec<&SmallLeaf> = leaves.iter().filter(|l| l.token_count < cap / 4).collect();
    by_size.sort_by_key(|l| (l.token_count, l.id));
    by_size.into_iter().find_map(|from| {
        let near = |l: &SmallLeaf| dot_f32(l.centre.as_slice(), from.centre.as_slice());
        leaves
            .iter()
            .filter(|into| {
                into.id != from.id
                    && into.parent_id == from.parent_id
                    && into.token_count + from.token_count <= cap / 4 * 3
                    && !skip.contains(&(from.id, into.id))
            })
            .max_by(|a, b| near(a).total_cmp(&near(b)).then(b.id.cmp(&a.id)))
            .map(|into| (from.id, into.id))
    })
}

impl Engine {
    /// Splits the leaf a write found full. `false`: it cannot be split, so the write fails.
    ///
    /// In a task of its own: a client that stops waiting takes its write back, but not the split,
    /// so the next attempt finds the room.
    pub(crate) async fn make_room(&self, tenant: Tenant, room: Room) -> Result<bool> {
        let leaf = room.leaf;
        Ok(!matches!(
            self.split(tenant, leaf, Some(room)).await?,
            Split::Whole
        ))
    }

    async fn split(&self, tenant: Tenant, leaf: Uuid, room: Option<Room>) -> Result<Split> {
        let done = tokio::spawn(split(
            self.pool.clone(),
            tenant,
            leaf,
            room,
            self.cfg.leaf_max_tokens,
            self.cfg.profile_alpha,
        ))
        .await
        .map_err(|e| StrataError::Model(format!("the split of a leaf stopped: {e}")))??;
        self.cache.invalidate(tenant).await;
        Ok(done)
    }

    /// Splits leaf `store_id` now (`POST /api/stores/{id}/split`), whatever it holds.
    pub async fn split_leaf(&self, tenant: Tenant, store_id: Uuid) -> Result<SplitReport> {
        let mut conn = self.pool.acquire().await?;
        let store = stores::get_store(&mut conn, tenant, store_id).await?;
        drop(conn);
        if store.kind == StoreKind::Router {
            return Err(StrataError::InvalidTarget(format!(
                "store {store_id} is a router; only a leaf can be split"
            )));
        }
        match self.split(tenant, store_id, None).await? {
            Split::Done(report) => Ok(report),
            Split::Changed => Err(StrataError::Conflict {
                message: format!("store {store_id} was changed concurrently; retry the request"),
                retryable: true,
            }),
            Split::Whole => Err(StrataError::Conflict {
                message: format!("store {store_id} holds fewer than two documents"),
                retryable: false,
            }),
        }
    }

    /// Merges small neighbouring leaves below `store_id` (`POST /api/stores/{id}/merge`), a pair at
    /// a time, each in its own transaction. Only leaves strata made, because a merged leaf's id is
    /// gone. Two leaves that hold the same item, or the same text without an item key, stay apart.
    pub async fn merge_leaves(&self, tenant: Tenant, store_id: Uuid) -> Result<Vec<Merge>> {
        let mut merged = Vec::new();
        let mut skip = HashSet::new();
        loop {
            let next =
                crate::db::retry_once(|| self.merge_next(tenant, store_id, skip.clone())).await?;
            match next {
                None => break,
                Some(Ok(merge)) => {
                    merged.push(merge);
                    self.cache.invalidate(tenant).await;
                }
                Some(Err(pair)) => {
                    skip.insert(pair);
                }
            }
        }
        Ok(merged)
    }

    /// One merge below `root`; `Err` names a pair that must stay apart, `None` ends the work.
    async fn merge_next(
        &self,
        tenant: Tenant,
        root: Uuid,
        skip: HashSet<(Uuid, Uuid)>,
    ) -> Result<Option<std::result::Result<Merge, (Uuid, Uuid)>>> {
        let mut tx = self.pool.begin().await?;
        stores::lock_tenant_writes(&mut tx, tenant).await?;
        stores::get_store(&mut tx, tenant, root).await?;
        crate::db::platform::assert_writable(&mut *tx, root).await?;
        // a leaf with a provider of its own, or one a running job still names, is left alone
        let leaves: Vec<SmallLeaf> = sqlx::query_as(
            "WITH RECURSIVE sub (id) AS ( \
                 SELECT id FROM stores WHERE id = $1 \
                 UNION ALL \
                 SELECT s.id FROM stores s JOIN sub ON s.parent_id = sub.id) \
             SELECT s.id, s.parent_id, s.token_count, COALESCE(s.content_vec, s.desc_vec) AS centre \
             FROM stores s JOIN sub USING (id) \
             WHERE s.managed AND s.kind = 'leaf' AND s.parent_id IS NOT NULL AND s.id <> $1 \
               AND NOT EXISTS (SELECT 1 FROM store_providers p WHERE p.store = s.id) \
               AND NOT EXISTS (SELECT 1 FROM ingest_jobs j \
                               WHERE j.store_id = s.id AND j.state = 'running') \
             ORDER BY s.id",
        )
        .bind(root)
        .fetch_all(&mut *tx)
        .await?;
        let Some((from, into)) = next_merge(&leaves, self.cfg.leaf_max_tokens, &skip) else {
            return Ok(None);
        };
        stores::lock_stores(&mut tx, tenant, &[from, into]).await?;
        crate::db::stop_after(&mut tx, MOVE_LIMIT).await?;
        let twice: bool = sqlx::query_scalar(
            "SELECT EXISTS (SELECT 1 FROM documents a JOIN documents b \
               ON b.store_id = $2 AND a.item_key IS NOT DISTINCT FROM b.item_key \
              AND CASE WHEN a.item_key IS NULL THEN a.content_hash = b.content_hash \
                       ELSE a.source_id = b.source_id END \
             WHERE a.store_id = $1)",
        )
        .bind(from)
        .bind(into)
        .fetch_one(&mut *tx)
        .await?;
        if twice {
            return Ok(Some(Err((from, into))));
        }
        let ids: Vec<Uuid> =
            sqlx::query_scalar("SELECT id FROM documents WHERE store_id = $1 ORDER BY id")
                .bind(from)
                .fetch_all(&mut *tx)
                .await?;
        move_documents(&mut tx, &ids, from, into, None).await?;
        // A finished job would go with the leaf; `Engine::ingest_job` still finds it by the leaf's
        // old id.
        sqlx::query("UPDATE ingest_jobs SET store_id = $2 WHERE store_id = $1")
            .bind(from)
            .bind(into)
            .execute(&mut *tx)
            .await?;
        stores::delete_store(&mut tx, tenant, from, false).await?;
        let docs = document_vectors(&mut tx, into).await?;
        if !docs.is_empty() {
            let docs: Vec<&DocVector> = docs.iter().collect();
            sketch_leaf(&mut tx, into, &centre(&docs)).await?;
        }
        finish(&mut tx, tenant, &[into], &[], self.cfg.profile_alpha).await?;
        tx.commit().await?;
        tracing::info!(%tenant, %from, %into, documents = ids.len(), "leaves merged");
        Ok(Some(Ok(Merge {
            from,
            into,
            documents: ids.len(),
        })))
    }

    /// Makes the descriptions of managed stores right again: those a split or merge only sketched,
    /// and those whose content changed since they were made at least `min_age` ago. Leaves come
    /// before the routers that quote them. Returns how many were rewritten. A store that fails is
    /// logged and tried again on a later pass. Replaced trees and published packs stay as they are.
    pub async fn refresh_descriptions(&self, min_age: Duration) -> Result<usize> {
        let stale: Vec<(Uuid, Uuid)> = sqlx::query_as(
            "WITH RECURSIVE tree (id, depth) AS ( \
                 SELECT r.id, 0 FROM stores r \
                 WHERE r.parent_id IS NULL AND r.superseded_by IS NULL \
                   AND NOT EXISTS (SELECT 1 FROM platform_packs p \
                                   WHERE p.root_id = r.id AND p.published_at IS NOT NULL) \
                 UNION ALL \
                 SELECT s.id, tree.depth + 1 FROM stores s JOIN tree ON s.parent_id = tree.id) \
             SELECT s.id, s.tenant FROM stores s JOIN tree USING (id) \
             WHERE s.managed AND (s.described_at IS NULL \
                OR (s.updated_at > s.described_at \
                    AND s.described_at < now() - make_interval(secs => $1))) \
             ORDER BY tree.depth DESC, random() LIMIT $2",
        )
        .bind(min_age.as_secs_f64())
        .bind(DESCRIBE_BATCH)
        .fetch_all(&self.pool)
        .await?;
        let mut rewritten = 0;
        for (id, tenant) in stale {
            match self.redescribe(Tenant::new(tenant)?, id).await {
                Ok(true) => rewritten += 1,
                Ok(false) => {}
                Err(e) => tracing::warn!(store = %id, error = %e, "description not refreshed"),
            }
        }
        Ok(rewritten)
    }

    async fn redescribe(&self, tenant: Tenant, id: Uuid) -> Result<bool> {
        let mut conn = self.pool.acquire().await?;
        let store = stores::get_store(&mut conn, tenant, id).await?;
        // the text `updated_at` stands for; a write in between makes this pass void
        let (read_at, sketched): (
            sqlx::types::chrono::DateTime<sqlx::types::chrono::Utc>,
            bool,
        ) = sqlx::query_as("SELECT updated_at, described_at IS NULL FROM stores WHERE id = $1")
            .bind(id)
            .fetch_one(&mut *conn)
            .await?;
        let description = match store.kind {
            StoreKind::Leaf => {
                let centre = store.content_vec.as_ref().unwrap_or(&store.desc_vec);
                describe_leaf(&mut conn, id, centre).await?
            }
            StoreKind::Router => {
                drop(conn);
                let children =
                    crate::db::summaries::child_descriptions(&self.pool, tenant, id).await?;
                conn = self.pool.acquire().await?;
                router_description(&children)
            }
        };
        if !sketched && description == store.description {
            sqlx::query("UPDATE stores SET described_at = now() WHERE id = $1 AND updated_at = $2")
                .bind(id)
                .bind(read_at)
                .execute(&mut *conn)
                .await?;
            return Ok(false);
        }
        drop(conn);
        let inf = self.inference_for(tenant, Some(id)).await?;
        let model = inf.embed_model_id()?.to_string();
        let desc_vec = inf.embed_one(desc_text(&store.name, &description)).await?;

        let mut tx = self.pool.begin().await?;
        stores::lock_tenant_writes(&mut tx, tenant).await?;
        crate::db::platform::assert_writable(&mut *tx, id).await?;
        self.check_lineage_embed_model(&mut tx, id, &model).await?;
        let written = sqlx::query(
            "UPDATE stores SET description = $2, desc_vec = $3, described_at = now() \
             WHERE id = $1 AND managed AND updated_at = $4",
        )
        .bind(id)
        .bind(&description)
        .bind(Vector::from(desc_vec))
        .bind(read_at)
        .execute(&mut *tx)
        .await?
        .rows_affected();
        if written == 0 {
            return Ok(false);
        }
        // `updated_at` becomes this transaction's time too, so the store is not stale by itself
        stores::recompute_upwards(&mut tx, tenant, id, self.cfg.profile_alpha).await?;
        tx.commit().await?;
        self.cache.invalidate(tenant).await;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(id: u128, tokens: i64, axis: usize) -> DocVector {
        let mut vector = vec![0.01; DIM];
        vector[axis] = 1.0;
        crate::vecmath::l2_normalize(&mut vector);
        DocVector {
            id: Uuid::from_u128(id),
            tokens,
            vector,
        }
    }

    fn sizes(docs: &[DocVector], second: &[bool]) -> (i64, i64) {
        let of = |which| {
            let side = docs.iter().zip(second).filter(|(_, s)| **s == which);
            side.map(|(d, _)| d.tokens).sum()
        };
        (of(false), of(true))
    }

    #[test]
    fn two_subjects_are_parted_and_the_same_way_every_time() {
        let docs: Vec<DocVector> = (0..10).map(|i| doc(i, 10, (i % 2) as usize)).collect();
        let second = halves(&docs);
        for (i, s) in second.iter().enumerate() {
            assert_eq!(*s, second[i % 2], "document {i}");
        }
        assert_ne!(second[0], second[1]);
        assert_eq!(second, halves(&docs));
    }

    #[test]
    fn neither_half_is_a_sliver_whatever_the_documents() {
        // one stray document, equal documents, and one that is most of the leaf
        let stray: Vec<DocVector> = (0..20).map(|i| doc(i, 10, usize::from(i == 7))).collect();
        let (a, b) = sizes(&stray, &halves(&stray));
        assert!(a.min(b) >= 50, "{a} {b}");
        let equal: Vec<DocVector> = (0..8).map(|i| doc(i, 10, 0)).collect();
        assert_eq!(sizes(&equal, &halves(&equal)), (40, 40));
        let lump: Vec<DocVector> = (0..5)
            .map(|i| doc(i, if i == 2 { 900 } else { 10 }, 0))
            .collect();
        let (a, b) = sizes(&lump, &halves(&lump));
        assert!(a > 0 && b > 0);
        let pair = [doc(1, 1, 0), doc(2, 99, 0)];
        let (a, b) = sizes(&pair, &halves(&pair));
        assert_eq!(a.min(b), 1);
    }

    #[test]
    fn a_small_leaf_joins_its_nearest_neighbour_with_room() {
        let leaf = |id: u128, parent: u128, tokens: i64, axis: usize| SmallLeaf {
            id: Uuid::from_u128(id),
            parent_id: Uuid::from_u128(parent),
            token_count: tokens,
            centre: Vector::from(doc(id, 0, axis).vector),
        };
        let leaves = [
            leaf(1, 9, 5, 0),
            leaf(2, 9, 60, 1),
            leaf(3, 9, 40, 0),
            leaf(4, 9, 74, 0), // no room for five more
            leaf(5, 8, 10, 0), // another router's
        ];
        let pair = |a: u128, b: u128| (Uuid::from_u128(a), Uuid::from_u128(b));
        assert_eq!(next_merge(&leaves, 100, &HashSet::new()), Some(pair(1, 3)));
        let skip = HashSet::from([pair(1, 3)]);
        assert_eq!(next_merge(&leaves, 100, &skip), Some(pair(1, 2)));
        assert_eq!(next_merge(&leaves[1..], 100, &HashSet::new()), None);
    }
}
