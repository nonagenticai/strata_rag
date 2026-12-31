//! `strata reembed` (spec §8.3): re-embed a tenant's whole tree with its CURRENT embed provider.
//!
//! A store records the model that made its vectors (`stores.embed_model`), and query / ingest /
//! re-describe refuse a tree in another model than the configured one (409
//! `embed_model_mismatch`). After a provider switch this is the way out: every chunk and every
//! store's `desc_vec` is embedded again, the content / profile rollups are recomputed from the new
//! vectors, and the tree is tagged with the new model, all in ONE transaction, so a query never
//! sees a tree half in one vector space and half in another.
//!
//! As in ingest, the vectors are computed BEFORE the transaction (no row lock is held during
//! inference). After a provider switch nothing can add to the tree meanwhile: every write into it is
//! refused with `embed_model_mismatch` while the stores still carry the old model. A tree
//! re-embedded in its own model does take writes: the final transaction compares each document with
//! what its vectors were made from, and one that was added, changed or renamed since is embedded by
//! another pass, at most [`REEMBED_MAX_PASSES`]. So are the stores: a leaf that was split or merged
//! meanwhile (`crate::layout`), a store added, deleted or described anew, a summary replaced. A
//! document that only moved to another leaf keeps its staged vectors. A tree that keeps changing
//! fails the run with a retryable conflict; the next run of the tree with the same provider goes on
//! with the vectors that one staged ([`Engine::reembed_tree_with`] can start afresh).
//!
//! Memory is bounded by one batch, whatever the tree holds: chunks are read and embedded `batch`
//! at a time (so are the documents' title and profile texts) and each batch of vectors is staged in `reembed_staging` (migration 0021) under the
//! ids of this tree and provider; the transaction then copies them into `chunks` `batch` rows per UPDATE. Only the
//! chunk and document ids (16 bytes each) and the store descriptions' vectors are held for the whole run.

use std::collections::{HashMap, HashSet};
use std::time::Duration;

use pgvector::Vector;
use sha2::{Digest, Sha256};
use sqlx::PgConnection;
use uuid::Uuid;

use crate::backfill::current_profile_text;
use crate::db::documents::{leading_text, made_from};
use crate::db::stores::{self, StoreRow};
use crate::db::{begin_within, stop_after};
use crate::engine::{Engine, desc_text};
use crate::error::{Result, StrataError};
use crate::inference::InferenceHandle;
use crate::ingest::title_embed_text;
use crate::tenant::Tenant;

/// Default `--batch`: chunk texts handed to the embed provider lane per call (the lane itself
/// splits them into `STRATA_BULK_EMBED_BATCH`-sized requests) and rows per UPDATE.
pub const DEFAULT_REEMBED_BATCH: usize = 256;

/// Passes, each followed by an attempt to switch the tree, before a run whose documents keep
/// changing gives up.
pub const REEMBED_MAX_PASSES: usize = 8;

/// What one statement over the whole tree may take. The pool's limit is for requests. The slowest
/// one adds up the vectors of every chunk: measured 9 s per million chunks, so ten million have
/// room to take six times as long.
const WHOLE_TREE_LIMIT: Duration = Duration::from_secs(10 * 60);

/// What the final transaction takes for one chunk or document, nearly all of it for the HNSW
/// indexes: measured 10 ms, for 20,000 chunks and 5,000 documents. Only for a warning.
const SWITCH_TIME_PER_ROW: Duration = Duration::from_millis(10);

/// The tenant's writes wait for the final transaction, and by default a statement may take this.
const WRITES_WAIT: Duration = Duration::from_secs(30);

/// The ids under which the three kinds of vectors of one tree from one provider are staged in
/// `reembed_staging`. A run finds there what an earlier one left. The provider is its endpoint
/// and the model asked of it, not only the name the vectors are recorded under: one that was
/// replaced under the same name makes other vectors. Vectors are used only while they
/// match the current rows, so two runs at once cannot spoil each other's result.
#[derive(Debug, Clone, Copy)]
struct Runs {
    chunks: Uuid,
    titles: Uuid,
    profiles: Uuid,
}

impl Runs {
    fn of(root: Uuid, model: &str, source: &str) -> Runs {
        let id = |kind: &str| {
            let digest = Sha256::digest(format!("{kind}\n{root}\n{model}\n{source}"));
            let mut bytes = [0u8; 16];
            bytes.copy_from_slice(&digest[..16]);
            Uuid::from_bytes(bytes)
        };
        Runs {
            chunks: id("chunks"),
            titles: id("titles"),
            profiles: id("profiles"),
        }
    }

    fn all(self) -> Vec<Uuid> {
        vec![self.chunks, self.titles, self.profiles]
    }
}

/// The stores of a tree and the texts embedded for them.
#[derive(Debug, PartialEq)]
struct Nodes {
    /// Every store with its depth (root = 0), in id order.
    members: Vec<(Uuid, i32)>,
    /// `desc_text` of each member, in the same order.
    descs: Vec<String>,
    /// `(id, store_id, text)` of every summary passage.
    summaries: Vec<(Uuid, Uuid, String)>,
}

impl Nodes {
    async fn read(conn: &mut PgConnection, tenant: Tenant, root: Uuid) -> Result<Self> {
        let mut members = stores::subtree(&mut *conn, tenant, root).await?;
        members.sort_unstable();
        let ids: Vec<Uuid> = members.iter().map(|(id, _)| *id).collect();
        let texts: Vec<(Uuid, String, String)> = sqlx::query_as(
            "SELECT id, name, description FROM stores WHERE id = ANY($1) ORDER BY id",
        )
        .bind(&ids)
        .fetch_all(&mut *conn)
        .await?;
        // two reads: a store deleted in between is not one of the tree
        members.retain(|(id, _)| texts.iter().any(|(t, _, _)| t == id));
        let summaries = sqlx::query_as(
            "SELECT id, store_id, text FROM store_summaries WHERE store_id = ANY($1) ORDER BY id",
        )
        .bind(&ids)
        .fetch_all(&mut *conn)
        .await?;
        Ok(Self {
            members,
            descs: texts.iter().map(|(_, n, d)| desc_text(n, d)).collect(),
            summaries,
        })
    }

    fn ids(&self) -> Vec<Uuid> {
        self.members.iter().map(|(id, _)| *id).collect()
    }
}

/// The vectors of store texts, kept over the passes so that a pass embeds only new ones.
#[derive(Default)]
struct NodeVectors {
    descs: HashMap<String, Vec<f32>>,
    summaries: HashMap<String, Vec<f32>>,
}

impl NodeVectors {
    async fn embed(&mut self, inf: &InferenceHandle, nodes: &Nodes, batch: usize) -> Result<()> {
        // desc_vec as create_store embeds it (query lane)
        let new = unembedded(nodes.descs.iter(), &self.descs);
        for part in new.chunks(batch) {
            let vecs = inf.embed_queries(part.to_vec()).await?;
            keep(&mut self.descs, part, vecs)?;
        }
        // Store summary passages are node-level vectors too; they must be re-embedded into the
        // new model or a multi-level query would compare them in the old vector space.
        let new = unembedded(nodes.summaries.iter().map(|(_, _, t)| t), &self.summaries);
        for part in new.chunks(batch) {
            let vecs = inf.embed(part.to_vec()).await?;
            keep(&mut self.summaries, part, vecs)?;
        }
        Ok(())
    }
}

fn unembedded<'a>(
    texts: impl Iterator<Item = &'a String>,
    known: &HashMap<String, Vec<f32>>,
) -> Vec<String> {
    let new: HashSet<&String> = texts.filter(|t| !known.contains_key(*t)).collect();
    new.into_iter().cloned().collect()
}

fn keep(
    known: &mut HashMap<String, Vec<f32>>,
    texts: &[String],
    vecs: Vec<Vec<f32>>,
) -> Result<()> {
    if vecs.len() != texts.len() {
        return Err(StrataError::Model(format!(
            "{} embeddings for {} store texts",
            vecs.len(),
            texts.len()
        )));
    }
    known.extend(texts.iter().cloned().zip(vecs));
    Ok(())
}

fn vector_for(known: &HashMap<String, Vec<f32>>, text: &str) -> Result<Vector> {
    let vec = known
        .get(text)
        .ok_or_else(|| StrataError::Model("a store text was not embedded".to_string()))?;
    Ok(Vector::from(vec.clone()))
}

/// The documents in `stores` without staged vectors of what they are now.
async fn pending_documents(
    conn: &mut PgConnection,
    stores: &[Uuid],
    runs: Runs,
) -> Result<Vec<Uuid>> {
    Ok(sqlx::query_scalar(concat!(
        "SELECT d.id FROM documents d \
         LEFT JOIN reembed_staging r ON r.run = $2 AND r.chunk_id = d.id \
         WHERE d.store_id = ANY($1) AND r.made_from IS DISTINCT FROM ",
        made_from!("d"),
        " ORDER BY d.id"
    ))
    .bind(stores)
    .bind(runs.profiles)
    .fetch_all(conn)
    .await?)
}

/// The chunks in `stores` without a staged vector. A chunk's text never changes under its id.
async fn pending_chunks(conn: &mut PgConnection, stores: &[Uuid], runs: Runs) -> Result<Vec<Uuid>> {
    Ok(sqlx::query_scalar(
        "SELECT c.id FROM chunks c WHERE c.store_id = ANY($1) AND NOT EXISTS ( \
           SELECT 1 FROM reembed_staging r WHERE r.run = $2 AND r.chunk_id = c.id) \
         ORDER BY c.id",
    )
    .bind(stores)
    .bind(runs.chunks)
    .fetch_all(conn)
    .await?)
}

/// The vector of every text that is there.
pub(crate) async fn embed_present(
    inf: &InferenceHandle,
    texts: Vec<Option<String>>,
) -> Result<Vec<Option<Vec<f32>>>> {
    let wanted: Vec<String> = texts.iter().flatten().cloned().collect();
    let expected = wanted.len();
    let vecs = if wanted.is_empty() {
        Vec::new()
    } else {
        inf.embed(wanted).await?
    };
    if vecs.len() != expected {
        return Err(StrataError::Model(format!(
            "{} embeddings for {expected} texts",
            vecs.len()
        )));
    }
    let mut vecs = vecs.into_iter();
    Ok(texts
        .iter()
        .map(|t| t.as_ref().and_then(|_| vecs.next()))
        .collect())
}

fn as_vectors(vecs: Vec<Option<Vec<f32>>>) -> Vec<Option<Vector>> {
    vecs.into_iter().map(|v| v.map(Vector::from)).collect()
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ReembedReport {
    pub root: Uuid,
    pub stores: usize,
    pub chunks: usize,
    pub embed_model: String,
}

/// `root` and every descendant among `rows`, each with its depth (root = 0).
pub(crate) fn subtree_depths(rows: &[StoreRow], root: Uuid) -> Vec<(Uuid, i32)> {
    let mut children: HashMap<Uuid, Vec<Uuid>> = HashMap::new();
    for r in rows {
        if let Some(p) = r.parent_id {
            children.entry(p).or_default().push(r.id);
        }
    }
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut stack = vec![(root, 0)];
    while let Some((id, depth)) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        out.push((id, depth));
        for c in children.get(&id).into_iter().flatten() {
            stack.push((*c, depth + 1));
        }
    }
    out
}

/// The tree kept changing, or its root is gone. Nothing was written; a fresh run starts from the
/// current rows, so it is retryable.
fn changed_meanwhile(what: String) -> StrataError {
    StrataError::Conflict {
        message: format!("{what} changed during the re-embed; nothing was written, run it again"),
        retryable: true,
    }
}

impl Engine {
    /// Re-embeds `tenant`'s tree under `root` (its root store: a subtree re-embedded below an
    /// ancestor in the old model would mix two vector spaces in that ancestor's rollup) with the
    /// tenant's current embed provider. `batch`: chunk texts per embed call and rows per UPDATE.
    pub async fn reembed_tree(
        &self,
        tenant: Tenant,
        root: Uuid,
        batch: usize,
    ) -> Result<ReembedReport> {
        self.reembed_tree_with(tenant, root, batch, false).await
    }

    /// [`Self::reembed_tree`]; `fresh` first drops the vectors that an unfinished run left, for a
    /// provider that makes other vectors now behind the same endpoint and model name.
    pub async fn reembed_tree_with(
        &self,
        tenant: Tenant,
        root: Uuid,
        batch: usize,
        fresh: bool,
    ) -> Result<ReembedReport> {
        if batch == 0 {
            return Err(StrataError::InvalidInput(
                "batch must be at least 1".to_string(),
            ));
        }
        let rows = stores::list_stores(&self.pool, tenant).await?;
        let root_row = rows
            .iter()
            .find(|r| r.id == root)
            .ok_or_else(|| StrataError::NotFound(format!("store {root}")))?;
        if root_row.parent_id.is_some() {
            return Err(StrataError::InvalidInput(format!(
                "store {root} is not a root: reembed re-embeds a whole tree, from its root"
            )));
        }
        // a published platform pack is frozen (checked again under the tree lock)
        crate::db::platform::assert_writable(&self.pool, root).await?;
        // the root's providers: its own store binding, else the tenant's
        let inf = self.inference_for(tenant, Some(root)).await?;
        let model = inf.embed_model_id()?.to_string();

        let runs = Runs::of(root, &model, inf.embed_source()?);
        if fresh {
            self.drop_staged(runs).await?;
        }
        // rows that no later run came to use
        let mut tx = begin_within(&self.pool, WHOLE_TREE_LIMIT).await?;
        sqlx::query("DELETE FROM reembed_staging WHERE created_at < now() - interval '7 days'")
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        let done = self
            .reembed_staged(tenant, root, batch, runs, &model, &inf)
            .await;
        // The transaction rolled back. A run that was only overtaken by writers is to be run again,
        // and then needs its vectors; after any other failure they go (best effort).
        if let Err(failed) = &done
            && !failed.is_retryable()
            && let Err(e) = self.drop_staged(runs).await
        {
            tracing::warn!(run = %runs.chunks, error = %e, "reembed: staged vectors not removed");
        }
        let (stores, chunks) = done?;
        self.cache.invalidate(tenant).await;
        Ok(ReembedReport {
            root,
            stores,
            chunks,
            embed_model: model,
        })
    }

    async fn drop_staged(&self, runs: Runs) -> Result<()> {
        let mut tx = begin_within(&self.pool, WHOLE_TREE_LIMIT).await?;
        sqlx::query("DELETE FROM reembed_staging WHERE run = ANY($1)")
            .bind(runs.all())
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok(())
    }

    /// The two phases of `reembed_tree`: embed and stage every document and chunk batch by batch,
    /// then one transaction that locks the tree and switches it to the staged vectors. Returns the
    /// number of stores and chunks re-embedded.
    async fn reembed_staged(
        &self,
        tenant: Tenant,
        root: Uuid,
        batch: usize,
        runs: Runs,
        model: &str,
        inf: &InferenceHandle,
    ) -> Result<(usize, usize)> {
        let mut vectors = NodeVectors::default();
        // What changes while a pass embeds is found under the locks and embedded by another pass,
        // with everything embedded so far kept.
        for pass in 1..=REEMBED_MAX_PASSES {
            let mut conn = self.pool.acquire().await?;
            let nodes = Nodes::read(&mut conn, tenant, root).await?;
            drop(conn);
            if nodes.members.is_empty() {
                return Err(changed_meanwhile(format!("store {root}")));
            }
            if pass == 1 {
                self.warn_of_long_switch(tenant, root, &nodes.ids()).await?;
            }
            vectors.embed(inf, &nodes, batch).await?;
            self.stage_pending(tenant, batch, runs, &nodes.ids(), inf)
                .await?;
            let switched = self
                .switch_tree(tenant, root, batch, runs, &nodes, &vectors, model)
                .await?;
            if let Some(chunks) = switched {
                return Ok((nodes.members.len(), chunks));
            }
            tracing::info!(%tenant, %root, pass, "reembed: the tree changed; embedding what is new");
        }
        Err(changed_meanwhile(format!("the documents under {root}")))
    }

    /// Warns, before anything is embedded, when the final transaction will hold the tree for longer
    /// than writes wait.
    async fn warn_of_long_switch(
        &self,
        tenant: Tenant,
        root: Uuid,
        member_ids: &[Uuid],
    ) -> Result<()> {
        let rows: i64 = sqlx::query_scalar(
            "SELECT (SELECT COALESCE(sum(content_chunks), 0)::bigint FROM stores \
                     WHERE id = ANY($1)) \
                  + (SELECT count(*) FROM documents WHERE store_id = ANY($1))",
        )
        .bind(member_ids)
        .fetch_one(&self.pool)
        .await?;
        let expected = SWITCH_TIME_PER_ROW.saturating_mul(u32::try_from(rows).unwrap_or(u32::MAX));
        if expected > WRITES_WAIT {
            tracing::warn!(
                %tenant,
                %root,
                rows,
                expected_seconds = expected.as_secs(),
                "reembed: the switch at the end locks the tree for about this long; meanwhile the \
                 tenant's writes wait and then fail"
            );
        }
        Ok(())
    }

    /// Embeds and stages, `batch` at a time, the documents and chunks of `member_ids` that `runs`
    /// has no current vectors of: in the first pass all of them, but for what an earlier run left.
    async fn stage_pending(
        &self,
        tenant: Tenant,
        batch: usize,
        runs: Runs,
        member_ids: &[Uuid],
        inf: &InferenceHandle,
    ) -> Result<()> {
        type Head = (Uuid, String, Option<String>, Option<String>, String, String);
        let mut tx = begin_within(&self.pool, WHOLE_TREE_LIMIT).await?;
        let documents = pending_documents(&mut tx, member_ids, runs).await?;
        let chunk_ids = pending_chunks(&mut tx, member_ids, runs).await?;
        tx.commit().await?;
        for ids in documents.chunks(batch) {
            let part: Vec<Head> = sqlx::query_as(concat!(
                "SELECT d.id, d.source, d.title, d.profile_text, ",
                leading_text!("d"),
                ", ",
                made_from!("d"),
                " FROM documents d WHERE d.id = ANY($1) ORDER BY d.id"
            ))
            .bind(ids)
            .fetch_all(&self.pool)
            .await?;
            let mut ids = Vec::with_capacity(part.len());
            let mut titles = Vec::with_capacity(part.len());
            let mut profiles = Vec::with_capacity(part.len());
            let mut made_from = Vec::with_capacity(part.len());
            for (id, source, title, profile, leading, from) in part {
                let title = title.as_deref();
                titles.push(title_embed_text(title, &source));
                profiles.push(current_profile_text(title, &source, profile, &leading));
                ids.push(id);
                made_from.push(from);
            }
            let title_vecs = as_vectors(embed_present(inf, titles).await?);
            let profile_vecs = as_vectors(embed_present(inf, profiles.clone()).await?);
            sqlx::query(
                "INSERT INTO reembed_staging (run, chunk_id, embedding, text, made_from) \
                 SELECT r.run, r.id, r.v, r.t, r.f FROM ( \
                   SELECT $1::uuid AS run, u.id, u.v, NULL AS t, u.f \
                   FROM unnest($3::uuid[], $4::vector[], $7::text[]) AS u(id, v, f) \
                   UNION ALL \
                   SELECT $2::uuid, u.id, u.v, u.t, u.f \
                   FROM unnest($3::uuid[], $5::vector[], $6::text[], $7::text[]) \
                     AS u(id, v, t, f)) r \
                 ON CONFLICT (run, chunk_id) DO UPDATE SET embedding = excluded.embedding, \
                   text = excluded.text, made_from = excluded.made_from",
            )
            .bind(runs.titles)
            .bind(runs.profiles)
            .bind(ids)
            .bind(title_vecs)
            .bind(profile_vecs)
            .bind(profiles)
            .bind(made_from)
            .execute(&self.pool)
            .await?;
        }
        let mut staged = 0usize;
        for ids in chunk_ids.chunks(batch) {
            // a chunk deleted since the id scan is simply not staged
            let part: Vec<(Uuid, String)> =
                sqlx::query_as("SELECT id, text FROM chunks WHERE id = ANY($1) ORDER BY id")
                    .bind(ids)
                    .fetch_all(&self.pool)
                    .await?;
            staged += part.len();
            let (ids, texts): (Vec<Uuid>, Vec<Option<String>>) =
                part.into_iter().map(|(id, text)| (id, Some(text))).unzip();
            let vecs = as_vectors(embed_present(inf, texts).await?);
            sqlx::query(
                "INSERT INTO reembed_staging (run, chunk_id, embedding) \
                 SELECT $1, u.id, u.v FROM unnest($2::uuid[], $3::vector[]) AS u(id, v) \
                 ON CONFLICT (run, chunk_id) DO NOTHING",
            )
            .bind(runs.chunks)
            .bind(ids)
            .bind(vecs)
            .execute(&self.pool)
            .await?;
            tracing::info!(
                %tenant,
                done = staged,
                total = chunk_ids.len(),
                "reembed: chunks embedded"
            );
        }
        Ok(())
    }

    /// The final transaction: the tree switches to the staged vectors and `model`. `None`, with
    /// nothing written, when a store, document or chunk was added or changed since it was staged.
    /// Otherwise the number of chunks written.
    #[allow(clippy::too_many_arguments)]
    async fn switch_tree(
        &self,
        tenant: Tenant,
        root: Uuid,
        batch: usize,
        runs: Runs,
        nodes: &Nodes,
        vectors: &NodeVectors,
        model: &str,
    ) -> Result<Option<usize>> {
        let member_ids = nodes.ids();
        // lock the tree child before parent (every writer's order), then write chunks, desc_vecs
        // and the model, then recompute the rollups bottom-up.
        let mut tx = self.pool.begin().await?;
        let depths: Vec<i32> = nodes.members.iter().map(|(_, d)| *d).collect();
        let locked: Vec<Uuid> = sqlx::query_scalar(
            "SELECT s.id FROM stores s \
             JOIN unnest($1::uuid[], $2::int4[]) AS t(id, depth) ON t.id = s.id \
             WHERE s.tenant = $3 \
             ORDER BY t.depth DESC, s.id \
             FOR UPDATE OF s",
        )
        .bind(member_ids.as_slice())
        .bind(depths.as_slice())
        .bind(tenant.id())
        .fetch_all(&mut *tx)
        .await?;
        crate::db::platform::assert_writable(&mut *tx, root).await?;
        // Every writer of a store or summary holds the store, and a new child holds its parent.
        if Nodes::read(&mut tx, tenant, root).await? != *nodes {
            tx.rollback().await?;
            return Ok(None);
        }
        // the wait for the locks had the pool's limit
        stop_after(&mut tx, WHOLE_TREE_LIMIT).await?;
        // Every writer of a document holds its leaf, so what is current now stays so.
        if !pending_documents(&mut tx, &member_ids, runs)
            .await?
            .is_empty()
            || !pending_chunks(&mut tx, &member_ids, runs).await?.is_empty()
        {
            tx.rollback().await?;
            return Ok(None);
        }
        // the staged vectors, `batch` rows per UPDATE (the id list is sorted: each batch is a
        // contiguous stretch of the staging table's primary key)
        let chunk_ids: Vec<Uuid> =
            sqlx::query_scalar("SELECT id FROM chunks WHERE store_id = ANY($1) ORDER BY id")
                .bind(member_ids.as_slice())
                .fetch_all(&mut *tx)
                .await?;
        let mut updated = 0u64;
        for ids in chunk_ids.chunks(batch) {
            updated += sqlx::query(
                "UPDATE chunks c SET embedding = r.embedding FROM reembed_staging r \
                 WHERE r.run = $1 AND r.chunk_id = ANY($2) AND c.id = r.chunk_id",
            )
            .bind(runs.chunks)
            .bind(ids)
            .execute(&mut *tx)
            .await?
            .rows_affected();
        }
        let updated = usize::try_from(updated).unwrap_or(usize::MAX);
        let documents: Vec<Uuid> =
            sqlx::query_scalar("SELECT id FROM documents WHERE store_id = ANY($1) ORDER BY id")
                .bind(member_ids.as_slice())
                .fetch_all(&mut *tx)
                .await?;
        let mut updated_documents = 0u64;
        for ids in documents.chunks(batch) {
            updated_documents += sqlx::query(
                "UPDATE documents d SET title_embedding = t.embedding, profile_text = p.text, \
                   profile_embedding = p.embedding::halfvec(1024) \
                 FROM reembed_staging t, reembed_staging p \
                 WHERE t.run = $1 AND p.run = $2 AND t.chunk_id = ANY($3) \
                   AND p.chunk_id = t.chunk_id AND d.id = t.chunk_id",
            )
            .bind(runs.titles)
            .bind(runs.profiles)
            .bind(ids)
            .execute(&mut *tx)
            .await?
            .rows_affected();
        }
        // no chunk or document of the tree may keep an old vector
        if updated != chunk_ids.len()
            || usize::try_from(updated_documents).unwrap_or(usize::MAX) != documents.len()
        {
            return Err(changed_meanwhile(format!(
                "the staged vectors of the tree under {root}"
            )));
        }
        for (id, desc) in member_ids.iter().zip(&nodes.descs) {
            sqlx::query(
                "UPDATE stores SET desc_vec = $2, embed_model = $3, updated_at = now() \
                 WHERE id = $1 AND tenant = $4",
            )
            .bind(id)
            .bind(vector_for(&vectors.descs, desc)?)
            .bind(model)
            .bind(tenant.id())
            .execute(&mut *tx)
            .await?;
        }
        for (id, _, text) in &nodes.summaries {
            sqlx::query(
                "UPDATE store_summaries SET embedding = $2, embed_model = $3, updated_at = now() \
                 WHERE id = $1",
            )
            .bind(id)
            .bind(vector_for(&vectors.summaries, text)?)
            .bind(model)
            .execute(&mut *tx)
            .await?;
        }
        // every vector changed: rebuild the leaves' running sums exactly, then the rollups
        // deepest first (a router aggregates its children's fresh content_vecs)
        stores::rebuild_content_sums(&mut tx, &member_ids).await?;
        for id in &locked {
            stores::recompute_node(&mut tx, tenant, *id, self.cfg.profile_alpha).await?;
        }
        sqlx::query("DELETE FROM reembed_staging WHERE run = ANY($1)")
            .bind(runs.all())
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok(Some(updated))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::stores::StoreKind;

    fn row(id: u128, parent: Option<u128>) -> StoreRow {
        StoreRow {
            id: Uuid::from_u128(id),
            tenant: Uuid::from_u128(99),
            parent_id: parent.map(Uuid::from_u128),
            kind: StoreKind::Router,
            name: format!("s{id}"),
            description: String::new(),
            desc_vec: Vec::new(),
            content_vec: None,
            profile_vec: Vec::new(),
            token_count: 0,
            chunk_count: 0,
            embed_model: "m".to_string(),
            managed: false,
            superseded_by: None,
        }
    }

    #[test]
    fn staged_vectors_belong_to_one_tree_model_and_provider() {
        let (a, b) = (Uuid::from_u128(1), Uuid::from_u128(2));
        let ids: Vec<Uuid> = [
            (a, "m", "http://one m"),
            (a, "m", "http://two m"),
            (a, "n", "http://one m"),
            (b, "m", "http://one m"),
        ]
        .into_iter()
        .flat_map(|(root, model, source)| Runs::of(root, model, source).all())
        .collect();
        assert_eq!(ids.iter().collect::<HashSet<_>>().len(), 12);
        assert_eq!(Runs::of(a, "m", "http://one m").all(), ids[..3]);
    }

    #[test]
    fn subtree_depths_walks_the_tree_only() {
        let rows = vec![
            row(1, None),
            row(2, Some(1)),
            row(3, Some(2)),
            row(4, Some(1)),
            row(5, None), // another root: not in 1's tree
            row(6, Some(5)),
        ];
        let mut got = subtree_depths(&rows, Uuid::from_u128(1));
        got.sort();
        let want: Vec<(Uuid, i32)> = [(1, 0), (2, 1), (3, 2), (4, 1)]
            .into_iter()
            .map(|(id, d)| (Uuid::from_u128(id), d))
            .collect();
        assert_eq!(got, want);
    }
}
