//! `strata backfill-titles`: fills `documents.title_embedding` (migration 0036) for documents
//! ingested before title embeddings existed, or whose title vector was cleared by a title/source
//! change during a same-source re-delivery.
//!
//! Resumable and idempotent: only rows with `title_embedding IS NULL` are read and updated, in
//! keyset order per leaf, so a killed run leaves the finished rows done and a second run only sees
//! what is left. Each leaf is embedded with its own resolved provider (its store binding, else
//! the tenant's) and the tree's embed-model lineage is checked first, like ingest.

use pgvector::Vector;
use uuid::Uuid;

use crate::db::stores;
use crate::engine::Engine;
use crate::error::{Result, StrataError};
use crate::ingest::{profile_embed_text, title_embed_text};
use crate::reembed::subtree_depths;
use crate::tenant::Tenant;

/// Default `--batch-size`: documents embedded per provider call and per keyset page.
pub const DEFAULT_BACKFILL_BATCH: usize = 256;

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct BackfillReport {
    /// Documents whose title vector was written.
    pub documents: usize,
    /// Leaves with at least one document written.
    pub stores: usize,
    /// Documents whose title and source label are both blank: no text to embed, left NULL.
    pub skipped: usize,
}

impl Engine {
    /// Backfills `title_embedding` for `tenant`'s documents in `store`'s subtree (`None` = the
    /// whole tenant), `batch_size` documents per provider call. Only NULL vectors are touched.
    pub async fn backfill_titles(
        &self,
        tenant: Tenant,
        store: Option<Uuid>,
        batch_size: usize,
    ) -> Result<BackfillReport> {
        if batch_size == 0 {
            return Err(StrataError::InvalidInput(
                "batch_size must be at least 1".to_string(),
            ));
        }
        let rows = stores::list_stores(&self.pool, tenant).await?;
        let member_ids: Vec<Uuid> = match store {
            Some(root) => {
                if !rows.iter().any(|r| r.id == root) {
                    return Err(StrataError::NotFound(format!("store {root}")));
                }
                subtree_depths(&rows, root)
                    .into_iter()
                    .map(|(id, _)| id)
                    .collect()
            }
            None => rows.iter().map(|r| r.id).collect(),
        };
        if member_ids.is_empty() {
            return Ok(BackfillReport {
                documents: 0,
                stores: 0,
                skipped: 0,
            });
        }
        let batch_i64 = i64::try_from(batch_size).unwrap_or(i64::MAX);
        let leaves: Vec<Uuid> = sqlx::query_scalar(
            "SELECT DISTINCT d.store_id FROM documents d JOIN stores s ON s.id = d.store_id \
             WHERE d.title_embedding IS NULL AND s.tenant = $1 AND d.store_id = ANY($2) \
             ORDER BY d.store_id",
        )
        .bind(tenant.id())
        .bind(member_ids.as_slice())
        .fetch_all(&self.pool)
        .await?;

        let mut documents = 0usize;
        let mut stores_done = 0usize;
        let mut skipped = 0usize;
        for leaf in leaves {
            crate::db::platform::assert_writable(&self.pool, leaf).await?;
            let inf = self.inference_for(tenant, Some(leaf)).await?;
            {
                let mut conn = self.pool.acquire().await?;
                self.check_lineage_embed_model(&mut conn, leaf, inf.embed_model_id()?)
                    .await?;
            }
            let mut last: Option<Uuid> = None;
            let mut written_here = 0usize;
            loop {
                let batch: Vec<(Uuid, String, Option<String>)> = sqlx::query_as(
                    "SELECT id, source, title FROM documents \
                     WHERE store_id = $1 AND title_embedding IS NULL \
                       AND ($2::uuid IS NULL OR id > $2) \
                     ORDER BY id LIMIT $3",
                )
                .bind(leaf)
                .bind(last)
                .bind(batch_i64)
                .fetch_all(&self.pool)
                .await?;
                let Some(last_row) = batch.last() else {
                    break;
                };
                let n = batch.len();
                last = Some(last_row.0);
                let mut pending: Vec<(Uuid, String)> = Vec::new();
                for (id, source, title) in batch {
                    match title_embed_text(title.as_deref(), &source) {
                        Some(text) => pending.push((id, text)),
                        None => skipped += 1,
                    }
                }
                if !pending.is_empty() {
                    let vecs = inf
                        .embed(pending.iter().map(|(_, text)| text.clone()).collect())
                        .await?;
                    if vecs.len() != pending.len() {
                        return Err(StrataError::Model(format!(
                            "{} embeddings for {} document titles",
                            vecs.len(),
                            pending.len()
                        )));
                    }
                    for ((id, _), vec) in pending.into_iter().zip(vecs) {
                        let changed = sqlx::query(
                            "UPDATE documents SET title_embedding = $1 \
                             WHERE id = $2 AND title_embedding IS NULL",
                        )
                        .bind(Vector::from(vec))
                        .bind(id)
                        .execute(&self.pool)
                        .await?
                        .rows_affected();
                        let changed = usize::try_from(changed).unwrap_or(usize::MAX);
                        documents += changed;
                        written_here += changed;
                    }
                }
                if n < batch_size {
                    break;
                }
            }
            if written_here > 0 {
                stores_done += 1;
            }
        }
        Ok(BackfillReport {
            documents,
            stores: stores_done,
            skipped,
        })
    }

    /// Backfills `profile_text` and `profile_embedding` for `tenant`'s documents in `store`'s
    /// subtree (`None` = whole tenant): title + source + the document's leading chunks, embedded
    /// once per document. With `refresh = true` existing profile vectors are recomputed too;
    /// otherwise only NULL rows are touched. Resumable and idempotent.
    pub async fn backfill_profiles(
        &self,
        tenant: Tenant,
        store: Option<Uuid>,
        batch_size: usize,
        refresh: bool,
    ) -> Result<BackfillReport> {
        if batch_size == 0 {
            return Err(StrataError::InvalidInput(
                "batch_size must be at least 1".to_string(),
            ));
        }
        let rows = stores::list_stores(&self.pool, tenant).await?;
        let member_ids: Vec<Uuid> = match store {
            Some(root) => {
                if !rows.iter().any(|r| r.id == root) {
                    return Err(StrataError::NotFound(format!("store {root}")));
                }
                subtree_depths(&rows, root)
                    .into_iter()
                    .map(|(id, _)| id)
                    .collect()
            }
            None => rows.iter().map(|r| r.id).collect(),
        };
        if member_ids.is_empty() {
            return Ok(BackfillReport {
                documents: 0,
                stores: 0,
                skipped: 0,
            });
        }
        let batch_i64 = i64::try_from(batch_size).unwrap_or(i64::MAX);
        let leaves: Vec<Uuid> = sqlx::query_scalar(
            "SELECT DISTINCT d.store_id FROM documents d JOIN stores s ON s.id = d.store_id \
             WHERE ($2::bool OR d.profile_embedding IS NULL) AND s.tenant = $1 \
               AND d.store_id = ANY($3) ORDER BY d.store_id",
        )
        .bind(tenant.id())
        .bind(refresh)
        .bind(member_ids.as_slice())
        .fetch_all(&self.pool)
        .await?;
        let mut documents = 0usize;
        let mut stores_done = 0usize;
        let mut skipped = 0usize;
        for leaf in leaves {
            crate::db::platform::assert_writable(&self.pool, leaf).await?;
            let inf = self.inference_for(tenant, Some(leaf)).await?;
            {
                let mut conn = self.pool.acquire().await?;
                self.check_lineage_embed_model(&mut conn, leaf, inf.embed_model_id()?)
                    .await?;
            }
            let mut last: Option<Uuid> = None;
            let mut written_here = 0usize;
            loop {
                let batch: Vec<(Uuid, String, Option<String>, String)> = sqlx::query_as(
                    "SELECT d.id, d.source, d.title, COALESCE(( \
                        SELECT string_agg(c.text, ' ' ORDER BY c.ord) \
                        FROM (SELECT text, ord FROM chunks WHERE document_id = d.id \
                              ORDER BY ord, id LIMIT 4) c), '') \
                     FROM documents d WHERE d.store_id = $1 \
                       AND ($2::bool OR d.profile_embedding IS NULL) \
                       AND ($3::uuid IS NULL OR d.id > $3) \
                     ORDER BY d.id LIMIT $4",
                )
                .bind(leaf)
                .bind(refresh)
                .bind(last)
                .bind(batch_i64)
                .fetch_all(&self.pool)
                .await?;
                let Some(last_row) = batch.last() else {
                    break;
                };
                let n = batch.len();
                last = Some(last_row.0);
                let mut pending: Vec<(Uuid, String)> = Vec::new();
                for (id, source, title, body) in batch {
                    match profile_embed_text(title.as_deref(), &source, &body) {
                        Some(text) => pending.push((id, text)),
                        None => skipped += 1,
                    }
                }
                if !pending.is_empty() {
                    let vecs = inf
                        .embed(pending.iter().map(|(_, text)| text.clone()).collect())
                        .await?;
                    if vecs.len() != pending.len() {
                        return Err(StrataError::Model(format!(
                            "{} embeddings for {} document profiles",
                            vecs.len(),
                            pending.len()
                        )));
                    }
                    // One transaction per batch: 511k profile rows are written with ~1k
                    // commits rather than one fsync per document.
                    let mut tx = self.pool.begin().await?;
                    for ((id, text), vec) in pending.into_iter().zip(vecs) {
                        let query = if refresh {
                            "UPDATE documents SET profile_text = $1, profile_embedding = $2::halfvec WHERE id = $3"
                        } else {
                            "UPDATE documents SET profile_text = $1, profile_embedding = $2::halfvec WHERE id = $3 AND profile_embedding IS NULL"
                        };
                        let changed = sqlx::query(query)
                            .bind(&text)
                            .bind(Vector::from(vec))
                            .bind(id)
                            .execute(&mut *tx)
                            .await?
                            .rows_affected();
                        let changed = usize::try_from(changed).unwrap_or(usize::MAX);
                        documents += changed;
                        written_here += changed;
                    }
                    tx.commit().await?;
                }
                if n < batch_size {
                    break;
                }
            }
            if written_here > 0 {
                stores_done += 1;
            }
        }
        Ok(BackfillReport {
            documents,
            stores: stores_done,
            skipped,
        })
    }
}
