//! Backfills of what ingest writes beside a document's text, for documents that lack it or have it
//! from before a change:
//!
//! - `strata backfill-titles`: `documents.title_embedding` (migration 0036) where it is NULL.
//! - `strata backfill-profiles`: `profile_text` / `profile_embedding` (migration 0037) where they
//!   are NULL or were made for an earlier title or source label.
//! - `strata backfill-origins`: `document_origins` (migration 0050), read from the stored title,
//!   source, metadata and first lines (`origin`). No embedding.
//!
//! All are resumable and idempotent: they walk the documents in keyset order and write only what
//! is missing or differs, so a killed run leaves the finished rows done. The embedding ones use each
//! leaf's own resolved provider (its store binding, else the tenant's) and check the tree's
//! embed-model lineage like ingest: first, and again under the leaf lock with every batch they
//! write, so a run that a re-embed overtakes stops instead of storing the old model's vectors.

mod origin;

use std::collections::BTreeMap;

use pgvector::Vector;
use serde_json::{Map, Value};
use sqlx::types::Json;
use sqlx::{Postgres, Transaction};
use uuid::Uuid;

use crate::db::documents::{Origin, leading_text};
use crate::db::stores;
use crate::engine::Engine;
use crate::error::{Result, StrataError};
use crate::inference::InferenceHandle;
use crate::ingest::{PROFILE_EMBED_MAX_CHARS, profile_embed_text, title_embed_text};
use crate::reembed::subtree_depths;
use crate::tenant::Tenant;

/// Default `--batch-size`: documents per keyset page, and per provider call where one is made.
pub const DEFAULT_BACKFILL_BATCH: usize = 256;

#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct BackfillReport {
    /// Documents whose vector was written.
    pub documents: usize,
    /// Leaves with at least one document written.
    pub stores: usize,
    /// Documents without any text to embed, left NULL.
    pub skipped: usize,
}

/// What one source type's documents have in an origin backfill.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct OriginCoverage {
    pub documents: usize,
    /// Documents whose origin the caller gave: never read or changed.
    pub given: usize,
    pub kind: usize,
    pub origin_at: usize,
    pub author: usize,
    pub container_key: usize,
    pub thread_key: usize,
    pub parent_item_key: usize,
    pub sequence: usize,
}

impl OriginCoverage {
    fn count(&mut self, origin: &Origin) {
        self.kind += usize::from(origin.kind.is_some());
        self.origin_at += usize::from(origin.origin_at.is_some());
        self.author += usize::from(origin.author.is_some());
        self.container_key += usize::from(origin.container_key.is_some());
        self.thread_key += usize::from(origin.thread_key.is_some());
        self.parent_item_key += usize::from(origin.parent_item_key.is_some());
        self.sequence += usize::from(origin.sequence.is_some());
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct OriginReport {
    /// Documents whose stored origin was written, corrected or removed; 0 on a dry run.
    pub written: usize,
    /// By source type; labels the parser does not know count as `other`.
    pub sources: BTreeMap<&'static str, OriginCoverage>,
}

/// Whether `profile_text` was made for another title or source label. The text starts with both
/// ([`profile_embed_text`]), so the body is not needed to tell.
fn profile_is_stale(title: Option<&str>, source: &str, profile_text: &str) -> bool {
    let head = format!("{}\n{}\n", title.unwrap_or("").trim(), source.trim());
    let head: String = head
        .trim_start()
        .chars()
        .take(PROFILE_EMBED_MAX_CHARS)
        .collect();
    !profile_text.starts_with(&head) && profile_text != head.trim_end()
}

/// The profile text of a document as it is now: the stored one, or one from its leading chunks when
/// there is none or it was made for another title or label.
pub(crate) fn current_profile_text(
    title: Option<&str>,
    source: &str,
    stored: Option<String>,
    leading: &str,
) -> Option<String> {
    stored
        .filter(|text| !profile_is_stale(title, source, text))
        .or_else(|| profile_embed_text(title, source, leading))
}

/// A title vector to store, with what it was made from: a document that has a vector by now, or
/// changed, is left alone.
struct NewTitle {
    id: Uuid,
    source: String,
    title: Option<String>,
    vector: Vector,
}

/// A profile to store, with what it was made from: a document that changed since is left alone.
struct NewProfile {
    id: Uuid,
    hash: Vec<u8>,
    source: String,
    title: Option<String>,
    text: String,
    vector: Vector,
}

/// A page row of the origin backfill.
#[derive(sqlx::FromRow)]
struct StoredDocument {
    id: Uuid,
    hash: String,
    source: String,
    title: Option<String>,
    source_id: Option<String>,
    metadata: Json<Map<String, Value>>,
    lead: String,
    /// NULL without a stored origin.
    inferred: Option<bool>,
}

/// An origin to store, with what it was read from: a document that changed since is left alone.
#[derive(serde::Serialize)]
struct FoundOrigin {
    id: Uuid,
    hash: String,
    source: String,
    title: Option<String>,
    #[serde(flatten)]
    origin: Origin,
}

impl Engine {
    /// The stores of a backfill: `store`'s subtree, or all of `tenant`'s.
    async fn backfill_scope(
        &self,
        tenant: Tenant,
        store: Option<Uuid>,
        batch_size: usize,
    ) -> Result<Vec<Uuid>> {
        if batch_size == 0 {
            return Err(StrataError::InvalidInput(
                "batch_size must be at least 1".to_string(),
            ));
        }
        let rows = stores::list_stores(&self.pool, tenant).await?;
        let Some(root) = store else {
            return Ok(rows.iter().map(|r| r.id).collect());
        };
        if !rows.iter().any(|r| r.id == root) {
            return Err(StrataError::NotFound(format!("store {root}")));
        }
        Ok(subtree_depths(&rows, root)
            .into_iter()
            .map(|(id, _)| id)
            .collect())
    }

    /// The provider that embeds for `leaf`, once writing there is known to be allowed.
    async fn backfill_inference(&self, tenant: Tenant, leaf: Uuid) -> Result<InferenceHandle> {
        crate::db::platform::assert_writable(&self.pool, leaf).await?;
        let inf = self.inference_for(tenant, Some(leaf)).await?;
        let mut conn = self.pool.acquire().await?;
        self.check_lineage_embed_model(&mut conn, leaf, inf.embed_model_id()?)
            .await?;
        Ok(inf)
    }

    /// The transaction for one batch of `model`'s vectors in `leaf`. It holds the leaf, so the tree
    /// cannot get another model before the batch is committed; one that has another by now is refused.
    async fn begin_backfill_batch(
        &self,
        tenant: Tenant,
        leaf: Uuid,
        model: &str,
    ) -> Result<Transaction<'static, Postgres>> {
        let mut tx = self.pool.begin().await?;
        stores::lock_tenant_writes(&mut tx, tenant).await?;
        stores::get_store_for_update(&mut tx, tenant, leaf).await?;
        crate::db::platform::assert_writable(&mut *tx, leaf).await?;
        self.check_lineage_embed_model(&mut tx, leaf, model).await?;
        Ok(tx)
    }

    /// Stores one batch of title vectors; returns how many were written.
    async fn store_titles(
        &self,
        tenant: Tenant,
        leaf: Uuid,
        model: &str,
        titles: &[NewTitle],
    ) -> Result<usize> {
        let mut tx = self.begin_backfill_batch(tenant, leaf, model).await?;
        let mut written = 0u64;
        for new in titles {
            written += sqlx::query(
                "UPDATE documents SET title_embedding = $1 \
                 WHERE id = $2 AND title_embedding IS NULL AND source = $3 \
                   AND title IS NOT DISTINCT FROM $4",
            )
            .bind(&new.vector)
            .bind(new.id)
            .bind(&new.source)
            .bind(&new.title)
            .execute(&mut *tx)
            .await?
            .rows_affected();
        }
        tx.commit().await?;
        Ok(usize::try_from(written).unwrap_or(usize::MAX))
    }

    /// Stores one batch of profiles; returns how many were written. One transaction per batch:
    /// 511k profile rows are written with ~1k commits rather than one fsync per document.
    async fn store_profiles(
        &self,
        tenant: Tenant,
        leaf: Uuid,
        model: &str,
        profiles: &[NewProfile],
    ) -> Result<usize> {
        let mut tx = self.begin_backfill_batch(tenant, leaf, model).await?;
        let mut written = 0u64;
        for new in profiles {
            written += sqlx::query(
                "UPDATE documents SET profile_text = $1, profile_embedding = $2::vector::halfvec \
                 WHERE id = $3 AND content_hash = $4 AND source = $5 \
                   AND title IS NOT DISTINCT FROM $6",
            )
            .bind(&new.text)
            .bind(&new.vector)
            .bind(new.id)
            .bind(&new.hash)
            .bind(&new.source)
            .bind(&new.title)
            .execute(&mut *tx)
            .await?
            .rows_affected();
        }
        tx.commit().await?;
        Ok(usize::try_from(written).unwrap_or(usize::MAX))
    }

    /// Backfills `title_embedding` for `tenant`'s documents in `store`'s subtree (`None` = the
    /// whole tenant), `batch_size` documents per provider call. Only NULL vectors are touched.
    pub async fn backfill_titles(
        &self,
        tenant: Tenant,
        store: Option<Uuid>,
        batch_size: usize,
    ) -> Result<BackfillReport> {
        let member_ids = self.backfill_scope(tenant, store, batch_size).await?;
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
            let inf = self.backfill_inference(tenant, leaf).await?;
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
                let mut pending: Vec<(Uuid, String, Option<String>, String)> = Vec::new();
                for (id, source, title) in batch {
                    match title_embed_text(title.as_deref(), &source) {
                        Some(text) => pending.push((id, source, title, text)),
                        None => skipped += 1,
                    }
                }
                if !pending.is_empty() {
                    let vecs = inf
                        .embed(pending.iter().map(|p| p.3.clone()).collect())
                        .await?;
                    if vecs.len() != pending.len() {
                        return Err(StrataError::Model(format!(
                            "{} embeddings for {} document titles",
                            vecs.len(),
                            pending.len()
                        )));
                    }
                    let titles: Vec<NewTitle> = pending
                        .into_iter()
                        .zip(vecs)
                        .map(|((id, source, title, _), vec)| NewTitle {
                            id,
                            source,
                            title,
                            vector: Vector::from(vec),
                        })
                        .collect();
                    let model = inf.embed_model_id()?;
                    let written =
                        crate::db::retry_once(|| self.store_titles(tenant, leaf, model, &titles))
                            .await?;
                    documents += written;
                    written_here += written;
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
    /// once per document. Documents without a profile vector get one, and those whose profile was
    /// made for an earlier title or source label get a new one; with `refresh = true` every
    /// document does. Resumable and idempotent.
    pub async fn backfill_profiles(
        &self,
        tenant: Tenant,
        store: Option<Uuid>,
        batch_size: usize,
        refresh: bool,
    ) -> Result<BackfillReport> {
        let member_ids = self.backfill_scope(tenant, store, batch_size).await?;
        let batch_i64 = i64::try_from(batch_size).unwrap_or(i64::MAX);
        let mut report = BackfillReport::default();
        for leaf in member_ids {
            // resolved with the first document to embed: a finished or frozen leaf needs none
            let mut inf: Option<InferenceHandle> = None;
            let mut last: Option<Uuid> = None;
            let mut written_here = 0usize;
            loop {
                type Head = (Uuid, String, Option<String>, Option<String>);
                let page: Vec<Head> = sqlx::query_as(
                    "SELECT id, source, title, \
                            CASE WHEN profile_embedding IS NOT NULL THEN profile_text END \
                     FROM documents WHERE store_id = $1 AND ($2::uuid IS NULL OR id > $2) \
                     ORDER BY id LIMIT $3",
                )
                .bind(leaf)
                .bind(last)
                .bind(batch_i64)
                .fetch_all(&self.pool)
                .await?;
                let Some(last_row) = page.last() else {
                    break;
                };
                last = Some(last_row.0);
                let n = page.len();
                let wanted: Vec<Uuid> = page
                    .iter()
                    .filter(|(_, source, title, profile)| {
                        refresh
                            || profile
                                .as_deref()
                                .is_none_or(|p| profile_is_stale(title.as_deref(), source, p))
                    })
                    .map(|(id, ..)| *id)
                    .collect();
                if !wanted.is_empty() {
                    let written = self
                        .embed_profiles(tenant, leaf, &mut inf, &wanted, &mut report.skipped)
                        .await?;
                    report.documents += written;
                    written_here += written;
                }
                if n < batch_size {
                    break;
                }
            }
            if written_here > 0 {
                report.stores += 1;
            }
        }
        Ok(report)
    }

    /// Embeds and stores the profiles of `documents`, all in `leaf`; returns how many were written.
    async fn embed_profiles(
        &self,
        tenant: Tenant,
        leaf: Uuid,
        inf: &mut Option<InferenceHandle>,
        documents: &[Uuid],
        skipped: &mut usize,
    ) -> Result<usize> {
        type Body = (Uuid, Vec<u8>, String, Option<String>, String);
        let rows: Vec<Body> = sqlx::query_as(concat!(
            "SELECT d.id, d.content_hash, d.source, d.title, ",
            leading_text!("d"),
            " FROM documents d WHERE d.id = ANY($1) ORDER BY d.id"
        ))
        .bind(documents)
        .fetch_all(&self.pool)
        .await?;
        let mut pending: Vec<(Body, String)> = Vec::new();
        for row in rows {
            match profile_embed_text(row.3.as_deref(), &row.2, &row.4) {
                Some(text) => pending.push((row, text)),
                None => *skipped += 1,
            }
        }
        if pending.is_empty() {
            return Ok(0);
        }
        let inf = match inf {
            Some(inf) => inf,
            None => inf.insert(self.backfill_inference(tenant, leaf).await?),
        };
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
        let profiles: Vec<NewProfile> = pending
            .into_iter()
            .zip(vecs)
            .map(|(((id, hash, source, title, _), text), vec)| NewProfile {
                id,
                hash,
                source,
                title,
                text,
                vector: Vector::from(vec),
            })
            .collect();
        let model = inf.embed_model_id()?;
        crate::db::retry_once(|| self.store_profiles(tenant, leaf, model, &profiles)).await
    }

    /// Reads the origin of `tenant`'s documents in `store`'s subtree (`None` = whole tenant) from
    /// what is stored of them, and stores it where the caller gave none; what an earlier run read
    /// is corrected when it would read otherwise now. `dry_run` only counts. No embedding, and no
    /// lock longer than one batch's insert.
    pub async fn backfill_origins(
        &self,
        tenant: Tenant,
        store: Option<Uuid>,
        batch_size: usize,
        dry_run: bool,
    ) -> Result<OriginReport> {
        let member_ids = self.backfill_scope(tenant, store, batch_size).await?;
        let batch_i64 = i64::try_from(batch_size).unwrap_or(i64::MAX);
        let mut report = OriginReport::default();
        let mut last = Uuid::nil();
        loop {
            let page: Vec<StoredDocument> = sqlx::query_as(
                "SELECT d.id, encode(d.content_hash, 'hex') AS hash, d.source, d.title, \
                        d.source_id, d.metadata, \
                        (SELECT o.inferred FROM document_origins o \
                         WHERE o.document_id = d.id) AS inferred, \
                        COALESCE((SELECT left(c.text, 2000) FROM chunks c \
                                  WHERE c.document_id = d.id ORDER BY c.ord LIMIT 1), '') AS lead \
                 FROM documents d WHERE d.store_id = ANY($1) AND d.id > $2 ORDER BY d.id LIMIT $3",
            )
            .bind(&member_ids)
            .bind(last)
            .bind(batch_i64)
            .fetch_all(&self.pool)
            .await?;
            let Some(last_row) = page.last() else {
                return Ok(report);
            };
            last = last_row.id;
            let mut found: Vec<FoundOrigin> = Vec::new();
            for doc in page {
                let read = origin::infer(
                    &doc.source,
                    doc.source_id.as_deref(),
                    doc.title.as_deref(),
                    &doc.metadata,
                    &doc.lead,
                );
                let coverage = report.sources.entry(read.source_type).or_default();
                coverage.documents += 1;
                if doc.inferred == Some(false) {
                    coverage.given += 1;
                    continue;
                }
                coverage.count(&read.origin);
                if doc.inferred.is_some() || read.origin != Origin::default() {
                    found.push(FoundOrigin {
                        id: doc.id,
                        hash: doc.hash,
                        source: doc.source,
                        title: doc.title,
                        origin: read.origin,
                    });
                }
            }
            if !dry_run && !found.is_empty() {
                report.written +=
                    crate::db::retry_once(|| self.store_origins(tenant, &found)).await?;
            }
        }
    }

    /// Stores one batch of inferred origins; returns how many rows changed. It holds the tenant's
    /// write lock, so no ingest changes a document between the check and the insert.
    async fn store_origins(&self, tenant: Tenant, found: &[FoundOrigin]) -> Result<usize> {
        let mut tx = self.pool.begin().await?;
        stores::lock_tenant_writes(&mut tx, tenant).await?;
        let empty: Vec<Uuid> = found
            .iter()
            .filter(|f| f.origin == Origin::default())
            .map(|f| f.id)
            .collect();
        let removed =
            sqlx::query("DELETE FROM document_origins WHERE document_id = ANY($1) AND inferred")
                .bind(&empty)
                .execute(&mut *tx)
                .await?
                .rows_affected();
        let named: Vec<&FoundOrigin> = found
            .iter()
            .filter(|f| f.origin != Origin::default())
            .collect();
        let stored = sqlx::query(
            "INSERT INTO document_origins AS o (document_id, store_id, tenant, source_id, kind, \
               origin_at, author, container_key, thread_key, parent_item_key, sequence, inferred) \
             SELECT d.id, d.store_id, s.tenant, d.source_id, x.kind, x.origin_at, x.author, \
                    x.container_key, x.thread_key, x.parent_item_key, x.sequence, true \
             FROM jsonb_to_recordset($1) AS x(id uuid, hash text, source text, title text, \
                    kind text, origin_at timestamptz, author text, container_key text, \
                    thread_key text, parent_item_key text, sequence bigint) \
             JOIN documents d ON d.id = x.id AND d.content_hash = decode(x.hash, 'hex') \
                             AND d.source = x.source AND d.title IS NOT DISTINCT FROM x.title \
             JOIN stores s ON s.id = d.store_id \
             ON CONFLICT (document_id) DO UPDATE SET source_id = excluded.source_id, \
               kind = excluded.kind, origin_at = excluded.origin_at, author = excluded.author, \
               container_key = excluded.container_key, thread_key = excluded.thread_key, \
               parent_item_key = excluded.parent_item_key, sequence = excluded.sequence \
             WHERE o.inferred AND \
               (o.source_id, o.kind, o.origin_at, o.author, o.container_key, o.thread_key, \
                o.parent_item_key, o.sequence) IS DISTINCT FROM \
               (excluded.source_id, excluded.kind, excluded.origin_at, excluded.author, \
                excluded.container_key, excluded.thread_key, excluded.parent_item_key, \
                excluded.sequence)",
        )
        .bind(Json(&named))
        .execute(&mut *tx)
        .await?
        .rows_affected();
        tx.commit().await?;
        Ok(usize::try_from(removed + stored).unwrap_or(usize::MAX))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_profile_is_stale_exactly_when_its_title_or_label_changed() {
        let long = "word ".repeat(400);
        for (title, source, body) in [
            (Some("Tide tables"), "wiki", "high water"),
            (None, "wiki", "high water"),
            (Some("Tide tables"), "wiki", ""),
            (Some("Tide tables"), "", "high water"),
            (Some(" Tide tables "), " wiki ", "high water"),
            (Some(long.as_str()), "wiki", "high water"),
        ] {
            let text = profile_embed_text(title, source, body).unwrap();
            assert!(!profile_is_stale(title, source, &text), "{title:?}");
            assert!(profile_is_stale(Some("Berths"), source, &text));
        }
        let text = profile_embed_text(Some("Tide tables"), "wiki", "high water").unwrap();
        assert!(profile_is_stale(Some("Tide tables"), "notes", &text));
        assert!(profile_is_stale(None, "wiki", &text));
        assert!(profile_is_stale(Some("Tide"), "wiki", &text));
    }
}
