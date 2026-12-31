//! Store summary passages: engine-level set/list/delete and validation.
//!
//! A store node may own a small ordered set of text passages embedded with the store's resolved
//! embed model. They are written atomically under the store row lock; query-time multi-level search
//! reads them through `db::summaries::search` (wired into the query planner in the multi-level
//! search unit). Summaries do not change `stores.profile_vec` or the routing tree cache.

use std::sync::Arc;
use std::time::Duration;

use sha2::{Digest, Sha256};
use sqlx::types::chrono::{DateTime, Utc};
use uuid::Uuid;

use crate::db::stores;
use crate::db::stores::StoreKind;
use crate::db::summaries::{self, StoreSummary};
use crate::engine::Engine;
use crate::error::{Result, StrataError};
use crate::tenant::Tenant;

/// The summary kind the store-summary API owns.
pub const SUMMARY_KIND: &str = "summary";
/// Most passages one store may carry.
pub const MAX_STORE_SUMMARIES: usize = 32;
/// Largest single passage, in bytes (UTF-8). Keeps an embed request bounded.
pub const MAX_SUMMARY_BYTES: usize = 4096;
/// Passages `generate_store_summaries` produces per store: a leaf of thousands of chunks has many
/// subjects, and each passage can be the one that names it.
pub const GENERATED_SUMMARIES: usize = 12;
/// Most leaf chunks sampled for deterministic passage selection.
const SAMPLE_CHUNKS: i64 = 64;

/// How often the server looks for stale generated passages, how many stores one pass takes, and
/// how long a store's passages stand before they are read again.
const REFRESH_EVERY: Duration = Duration::from_secs(60);
const REFRESH_BATCH: i64 = 64;
const REFRESH_MIN_AGE: Duration = Duration::from_secs(600);

/// What marks passages as generated: the digest of their text, and when their content was read.
struct Generated {
    digest: Vec<u8>,
    as_of: DateTime<Utc>,
}

/// Trim and validate one passage.
fn clean_text(text: &str) -> Result<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(StrataError::InvalidInput(
            "summary text must not be empty".to_string(),
        ));
    }
    if trimmed.len() > MAX_SUMMARY_BYTES {
        return Err(StrataError::InvalidInput(format!(
            "summary text is {} bytes; the limit is {MAX_SUMMARY_BYTES}",
            trimmed.len()
        )));
    }
    Ok(trimmed.to_string())
}

fn clean_all(texts: Vec<String>) -> Result<Vec<String>> {
    if texts.len() > MAX_STORE_SUMMARIES {
        return Err(StrataError::InvalidInput(format!(
            "at most {MAX_STORE_SUMMARIES} summaries per store, got {}",
            texts.len()
        )));
    }
    texts.iter().map(|t| clean_text(t)).collect()
}

impl Engine {
    /// Lists the store's summary passages. Another tenant's store (or an unknown one) is 404.
    pub async fn list_store_summaries(
        &self,
        tenant: Tenant,
        store_id: Uuid,
    ) -> Result<Vec<StoreSummary>> {
        let mut conn = self.pool.acquire().await?;
        stores::get_store(&mut conn, tenant, store_id).await?;
        summaries::list(&self.pool, tenant, store_id).await
    }

    /// Replaces the store's summary passages with `texts` (ord 0..n-1). Empty `texts` clears them.
    /// Embeddings are computed before the transaction; the write re-checks the store, its provider
    /// lineage and platform writability under the lock.
    pub async fn put_store_summaries(
        &self,
        tenant: Tenant,
        store_id: Uuid,
        texts: Vec<String>,
    ) -> Result<Vec<StoreSummary>> {
        self.write_store_summaries(tenant, store_id, texts, None)
            .await
    }

    async fn write_store_summaries(
        &self,
        tenant: Tenant,
        store_id: Uuid,
        texts: Vec<String>,
        generated: Option<Generated>,
    ) -> Result<Vec<StoreSummary>> {
        let texts = clean_all(texts)?;
        {
            let mut conn = self.pool.acquire().await?;
            stores::get_store(&mut conn, tenant, store_id).await?;
        }
        let inf = self.inference_for(tenant, Some(store_id)).await?;
        let model = inf.embed_model_id()?.to_string();
        {
            let mut conn = self.pool.acquire().await?;
            self.check_lineage_embed_model(&mut conn, store_id, &model)
                .await?;
        }
        let embeddings = if texts.is_empty() {
            Vec::new()
        } else {
            inf.embed(texts.clone()).await?
        };
        if embeddings.len() != texts.len() {
            return Err(StrataError::Model(format!(
                "{} embeddings for {} summaries",
                embeddings.len(),
                texts.len()
            )));
        }
        crate::db::retry_once(|| {
            self.put_store_summaries_tx(
                tenant,
                store_id,
                texts.clone(),
                embeddings.clone(),
                model.clone(),
                generated.as_ref(),
            )
        })
        .await
    }

    async fn put_store_summaries_tx(
        &self,
        tenant: Tenant,
        store_id: Uuid,
        texts: Vec<String>,
        embeddings: Vec<Vec<f32>>,
        model: String,
        generated: Option<&Generated>,
    ) -> Result<Vec<StoreSummary>> {
        let mut tx = self.pool.begin().await?;
        stores::get_store_for_update(&mut tx, tenant, store_id).await?;
        crate::db::platform::assert_writable(&mut *tx, store_id).await?;
        self.check_lineage_embed_model(&mut tx, store_id, &model)
            .await?;
        let rows = summaries::replace(
            &mut tx,
            tenant,
            store_id,
            SUMMARY_KIND,
            &texts,
            &embeddings,
            &model,
            generated.map(|g| g.digest.as_slice()),
            generated.map(|g| g.as_of),
        )
        .await?;
        tx.commit().await?;
        Ok(rows)
    }

    /// Replaces the store's summary passages with deterministic extractive passages derived from
    /// its own content: for a leaf, up to [`GENERATED_SUMMARIES`] diverse representative chunks
    /// (farthest-point selection over an evenly strided chunk sample, each `title: text`); for a
    /// router, its children's `name: description` labels grouped into at most that many passages.
    /// The passages are marked as generated: [`Self::refresh_stale_summaries`] keeps them current.
    pub async fn generate_store_summaries(
        &self,
        tenant: Tenant,
        store_id: Uuid,
    ) -> Result<Vec<StoreSummary>> {
        let (texts, generated) = self.generated_texts(tenant, store_id).await?;
        self.write_store_summaries(tenant, store_id, texts, Some(generated))
            .await
    }

    async fn generated_texts(
        &self,
        tenant: Tenant,
        store_id: Uuid,
    ) -> Result<(Vec<String>, Generated)> {
        let as_of = summaries::read_mark(&self.pool).await?;
        let store = {
            let mut conn = self.pool.acquire().await?;
            stores::get_store(&mut conn, tenant, store_id).await?
        };
        let texts = match store.kind {
            StoreKind::Leaf => self.generate_leaf_summary_texts(tenant, &store).await?,
            StoreKind::Router => self.generate_router_summary_texts(tenant, store_id).await?,
        };
        let digest = Sha256::digest(texts.join("\0").as_bytes()).to_vec();
        Ok((texts, Generated { digest, as_of }))
    }

    /// Rewrites the generated passages of stores whose documents or children changed since, and
    /// writes them for new leaves of a summarised branch: a query chooses its leaves by them, so a
    /// leaf that takes on a new subject must say so. Returns how many stores got new passages. A
    /// store that fails is logged and tried again on a later pass.
    pub async fn refresh_stale_summaries(&self, min_age: Duration) -> Result<usize> {
        let stale = summaries::stale(
            &self.pool,
            SUMMARY_KIND,
            min_age.as_secs_f64(),
            REFRESH_BATCH,
        )
        .await?;
        let mut rewritten = 0;
        for store in stale {
            match self.refresh_summaries(&store).await {
                Ok(true) => rewritten += 1,
                Ok(false) => {}
                Err(e) => tracing::warn!(store = %store.id, error = %e, "summaries not refreshed"),
            }
        }
        Ok(rewritten)
    }

    async fn refresh_summaries(&self, store: &summaries::StaleStore) -> Result<bool> {
        let tenant = Tenant::new(store.tenant)?;
        let (texts, generated) = self.generated_texts(tenant, store.id).await?;
        if store.digest.as_deref() == Some(generated.digest.as_slice()) {
            summaries::confirm(
                &self.pool,
                store.id,
                SUMMARY_KIND,
                &generated.digest,
                generated.as_of,
            )
            .await?;
            return Ok(false);
        }
        self.write_store_summaries(tenant, store.id, texts, Some(generated))
            .await?;
        Ok(true)
    }

    /// Runs [`Self::refresh_descriptions`] and [`Self::refresh_stale_summaries`] for the life of the
    /// server; descriptions first, because a router's passages quote its children's.
    pub async fn keep_summaries_current(self: Arc<Self>) {
        let mut tick = tokio::time::interval(REFRESH_EVERY);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tick.tick().await;
            match self.refresh_descriptions(REFRESH_MIN_AGE).await {
                Ok(0) => {}
                Ok(stores) => tracing::info!(stores, "store descriptions refreshed"),
                Err(e) => tracing::warn!(error = %e, "description refresh failed; retrying"),
            }
            match self.refresh_stale_summaries(REFRESH_MIN_AGE).await {
                Ok(0) => {}
                Ok(stores) => tracing::info!(stores, "store summaries refreshed"),
                Err(e) => tracing::warn!(error = %e, "store summary refresh failed; retrying"),
            }
        }
    }

    async fn generate_leaf_summary_texts(
        &self,
        tenant: Tenant,
        store: &stores::StoreRow,
    ) -> Result<Vec<String>> {
        let stride = (store.chunk_count / SAMPLE_CHUNKS).max(1);
        let samples =
            summaries::sample_leaf_chunks(&self.pool, tenant, store.id, stride, SAMPLE_CHUNKS)
                .await?;
        if samples.is_empty() {
            return Ok(Vec::new());
        }
        let center: Vec<f32> = store
            .content_vec
            .clone()
            .unwrap_or_else(|| samples[0].embedding.clone());
        Ok(leaf_summary_texts(&samples, &center))
    }

    async fn generate_router_summary_texts(
        &self,
        tenant: Tenant,
        store_id: Uuid,
    ) -> Result<Vec<String>> {
        let children = summaries::child_descriptions(&self.pool, tenant, store_id).await?;
        Ok(router_summary_texts(&child_labels(&children)))
    }

    /// Deletes the store's summary passages; returns how many were removed.
    pub async fn delete_store_summaries(&self, tenant: Tenant, store_id: Uuid) -> Result<u64> {
        crate::db::retry_once(|| self.delete_store_summaries_tx(tenant, store_id)).await
    }

    async fn delete_store_summaries_tx(&self, tenant: Tenant, store_id: Uuid) -> Result<u64> {
        let mut tx = self.pool.begin().await?;
        stores::get_store_for_update(&mut tx, tenant, store_id).await?;
        crate::db::platform::assert_writable(&mut *tx, store_id).await?;
        let deleted = summaries::delete(&mut tx, tenant, store_id, SUMMARY_KIND).await?;
        tx.commit().await?;
        Ok(deleted)
    }
}

/// Deterministic farthest-point selection of up to [`GENERATED_SUMMARIES`] sample passages,
/// starting at the chunk closest to `center` and then always taking the chunk least similar to
/// everything already chosen (ties by index). Shared by `generate_store_summaries` and the
/// semantic hierarchy builder so both produce the same passage texts for the same samples.
pub(crate) fn leaf_summary_texts(
    samples: &[summaries::ChunkSample],
    center: &[f32],
) -> Vec<String> {
    if samples.is_empty() {
        return Vec::new();
    }
    let k = GENERATED_SUMMARIES.min(samples.len());
    let mut chosen: Vec<usize> = Vec::with_capacity(k);
    let first = samples
        .iter()
        .enumerate()
        .map(|(i, s)| (dot(center, &s.embedding), i))
        .max_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.1.cmp(&a.1)))
        .map(|(_, i)| i)
        .unwrap_or(0);
    chosen.push(first);
    while chosen.len() < k {
        let best = samples
            .iter()
            .enumerate()
            .filter(|(i, _)| !chosen.contains(i))
            .map(|(i, s)| {
                let max_sim = chosen
                    .iter()
                    .map(|&j| dot(&s.embedding, &samples[j].embedding))
                    .fold(f32::NEG_INFINITY, f32::max);
                (max_sim, i)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        match best {
            Some((_, i)) => chosen.push(i),
            None => break,
        }
    }
    let mut texts: Vec<String> = Vec::with_capacity(chosen.len());
    for i in chosen {
        let s = &samples[i];
        let text = summary_text(s.title.as_deref(), &s.text);
        if !text.is_empty() && !texts.contains(&text) {
            texts.push(text);
        }
    }
    texts
}

/// `name: description` labels for a router's children, whitespace-collapsed and in input order.
pub(crate) fn child_labels(children: &[(String, String)]) -> Vec<String> {
    children
        .iter()
        .map(|(name, description)| {
            let d = description.split_whitespace().collect::<Vec<_>>().join(" ");
            if d.is_empty() {
                name.clone()
            } else {
                format!("{name}: {d}")
            }
        })
        .filter(|l| !l.trim().is_empty())
        .collect()
}

/// Router summary passages: the child labels split into at most [`GENERATED_SUMMARIES`] groups.
pub(crate) fn router_summary_texts(labels: &[String]) -> Vec<String> {
    if labels.is_empty() {
        return Vec::new();
    }
    let k = GENERATED_SUMMARIES.min(labels.len());
    let mut texts = Vec::with_capacity(k);
    for group in 0..k {
        let start = group * labels.len() / k;
        let end = (group + 1) * labels.len() / k;
        let joined = labels[start..end].join("; ");
        let text = truncate_summary(&joined);
        if !text.is_empty() && !texts.contains(&text) {
            texts.push(text);
        }
    }
    texts
}

/// Dot product (embeddings are unit-length from the embed providers; no normalisation needed
/// beyond what the vectors carry).
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `title: text` with whitespace collapsed and the whole bounded to `MAX_SUMMARY_BYTES`.
fn summary_text(title: Option<&str>, text: &str) -> String {
    let body = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let title = title
        .map(|t| t.split_whitespace().collect::<Vec<_>>().join(" "))
        .unwrap_or_default();
    let joined = if title.is_empty() {
        body
    } else {
        format!("{title}: {body}")
    };
    truncate_summary(&joined)
}

/// Truncates `s` to at most `MAX_SUMMARY_BYTES` bytes on a char boundary.
fn truncate_summary(s: &str) -> String {
    if s.len() <= MAX_SUMMARY_BYTES {
        return s.trim().to_string();
    }
    let mut end = MAX_SUMMARY_BYTES;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_text_trims_and_rejects_empty_or_oversize() {
        assert_eq!(clean_text("  hello  ").unwrap(), "hello");
        assert!(clean_text("   ").is_err());
        assert!(clean_text(&"x".repeat(MAX_SUMMARY_BYTES + 1)).is_err());
        assert!(clean_text(&"x".repeat(MAX_SUMMARY_BYTES)).is_ok());
    }

    #[test]
    fn clean_all_enforces_count_limit() {
        let many = vec!["x".to_string(); MAX_STORE_SUMMARIES + 1];
        assert!(clean_all(many).is_err());
        let ok = vec!["x".to_string(); MAX_STORE_SUMMARIES];
        assert!(clean_all(ok).is_ok());
    }
}
