//! Store summary passages: engine-level set/list/delete and validation.
//!
//! A store node may own a small ordered set of text passages embedded with the store's resolved
//! embed model. They are written atomically under the store row lock; query-time multi-level search
//! reads them through `db::summaries::search` (wired into the query planner in the multi-level
//! search unit). Summaries do not change `stores.profile_vec` or the routing tree cache.

use uuid::Uuid;

use crate::db::stores;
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
            None,
        )
        .await?;
        tx.commit().await?;
        Ok(rows)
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
