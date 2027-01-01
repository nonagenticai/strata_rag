use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sqlx::types::chrono::{DateTime, Utc};

use crate::config::{Secret, redact_url};
use crate::error::{Result, StrataError};
use crate::inference::{EmbedLane, InferenceHandle};
use crate::providers::crypto::Sealed;
use crate::providers::{Capability, DEFAULT_CONCURRENCY, ProviderSpec};

use super::registered_timeout_ms;

/// `PUT /api/tenant/providers` body: the tenant's whole provider set. A capability left out or
/// `null` is removed.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PutProviders {
    #[serde(default)]
    pub embed: Option<ProviderInput>,
    #[serde(default)]
    pub rerank: Option<ProviderInput>,
    #[serde(default)]
    pub chat: Option<ProviderInput>,
}

/// One capability in a PUT. `api_key` is write-only: omitted = keep the stored key (same
/// `base_url` only). `Debug` redacts it.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderInput {
    pub base_url: String,
    pub dialect: String,
    pub model: String,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub dims: Option<i32>,
    pub regions: Vec<String>,
    pub zdr: bool,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    #[serde(default)]
    pub concurrency: Option<usize>,
    #[serde(default)]
    pub api_key: Option<Secret>,
    /// Chat only: `chat_template_kwargs.enable_thinking` (a vLLM extension); omitted = not sent.
    #[serde(default)]
    pub thinking: Option<bool>,
    /// Chat only; omitted = not sent (the server's default).
    #[serde(default)]
    pub temperature: Option<f64>,
}

impl ProviderInput {
    pub(super) fn into_spec(self, cap: Capability) -> ProviderSpec {
        ProviderSpec {
            // not trimmed: whitespace is refused by the URL check, never silently fixed
            base_url: self.base_url.trim_end_matches('/').to_string(),
            dialect: self.dialect.trim().to_string(),
            model: self.model.trim().to_string(),
            model_id: self.model_id.map(|m| m.trim().to_string()),
            dims: self.dims,
            regions: self.regions.iter().map(|r| r.trim().to_string()).collect(),
            zdr: self.zdr,
            timeout_ms: registered_timeout_ms(cap, self.timeout_ms),
            concurrency: self.concurrency.unwrap_or(DEFAULT_CONCURRENCY),
            api_key: self.api_key,
            thinking: self.thinking,
            temperature: self.temperature,
        }
    }
}

/// `PUT /api/stores/{id}/providers` body: the store's own provider set. A capability left out or
/// `null` is removed (the store then inherits it). Any other field is refused (422).
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PutStoreProviders {
    #[serde(default)]
    pub embed: Option<ProviderInput>,
    #[serde(default)]
    pub rerank: Option<ProviderInput>,
    /// Chat per store (D92, migration 0017): `/api/ask` and query expansion from this store.
    #[serde(default)]
    pub chat: Option<ProviderInput>,
}

/// `POST /api/tenant/providers/test` body: one provider to try without saving it (06 §3 A3).
/// The same fields as a registration plus `capability`; `regions`, `zdr` and (embed) `dims` are
/// save-time declarations a probe cannot check, so omitted they take the values this deployment
/// accepts (the deployment region, `zdr = true`, 1024) and the save still enforces them. `api_key`
/// omitted = the tenant's stored key of that capability when `base_url` is unchanged. `Debug`
/// redacts the key.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TestProvider {
    pub capability: String,
    pub base_url: String,
    pub dialect: String,
    pub model: String,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub dims: Option<i32>,
    #[serde(default)]
    pub regions: Option<Vec<String>>,
    #[serde(default)]
    pub zdr: Option<bool>,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    /// Accepted so a registration body can be tried as is; validated, unused by the one call.
    #[serde(default)]
    pub concurrency: Option<usize>,
    #[serde(default)]
    pub api_key: Option<Secret>,
    #[serde(default)]
    pub thinking: Option<bool>,
    #[serde(default)]
    pub temperature: Option<f64>,
}

/// `POST /api/tenant/providers/test` answer. A provider that answers badly is `ok: false` with
/// its error class (never a 5xx); `detail` never carries the key or the URL.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ProviderTestResult {
    pub ok: bool,
    pub capability: &'static str,
    pub model: String,
    /// Wall time of the probe call.
    pub latency_ms: u64,
    /// Embed only, on success: the vector size the provider returned (the probe refuses any
    /// other than the schema's).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dims: Option<usize>,
    /// On failure: `auth`, `retryable`, `invalid_request`, `invalid_response`, `timeout`,
    /// `internal` (a transient service-side fault; retry) or `misconfigured` (a permanent
    /// deployment fault such as an unset `STRATA_PROVIDER_KEY`; retrying will not help).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_class: Option<&'static str>,
    pub detail: String,
}

pub(super) fn parse_capability(s: &str) -> Result<Capability> {
    Capability::ALL
        .into_iter()
        .find(|c| c.as_str() == s.trim())
        .ok_or_else(|| StrataError::ProviderRejected {
            code: "unknown_capability",
            message: format!(
                "capability {s:?} is not one strata_rag serves (embed, rerank or chat)"
            ),
        })
}

/// The capabilities a store can bind (`store_providers`, migrations 0016 and 0017).
pub const STORE_CAPABILITIES: [Capability; 3] =
    [Capability::Embed, Capability::Rerank, Capability::Chat];

/// A store PUT that passed validation and its live probes, keys sealed for the store: what the
/// engine writes in its store transaction ([`crate::db::providers::store_upsert`]).
pub struct PreparedStoreProviders {
    pub set: Vec<(Capability, ProviderSpec, Option<Sealed>)>,
    /// A lane of the new embed registration (for the store's own `desc_vec` when its model
    /// changes); `None` without an embed registration or on fixed providers.
    pub(super) embed_lane: Option<Arc<EmbedLane>>,
}

impl std::fmt::Debug for PreparedStoreProviders {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedStoreProviders")
            .field(
                "set",
                &self.set.iter().map(|(c, s, _)| (c, s)).collect::<Vec<_>>(),
            )
            .finish_non_exhaustive()
    }
}

impl PreparedStoreProviders {
    /// The embed registration's model identity (`stores.embed_model` format), if one is set.
    pub fn embed_model_id(&self) -> Option<String> {
        self.set
            .iter()
            .find(|(c, _, _)| *c == Capability::Embed)
            .map(|(_, spec, _)| spec.embed_model_id())
    }

    /// The new embed registration as an inference handle (embed only).
    pub fn embed_handle(&self) -> Option<InferenceHandle> {
        self.embed_lane
            .clone()
            .map(|l| InferenceHandle::from_lanes(Some(l), None, None))
    }
}

/// `GET /api/stores/{id}/providers` (and the PUT / DELETE answer): per capability the store
/// binds, which registration a request on this store uses and its settings. Never a key.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct StoreProvidersView {
    pub store_id: uuid::Uuid,
    /// The model that made the store's vectors (`stores.embed_model`).
    pub embed_model: String,
    pub embed: StoreCapabilityView,
    pub rerank: StoreCapabilityView,
    pub chat: StoreCapabilityView,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct StoreCapabilityView {
    /// `store` (this store's own row), `ancestor` (inherited from `from_store`), `tenant`,
    /// `default` (the dev deployment default) or `unconfigured`.
    pub source: &'static str,
    /// The ancestor whose row is inherited (`source = "ancestor"` only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub from_store: Option<uuid::Uuid>,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub provider: Option<ProviderView>,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub default: Option<DefaultView>,
}

/// `GET /api/tenant/providers` (and the PUT answer): per capability, where the provider comes
/// from and its settings. Never a key.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ProvidersView {
    pub embed: CapabilityView,
    pub rerank: CapabilityView,
    pub chat: CapabilityView,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct CapabilityView {
    /// `tenant` (a registration), `default` (the dev deployment default) or `unconfigured`.
    pub source: &'static str,
    /// A tenant registration's settings.
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub provider: Option<ProviderView>,
    /// A dev default: what it is, never where (no `base_url`, no regions).
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub default: Option<DefaultView>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct DefaultView {
    pub dialect: String,
    pub model: String,
    pub dims: Option<i32>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct ProviderView {
    pub base_url: String,
    pub dialect: String,
    pub model: String,
    pub model_id: Option<String>,
    pub dims: Option<i32>,
    pub regions: Vec<String>,
    pub zdr: bool,
    pub timeout_ms: u64,
    pub concurrency: usize,
    pub has_api_key: bool,
    /// Chat only; omitted when not set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<bool>,
    /// Chat only; omitted when not set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// RFC 3339 (UTC, microseconds); `null` for a default.
    pub updated_at: Option<String>,
}

impl ProviderView {
    pub(super) fn of(
        cap: Capability,
        spec: &ProviderSpec,
        has_api_key: bool,
        updated_at: Option<DateTime<Utc>>,
    ) -> Self {
        ProviderView {
            base_url: redact_url(&spec.base_url),
            dialect: spec.dialect.clone(),
            model: spec.model.clone(),
            model_id: spec.model_id.clone(),
            dims: spec.dims,
            regions: spec.regions.clone(),
            zdr: spec.zdr,
            timeout_ms: spec.timeout_ms,
            concurrency: spec.concurrency,
            has_api_key,
            thinking: spec.thinking.filter(|_| cap == Capability::Chat),
            temperature: spec.temperature.filter(|_| cap == Capability::Chat),
            updated_at: updated_at.map(|t| t.format("%Y-%m-%dT%H:%M:%S%.6fZ").to_string()),
        }
    }
}
pub(super) const UNCONFIGURED: CapabilityView = CapabilityView {
    source: "unconfigured",
    provider: None,
    default: None,
};
pub(super) const STORE_UNCONFIGURED: StoreCapabilityView = StoreCapabilityView {
    source: "unconfigured",
    from_store: None,
    provider: None,
    default: None,
};
