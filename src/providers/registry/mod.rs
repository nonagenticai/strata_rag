//! Per-request provider resolution and the tenant / store provider-config API (spec §4.1, D83).
//!
//! Resolution for a request, per capability: when the request acts on a store, the registration
//! nearest to it (`store_providers`: the store's own row, else its nearest ancestor's; embed,
//! rerank and chat, D92) → the tenant's registration → else (dev deployment only) the `providers.toml`
//! default → else the capability is unconfigured, and the first call that needs it fails with
//! `409 provider_not_configured`.
//!
//! Built clients are cached per `(tenant or store, capability)`, keyed by the row's `updated_at`.
//! Every resolution reads the tenant's `(capability, updated_at)` pairs and, for a store, its
//! lineage's (one indexed query each), so a PUT on any replica switches every replica on its next
//! request; the replica that took the PUT also drops its entries at once. A cached client keeps
//! its own query / bulk slots across requests.

use std::time::Duration;

/// Longest `timeout_ms` a tenant may register (a slow tenant provider holds query slots).
pub const MAX_TENANT_EMBED_TIMEOUT_MS: u64 = 30_000;
pub const MAX_TENANT_RERANK_TIMEOUT_MS: u64 = 15_000;
/// Chat generates (an answer of up to 8192 tokens), so it may be slower: 300 s covers the full
/// token cap at about 7.5 tok/s with headroom. Applies to tenant registrations only; the
/// deployment `[default.chat]` is bounded by `MAX_TIMEOUT_MS` (600 s) alone.
pub const MAX_TENANT_CHAT_TIMEOUT_MS: u64 = 300_000;

/// Upper bound for one registration probe (connect + call + retries).
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(10);
/// Upper bound for a chat registration probe: the provider's `timeout_ms`, at most this.
pub const CHAT_PROBE_TIMEOUT_MAX: Duration = Duration::from_secs(30);

mod engine;
mod probe;
mod types;

pub use engine::{LaneLimits, Providers};
pub use types::{
    CapabilityView, DefaultView, PreparedStoreProviders, ProviderInput, ProviderTestResult,
    ProviderView, ProvidersView, PutProviders, PutStoreProviders, STORE_CAPABILITIES,
    StoreCapabilityView, StoreProvidersView, TestProvider,
};

#[cfg(test)]
mod tests;
