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

use super::Capability;

/// Longest `timeout_ms` a tenant may register (a slow tenant provider holds query slots).
pub const MAX_TENANT_EMBED_TIMEOUT_MS: u64 = 30_000;
/// Also what a rerank registration that names no `timeout_ms` gets. Measured in the last week of
/// 2026 on a shared reranker: 30 s cuts 5 of 1,897 calls on ordinary days (10 s cut 55), the
/// longest call took 44 s. More would not help a search: callers give up on one after 45 s.
pub const MAX_TENANT_RERANK_TIMEOUT_MS: u64 = 30_000;
/// What one search may spend on a registered reranker in all: every batch, the wait for a slot and
/// the retry. Without it, calls that are each within `timeout_ms` add up past the request's limit.
pub const TENANT_RERANK_BUDGET: Duration = Duration::from_millis(MAX_TENANT_RERANK_TIMEOUT_MS);
/// The rerank default before 2027. Stored rows hold it as if it had been chosen.
const OLD_RERANK_TIMEOUT_MS: u64 = 10_000;
/// Chat generates (an answer of up to 8192 tokens), so it may be slower: 300 s covers the full
/// token cap at about 7.5 tok/s with headroom. Applies to tenant registrations only; the
/// deployment `[default.chat]` is bounded by `MAX_TIMEOUT_MS` (600 s) alone.
pub const MAX_TENANT_CHAT_TIMEOUT_MS: u64 = 300_000;

/// Upper bound for one registration probe (connect + call + retries).
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(10);
/// Upper bound for a chat registration probe: the provider's `timeout_ms`, at most this.
pub const CHAT_PROBE_TIMEOUT_MAX: Duration = Duration::from_secs(30);

/// The `timeout_ms` a registration runs with, from what was sent or stored (`None` = not sent).
/// For rerank, 10000 reads as "not chosen": no column says whether a stored 10000 was sent or
/// filled in, and the applications that register providers never send one.
pub fn registered_timeout_ms(cap: Capability, given: Option<u64>) -> u64 {
    match (cap, given) {
        (Capability::Rerank, None | Some(OLD_RERANK_TIMEOUT_MS)) => MAX_TENANT_RERANK_TIMEOUT_MS,
        (_, Some(ms)) => ms,
        (_, None) => cap.default_timeout_ms(),
    }
}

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
