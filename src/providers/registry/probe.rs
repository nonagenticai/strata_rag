use std::time::Duration;

use crate::clients::embed::EmbedClient;
use crate::clients::provider::error_class;
use crate::clients::rerank::RerankClient;
use crate::db::providers::ProviderRow;
use crate::error::{Result, StrataError};
use crate::providers::crypto::Sealed;
use crate::providers::ssrf::HostGuard;
use crate::providers::{Capability, ProviderSpec};

use super::engine::chat_client;
use super::{CHAT_PROBE_TIMEOUT_MAX, PROBE_TIMEOUT};

/// The stored sealed key a PUT without `api_key` keeps (see `Registry::kept_key`).
pub(super) fn kept_sealed<'a>(
    cap: Capability,
    spec: &ProviderSpec,
    stored: &'a [ProviderRow],
) -> Result<Option<&'a Sealed>> {
    let Some(row) = stored.iter().find(|r| r.capability == cap.as_str()) else {
        return Ok(None);
    };
    let Some(sealed) = row.sealed_key.as_ref() else {
        return Ok(None);
    };
    if row.base_url != spec.base_url {
        return Err(StrataError::ProviderRejected {
            code: "api_key_required",
            message: format!(
                "{cap}: base_url changed, so the stored key is not reused; send api_key"
            ),
        });
    }
    Ok(Some(sealed))
}

/// The registration probe: a fresh client (never the cache), one minimal call through the same
/// client code requests use. Failure → 422 `probe_failed` naming the provider error class
/// (`auth`, `retryable`, `invalid_request`, `invalid_response`, `timeout`), never the key or URL.
pub(super) async fn probe(cap: Capability, spec: &ProviderSpec, guard: &HostGuard) -> Result<()> {
    match probe_outcome(cap, spec, guard).await? {
        Ok(()) => Ok(()),
        Err(class) => Err(StrataError::ProviderRejected {
            code: "probe_failed",
            message: probe_failed_message(cap, class),
        }),
    }
}

pub(super) fn probe_failed_message(cap: Capability, class: &str) -> String {
    format!("{cap}: the provider probe failed with error class {class}")
}

/// The probe call itself. `Ok(Err(class))` = the provider answered badly (or not in time);
/// `Err` = the input itself is refused (a client that cannot be built, a host the connect-time
/// SSRF guard refuses): the caller's error, 422.
pub(super) async fn probe_outcome(
    cap: Capability,
    spec: &ProviderSpec,
    guard: &HostGuard,
) -> Result<std::result::Result<(), &'static str>> {
    let call = async {
        match cap {
            Capability::Embed => {
                EmbedClient::with_guard(
                    &spec.base_url,
                    spec.api_key.clone(),
                    &spec.model,
                    spec.timeout_ms,
                    guard,
                )
                .map_err(invalid_client)?
                .probe()
                .await
            }
            Capability::Rerank => {
                RerankClient::with_guard(
                    &spec.base_url,
                    spec.api_key.clone(),
                    &spec.model,
                    spec.timeout_ms,
                    guard,
                )
                .map_err(invalid_client)?
                .probe()
                .await
            }
            Capability::Chat => {
                chat_client(spec, guard)
                    .map_err(invalid_client)?
                    .probe()
                    .await
            }
        }
    };
    // a chat probe generates (slower); embed / rerank keep the 10 s bound
    let limit = match cap {
        Capability::Chat => Duration::from_millis(spec.timeout_ms).min(CHAT_PROBE_TIMEOUT_MAX),
        _ => PROBE_TIMEOUT,
    };
    match tokio::time::timeout(limit, call).await {
        Ok(Ok(())) => Ok(Ok(())),
        Ok(Err(e @ StrataError::ProviderRejected { .. })) => Err(e),
        Ok(Err(e)) => {
            tracing::info!(capability = %cap, class = error_class(&e), "provider probe failed");
            Ok(Err(error_class(&e)))
        }
        Err(_) => Ok(Err("timeout")),
    }
}

/// A client that cannot be built from the input (e.g. a key with a newline) is the caller's error.
fn invalid_client(e: StrataError) -> StrataError {
    match e {
        StrataError::Config(m) => StrataError::ProviderRejected {
            code: "invalid_provider",
            message: m,
        },
        other => other,
    }
}
