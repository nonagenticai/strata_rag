use std::future::Future;
use std::net::IpAddr;

use axum::http::HeaderMap;
use serde_json::{Map, Value, json};
use sqlx::types::chrono::{DateTime, Utc};
use uuid::Uuid;

use crate::tenant::Tenant;

use super::COST_SOURCE;

/// The kind of provider call; `service_key` = `strata-rag-<kind>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CallKind {
    Embed,
    Rerank,
    Chat,
}

impl CallKind {
    pub fn as_str(self) -> &'static str {
        match self {
            CallKind::Embed => "embed",
            CallKind::Rerank => "rerank",
            CallKind::Chat => "chat",
        }
    }

    pub fn service_key(self) -> &'static str {
        match self {
            CallKind::Embed => "strata-rag-embed",
            CallKind::Rerank => "strata-rag-rerank",
            CallKind::Chat => "strata-rag-chat",
        }
    }
}

/// Whose money (or hardware) paid for a call (billing's `funding`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Funding {
    LocalGpu,
    PlatformExternal,
    TenantByo,
}

impl Funding {
    pub fn as_str(self) -> &'static str {
        match self {
            Funding::LocalGpu => "local_gpu",
            Funding::PlatformExternal => "platform_external",
            Funding::TenantByo => "tenant_byo",
        }
    }
}

/// Billing's `quantity_unit` for `input_tokens` / `output_tokens`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantityUnit {
    Tokens,
    Passages,
}

impl QuantityUnit {
    pub fn as_str(self) -> &'static str {
        match self {
            QuantityUnit::Tokens => "tokens",
            QuantityUnit::Passages => "passages",
        }
    }
}

/// What served a call: `provider` (a short name derived from the endpoint host, see
/// [`provider_name`]), the `model` sent to it, and who pays.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProviderMeta {
    pub provider: String,
    pub model: String,
    pub funding: Funding,
    /// The endpoint is self-hosted ([`is_local_endpoint`]); decides the funding a platform-funded
    /// call of a tenant-registered provider takes ([`Self::platform_funded`]).
    pub local: bool,
    /// The endpoint meters the call itself (`meters_itself`): strata records no cost event,
    /// a second one would count the same tokens twice.
    pub metered_upstream: bool,
}

impl ProviderMeta {
    /// A provider the tenant registered with its own key: `tenant_byo`.
    pub fn tenant_registered(base_url: &str, model: &str) -> Self {
        ProviderMeta {
            provider: provider_name(base_url),
            model: model.to_string(),
            funding: Funding::TenantByo,
            local: is_local_endpoint(base_url),
            metered_upstream: meters_itself(base_url),
        }
    }

    /// The same provider with the call paid by the platform (spec platform-knowledge §7: the
    /// question's embed for platform leaves, on the platform owner's provider): a `tenant_byo`
    /// funding becomes `local_gpu` on a self-hosted endpoint, else `platform_external`; any other
    /// funding is already the platform's and stays.
    pub fn platform_funded(&self) -> Self {
        let funding = match self.funding {
            Funding::TenantByo if self.local => Funding::LocalGpu,
            Funding::TenantByo => Funding::PlatformExternal,
            other => other,
        };
        ProviderMeta {
            funding,
            ..self.clone()
        }
    }

    /// A deployment default (`providers.toml`): `local_gpu` on a self-hosted endpoint, else
    /// `platform_external` (the platform's key paid a vendor).
    pub fn deployment_default(base_url: &str, model: &str) -> Self {
        let local = is_local_endpoint(base_url);
        ProviderMeta {
            provider: provider_name(base_url),
            model: model.to_string(),
            funding: if local {
                Funding::LocalGpu
            } else {
                Funding::PlatformExternal
            },
            local,
            metered_upstream: false,
        }
    }

    /// An in-process model (fakes, test doubles).
    pub fn in_process(model: &str) -> Self {
        ProviderMeta {
            provider: "in-process".to_string(),
            model: model.to_string(),
            funding: Funding::LocalGpu,
            local: true,
            metered_upstream: false,
        }
    }

    /// The platform's vLLM (behind the gateway): self-hosted.
    pub fn vllm(model: &str) -> Self {
        ProviderMeta {
            provider: "vllm".to_string(),
            model: model.to_string(),
            funding: Funding::LocalGpu,
            local: true,
            metered_upstream: false,
        }
    }
}

/// Domain suffixes that only resolve inside our own networks.
const LOCAL_SUFFIXES: [&str; 6] = [
    ".internal",
    ".local",
    ".localhost",
    ".cluster.local",
    ".svc",
    ".ts.net",
];

fn is_local_domain(host: &str) -> bool {
    host == "localhost" || !host.contains('.') || LOCAL_SUFFIXES.iter().any(|s| host.ends_with(s))
}

fn is_local_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let [a, b, ..] = v4.octets();
            v4.is_private()
                || v4.is_loopback()
                || v4.is_link_local()
                // 100.64/10: the carrier-grade NAT range
                || (a == 100 && (64..128).contains(&b))
        }
        IpAddr::V6(v6) => v6.is_loopback() || (v6.segments()[0] & 0xfe00) == 0xfc00,
    }
}

/// The platform's own API gateway (`api.nonagentic.ai/<service>/...`): the self-hosted services
/// behind it (vLLM, laya) are local GPU, named by their first path segment.
const PLATFORM_DOMAIN: &str = "nonagentic.ai";

fn is_platform_domain(host: &str) -> bool {
    host == PLATFORM_DOMAIN || host.ends_with(&format!(".{PLATFORM_DOMAIN}"))
}

/// The inference-router behind the platform's API gateway. It bills every completion, from the
/// provider's own usage, to the tenant of the licence token the call carries.
const ROUTER_HOST: &str = "api.nonagentic.ai";
const ROUTER_SEGMENT: &str = "inference-router";

/// `true` for a tenant registration of the platform's inference-router
/// (`https://api.nonagentic.ai/inference-router/...`), the one endpoint that records the call's
/// tokens itself. The gateway's other services are not: it counts their requests, not their tokens.
fn meters_itself(base_url: &str) -> bool {
    url::Url::parse(base_url).is_ok_and(|u| {
        u.scheme() == "https"
            && u.port().is_none()
            && u.host_str() == Some(ROUTER_HOST)
            && u.path_segments().and_then(|mut s| s.next()) == Some(ROUTER_SEGMENT)
    })
}

/// `true` for an endpoint on our own hosts: a cluster-internal / private-network / `.local` name, a
/// single-label service name, a private, loopback, link-local or CGNAT address, or the
/// platform's own gateway.
pub fn is_local_endpoint(base_url: &str) -> bool {
    match url::Url::parse(base_url)
        .ok()
        .and_then(|u| u.host().map(|h| h.to_owned()))
    {
        Some(url::Host::Domain(d)) => {
            let d = d.trim_end_matches('.').to_ascii_lowercase();
            is_local_domain(&d) || is_platform_domain(&d)
        }
        Some(url::Host::Ipv4(ip)) => is_local_ip(IpAddr::V4(ip)),
        Some(url::Host::Ipv6(ip)) => is_local_ip(IpAddr::V6(ip)),
        None => false,
    }
}

/// A short provider name from an endpoint URL: the label of a single-label private name
/// (`mlx-api` → `mlx-api`), the registrable name of a public one (`api.voyageai.com` →
/// `voyageai`), the service path segment behind the platform gateway
/// (`api.nonagentic.ai/vllm/v1` → `vllm`), the address itself for an IP. Never the port or
/// credentials.
pub fn provider_name(base_url: &str) -> String {
    let parsed = url::Url::parse(base_url).ok();
    let host = parsed.as_ref().and_then(|u| u.host().map(|h| h.to_owned()));
    match host {
        Some(url::Host::Domain(d)) => {
            let d = d.trim_end_matches('.').to_ascii_lowercase();
            if is_platform_domain(&d) {
                let service = parsed
                    .as_ref()
                    .and_then(|u| u.path_segments())
                    .and_then(|mut segs| segs.next())
                    .filter(|s| !s.is_empty() && *s != "v1");
                return service.unwrap_or("nonagentic").to_ascii_lowercase();
            }
            let labels: Vec<&str> = d.split('.').filter(|l| !l.is_empty()).collect();
            let name = if is_local_domain(&d) {
                labels.first().copied()
            } else if labels.len() >= 2 {
                Some(labels[labels.len() - 2])
            } else {
                labels.first().copied()
            };
            name.unwrap_or("unknown").to_string()
        }
        Some(url::Host::Ipv4(ip)) => ip.to_string(),
        Some(url::Host::Ipv6(ip)) => ip.to_string(),
        None => "unknown".to_string(),
    }
}

/// Billing's tenant-level project id (`tenancy.tenant_level_project_id`): the 32 hex digits of
/// the tenant uuid, reversed, as a uuid. Sent as `project_id` when the caller named no project.
/// An involution. Fixed vector: `0195f48b-d000-7000-8000-000000000100` →
/// `00100000-0000-0008-0007-000db84f5910`.
pub fn tenant_level_project_id(tenant: Uuid) -> Uuid {
    // reversing the hex string = reversing the bytes, then the two nibbles of each byte
    let b = tenant.as_u128().swap_bytes();
    let lo = 0x0f0f_0f0f_0f0f_0f0f_0f0f_0f0f_0f0f_0f0f_u128;
    Uuid::from_u128(((b & lo) << 4) | ((b >> 4) & lo))
}

/// The caller's attribution headers, read once per request by the API middleware.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Caller {
    pub project_id: Option<Uuid>,
    /// The calling app's licences-registry key (see [`app_header`]).
    pub app_id: Option<String>,
    pub actor_id: Option<Uuid>,
    pub license_id: Option<Uuid>,
}

/// One header holding one non-nil uuid; absent, repeated or malformed → `None`.
fn uuid_header(h: &HeaderMap, name: &str) -> Option<Uuid> {
    let mut values = h.get_all(name).iter();
    let v = values.next()?;
    if values.next().is_some() {
        return None;
    }
    Uuid::parse_str(v.to_str().ok()?.trim())
        .ok()
        .filter(|u| !u.is_nil())
}

/// Longest relayed `X-App-Id`: registry keys are short slugs, anything longer is not one.
const APP_ID_MAX_LEN: usize = 128;

/// One `X-App-Id` holding a relayable app key: trimmed, non-empty, at most [`APP_ID_MAX_LEN`]
/// printable ASCII characters (it rides the next hop's header and lands in billing), not a nil
/// uuid. Absent, repeated or unrelayable → `None` (an absence, never repaired). Same screen as
/// `kag_common.attribution`.
fn app_header(h: &HeaderMap) -> Option<String> {
    let mut values = h.get_all("x-app-id").iter();
    let v = values.next()?;
    if values.next().is_some() {
        return None;
    }
    let v = v.to_str().ok()?.trim_matches([' ', '\t']);
    let relayable = !v.is_empty()
        && v.len() <= APP_ID_MAX_LEN
        && v.chars().all(|c| (' '..='~').contains(&c))
        && !matches!(Uuid::parse_str(v), Ok(u) if u.is_nil());
    relayable.then(|| v.to_string())
}

impl Caller {
    pub fn from_headers(h: &HeaderMap) -> Self {
        Caller {
            project_id: uuid_header(h, "x-project-id"),
            app_id: app_header(h),
            actor_id: uuid_header(h, "x-actor-id"),
            license_id: uuid_header(h, "x-license-id"),
        }
    }
}

tokio::task_local! {
    static CALLER: Caller;
}

/// Runs `f` (a request) with `caller` as its attribution: every provider call it makes reads it
/// through [`current_caller`]. Provider calls run inside the request's task (joins, not spawns).
pub async fn with_caller<F: Future>(caller: Caller, f: F) -> F::Output {
    CALLER.scope(caller, f).await
}

/// The running request's caller; none outside a request (CLI, background work).
pub fn current_caller() -> Caller {
    CALLER.try_with(Caller::clone).unwrap_or_default()
}

/// Who a metered call is billed to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Attribution {
    pub tenant: Tenant,
    pub caller: Caller,
}

impl Attribution {
    pub fn project_id(&self) -> Uuid {
        self.caller
            .project_id
            .unwrap_or_else(|| tenant_level_project_id(self.tenant.id()))
    }
}

/// What one call consumed.
#[derive(Clone, Debug)]
pub struct Usage {
    pub call: CallKind,
    pub input: u64,
    pub output: u64,
    pub unit: QuantityUnit,
    pub latency_ms: u64,
    pub extra: Map<String, Value>,
}

/// One cost event: the flat field list `XADD` writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CostEvent(pub Vec<(&'static str, String)>);

impl CostEvent {
    pub fn get(&self, key: &str) -> Option<&str> {
        self.0
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| v.as_str())
    }
}

/// The event for one call (pure; see the module docs for the field map).
pub fn cost_event(
    attr: &Attribution,
    meta: &ProviderMeta,
    usage: &Usage,
    event_key: Uuid,
    at: DateTime<Utc>,
) -> CostEvent {
    let mut extra = usage.extra.clone();
    extra.insert("call".to_string(), json!(usage.call.as_str()));
    if meta.funding == Funding::TenantByo {
        extra.insert("byo".to_string(), Value::Bool(true));
    }
    let opt = |u: Option<Uuid>| u.map(|u| u.to_string()).unwrap_or_default();
    CostEvent(vec![
        ("tenant_id", attr.tenant.id().to_string()),
        ("project_id", attr.project_id().to_string()),
        ("app_id", attr.caller.app_id.clone().unwrap_or_default()),
        ("actor_id", opt(attr.caller.actor_id)),
        ("license_id", opt(attr.caller.license_id)),
        ("subject_id", String::new()),
        ("service_key", usage.call.service_key().to_string()),
        ("cost_source", COST_SOURCE.to_string()),
        ("provider", meta.provider.clone()),
        ("model", meta.model.clone()),
        ("served_model", meta.model.clone()),
        ("input_tokens", usage.input.to_string()),
        ("output_tokens", usage.output.to_string()),
        ("quantity_unit", usage.unit.as_str().to_string()),
        ("funding", meta.funding.as_str().to_string()),
        ("latency_ms", usage.latency_ms.to_string()),
        ("provider_request_id", String::new()),
        ("usage_extra", Value::Object(extra).to_string()),
        ("event_key", event_key.to_string()),
        // RFC 3339, UTC, microseconds
        ("timestamp", at.format("%Y-%m-%dT%H:%M:%S%.6fZ").to_string()),
    ])
}

impl CostEvent {
    /// The event's `event_key` (always set by [`cost_event`]).
    pub fn event_key(&self) -> Option<Uuid> {
        self.get("event_key").and_then(|k| Uuid::parse_str(k).ok())
    }

    /// The event's `tenant_id` (always set by [`cost_event`]).
    pub fn tenant_id(&self) -> Option<Uuid> {
        self.get("tenant_id").and_then(|t| Uuid::parse_str(t).ok())
    }

    /// The field map as a JSON object (`metering_outbox.payload`).
    pub fn payload(&self) -> String {
        let m: Map<String, Value> = self
            .0
            .iter()
            .map(|(k, v)| (k.to_string(), Value::String(v.clone())))
            .collect();
        Value::Object(m).to_string()
    }
}

/// A new event for `usage`: a fresh uuid v7 `event_key` and the current time. The key is made here,
/// once, and travels in the outbox row, so every re-delivery of the event carries the same key.
pub fn record(attr: &Attribution, meta: &ProviderMeta, usage: &Usage) -> CostEvent {
    cost_event(attr, meta, usage, Uuid::now_v7(), Utc::now())
}
