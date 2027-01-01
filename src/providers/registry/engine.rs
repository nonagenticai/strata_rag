use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use sqlx::types::chrono::{DateTime, Utc};

use crate::clients::chat::{ChatClient, ChatOptions};
use crate::clients::embed::EmbedClient;
use crate::clients::rerank::RerankClient;
use crate::config::Secret;
use crate::db::providers::{self as rows, ProviderRow};
use crate::error::{Result, StrataError};
use crate::inference::{ChatLane, EmbedLane, InferenceHandle, LaneFault, Limits, RerankLane};
use crate::metering::ProviderMeta;
use crate::providers::crypto::{KeyCipher, Sealed};
use crate::providers::deployment::{Deployment, Mode};
use crate::providers::ssrf::HostGuard;
use crate::providers::{Capability, ProviderSpec, Rejection, validate};
use crate::tenant::Tenant;
use crate::vecmath::DIM;

use super::probe::{kept_sealed, probe, probe_failed_message, probe_outcome};
use super::types::{
    CapabilityView, DefaultView, PreparedStoreProviders, ProviderInput, ProviderTestResult,
    ProviderView, ProvidersView, PutProviders, PutStoreProviders, STORE_CAPABILITIES,
    STORE_UNCONFIGURED, StoreCapabilityView, StoreProvidersView, TestProvider, UNCONFIGURED,
    parse_capability,
};
use super::{
    MAX_TENANT_CHAT_TIMEOUT_MS, MAX_TENANT_EMBED_TIMEOUT_MS, MAX_TENANT_RERANK_TIMEOUT_MS,
    TENANT_RERANK_BUDGET, registered_timeout_ms,
};

/// Deployment-wide lane settings applied to every resolved embed provider.
#[derive(Debug, Clone, Copy)]
pub struct LaneLimits {
    /// Texts per ingest embed request (`STRATA_BULK_EMBED_BATCH`).
    pub embed_batch: usize,
    /// Concurrent ingest embed requests per embed provider (`STRATA_PROVIDER_BULK_CONCURRENCY`),
    /// never more than the provider's own `concurrency`.
    pub bulk_concurrency: usize,
}

impl Default for LaneLimits {
    fn default() -> Self {
        LaneLimits {
            embed_batch: 32,
            bulk_concurrency: 2,
        }
    }
}

#[derive(Clone)]
pub(super) enum Lane {
    Embed(Arc<EmbedLane>),
    Rerank(Arc<RerankLane>),
    Chat(Arc<ChatLane>),
}

struct Cached {
    updated_at: DateTime<Utc>,
    lane: Lane,
}

/// Whose registration a cached lane was built from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Scope {
    Tenant(Tenant),
    /// A `store_providers` row of this store.
    Store(uuid::Uuid),
}

/// The engine's provider source.
pub struct Providers(Source);

enum Source {
    /// One handle for every tenant (tests, in-process tools): no registrations.
    Fixed(InferenceHandle),
    Registry(Box<Registry>),
}

struct Registry {
    pool: sqlx::PgPool,
    deployment: Deployment,
    cipher: Option<KeyCipher>,
    limits: LaneLimits,
    /// The dev defaults' lanes, built once (`None` in production or when not configured).
    default_embed: Option<Arc<EmbedLane>>,
    default_rerank: Option<Arc<RerankLane>>,
    default_chat: Option<Arc<ChatLane>>,
    cache: Mutex<HashMap<(Scope, Capability), Cached>>,
}

/// Who pays for a lane's calls (`crate::metering`): the tenant's own registration, or the
/// deployment's default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Owner {
    Tenant,
    Deployment,
}

fn meta(owner: Owner, spec: &ProviderSpec) -> ProviderMeta {
    match owner {
        Owner::Tenant => ProviderMeta::tenant_registered(&spec.base_url, &spec.model),
        Owner::Deployment => ProviderMeta::deployment_default(&spec.base_url, &spec.model),
    }
}

/// `guard`: on for a tenant registration under the SSRF guard (`crate::providers::ssrf`).
fn build_embed(
    spec: &ProviderSpec,
    limits: LaneLimits,
    guard: &HostGuard,
    owner: Owner,
) -> Result<Arc<EmbedLane>> {
    let client = EmbedClient::with_guard(
        &spec.base_url,
        spec.api_key.clone(),
        &spec.model,
        spec.timeout_ms,
        guard,
    )?;
    Ok(Arc::new(
        EmbedLane::new(
            Arc::new(client),
            spec.embed_model_id(),
            Limits {
                embed_batch: limits.embed_batch,
                query_concurrency: spec.concurrency,
                bulk_concurrency: limits.bulk_concurrency.min(spec.concurrency),
            },
        )
        .with_meta(meta(owner, spec)),
    ))
}

fn build_rerank(spec: &ProviderSpec, guard: &HostGuard, owner: Owner) -> Result<Arc<RerankLane>> {
    let client = RerankClient::with_guard(
        &spec.base_url,
        spec.api_key.clone(),
        &spec.model,
        spec.timeout_ms,
        guard,
    )?;
    let lane = RerankLane::new(Arc::new(client), spec.concurrency).with_meta(meta(owner, spec));
    Ok(Arc::new(match owner {
        // somebody else runs this endpoint: it may not hold a search longer than the budget
        Owner::Tenant => lane.with_budget(TENANT_RERANK_BUDGET),
        Owner::Deployment => lane,
    }))
}

pub(super) fn chat_client(spec: &ProviderSpec, guard: &HostGuard) -> Result<ChatClient> {
    ChatClient::with_guard(
        &spec.base_url,
        spec.api_key.clone(),
        &spec.model,
        spec.timeout_ms,
        ChatOptions {
            thinking: spec.thinking,
            temperature: spec.temperature,
        },
        guard,
    )
}

/// `routed`: the deployment default's `[default.chat] routed` (always `false` for a tenant lane).
fn build_chat(
    spec: &ProviderSpec,
    guard: &HostGuard,
    owner: Owner,
    routed: bool,
) -> Result<Arc<ChatLane>> {
    Ok(Arc::new(
        ChatLane::new(
            Arc::new(chat_client(spec, guard)?.with_routed(routed)),
            spec.concurrency,
        )
        .with_meta(meta(owner, spec))
        .with_routed(routed),
    ))
}

/// A tenant registration's lane.
pub(super) fn build(
    cap: Capability,
    spec: &ProviderSpec,
    limits: LaneLimits,
    guard: &HostGuard,
) -> Result<Lane> {
    Ok(match cap {
        Capability::Embed => Lane::Embed(build_embed(spec, limits, guard, Owner::Tenant)?),
        Capability::Rerank => Lane::Rerank(build_rerank(spec, guard, Owner::Tenant)?),
        // a tenant's own provider is never the inference-router lane
        Capability::Chat => Lane::Chat(build_chat(spec, guard, Owner::Tenant, false)?),
    })
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// A stored row as a spec (key not yet attached).
fn spec_of(row: &ProviderRow) -> ProviderSpec {
    let stored_ms = u64::try_from(row.timeout_ms).unwrap_or(1);
    ProviderSpec {
        base_url: row.base_url.clone(),
        dialect: row.dialect.clone(),
        model: row.model.clone(),
        model_id: row.model_id.clone(),
        dims: row.dims,
        regions: row.regions.clone(),
        zdr: row.zdr,
        timeout_ms: Capability::ALL
            .into_iter()
            .find(|c| c.as_str() == row.capability)
            .map_or(stored_ms, |c| registered_timeout_ms(c, Some(stored_ms))),
        concurrency: usize::try_from(row.concurrency).unwrap_or(1),
        api_key: None,
        thinking: row.thinking,
        temperature: row.temperature,
    }
}

/// Equal in every field but `api_key`. Destructured, so a new field cannot be left out.
fn same_settings(a: &ProviderSpec, b: &ProviderSpec) -> bool {
    let ProviderSpec {
        base_url,
        dialect,
        model,
        model_id,
        dims,
        regions,
        zdr,
        timeout_ms,
        concurrency,
        api_key: _,
        thinking,
        temperature,
    } = a;
    *base_url == b.base_url
        && *dialect == b.dialect
        && *model == b.model
        && *model_id == b.model_id
        && *dims == b.dims
        && *regions == b.regions
        && *zdr == b.zdr
        && *timeout_ms == b.timeout_ms
        && *concurrency == b.concurrency
        && *thinking == b.thinking
        && *temperature == b.temperature
}

fn rejected(r: Rejection) -> StrataError {
    StrataError::ProviderRejected {
        code: r.code,
        message: r.message,
    }
}
pub(super) type DefaultLanes = (
    Option<Arc<EmbedLane>>,
    Option<Arc<RerankLane>>,
    Option<Arc<ChatLane>>,
);

/// The dev defaults' lanes (`None` each in production or when not configured).
pub(super) fn default_lanes(deployment: &Deployment, limits: LaneLimits) -> Result<DefaultLanes> {
    if deployment.mode != Mode::Dev {
        return Ok((None, None, None));
    }
    Ok((
        deployment
            .default_embed
            .as_ref()
            // operator-set defaults are exempt from the SSRF guard
            .map(|s| build_embed(s, limits, &HostGuard::Off, Owner::Deployment))
            .transpose()?,
        deployment
            .default_rerank
            .as_ref()
            .map(|s| build_rerank(s, &HostGuard::Off, Owner::Deployment))
            .transpose()?,
        deployment
            .default_chat
            .as_ref()
            .map(|s| {
                build_chat(
                    s,
                    &HostGuard::Off,
                    Owner::Deployment,
                    deployment.default_chat_routed,
                )
            })
            .transpose()?,
    ))
}

impl Providers {
    /// The same handle for every tenant (tests, in-process tools).
    pub fn fixed(inf: InferenceHandle) -> Self {
        Providers(Source::Fixed(inf))
    }

    /// Tenant registrations over `pool`, with `deployment`'s policy and (dev) defaults. Refuses to
    /// start when a stored key exists and `cipher` is `None` (`STRATA_PROVIDER_KEY` unset).
    pub async fn registry(
        pool: sqlx::PgPool,
        deployment: Deployment,
        cipher: Option<KeyCipher>,
        limits: LaneLimits,
    ) -> Result<Self> {
        if cipher.is_none() && rows::any_stored_key(&pool).await? {
            return Err(StrataError::Config(
                "tenant provider keys are stored but STRATA_PROVIDER_KEY is unset; set it to the \
                 key they were sealed with"
                    .to_string(),
            ));
        }
        let (default_embed, default_rerank, default_chat) = default_lanes(&deployment, limits)?;
        Ok(Providers(Source::Registry(Box::new(Registry {
            pool,
            deployment,
            cipher,
            limits,
            default_embed,
            default_rerank,
            default_chat,
            cache: Mutex::new(HashMap::new()),
        }))))
    }

    /// Fixed providers with `chat` added; a registry is returned unchanged.
    pub fn with_fixed_chat(self, chat: Arc<dyn crate::inference::Chat>) -> Self {
        match self.0 {
            Source::Fixed(inf) => Providers(Source::Fixed(inf.with_chat(chat))),
            other => Providers(other),
        }
    }

    /// The deployment layer, when this is a registry.
    pub fn deployment(&self) -> Option<&Deployment> {
        match &self.0 {
            Source::Fixed(_) => None,
            Source::Registry(r) => Some(&r.deployment),
        }
    }

    /// `tenant`'s providers for one request that acts on no particular store.
    pub async fn resolve(&self, tenant: Tenant) -> Result<InferenceHandle> {
        self.resolve_for(tenant, None).await
    }

    /// The providers of one request acting on `store` (of `tenant`): per capability the
    /// registration nearest to the store, else the tenant's, else the dev default. `None` = the
    /// tenant's. A store that is not `tenant`'s binds nothing (the caller's lookup answers 404).
    pub async fn resolve_for(
        &self,
        tenant: Tenant,
        store: Option<uuid::Uuid>,
    ) -> Result<InferenceHandle> {
        match &self.0 {
            Source::Fixed(inf) => Ok(inf.clone()),
            Source::Registry(r) => r.resolve(tenant, store).await,
        }
    }

    /// What the unauthenticated `/health` probes: the fixed handle, or the DEFAULT providers of a
    /// dev deployment. Never a tenant's registration (production: nothing).
    pub fn health_handle(&self) -> InferenceHandle {
        match &self.0 {
            Source::Fixed(inf) => inf.clone(),
            Source::Registry(r) => InferenceHandle::from_lanes(
                r.default_embed.clone(),
                r.default_rerank.clone(),
                r.default_chat.clone(),
            ),
        }
    }

    pub async fn view(&self, tenant: Tenant) -> Result<ProvidersView> {
        match &self.0 {
            Source::Fixed(_) => Err(fixed_has_no_registry()),
            Source::Registry(r) => r.view(tenant).await,
        }
    }

    pub async fn replace(&self, tenant: Tenant, body: PutProviders) -> Result<ProvidersView> {
        match &self.0 {
            Source::Fixed(_) => Err(fixed_has_no_registry()),
            Source::Registry(r) => r.replace(tenant, body).await,
        }
    }

    /// The store view; `embed_model` is the store's `stores.embed_model` (the caller read the
    /// store within `tenant`).
    pub async fn store_view(
        &self,
        tenant: Tenant,
        store: uuid::Uuid,
        embed_model: String,
    ) -> Result<StoreProvidersView> {
        match &self.0 {
            Source::Fixed(_) => Err(fixed_has_no_registry()),
            Source::Registry(r) => r.store_view(tenant, store, embed_model).await,
        }
    }

    /// Validates, probes and seals a store PUT (nothing is written: the engine writes it under
    /// the store's row lock).
    pub async fn prepare_store(
        &self,
        tenant: Tenant,
        store: uuid::Uuid,
        body: PutStoreProviders,
    ) -> Result<PreparedStoreProviders> {
        match &self.0 {
            Source::Fixed(_) => Err(fixed_has_no_registry()),
            Source::Registry(r) => r.prepare_store(tenant, store, body).await,
        }
    }

    /// Probes one provider the tenant has not saved: the same validation, SSRF guard and live
    /// probe as `PUT /api/tenant/providers`, storing nothing, caching nothing and metering nothing
    /// (a fresh client, never a metered lane: a probe is not a tenant's use).
    pub async fn test(&self, tenant: Tenant, body: TestProvider) -> Result<ProviderTestResult> {
        match &self.0 {
            Source::Fixed(_) => Err(fixed_has_no_registry()),
            Source::Registry(r) => r.test(tenant, body).await,
        }
    }

    /// Drops this replica's cached lanes of `store`'s rows (after a write, also a failed one).
    pub fn forget_store(&self, store: uuid::Uuid) {
        if let Source::Registry(r) = &self.0 {
            lock(&r.cache).retain(|(s, _), _| *s != Scope::Store(store));
        }
    }
}

fn fixed_has_no_registry() -> StrataError {
    StrataError::Config("this engine has fixed providers and no tenant registry".to_string())
}
impl Registry {
    async fn resolve(&self, tenant: Tenant, store: Option<uuid::Uuid>) -> Result<InferenceHandle> {
        let versions = rows::versions(&self.pool, tenant).await?;
        let bound = match store {
            Some(id) => rows::lineage_versions(&self.pool, tenant, id).await?,
            None => Vec::new(),
        };
        let mut embed = None;
        let mut rerank = None;
        let mut chat = None;
        let mut faults: Vec<(Capability, LaneFault)> = Vec::new();
        'caps: for cap in Capability::ALL {
            // the store's (or its nearest ancestor's) row first, then the tenant's
            let holder = bound
                .iter()
                .find(|(c, _, _)| c == cap.as_str())
                .map(|(_, holder, at)| (Scope::Store(*holder), *at));
            let own = versions
                .iter()
                .find(|(c, _)| c == cap.as_str())
                .map(|(_, at)| (Scope::Tenant(tenant), *at));
            if own.is_none() {
                lock(&self.cache).remove(&(Scope::Tenant(tenant), cap));
            }
            let mut lane = None;
            for (scope, at) in [holder, own].into_iter().flatten() {
                match self.scoped_lane(tenant, scope, cap, at).await {
                    Ok(Some(l)) => {
                        lane = Some(l);
                        break;
                    }
                    // deleted since the version read: the next layer
                    Ok(None) => {}
                    Err(e) => {
                        // this capability is unusable; the others still serve the request
                        tracing::warn!(
                            %tenant,
                            capability = %cap,
                            store = ?store,
                            code = e.code(),
                            "provider registration unusable"
                        );
                        faults.push((cap, LaneFault::of(&e)));
                        continue 'caps;
                    }
                }
            }
            match (cap, lane) {
                (Capability::Embed, Some(Lane::Embed(l))) => embed = Some(l),
                (Capability::Rerank, Some(Lane::Rerank(l))) => rerank = Some(l),
                (Capability::Chat, Some(Lane::Chat(l))) => chat = Some(l),
                (Capability::Embed, _) => embed = self.default_embed.clone(),
                (Capability::Rerank, _) => rerank = self.default_rerank.clone(),
                (Capability::Chat, _) => chat = self.default_chat.clone(),
            }
        }
        Ok(faults.into_iter().fold(
            InferenceHandle::from_lanes(embed, rerank, chat),
            |inf, (cap, fault)| inf.with_fault(cap.as_str(), fault),
        ))
    }

    /// The cached lane of `scope`'s row for the version `at`, else the row loaded, decrypted and
    /// built. `None` when the row was deleted since the version read (the caller falls back).
    async fn scoped_lane(
        &self,
        tenant: Tenant,
        scope: Scope,
        cap: Capability,
        at: DateTime<Utc>,
    ) -> Result<Option<Lane>> {
        if let Some(c) = lock(&self.cache).get(&(scope, cap))
            && c.updated_at == at
        {
            return Ok(Some(c.lane.clone()));
        }
        let row = match scope {
            Scope::Tenant(_) => rows::get(&self.pool, tenant, cap).await?,
            Scope::Store(id) => rows::store_get(&self.pool, tenant, id, cap).await?,
        };
        let Some(row) = row else {
            return Ok(None);
        };
        // A stored row is re-checked before any client is built from it: rows stored before the
        // guard existed, and IP literals (which never pass through the connect-time resolver).
        if self.guarded()
            && let Err(r) = crate::providers::ssrf::check_static(cap, &row.base_url)
        {
            tracing::warn!(%tenant, capability = %cap, "stored provider host not allowed; refusing");
            return Err(rejected(r));
        }
        let mut spec = spec_of(&row);
        spec.api_key = match scope {
            Scope::Tenant(_) => self.open_key(tenant, cap, row.sealed_key.as_ref())?,
            Scope::Store(id) => self.open_store_key(tenant, id, cap, row.sealed_key.as_ref())?,
        };
        let lane = build(cap, &spec, self.limits, &self.guard())?;
        let mut cache = lock(&self.cache);
        // a newer version cached by a concurrent request wins
        match cache.get(&(scope, cap)) {
            Some(c) if c.updated_at > row.updated_at => Ok(Some(c.lane.clone())),
            _ => {
                cache.insert(
                    (scope, cap),
                    Cached {
                        updated_at: row.updated_at,
                        lane: lane.clone(),
                    },
                );
                Ok(Some(lane))
            }
        }
    }

    /// Tenant registrations are under the SSRF guard unless the dev-only policy flag lifts it.
    fn guarded(&self) -> bool {
        !self.deployment.policy.allow_internal_provider_hosts
    }

    /// [`Self::guarded`] as the clients take it, with the policy's trusted hosts.
    fn guard(&self) -> HostGuard {
        if self.guarded() {
            HostGuard::On(self.deployment.policy.trusted_provider_hosts.clone())
        } else {
            HostGuard::Off
        }
    }

    fn cipher(&self) -> Result<&KeyCipher> {
        self.cipher.as_ref().ok_or_else(|| {
            StrataError::ProviderKeyUnavailable(
                "STRATA_PROVIDER_KEY is not set on this deployment".to_string(),
            )
        })
    }

    fn open_key(
        &self,
        tenant: Tenant,
        cap: Capability,
        sealed: Option<&Sealed>,
    ) -> Result<Option<Secret>> {
        sealed
            .map(|s| self.cipher()?.open(tenant, cap, s))
            .transpose()
    }

    fn open_store_key(
        &self,
        tenant: Tenant,
        store: uuid::Uuid,
        cap: Capability,
        sealed: Option<&Sealed>,
    ) -> Result<Option<Secret>> {
        sealed
            .map(|s| self.cipher()?.open_store(tenant, store, cap, s))
            .transpose()
    }

    async fn view(&self, tenant: Tenant) -> Result<ProvidersView> {
        let stored = rows::list(&self.pool, tenant).await?;
        let view = |cap: Capability| {
            if let Some(row) = stored.iter().find(|r| r.capability == cap.as_str()) {
                return CapabilityView {
                    source: "tenant",
                    provider: Some(ProviderView::of(
                        cap,
                        &spec_of(row),
                        row.sealed_key.is_some(),
                        Some(row.updated_at),
                    )),
                    default: None,
                };
            }
            match (self.deployment.mode, self.deployment.default_for(cap)) {
                (Mode::Dev, Some(spec)) => CapabilityView {
                    source: "default",
                    provider: None,
                    default: Some(DefaultView {
                        dialect: spec.dialect.clone(),
                        model: spec.model.clone(),
                        dims: spec.dims,
                    }),
                },
                _ => UNCONFIGURED,
            }
        };
        Ok(ProvidersView {
            embed: view(Capability::Embed),
            rerank: view(Capability::Rerank),
            chat: view(Capability::Chat),
        })
    }

    async fn replace(&self, tenant: Tenant, body: PutProviders) -> Result<ProvidersView> {
        let cipher = self.cipher()?;
        let stored = rows::list(&self.pool, tenant).await?;
        let mut set: Vec<(Capability, ProviderSpec)> = Vec::new();
        let mut unchanged: Vec<Capability> = Vec::new();
        for (cap, input) in [
            (Capability::Embed, body.embed),
            (Capability::Rerank, body.rerank),
            (Capability::Chat, body.chat),
        ] {
            let Some(input) = input else { continue };
            // the policy and SSRF rules hold for an unchanged registration too
            let mut spec = self.checked_spec(cap, input).await?;
            if spec.api_key.is_none() {
                spec.api_key = self.kept_key(tenant, cap, &spec, &stored)?;
            }
            if self.is_stored(tenant, cap, &spec, &stored) {
                unchanged.push(cap);
            }
            set.push((cap, spec));
        }
        // live probes of the new and changed registrations, concurrently, each bounded by
        // PROBE_TIMEOUT; an unchanged one whose provider is down must not block the others
        let guard = self.guard();
        futures_util::future::try_join_all(
            set.iter()
                .filter(|(cap, _)| !unchanged.contains(cap))
                .map(|(cap, spec)| probe(*cap, spec, &guard)),
        )
        .await?;

        let sealed: Vec<(Capability, &ProviderSpec, Option<Sealed>)> = set
            .iter()
            .map(|(cap, spec)| {
                let key = spec
                    .api_key
                    .as_ref()
                    .map(|k| cipher.seal(tenant, *cap, k))
                    .transpose()?;
                Ok((*cap, spec, key))
            })
            .collect::<Result<_>>()?;
        let result = async {
            let mut tx = self.pool.begin().await?;
            for cap in Capability::ALL {
                match sealed.iter().find(|(c, _, _)| *c == cap) {
                    Some((_, spec, key)) => {
                        rows::upsert(&mut tx, tenant, cap, spec, key.as_ref()).await?
                    }
                    None => rows::delete(&mut tx, tenant, cap).await?,
                }
            }
            tx.commit().await?;
            Ok::<(), StrataError>(())
        }
        .await;
        // also on failure: a partly applied write must not leave a stale client behind
        lock(&self.cache).retain(|(s, _), _| *s != Scope::Tenant(tenant));
        result?;
        tracing::info!(
            %tenant,
            embed = set.iter().any(|(c, _)| *c == Capability::Embed),
            rerank = set.iter().any(|(c, _)| *c == Capability::Rerank),
            chat = set.iter().any(|(c, _)| *c == Capability::Chat),
            ?unchanged,
            "tenant providers replaced"
        );
        self.view(tenant).await
    }

    /// The stored key a PUT without `api_key` keeps: only for the same `base_url` (a stored key
    /// is never sent to a new host). A changed `base_url` with a stored key and no new key → 422
    /// `api_key_required`; no stored key → none.
    fn kept_key(
        &self,
        tenant: Tenant,
        cap: Capability,
        spec: &ProviderSpec,
        stored: &[ProviderRow],
    ) -> Result<Option<Secret>> {
        match kept_sealed(cap, spec, stored)? {
            Some(sealed) => self.open_key(tenant, cap, Some(sealed)),
            None => Ok(None),
        }
    }

    /// Whether `spec` (its kept key attached) is exactly `tenant`'s stored `cap` registration:
    /// every setting and the key. A stored key that does not open counts as changed, so a PUT
    /// with a new key can still repair the row.
    fn is_stored(
        &self,
        tenant: Tenant,
        cap: Capability,
        spec: &ProviderSpec,
        stored: &[ProviderRow],
    ) -> bool {
        let Some(row) = stored.iter().find(|r| r.capability == cap.as_str()) else {
            return false;
        };
        let same_key = match (&spec.api_key, &row.sealed_key) {
            (None, None) => true,
            (Some(key), Some(sealed)) => self
                .open_key(tenant, cap, Some(sealed))
                .is_ok_and(|k| k.is_some_and(|k| k.expose() == key.expose())),
            _ => false,
        };
        same_key && same_settings(spec, &spec_of(row))
    }

    /// A registration's input as a spec, under every registration rule: the shared validation,
    /// the tenant timeout caps, and (guarded) the SSRF check of its host.
    async fn checked_spec(&self, cap: Capability, input: ProviderInput) -> Result<ProviderSpec> {
        let spec = input.into_spec(cap);
        validate(cap, &spec, self.deployment.region, &self.deployment.policy).map_err(rejected)?;
        let max_timeout = match cap {
            Capability::Embed => MAX_TENANT_EMBED_TIMEOUT_MS,
            Capability::Rerank => MAX_TENANT_RERANK_TIMEOUT_MS,
            Capability::Chat => MAX_TENANT_CHAT_TIMEOUT_MS,
        };
        if spec.timeout_ms > max_timeout {
            return Err(StrataError::ProviderRejected {
                code: "invalid_provider",
                message: format!("{cap}: timeout_ms must be at most {max_timeout}"),
            });
        }
        if let HostGuard::On(trusted) = self.guard() {
            crate::providers::ssrf::check_registration(cap, &spec.base_url, &trusted)
                .await
                .map_err(rejected)?;
        }
        Ok(spec)
    }

    async fn test(&self, tenant: Tenant, body: TestProvider) -> Result<ProviderTestResult> {
        let cap = parse_capability(&body.capability)?;
        let model = body.model.clone();
        let region = self.deployment.region;
        let input = ProviderInput {
            base_url: body.base_url,
            dialect: body.dialect,
            model: body.model,
            model_id: body.model_id,
            dims: match cap {
                Capability::Embed => body.dims.or(Some(DIM as i32)),
                _ => body.dims,
            },
            regions: body
                .regions
                .unwrap_or_else(|| vec![region.as_str().to_string()]),
            zdr: body.zdr.unwrap_or(true),
            timeout_ms: body.timeout_ms,
            concurrency: body.concurrency,
            api_key: body.api_key,
            thinking: body.thinking,
            temperature: body.temperature,
        };
        let mut spec = match self.checked_spec(cap, input).await {
            Ok(spec) => spec,
            Err(e) if Self::probe_internal(&e) => {
                return Ok(Self::probe_unavailable(cap, &model, &e));
            }
            Err(e) => return Err(e),
        };
        if spec.api_key.is_none() {
            let stored = match rows::list(&self.pool, tenant).await {
                Ok(stored) => stored,
                Err(e) if Self::probe_internal(&e) => {
                    return Ok(Self::probe_unavailable(cap, &model, &e));
                }
                Err(e) => return Err(e),
            };
            spec.api_key = match kept_sealed(cap, &spec, &stored) {
                Ok(Some(sealed)) => match self.open_key(tenant, cap, Some(sealed)) {
                    Ok(key) => key,
                    Err(e) if Self::probe_internal(&e) => {
                        return Ok(Self::probe_unavailable(cap, &model, &e));
                    }
                    Err(e) => return Err(e),
                },
                Ok(None) => None,
                Err(StrataError::ProviderRejected { .. }) => {
                    return Err(StrataError::ProviderRejected {
                        code: "secret_required_for_new_host",
                        message: format!(
                            "{cap}: base_url differs from the stored registration, so its key is \
                             not sent there; send api_key"
                        ),
                    });
                }
                Err(e) => return Err(e),
            };
        }
        let guard = self.guard();
        let started = std::time::Instant::now();
        let outcome = match probe_outcome(cap, &spec, &guard).await {
            Ok(outcome) => outcome,
            Err(e) if Self::probe_internal(&e) => {
                return Ok(Self::probe_unavailable(cap, &model, &e));
            }
            Err(e) => return Err(e),
        };
        let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        tracing::info!(
            %tenant,
            capability = %cap,
            ok = outcome.is_ok(),
            latency_ms,
            "provider test probe"
        );
        Ok(match outcome {
            Ok(()) => ProviderTestResult {
                ok: true,
                capability: cap.as_str(),
                model: spec.model,
                latency_ms,
                dims: (cap == Capability::Embed).then_some(DIM),
                error_class: None,
                detail: format!("{cap}: the provider answered the probe"),
            },
            Err(class) => ProviderTestResult {
                ok: false,
                capability: cap.as_str(),
                model: spec.model,
                latency_ms,
                dims: None,
                error_class: Some(class),
                detail: probe_failed_message(cap, class),
            },
        })
    }

    /// A probe is a diagnostic: an error the service itself hit (a database, the key store, an
    /// upstream it cannot reach) is reported as `ok: false`, not as the 5xx the same failure
    /// means for a save. The answer never carries the error's own text, which can name a
    /// database or a provider URL.
    fn probe_internal(e: &StrataError) -> bool {
        e.status() >= 500
    }

    /// An error no retry can fix: the deployment has no provider key store
    /// (`STRATA_PROVIDER_KEY` unset) or an unusable configuration. Reported as `misconfigured`,
    /// with advice that does not tell the caller to retry.
    fn probe_permanent(e: &StrataError) -> bool {
        matches!(
            e,
            StrataError::ProviderKeyUnavailable(_) | StrataError::Config(_)
        )
    }

    /// `ok: false` for an error the service itself hit. The real error is logged server-side —
    /// WARN for a permanent misconfiguration, ERROR for a transient fault — with the capability
    /// and provider model, never the URL or key. The answer carries only the class and a safe
    /// detail; the error's own text can name a database or a provider URL, so it stays in the log.
    fn probe_unavailable(cap: Capability, model: &str, e: &StrataError) -> ProviderTestResult {
        let permanent = Self::probe_permanent(e);
        if permanent {
            tracing::warn!(
                capability = %cap,
                model = %model,
                code = e.code(),
                error = %e,
                "provider test probe cannot run: deployment misconfigured"
            );
        } else {
            tracing::error!(
                capability = %cap,
                model = %model,
                code = e.code(),
                error = %e,
                "provider test probe could not run"
            );
        }
        let (error_class, detail) = if permanent {
            (
                "misconfigured",
                format!(
                    "{cap}: the probe could not run because this deployment's provider \
                     configuration is incomplete; an operator must fix it before the probe can \
                     succeed"
                ),
            )
        } else {
            (
                "internal",
                format!(
                    "{cap}: the probe could not run because the service is temporarily \
                     unavailable; retry"
                ),
            )
        };
        ProviderTestResult {
            ok: false,
            capability: cap.as_str(),
            model: model.to_string(),
            latency_ms: 0,
            dims: None,
            error_class: Some(error_class),
            detail,
        }
    }

    async fn store_view(
        &self,
        tenant: Tenant,
        store: uuid::Uuid,
        embed_model: String,
    ) -> Result<StoreProvidersView> {
        let bound = rows::lineage_versions(&self.pool, tenant, store).await?;
        let tenant_view = self.view(tenant).await?;
        let mut views = Vec::with_capacity(STORE_CAPABILITIES.len());
        for cap in STORE_CAPABILITIES {
            let holder = bound
                .iter()
                .find(|(c, _, _)| c == cap.as_str())
                .map(|(_, h, _)| *h);
            let row = match holder {
                Some(h) => rows::store_get(&self.pool, tenant, h, cap).await?,
                None => None,
            };
            views.push(match (holder, row) {
                (Some(h), Some(row)) => StoreCapabilityView {
                    source: if h == store { "store" } else { "ancestor" },
                    from_store: (h != store).then_some(h),
                    provider: Some(ProviderView::of(
                        cap,
                        &spec_of(&row),
                        row.sealed_key.is_some(),
                        Some(row.updated_at),
                    )),
                    default: None,
                },
                _ => {
                    let t = match cap {
                        Capability::Embed => &tenant_view.embed,
                        Capability::Rerank => &tenant_view.rerank,
                        Capability::Chat => &tenant_view.chat,
                    };
                    StoreCapabilityView {
                        source: t.source,
                        from_store: None,
                        provider: t.provider.clone(),
                        default: t.default.clone(),
                    }
                }
            });
        }
        let chat = views.pop().unwrap_or(STORE_UNCONFIGURED);
        let rerank = views.pop().unwrap_or(STORE_UNCONFIGURED);
        let embed = views.pop().unwrap_or(STORE_UNCONFIGURED);
        Ok(StoreProvidersView {
            store_id: store,
            embed_model,
            embed,
            rerank,
            chat,
        })
    }

    async fn prepare_store(
        &self,
        tenant: Tenant,
        store: uuid::Uuid,
        body: PutStoreProviders,
    ) -> Result<PreparedStoreProviders> {
        let cipher = self.cipher()?;
        let stored = rows::store_list(&self.pool, tenant, store).await?;
        let mut set: Vec<(Capability, ProviderSpec)> = Vec::new();
        for (cap, input) in [
            (Capability::Embed, body.embed),
            (Capability::Rerank, body.rerank),
            (Capability::Chat, body.chat),
        ] {
            let Some(input) = input else { continue };
            let mut spec = self.checked_spec(cap, input).await?;
            if spec.api_key.is_none() {
                spec.api_key = match kept_sealed(cap, &spec, &stored)? {
                    Some(sealed) => Some(cipher.open_store(tenant, store, cap, sealed)?),
                    None => None,
                };
            }
            set.push((cap, spec));
        }
        let guard = self.guard();
        futures_util::future::try_join_all(set.iter().map(|(cap, spec)| probe(*cap, spec, &guard)))
            .await?;
        let embed_lane = set
            .iter()
            .find(|(c, _)| *c == Capability::Embed)
            .map(|(_, spec)| build_embed(spec, self.limits, &self.guard(), Owner::Tenant))
            .transpose()?;
        let set: Vec<(Capability, ProviderSpec, Option<Sealed>)> = set
            .into_iter()
            .map(|(cap, spec)| {
                let key = spec
                    .api_key
                    .as_ref()
                    .map(|k| cipher.seal_store(tenant, store, cap, k))
                    .transpose()?;
                Ok((cap, spec, key))
            })
            .collect::<Result<_>>()?;
        Ok(PreparedStoreProviders { set, embed_lane })
    }
}
