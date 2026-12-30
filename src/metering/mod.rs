//! Cost events for provider calls, on billing's cost stream (billing-service
//! `docs/EMITTER_GUIDE.md`; spec §8.8), through a transactional outbox (`metering_outbox`, the
//! commonpractice model).
//!
//! One event per provider call that did real work: every embed request (query and ingest), every
//! rerank, every chat completion (`/api/ask`, query expansion). Health probes and the registration
//! probe are not metered, and a query-embedding cache hit makes no call, so it emits nothing.
//!
//! On when `METERING_REDIS_URL` is set (the one switch): then every process (`strata serve` and
//! every CLI command) RECORDS each event as a `metering_outbox` row, and `strata serve` also runs
//! the [`Drainer`], which XADDs pending rows to `METERING_STREAM` (default `billing:costs`,
//! `MAXLEN ~ 100000`) and marks them sent. Rows are written whether or not Redis is reachable; a
//! CLI process never drains, its rows wait for a serving replica.
//!
//! Every paid provider call gets a row, recorded AS THE CALL RETURNS and independent of any
//! business transaction (the commonpractice rule: the metering write never depends on the business
//! write). [`Metering::emit`] puts the event on a bounded in-memory queue (100 000 events, never
//! awaits) and one batch writer INSERTs up to `batch_max` events per statement, at most `linger`
//! (200 ms) after the first. So an ingest or reembed that rolls back, fails or is killed half-way
//! has already recorded (or queued) every call it paid for. Every process flushes the queue to
//! Postgres before it exits (`cli::run_command`; `strata serve` flushes before stopping its
//! drainer).
//!
//! Loss window: an event is lost only if the process dies without a graceful shutdown (crash, OOM
//! kill, SIGKILL) while the event is still in the in-memory queue, i.e. within ~`linger` (200 ms)
//! of the call while Postgres is up, and for as long as Postgres is unreachable (the writer holds
//! and retries); or if the queue is full (100 000 events), or Postgres refuses the row itself
//! (logged with its payload). Both are counted (`Metering::dropped`, `/health` `metering`). Once
//! the row is committed, a crash, a Redis outage or a pod restart loses nothing. Delivery is at
//! least once (a crash between the XADD and the `sent` update re-sends the row); billing
//! deduplicates on `event_key`, which is made once when the call is recorded and stored in the
//! row.
//!
//! Field map (the guide's canonical event, flat string → string):
//! - `cost_source` = `strata-rag` (the EMITTING service), `service_key` = `strata-rag-<call>`
//!   (`embed` / `rerank` / `chat`); the provider is in `provider`, its model in `model`.
//! - `funding`: `tenant_byo` (and `usage_extra.byo = true`) for a tenant-registered provider,
//!   `local_gpu` for self-hosted endpoints (mlx-api, vLLM, cluster-internal / private hosts),
//!   `platform_external` for a deployment default on a public host. The question's embed for
//!   platform-knowledge leaves runs on the platform owner's provider and is funded by the platform
//!   ([`ProviderMeta::platform_funded`]: never `tenant_byo`, even for a provider the platform owner
//!   registered as a tenant), while `tenant_id` stays the calling tenant.
//! - No event at all when the call is metered where it is served: a deployment default with
//!   `routed = true`, or a tenant's registration of the platform's inference-router
//!   ([`ProviderMeta::metered_upstream`]).
//! - `tenant_id` = the request's tenant; `project_id` = `X-Project-Id` when the caller sent one,
//!   else the tenant-level project id ([`tenant_level_project_id`], billing's owner ruling
//!   2026-10-07 for project-less callers); `actor_id` from `X-Actor-Id`; `license_id` from the
//!   licence token the request authenticated with (introspected, server-vouched), else the
//!   caller's `X-License-Id` header on a static-token path; all uuids, anything else is dropped,
//!   never guessed; `app_id` from `X-App-Id`: the calling app's licences-registry key (`agent`,
//!   `care-bus`), relayed verbatim after a header-safety screen, never defaulted and never
//!   strata's own (billing resolves a key or a uuid, `license_resolver.split_asserted_app`).
//! - `input_tokens` / `output_tokens` + `quantity_unit`: embed and chat count `tokens` (with
//!   strata's bge-m3 tokenizer; `usage_extra.tokens_counted_by` says so: providers do not report
//!   usage through these clients), rerank counts `passages` (`usage_extra.tokens` adds the token
//!   count of query + passages).
//! - `event_key` = a uuid v7 made when the call is recorded (billing dedups on it; every
//!   re-delivery carries the same key), `latency_ms`, RFC 3339 UTC `timestamp`, `usage_extra`
//!   JSON.

use std::time::Duration;

/// This service's `cost_source` (billing's registry of emitters).
pub const COST_SOURCE: &str = "strata-rag";
/// `METERING_STREAM` when unset: the stream billing consumes.
pub const DEFAULT_STREAM: &str = "billing:costs";
/// `XADD ... MAXLEN ~` (the guide's bound).
pub const STREAM_MAXLEN: usize = 100_000;
/// Events waiting for the batch writer; beyond this they are dropped (counted). The channel
/// allocates as it fills, so the bound costs nothing until an outage fills it (~1 KiB per event).
pub const QUEUE_CAPACITY: usize = 100_000;
/// `usage_extra.tokens_counted_by`: token counts are strata's own, not the provider's.
pub const TOKENS_COUNTED_BY: &str = "strata-bge-m3-tokenizer";

/// At most one warning per `LOG_EVERY` for each kind of failure (queue full, outbox insert failed,
/// Redis unavailable, drain failed), carrying how many happened since the last one: an outage must
/// not turn every provider call into a log line.
pub const LOG_EVERY: Duration = Duration::from_secs(30);
/// Bound on one Redis connect or one XADD pipeline.
pub const REDIS_TIMEOUT: Duration = Duration::from_secs(5);
/// Bound on one outbox INSERT by the batch writer.
pub const DB_TIMEOUT: Duration = Duration::from_secs(10);
/// The batch writer's wait after a transient INSERT failure, doubling up to the max; the batch is
/// kept (Postgres down must not lose events).
pub const WRITE_RETRY_MIN: Duration = Duration::from_millis(100);
pub const WRITE_RETRY_MAX: Duration = Duration::from_secs(5);
/// Longest [`DrainerHandle::stop`] waits for the drainer's last pass.
pub const DRAINER_STOP_TIMEOUT: Duration = Duration::from_secs(10);

mod drainer;
mod event;
mod writer;

pub use drainer::{DrainReport, Drainer, DrainerConfig, DrainerHandle, outbox_backlog};
pub use event::{
    Attribution, CallKind, Caller, CostEvent, Funding, ProviderMeta, QuantityUnit, Usage,
    cost_event, current_caller, is_local_endpoint, provider_name, record, tenant_level_project_id,
    with_caller,
};
pub use writer::{Metering, Throttle, WriterConfig, check_redis_url, extra, insert_outbox};

#[cfg(test)]
mod tests;
