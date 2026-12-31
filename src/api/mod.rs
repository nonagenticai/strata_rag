//! HTTP API (axum 0.8). Unversioned `/api/<resource>` routes plus `/health` (component report),
//! `/ready` (readiness: the database answers), `/live` (liveness: the listener is up, no
//! dependency probe) and `/metrics`.

pub mod auth;
mod error;
pub mod eval_api;
pub mod handlers;
pub mod licence;
pub mod openapi;
pub mod platform;

use std::future::IntoFuture;
use std::sync::Arc;

use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::http::StatusCode;
use axum::middleware::map_response;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use tower_http::limit::RequestBodyLimitLayer;
use tower_http::timeout::TimeoutLayer;
use tower_http::trace::TraceLayer;
use utoipa_axum::router::OpenApiRouter;
use utoipa_axum::routes;

use crate::engine::Engine;
use crate::error::{Result, StrataError};

/// Largest accepted request body (ingest of a whole book fits comfortably).
pub const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;

/// Longest the HTTP server's drain may run after a shutdown signal. The deadline starts when the
/// signal fires (see [`serve`]), not at startup: the server future is pending for the server's
/// whole life, so a timer wrapped around it would exit a healthy process after the budget with no
/// signal at all.
///
/// Budget: 8 s drain + `cli::run::METERING_FLUSH_TIMEOUT` (10 s) + `metering::DRAINER_STOP_TIMEOUT`
/// (10 s) = 28 s, strictly below the pod's 30 s `terminationGracePeriodSeconds`, so a stalled SSE
/// reader cannot hold the process past the grace and take the caller's metering flush
/// (`stop_metering`, run after [`serve`] returns) with it. The two eval-marking calls on the same
/// path are bounded at `EVAL_SHUTDOWN_TIMEOUT` (5 s) each and are normally single UPDATEs; a marker
/// that never ran is swept at the next startup, and whatever the last outbox pass does not send
/// stays for the next replica.
pub const HTTP_DRAIN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(8);

/// The API router with auth from `engine.cfg`. Fails only if the licence HTTP client cannot be
/// built (TLS backend init) — an embedder gets that as an error, not a panic ([`serve`] reports
/// it as a startup error).
pub fn router(engine: Arc<Engine>) -> Result<Router> {
    let tokens = auth::ApiTokens::from_config(&engine.cfg)?;
    Ok(router_with(engine, tokens))
}

fn router_with(engine: Arc<Engine>, tokens: auth::ApiTokens) -> Router {
    // install the Prometheus recorder before the first request records into it
    crate::metrics::handle();
    // The `Router` and the `OpenApi` are two halves of the same value, so every served route is
    // documented and every documented route is served.
    let (router, document) = timed_routes()
        // Inner: the budget. Outer: tower-http answers 408 with an empty body, so the rewrite has
        // to sit outside the timeout to see that response.
        .layer(TimeoutLayer::with_status_code(
            StatusCode::REQUEST_TIMEOUT,
            std::time::Duration::from_millis(engine.cfg.request_timeout_ms),
        ))
        .layer(map_response(json_408))
        .merge(untimed_routes())
        .with_state(engine)
        // inside the auth layer: the tenant it resolved, for the request's log event
        .layer(axum::middleware::from_fn(crate::metrics::capture_tenant))
        // Every route (and every unknown path) but `/health`, `/ready`, `/live`, `/metrics` and
        // `/api/openapi.json` needs a bearer token when STRATA_API_TOKENS is set (unauthenticated
        // requests learn nothing about routes), and a tenant: the token's own, or X-Tenant-Id
        // (see `auth`).
        .layer(axum::middleware::from_fn_with_state(
            tokens,
            auth::require_token,
        ))
        // axum's own 2 MB default would win over the tower-http limit; disable it.
        .layer(DefaultBodyLimit::disable())
        .layer(RequestBodyLimitLayer::new(MAX_BODY_BYTES))
        // tower-http answers 413 in plain text; rewrite it into the standard JSON error body.
        .layer(map_response(json_413))
        .layer(TraceLayer::new_for_http())
        // outermost: counts and times every request, 401s and 413s included
        .layer(axum::middleware::from_fn(crate::metrics::track))
        .split_for_parts();
    openapi::publish(&openapi::finalize(document));
    router
}

/// The document's view of the router: the same route-set builders `router_with` uses, without the
/// runtime layers. `utoipa_axum::routes!` requires each handler to carry `#[utoipa::path]`, so a
/// route registered here (or in `timed_routes`) without an annotation does not compile.
pub(crate) fn openapi_router() -> OpenApiRouter<handlers::AppState> {
    timed_routes().merge(untimed_routes())
}

/// Routes a slow request may legitimately occupy: SSE and generation (a long answer is not a hung
/// request), and the probes and metrics the kubelet and Prometheus call constantly.
fn untimed_routes() -> OpenApiRouter<handlers::AppState> {
    OpenApiRouter::new()
        .routes(routes!(handlers::ask))
        .routes(routes!(handlers::ask_stream))
        .routes(routes!(handlers::health))
        .routes(routes!(handlers::ready))
        .routes(routes!(handlers::live))
        .routes(routes!(openapi::metrics))
        .routes(routes!(openapi::openapi_json))
}

/// Everything else answers 408 in the JSON error body once `STRATA_REQUEST_TIMEOUT_MS` is up.
fn timed_routes() -> OpenApiRouter<handlers::AppState> {
    OpenApiRouter::new()
        .routes(routes!(handlers::create_store, handlers::list_stores))
        .routes(routes!(
            handlers::get_store,
            handlers::update_store,
            handlers::delete_store
        ))
        .routes(routes!(
            handlers::get_store_summaries,
            handlers::put_store_summaries,
            handlers::generate_store_summaries,
            handlers::delete_store_summaries
        ))
        .routes(routes!(
            handlers::get_store_providers,
            handlers::put_store_providers,
            handlers::delete_store_providers
        ))
        .routes(routes!(handlers::split_store))
        .routes(routes!(handlers::merge_stores))
        .routes(routes!(handlers::start_reembed_copy))
        .routes(routes!(handlers::get_reembed_copy))
        .routes(routes!(handlers::start_reembed))
        .routes(routes!(handlers::get_reembed))
        .routes(routes!(handlers::start_hierarchy))
        .routes(routes!(handlers::get_hierarchy_job))
        .routes(routes!(handlers::resume_hierarchy_job))
        .routes(routes!(handlers::start_graph))
        .routes(routes!(handlers::get_graph_job))
        .routes(routes!(handlers::resume_graph_job))
        .routes(routes!(handlers::ingest_document, handlers::list_documents))
        .routes(routes!(handlers::ingest_documents_batch))
        .routes(routes!(handlers::ingest_document_async))
        .routes(routes!(handlers::get_ingest_job))
        .routes(routes!(
            handlers::get_document,
            handlers::replace_document,
            handlers::delete_document
        ))
        .routes(routes!(handlers::prune_source))
        .routes(routes!(handlers::query))
        .routes(routes!(handlers::eval))
        .routes(routes!(eval_api::list_questions, eval_api::create_question))
        .routes(routes!(eval_api::import_questions))
        .routes(routes!(
            eval_api::update_question,
            eval_api::delete_question
        ))
        .routes(routes!(eval_api::list_runs))
        .routes(routes!(eval_api::get_run))
        .routes(routes!(handlers::purge_tenant))
        .routes(routes!(
            handlers::get_tenant_providers,
            handlers::put_tenant_providers
        ))
        .routes(routes!(handlers::test_tenant_provider))
        .routes(routes!(platform::list_packs, platform::register_pack))
        .routes(routes!(platform::publish_pack))
        .routes(routes!(platform::retire_pack))
        .routes(routes!(platform::list_pack_stores))
        .routes(routes!(
            platform::list_exclusions,
            platform::put_exclusion,
            platform::delete_exclusion
        ))
}

/// The metrics-only router: `GET` [`crate::metrics::METRICS_PATH`] and nothing else. Deliberately
/// not built from `router_with`, so no API route is reachable on `STRATA_METRICS_BIND` even if
/// network policy is wrong; every other path is axum's plain 404.
pub fn metrics_router(engine: Arc<Engine>) -> Router {
    Router::new()
        .route(crate::metrics::METRICS_PATH, get(crate::metrics::render))
        .with_state(engine)
}

/// Binds `STRATA_METRICS_BIND`; `Ok(None)` when it is unset (no listener).
pub async fn bind_metrics(
    addr: Option<std::net::SocketAddr>,
) -> Result<Option<tokio::net::TcpListener>> {
    let Some(addr) = addr else { return Ok(None) };
    match tokio::net::TcpListener::bind(addr).await {
        Ok(l) => Ok(Some(l)),
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => Err(StrataError::Config(format!(
            "port {} on {} is already in use; set STRATA_METRICS_BIND to a free port (never 8000)",
            addr.port(),
            addr.ip()
        ))),
        Err(e) => Err(e.into()),
    }
}

/// Rewrites any 413 into `{"error":{"code":"payload_too_large",...}}`.
async fn json_413(resp: Response) -> Response {
    if resp.status() == StatusCode::PAYLOAD_TOO_LARGE {
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            axum::Json(serde_json::json!({"error": {
                "code": StrataError::PayloadTooLarge(String::new()).code(),
                "message": "request body exceeds 16 MiB",
            }})),
        )
            .into_response();
    }
    resp
}

/// Rewrites any 408 (the request-timeout layer) into `{"error":{"code":"request_timeout",...}}`.
async fn json_408(resp: Response) -> Response {
    if resp.status() == StatusCode::REQUEST_TIMEOUT {
        return (
            StatusCode::REQUEST_TIMEOUT,
            axum::Json(serde_json::json!({"error": {
                "code": "request_timeout",
                "message": "the request exceeded the server's time budget",
            }})),
        )
            .into_response();
    }
    resp
}

/// Serves on `engine.cfg.bind`, the one address `check_serve_auth` validates: there is no second
/// address argument that could differ from the checked one (an open API on a public bind).
pub async fn serve(engine: Arc<Engine>) -> Result<()> {
    engine.cfg.check_serve_auth()?;
    let tokens = auth::ApiTokens::from_config(&engine.cfg)?;
    // A tenant eval runs in a task of the process that started it and beats while it does. On a
    // shutdown signal the process fails its own running runs `shutdown` (below). A run whose beat
    // went stale lost its task without that (its process was killed or crashed) and would block
    // its tenant's next run forever: swept now and every EVAL_SWEEP_EVERY. A run still beating
    // (its worker alive on another replica) is left alone.
    let interrupted =
        crate::db::eval::fail_stale_runs(&engine.pool, None, crate::db::eval::EVAL_STALE_AFTER)
            .await?;
    if interrupted > 0 {
        tracing::warn!(interrupted, "stale tenant eval runs marked failed");
    }
    // histogram samples are drained on every scrape, and here when nobody scrapes
    tokio::spawn(async {
        let mut tick = tokio::time::interval(crate::metrics::UPKEEP_EVERY);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tick.tick().await;
            crate::metrics::handle().run_upkeep();
        }
    });
    let sweeper = Arc::clone(&engine);
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(crate::db::eval::EVAL_SWEEP_EVERY);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        tick.tick().await; // the first tick is immediate; the start sweep above covered it
        loop {
            tick.tick().await;
            match crate::db::eval::fail_stale_runs(
                &sweeper.pool,
                None,
                crate::db::eval::EVAL_STALE_AFTER,
            )
            .await
            {
                Ok(0) => {}
                Ok(n) => tracing::warn!(interrupted = n, "stale tenant eval runs marked failed"),
                Err(e) => tracing::warn!(error = %e, "stale tenant eval sweep failed"),
            }
        }
    });
    let bind = engine.cfg.bind;
    // The same property for the two job tables: a `running` row whose process died pins its
    // tenant's `STRATA_TENANT_JOBS` cap and (for a re-embed) the one-running-per-store index until
    // it is swept. The read paths sweep the job a client asks for; a client that never asks must
    // not be able to keep it alive, so it is swept here and every JOB_SWEEP_EVERY.
    let interrupted_jobs = engine.sweep_stale_jobs(None).await?;
    if interrupted_jobs > 0 {
        tracing::warn!(
            interrupted = interrupted_jobs,
            "stale background jobs marked failed"
        );
    }
    let job_sweeper = Arc::clone(&engine);
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(crate::ingest_jobs::JOB_SWEEP_EVERY);
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        tick.tick().await; // the first tick is immediate; the start sweep above covered it
        loop {
            tick.tick().await;
            match job_sweeper.sweep_stale_jobs(None).await {
                Ok(0) => {}
                Ok(n) => tracing::warn!(interrupted = n, "stale background jobs marked failed"),
                Err(e) => tracing::warn!(error = %e, "stale background job sweep failed"),
            }
        }
    });
    tokio::spawn(Arc::clone(&engine).keep_summaries_current());
    if let Some(lexical) = &engine.lexical {
        tokio::spawn(Arc::clone(lexical).run(engine.pool.clone()));
    }
    if let Some(url) = &engine.cfg.license_introspect_url {
        tracing::info!(
            introspect_url = %url,
            app_keys = ?engine.cfg.license_app_keys,
            "licence-token auth on: bearers matching no STRATA_API_TOKENS entry are introspected"
        );
    }
    if !engine.cfg.auth_enabled() {
        tracing::info!(
            %bind,
            "STRATA_API_TOKENS is empty: API open on loopback, no auth (X-Tenant-Id still required)"
        );
    } else {
        tracing::info!(
            tokens = engine.cfg.api_tokens.len(),
            "bearer token auth (tenant-scoped) on for every route except /health, /ready, /live, /metrics and /api/openapi.json"
        );
    }
    let listener = match tokio::net::TcpListener::bind(bind).await {
        Ok(l) => l,
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {
            return Err(StrataError::Config(format!(
                "port {} on {} is already in use; set STRATA_BIND to a free port (never 8000)",
                bind.port(),
                bind.ip()
            )));
        }
        Err(e) => return Err(e.into()),
    };
    tracing::info!(%bind, "strata API listening");
    // Bound before the main server starts so a bad address fails startup, not a background task.
    let metrics_listener = bind_metrics(engine.cfg.metrics_bind).await?;
    let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
    let metrics_task = metrics_listener.map(|l| {
        tracing::info!(addr = ?l.local_addr().ok(), "strata metrics listening (GET /metrics only)");
        let app = metrics_router(Arc::clone(&engine));
        let mut stop = stop_rx.clone();
        tokio::spawn(async move {
            axum::serve(l, app)
                .with_graceful_shutdown(async move {
                    let _ = stop.wait_for(|s| *s).await;
                })
                .await
        })
    });
    let tasks = Arc::clone(&engine.eval_tasks);
    let pool = engine.pool.clone();
    // Graceful shutdown drains HTTP connections only; the eval tasks die with the process. Their
    // runs are failed `shutdown` at once on the signal, and again after the drain for any run a
    // draining request started.
    // The signal also publishes into `sig_tx`, so the drain deadline below starts when shutdown
    // begins rather than when the process starts.
    let (sig_tx, mut sig_rx) = tokio::sync::watch::channel(false);
    let on_signal = {
        let (tasks, pool) = (Arc::clone(&tasks), pool.clone());
        async move {
            shutdown_signal().await;
            let _ = sig_tx.send(true);
            let _ = stop_tx.send(true);
            tasks
                .fail_on_shutdown(&pool, crate::engine::EVAL_SHUTDOWN_TIMEOUT)
                .await;
        }
    };
    // The drain is bounded: a client that stops reading an SSE stream would otherwise hold the
    // server open until the pod is killed, and the caller's metering flush would never run. The
    // server future is pending for the process's whole life, so the timer is armed only once
    // `on_signal` reports the signal: on the deadline the listener is abandoned, the timeout is
    // logged, and shutdown continues.
    // `WithGracefulShutdown` is `IntoFuture`, not `Future`; convert once so the pinned future can
    // be polled by both arms below.
    let server = axum::serve(listener, router_with(engine, tokens))
        .with_graceful_shutdown(on_signal)
        .into_future();
    tokio::pin!(server);
    tokio::select! {
        r = &mut server => r?,
        // the guard `wait_for` returns is not `Send`; consume it inside the block so it is
        // dropped before the arm body, and `serve`'s future stays `Send`
        _ = async { let _ = sig_rx.wait_for(|s| *s).await; } => {
            match tokio::time::timeout(HTTP_DRAIN_TIMEOUT, &mut server).await {
                Ok(r) => r?,
                Err(_) => tracing::warn!(
                    budget = ?HTTP_DRAIN_TIMEOUT,
                    "HTTP drain exceeded its budget; exiting so the metering flush runs"
                ),
            }
        }
    }
    if let Some(t) = metrics_task {
        match t.await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => tracing::warn!(error = %e, "metrics listener failed"),
            Err(e) => tracing::warn!(error = %e, "metrics listener task panicked"),
        }
    }
    tasks
        .fail_on_shutdown(&pool, crate::engine::EVAL_SHUTDOWN_TIMEOUT)
        .await;
    tracing::info!("strata API stopped");
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(e) = tokio::signal::ctrl_c().await {
            tracing::error!(error = %e, "cannot listen for ctrl-c");
            std::future::pending::<()>().await;
        }
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut s) => {
                s.recv().await;
            }
            Err(e) => {
                tracing::error!(error = %e, "cannot listen for SIGTERM");
                std::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
    tracing::info!("shutdown signal received, draining connections");
}
