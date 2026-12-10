//! `strata_metering_outbox_pending` must not read as an idle outbox when the backlog could not be
//! counted and nothing is cached: the gauge is NaN, which an alert sees as unknown. This is its
//! own test binary on purpose — `OUTBOX_COUNT` is a process-wide cache, so a test sharing a binary
//! with a successful scrape could see that cached value and pass without exercising the failure.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use sqlx::postgres::PgPoolOptions;
use strata_rag::config::Config;
use strata_rag::engine::Engine;
use strata_rag::inference::InferenceHandle;
use strata_rag::metering::Metering;
use strata_rag::text::{TokenCounter, WhitespaceCounter};
use tower::ServiceExt;

#[tokio::test]
async fn outbox_pending_is_nan_when_the_count_fails_and_nothing_is_cached() {
    // Nothing listens on port 1: the count fails, and this process has never cached one.
    let pool = PgPoolOptions::new()
        .acquire_timeout(Duration::from_millis(100))
        .connect_lazy("postgres://u@127.0.0.1:1/db")
        .expect("lazy pool");
    let tc: Arc<dyn TokenCounter> = Arc::new(WhitespaceCounter);
    let engine = Engine::new(
        pool.clone(),
        InferenceHandle::fake(),
        Arc::clone(&tc),
        Config::from_map(&HashMap::new()).expect("default config"),
    )
    .with_metering(Metering::start(pool, tc));
    let app = strata_rag::api::metrics_router(Arc::new(engine));

    let resp = app
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("metrics router");
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.expect("body").to_bytes();
    let body = String::from_utf8_lossy(&bytes);

    // The sample line, never the `# HELP` line.
    let sample = body
        .lines()
        .find(|line| line.starts_with("strata_metering_outbox_pending "))
        .unwrap_or_else(|| panic!("no outbox gauge sample in:\n{body}"));
    assert!(
        sample.ends_with(" NaN"),
        "a failed count with no cached value must render NaN, never a stale/zero backlog: {sample}\n{body}"
    );
}
