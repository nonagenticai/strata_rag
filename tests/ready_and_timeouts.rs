//! Readiness, liveness and timeouts: `GET /ready` answers from a bare `SELECT 1` (503 when the
//! database is unreachable), `GET /live` answers 200 without touching the database or probing
//! providers, `STRATA_REQUEST_TIMEOUT_MS` bounds a non-streaming route with the standard JSON
//! 408, and `STRATA_DB_STATEMENT_TIMEOUT_MS` reaches every pooled connection.

mod common;

use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

fn app_of(engine: strata_rag::engine::Engine) -> axum::Router {
    strata_rag::api::router(Arc::new(engine)).expect("router")
}

fn get(uri: &str) -> Request<Body> {
    Request::builder()
        .uri(uri)
        .body(Body::empty())
        .expect("request")
}

async fn body_json(resp: axum::response::Response) -> Value {
    let bytes = resp.into_body().collect().await.expect("body").to_bytes();
    serde_json::from_slice(&bytes).expect("json body")
}

#[tokio::test]
async fn ready_is_200_when_the_database_answers() {
    let (engine, _db) = common::test_engine().await;
    let resp = app_of(engine)
        .oneshot(get("/ready"))
        .await
        .expect("infallible");
    let status = resp.status();
    let v = body_json(resp).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["ready"], true);
    assert_eq!(v["db"], "ok");
}

#[tokio::test]
async fn ready_does_not_need_a_bearer_or_a_tenant() {
    // `/ready` is a PUBLIC_PATH: the kubelet sends no credentials.
    let (engine, _db) = common::test_engine().await;
    let resp = app_of(engine)
        .oneshot(get("/ready"))
        .await
        .expect("infallible");
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn ready_is_503_when_the_database_is_unreachable() {
    let (engine, _db) = common::test_engine().await;
    // A closed pool is a database this pod cannot use: every acquire fails.
    engine.pool.close().await;
    let resp = app_of(engine)
        .oneshot(get("/ready"))
        .await
        .expect("infallible");
    let status = resp.status();
    let v = body_json(resp).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(v["ready"], false);
    assert_eq!(v["db"], "down");
}

#[tokio::test]
async fn live_is_200_without_touching_the_database() {
    let (engine, _db) = common::test_engine().await;
    // A closed pool is a database this pod cannot use: the liveness probe must not care.
    engine.pool.close().await;
    let resp = app_of(engine)
        .oneshot(get("/live"))
        .await
        .expect("infallible");
    let status = resp.status();
    let v = body_json(resp).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v, serde_json::json!({"live": true}));
}

#[tokio::test]
async fn live_does_not_probe_providers() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::routing::get as axum_get;

    let hits = Arc::new(AtomicUsize::new(0));
    let counter = hits.clone();
    let mock = common::mock::spawn(axum::Router::new().route(
        "/v1/models",
        axum_get(move || {
            let counter = counter.clone();
            async move {
                counter.fetch_add(1, Ordering::SeqCst);
                "{}"
            }
        }),
    ))
    .await;
    let (engine, _db) = common::test_engine().await;
    let app = app_of(engine.with_chat(common::chat_at(&mock, 60)));
    for _ in 0..5 {
        let resp = app.clone().oneshot(get("/live")).await.expect("infallible");
        assert_eq!(resp.status(), StatusCode::OK);
        let v = body_json(resp).await;
        assert_eq!(v["live"], true);
    }
    assert_eq!(
        hits.load(Ordering::SeqCst),
        0,
        "the liveness probe must not reach the provider"
    );
}

#[tokio::test]
async fn a_blocked_route_answers_408_in_the_json_error_body() {
    let (mut engine, db) = common::test_engine().await;
    engine.cfg.request_timeout_ms = 1;
    let app = app_of(engine);

    // Hold the table so the handler's query cannot even start: the timeout must fire, and the
    // assertion is a status, not a measurement.
    let mut tx = db.pool.begin().await.expect("transaction");
    sqlx::query("LOCK TABLE stores IN ACCESS EXCLUSIVE MODE")
        .execute(&mut *tx)
        .await
        .expect("lock stores");

    let resp = app
        .oneshot(common::with_tenant(get("/api/stores")))
        .await
        .expect("infallible");
    drop(tx);

    let status = resp.status();
    let v = body_json(resp).await;
    assert_eq!(status, StatusCode::REQUEST_TIMEOUT);
    assert_eq!(v["error"]["code"], "request_timeout");
}

#[tokio::test]
async fn pooled_connections_carry_the_statement_timeout() {
    let db = common::TestDb::start().await;
    let settings = strata_rag::db::PoolSettings {
        statement_timeout: Duration::from_millis(50),
        ..Default::default()
    };
    let pool = strata_rag::db::connect_with(&db.url, settings)
        .await
        .expect("connect + migrate");

    let mut conn = pool.acquire().await.expect("acquire");
    let (timeout,): (String,) = sqlx::query_as("SHOW statement_timeout")
        .fetch_one(&mut *conn)
        .await
        .expect("show statement_timeout");
    assert_eq!(timeout, "50ms");

    // Past the limit Postgres cancels the statement (SQLSTATE 57014): the connection comes back,
    // the query does not run forever.
    let err = sqlx::query("SELECT pg_sleep(0.2)")
        .execute(&mut *conn)
        .await
        .expect_err("a statement past the timeout is cancelled");
    match err {
        sqlx::Error::Database(e) => assert_eq!(e.code().as_deref(), Some("57014"), "{e}"),
        other => panic!("expected a cancelled statement, got {other:?}"),
    }
}

#[tokio::test]
async fn migrations_run_without_the_statement_timeout() {
    // The migration connection sets `statement_timeout = 0` first. Start from an unmigrated
    // database and give pooled statements 1 ms: if the limit applied to the migrator, the first
    // DDL statement would be cancelled.
    let db = common::TestDb::start().await;
    sqlx::query("DROP SCHEMA public CASCADE")
        .execute(&db.pool)
        .await
        .expect("drop the migrated schema");
    sqlx::query("CREATE SCHEMA public")
        .execute(&db.pool)
        .await
        .expect("recreate the schema");

    let settings = strata_rag::db::PoolSettings {
        statement_timeout: Duration::from_millis(1),
        ..Default::default()
    };
    strata_rag::db::connect_with(&db.url, settings)
        .await
        .expect("migrations are exempt from the pooled statement timeout");

    // The migrations really did run: the schema is back.
    let (n,): (i64,) = sqlx::query_as("SELECT count(*) FROM _sqlx_migrations WHERE success")
        .fetch_one(&db.pool)
        .await
        .expect("migration ledger");
    assert!(n >= 22, "expected every migration applied, got {n}");
}
