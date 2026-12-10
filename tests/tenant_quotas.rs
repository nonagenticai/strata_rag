//! Per-tenant concurrency limits: `STRATA_TENANT_QUERY_CONCURRENCY` and `STRATA_TENANT_JOBS`.
//!
//! One tenant at its cap is refused with `429 too_many_requests` + `Retry-After`, and another
//! tenant is served throughout — the point of a per-tenant limit is that neither can starve the
//! other. The job cap is counted in the database under a per-tenant lock, so it holds across
//! replicas; the query cap is in-process and the permit is freed when a request ends.

mod common;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::error::Result as StrataResult;
use strata_rag::inference::{Embedder, InferenceHandle, Reranker};
use strata_rag::tenant::Tenant;
use strata_rag::vecmath::DIM;
use tower::ServiceExt;
use uuid::Uuid;

use common::{OTHER_TENANT, TENANT, other, tn};

/// An embedder that reports when it is called, then holds the call long enough for a second
/// request to arrive while the first is still in flight.
struct SlowEmbedder {
    started: Arc<Mutex<Option<tokio::sync::oneshot::Sender<()>>>>,
}

impl Embedder for SlowEmbedder {
    fn embed(&mut self, texts: &[String]) -> StrataResult<Vec<Vec<f32>>> {
        if let Some(tx) = self.started.lock().expect("started sender").take() {
            let _ = tx.send(());
        }
        std::thread::sleep(Duration::from_millis(300));
        Ok(texts.iter().map(|_| vec![0.1_f32; DIM]).collect())
    }
}

/// A reranker with no preferences: every passage scores the same.
struct FlatReranker;

impl Reranker for FlatReranker {
    fn score(&mut self, _query: &str, passages: &[String]) -> StrataResult<Vec<f32>> {
        Ok(passages.iter().map(|_| 0.5_f32).collect())
    }
}

fn app_of(engine: Engine) -> axum::Router {
    strata_rag::api::router(Arc::new(engine)).expect("router")
}

/// One root + leaf + document for `tenant`, so a query has something to answer.
async fn one_tree(engine: &Engine, tenant: Tenant) -> Uuid {
    let root = engine
        .create_store(
            tenant,
            NewStore {
                parent_id: None,
                kind: StoreKind::Router,
                name: "library".to_string(),
                description: "root".to_string(),
            },
        )
        .await
        .expect("root")
        .id;
    let leaf = engine
        .create_store(
            tenant,
            NewStore {
                parent_id: Some(root),
                kind: StoreKind::Leaf,
                name: "books".to_string(),
                description: "leaf".to_string(),
            },
        )
        .await
        .expect("leaf")
        .id;
    engine
        .ingest(
            tenant,
            leaf,
            "moby.txt".to_string(),
            None,
            "the white whale",
        )
        .await
        .expect("ingest");
    leaf
}

fn query_request(caller: &str, leaf: Uuid) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri("/api/query")
        .header("content-type", "application/json")
        .header("x-tenant-id", caller)
        .body(Body::from(
            serde_json::json!({ "query": "white whale", "leaf_ids": [leaf] }).to_string(),
        ))
        .expect("request")
}

fn async_ingest_request(caller: &str, leaf: Uuid) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(format!("/api/stores/{leaf}/documents/async"))
        .header("content-type", "application/json")
        .header("x-tenant-id", caller)
        .body(Body::from(
            serde_json::json!({ "source": "README.md", "text": "call me Ishmael" }).to_string(),
        ))
        .expect("request")
}

#[tokio::test]
async fn a_tenant_at_its_query_cap_is_429_while_another_tenant_is_served() {
    let db = common::TestDb::start().await;
    let mut cfg = common::test_config();
    cfg.tenant_query_concurrency = 1;
    let (tx, rx) = tokio::sync::oneshot::channel();
    let started: Arc<Mutex<Option<tokio::sync::oneshot::Sender<()>>>> = Arc::new(Mutex::new(None));
    let engine = Engine::new(
        db.pool.clone(),
        InferenceHandle::in_process(
            Box::new(SlowEmbedder {
                started: Arc::clone(&started),
            }),
            Box::new(FlatReranker),
        ),
        Arc::new(strata_rag::text::WhitespaceCounter),
        cfg,
    );
    let leaf_a = one_tree(&engine, tn()).await;
    let leaf_b = one_tree(&engine, other()).await;
    // Armed only now: the ingests above already used the embedder, and the signal must prove the
    // QUERY reached it.
    *started.lock().expect("started") = Some(tx);
    let app = app_of(engine);

    // First request is admitted and reaches the embedder, which reports it: no sleep-and-hope.
    // Awaiting (not blocking on) the signal matters: the test runtime is single-threaded, so a
    // blocking recv would park the only thread the spawned request needs.
    let first = tokio::spawn(app.clone().oneshot(query_request(TENANT, leaf_a)));
    tokio::time::timeout(Duration::from_secs(10), rx)
        .await
        .expect("the first query reaches the embedder")
        .expect("the embedder signals");

    let second = app
        .clone()
        .oneshot(query_request(TENANT, leaf_a))
        .await
        .expect("response");
    assert_eq!(second.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        second
            .headers()
            .get("retry-after")
            .map(|v| v.to_str().expect("ascii")),
        Some("1"),
        "a 429 tells the caller when to retry"
    );
    let body = axum::body::to_bytes(second.into_body(), usize::MAX)
        .await
        .expect("body");
    let v: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(v["error"]["code"], "too_many_requests");

    // Another tenant is not behind the first tenant's cap.
    let other_resp = app
        .clone()
        .oneshot(query_request(OTHER_TENANT, leaf_b))
        .await
        .expect("response");
    assert_eq!(other_resp.status(), StatusCode::OK);

    assert_eq!(
        first.await.expect("join").expect("response").status(),
        StatusCode::OK,
        "the admitted request is unaffected"
    );
}

#[tokio::test]
async fn a_tenant_at_its_job_cap_is_429_and_another_tenant_is_not() {
    let db = common::TestDb::start().await;
    let mut cfg = common::test_config();
    cfg.tenant_jobs = 1;
    // Process caps must not be what refuses these requests: the tenant cap is under test.
    cfg.ingest_concurrency = 8;
    let engine = Engine::new(
        db.pool.clone(),
        InferenceHandle::fake(),
        Arc::new(strata_rag::text::WhitespaceCounter),
        cfg,
    );
    let leaf_a = one_tree(&engine, tn()).await;
    let leaf_b = one_tree(&engine, other()).await;
    // One job of tenant A already running is the whole cap.
    sqlx::query(
        "INSERT INTO ingest_jobs (id, tenant, store_id, state, source) \
         VALUES ($1, $2, $3, 'running', 'held')",
    )
    .bind(Uuid::now_v7())
    .bind(tn().id())
    .bind(leaf_a)
    .execute(&db.pool)
    .await
    .expect("held job row");
    let app = app_of(engine);

    let refused = app
        .clone()
        .oneshot(async_ingest_request(TENANT, leaf_a))
        .await
        .expect("response");
    assert_eq!(refused.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        refused
            .headers()
            .get("retry-after")
            .map(|v| v.to_str().expect("ascii")),
        Some("1")
    );
    let n: i64 = sqlx::query_scalar("SELECT count(*) FROM ingest_jobs WHERE tenant = $1")
        .bind(tn().id())
        .fetch_one(&db.pool)
        .await
        .expect("count");
    assert_eq!(n, 1, "a refused submit leaves no job row");

    let served = app
        .clone()
        .oneshot(async_ingest_request(OTHER_TENANT, leaf_b))
        .await
        .expect("response");
    assert_eq!(
        served.status(),
        StatusCode::ACCEPTED,
        "another tenant's cap is untouched"
    );
}
