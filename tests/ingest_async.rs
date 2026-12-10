//! Async ingest: `POST /api/stores/{id}/documents/async` answers 202 with a job and the document
//! is chunked + embedded in the background; `GET .../documents/jobs/{job}` reports the outcome and
//! is tenant-scoped; a stale running job reads `failed` (`interrupted`).

mod common;

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::error::StrataError;
use strata_rag::ingest::{IngestOutcome, IngestRequest, KnowledgeTag, SourceTag};
use tower::ServiceExt;
use uuid::Uuid;

use common::{TENANT, tn};

fn app_of(engine: Engine) -> axum::Router {
    strata_rag::api::router(Arc::new(engine)).expect("router")
}

async fn store(engine: &Engine) -> Uuid {
    let root = engine
        .create_store(
            tn(),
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
    engine
        .create_store(
            tn(),
            NewStore {
                parent_id: Some(root),
                kind: StoreKind::Leaf,
                name: "books".to_string(),
                description: "leaf".to_string(),
            },
        )
        .await
        .expect("leaf")
        .id
}

fn post(uri: &str, text: &str) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "text/plain")
        .body(Body::from(text.to_string()))
        .expect("request")
}

fn get(uri: &str) -> Request<Body> {
    Request::builder()
        .uri(uri)
        .body(Body::empty())
        .expect("request")
}

async fn body_json(resp: axum::response::Response) -> Value {
    let bytes = resp.into_body().collect().await.expect("body").to_bytes();
    serde_json::from_slice(&bytes).unwrap_or(Value::Null)
}

/// Polls the job until it leaves `running` (the background task is in this process).
async fn wait_done(app: &axum::Router, store: Uuid, job: &str) -> Value {
    for _ in 0..200 {
        let resp = app
            .clone()
            .oneshot(common::with_tenant(get(&format!(
                "/api/stores/{store}/documents/jobs/{job}"
            ))))
            .await
            .expect("infallible");
        assert_eq!(resp.status(), StatusCode::OK);
        let v = body_json(resp).await;
        if v["state"] != "running" {
            return v;
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
    panic!("job {job} never left running");
}

#[tokio::test]
async fn an_async_ingest_reports_its_outcome() {
    let (engine, _db) = common::test_engine().await;
    let leaf = store(&engine).await;
    let app = app_of(engine);

    let resp = app
        .clone()
        .oneshot(common::with_tenant(post(
            &format!("/api/stores/{leaf}/documents/async"),
            "the white whale swam past the harpoon boat",
        )))
        .await
        .expect("infallible");
    let status = resp.status();
    let v = body_json(resp).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{v}");
    assert_eq!(v["state"], "running");
    assert_eq!(v["store_id"], json!(leaf));
    let job = v["job"].as_str().expect("job id").to_string();

    let done = wait_done(&app, leaf, &job).await;
    assert_eq!(done["state"], "done", "{done}");
    assert!(done["chunks"].as_i64().is_some_and(|n| n >= 1), "{done}");
    assert!(done["finished_at"].is_string(), "{done}");
}

#[tokio::test]
async fn another_tenant_cannot_read_the_job() {
    let (engine, _db) = common::test_engine().await;
    let leaf = store(&engine).await;
    let app = app_of(engine);

    let resp = app
        .clone()
        .oneshot(common::with_tenant(post(
            &format!("/api/stores/{leaf}/documents/async"),
            "whales are large",
        )))
        .await
        .expect("infallible");
    let job = body_json(resp).await["job"].as_str().unwrap().to_string();

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/stores/{leaf}/documents/jobs/{job}"))
                .header("x-tenant-id", common::OTHER_TENANT)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .expect("infallible");
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    // and a job id that does not exist is 404 for its own tenant too
    let resp = app
        .oneshot(common::with_tenant(get(&format!(
            "/api/stores/{leaf}/documents/jobs/{}",
            Uuid::now_v7()
        ))))
        .await
        .expect("infallible");
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn a_stale_running_job_reads_as_interrupted() {
    let (engine, db) = common::test_engine().await;
    let leaf = store(&engine).await;
    let job = Uuid::now_v7();
    sqlx::query(
        "INSERT INTO ingest_jobs (id, tenant, store_id, state, source, heartbeat_at) \
         VALUES ($1, $2, $3, 'running', 'stale.txt', now() - interval '5 minutes')",
    )
    .bind(job)
    .bind(Uuid::parse_str(TENANT).expect("tenant uuid"))
    .bind(leaf)
    .execute(&db.pool)
    .await
    .unwrap();
    let got = engine.ingest_job(tn(), leaf, job).await.unwrap();
    assert_eq!(got.state, "failed");
    assert!(
        got.error
            .as_deref()
            .unwrap_or("")
            .starts_with("interrupted"),
        "{got:?}"
    );
    assert!(got.finished_at.is_some());
}

async fn insert_running(db: &common::TestDb, job: Uuid, tenant: &str, store: Uuid, secs: f64) {
    sqlx::query(
        "INSERT INTO ingest_jobs (id, tenant, store_id, state, source, heartbeat_at) \
         VALUES ($1, $2, $3, 'running', 'job.txt', now() - make_interval(secs => $4))",
    )
    .bind(job)
    .bind(Uuid::parse_str(tenant).expect("tenant uuid"))
    .bind(store)
    .bind(secs)
    .execute(&db.pool)
    .await
    .unwrap();
}

/// The sweep alone fails a crashed process's job: no client ever reads it, its tenant's
/// `STRATA_TENANT_JOBS` cap is released, and a live job of another tenant is left running.
#[tokio::test]
async fn a_stale_job_is_swept_without_a_client_read() {
    let (engine, db) = common::test_engine().await;
    let leaf = store(&engine).await;
    let cap = engine.cfg.tenant_jobs;
    assert!(cap >= 1, "{cap}");
    let first = Uuid::now_v7();
    for i in 0..cap {
        let job = if i == 0 { first } else { Uuid::now_v7() };
        insert_running(&db, job, TENANT, leaf, 300.0).await;
    }
    // another tenant's job, still beating: the sweep must not touch it
    let live = Uuid::now_v7();
    insert_running(&db, live, common::OTHER_TENANT, leaf, 0.0).await;

    let swept = engine.sweep_stale_jobs(None).await.expect("sweep");
    assert_eq!(swept, cap as u64, "every stale row, and only those");
    let got = engine.ingest_job(tn(), leaf, first).await.expect("job");
    assert_eq!(got.state, "failed");
    assert!(
        got.error
            .as_deref()
            .unwrap_or("")
            .starts_with("interrupted"),
        "{got:?}"
    );
    let live_state: String = sqlx::query_scalar("SELECT state FROM ingest_jobs WHERE id = $1")
        .bind(live)
        .fetch_one(&db.pool)
        .await
        .unwrap();
    assert_eq!(live_state, "running", "a beating job was swept");

    // the cap is free: the same tenant's next submit is accepted, and it would be a 429 if the
    // stale rows still counted.
    let app = app_of(engine);
    let resp = app
        .clone()
        .oneshot(common::with_tenant(post(
            &format!("/api/stores/{leaf}/documents/async"),
            "the white whale swam past the harpoon boat",
        )))
        .await
        .expect("infallible");
    assert_eq!(resp.status(), StatusCode::ACCEPTED);
    // Let the real background ingest finish before the per-test database goes away: otherwise it
    // can outlive teardown and log errors against a dropped database.
    let v = body_json(resp).await;
    let job = v["job"].as_str().expect("job id").to_string();
    wait_done(&app, leaf, &job).await;
}

/// A panic in the work comes back as an error and takes the heartbeat with it: an orphaned beat
/// would keep `heartbeat_at` fresh, so the row could never age into `interrupted`.
#[tokio::test]
async fn a_panicking_job_stops_its_beat() {
    let (engine, db) = common::test_engine().await;
    let leaf = store(&engine).await;
    let job = Uuid::now_v7();
    insert_running(&db, job, TENANT, leaf, 0.0).await;

    let outcome: std::result::Result<(), String> = engine
        .supervised(job, std::time::Duration::from_millis(20), async {
            tokio::time::sleep(std::time::Duration::from_millis(60)).await;
            panic!("injected job panic");
        })
        .await;
    assert!(
        outcome.is_err(),
        "a panicking job must come back as an error, not unwind the supervisor"
    );

    // let any beat already in flight land, then watch for several intervals
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    let first: i64 = sqlx::query_scalar(
        "SELECT (extract(epoch FROM heartbeat_at) * 1000000)::bigint \
                            FROM ingest_jobs WHERE id = $1",
    )
    .bind(job)
    .fetch_one(&db.pool)
    .await
    .unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let second: i64 = sqlx::query_scalar(
        "SELECT (extract(epoch FROM heartbeat_at) * 1000000)::bigint \
                            FROM ingest_jobs WHERE id = $1",
    )
    .bind(job)
    .fetch_one(&db.pool)
    .await
    .unwrap();
    assert_eq!(
        first, second,
        "the heartbeat outlived the panicking job: the row can never go stale"
    );
}

fn ingest_req<'a>(leaf: Uuid, text: &'a str) -> IngestRequest<'a> {
    IngestRequest {
        store_id: leaf,
        source: "async.txt".to_string(),
        title: None,
        text,
        tag: SourceTag::default(),
    }
}

/// The document and the job's `done` row are one transaction: a job the sweep failed while the
/// ingest was in flight must not leave a document behind, and the retry under a live job writes.
#[tokio::test]
async fn a_swept_job_cannot_commit_its_document() {
    let (engine, db) = common::test_engine().await;
    let leaf = store(&engine).await;
    let job = Uuid::now_v7();
    insert_running(&db, job, TENANT, leaf, 0.0).await;
    // what the stale sweep (or its read path) would have done while the ingest embedded
    sqlx::query(
        "UPDATE ingest_jobs SET state = 'failed', \
         error = 'interrupted: the process handling this job stopped', finished_at = now() \
         WHERE id = $1",
    )
    .bind(job)
    .execute(&db.pool)
    .await
    .unwrap();

    let out = engine
        .ingest_document_for_job(
            tn(),
            ingest_req(leaf, "the white whale swam past the harpoon boat"),
            KnowledgeTag::default(),
            job,
        )
        .await;
    match out {
        Err(StrataError::Conflict { retryable, .. }) => assert!(!retryable),
        other => panic!("a swept job must not commit a document: {other:?}"),
    }
    let docs: i64 = sqlx::query_scalar("SELECT count(*) FROM documents WHERE store_id = $1")
        .bind(leaf)
        .fetch_one(&db.pool)
        .await
        .unwrap();
    assert_eq!(docs, 0, "a document was committed under a failed job");
    // the rollup moved with the document: the leaf's token count is untouched
    let tokens: i64 =
        sqlx::query_scalar("SELECT coalesce(token_count, 0) FROM stores WHERE id = $1")
            .bind(leaf)
            .fetch_one(&db.pool)
            .await
            .unwrap();
    assert_eq!(tokens, 0, "the token rollup survived a rolled-back ingest");

    // a live job writes the document and finishes itself, with no supervisor involved
    let retry = Uuid::now_v7();
    insert_running(&db, retry, TENANT, leaf, 0.0).await;
    let created = engine
        .ingest_document_for_job(
            tn(),
            ingest_req(leaf, "the white whale swam past the harpoon boat"),
            KnowledgeTag::default(),
            retry,
        )
        .await
        .expect("retry");
    assert!(matches!(created, IngestOutcome::Created(_)), "{created:?}");
    let done = engine.ingest_job(tn(), leaf, retry).await.expect("job");
    assert_eq!(done.state, "done", "{done:?}");
    assert!(done.chunks >= 1, "{done:?}");
}
