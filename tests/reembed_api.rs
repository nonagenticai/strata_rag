//! Re-embed API (C2): `POST /api/stores/{id}/reembed` re-embeds a whole tree in the background and
//! answers 202 with a job; `GET .../reembed/{job}` reports it. The tree is untouched until the run's
//! one transaction. A non-root is 422, a second running re-embed of the same store is 409, and
//! both routes are scoped to the caller's tenant and to their own job kind.

mod common;

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use tower::ServiceExt;
use uuid::Uuid;

use common::{TENANT, tn};

fn app_of(engine: Engine) -> axum::Router {
    strata_rag::api::router(Arc::new(engine)).expect("router")
}

/// A root router with one leaf, and one ingested document in the leaf.
async fn tree(engine: &Engine) -> (Uuid, Uuid) {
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
    let leaf = engine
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
        .id;
    engine
        .ingest(
            tn(),
            leaf,
            "whale.txt".into(),
            None,
            "the white whale swam past the harpoon boat",
        )
        .await
        .expect("ingest");
    (root, leaf)
}

fn post(uri: &str) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(uri)
        .body(Body::empty())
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
async fn wait_done(app: &axum::Router, root: Uuid, job: &str) -> Value {
    for _ in 0..400 {
        let resp = app
            .clone()
            .oneshot(common::with_tenant(get(&format!(
                "/api/stores/{root}/reembed/{job}"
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
async fn a_reembed_reports_its_outcome() {
    let (engine, _db) = common::test_engine().await;
    let (root, _leaf) = tree(&engine).await;
    let app = app_of(engine);

    let resp = app
        .clone()
        .oneshot(common::with_tenant(post(&format!(
            "/api/stores/{root}/reembed"
        ))))
        .await
        .expect("infallible");
    let status = resp.status();
    let v = body_json(resp).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{v}");
    assert_eq!(v["kind"], "reembed", "{v}");
    assert_eq!(v["state"], "running", "{v}");
    assert_eq!(v["store_id"], json!(root));
    let job = v["job"].as_str().expect("job id").to_string();

    let done = wait_done(&app, root, &job).await;
    assert_eq!(done["state"], "done", "{done}");
    assert!(done["finished_at"].is_string(), "{done}");
    assert!(done["chunks"].as_i64().is_some_and(|n| n >= 1), "{done}");
    assert_eq!(done["detail"]["chunks"], done["chunks"], "{done}");
    assert_eq!(done["detail"]["stores"], json!(2), "{done}");
    assert!(
        done["detail"]["embed_model"].is_string(),
        "the model the tree now carries: {done}"
    );
}

#[tokio::test]
async fn a_reembed_can_be_told_to_start_afresh() {
    let (engine, _db) = common::test_engine().await;
    let (root, _leaf) = tree(&engine).await;
    let app = app_of(engine);
    for (query, status, fresh) in [
        (
            "?fresh=maybe",
            StatusCode::UNPROCESSABLE_ENTITY,
            Value::Null,
        ),
        ("?fresh=true", StatusCode::ACCEPTED, json!(true)),
        ("", StatusCode::ACCEPTED, json!(false)),
    ] {
        let resp = app
            .clone()
            .oneshot(common::with_tenant(post(&format!(
                "/api/stores/{root}/reembed{query}"
            ))))
            .await
            .expect("infallible");
        assert_eq!(resp.status(), status, "{query}");
        let v = body_json(resp).await;
        assert_eq!(v["detail"]["fresh"], fresh, "{v}");
        if let Some(job) = v["job"].as_str() {
            assert_eq!(wait_done(&app, root, job).await["state"], "done");
        }
    }
}

#[tokio::test]
async fn a_non_root_store_is_422() {
    let (engine, _db) = common::test_engine().await;
    let (_root, leaf) = tree(&engine).await;
    let app = app_of(engine);

    let resp = app
        .oneshot(common::with_tenant(post(&format!(
            "/api/stores/{leaf}/reembed"
        ))))
        .await
        .expect("infallible");
    let status = resp.status();
    let v = body_json(resp).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{v}");
    assert_eq!(v["error"]["code"], "invalid_input");
}

#[tokio::test]
async fn a_second_running_reembed_of_the_same_store_is_409() {
    let (engine, db) = common::test_engine().await;
    let (root, _leaf) = tree(&engine).await;
    sqlx::query(
        "INSERT INTO ingest_jobs (id, tenant, store_id, state, source, kind) \
         VALUES ($1, $2, $3, 'running', 'reembed', 'reembed')",
    )
    .bind(Uuid::now_v7())
    .bind(Uuid::parse_str(TENANT).expect("tenant uuid"))
    .bind(root)
    .execute(&db.pool)
    .await
    .unwrap();
    let app = app_of(engine);

    let resp = app
        .oneshot(common::with_tenant(post(&format!(
            "/api/stores/{root}/reembed"
        ))))
        .await
        .expect("infallible");
    let status = resp.status();
    let v = body_json(resp).await;
    assert_eq!(status, StatusCode::CONFLICT, "{v}");
    assert_eq!(v["error"]["code"], "conflict");
}

#[tokio::test]
async fn another_tenant_cannot_start_or_read_the_job() {
    let (engine, _db) = common::test_engine().await;
    let (root, _leaf) = tree(&engine).await;
    let app = app_of(engine);

    // starting on a store they do not own is 404, not 409 and not 202
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(format!("/api/stores/{root}/reembed"))
                .header("x-tenant-id", common::OTHER_TENANT)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .expect("infallible");
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);

    let resp = app
        .clone()
        .oneshot(common::with_tenant(post(&format!(
            "/api/stores/{root}/reembed"
        ))))
        .await
        .expect("infallible");
    let job = body_json(resp).await["job"].as_str().unwrap().to_string();

    let resp = app
        .oneshot(
            Request::builder()
                .uri(format!("/api/stores/{root}/reembed/{job}"))
                .header("x-tenant-id", common::OTHER_TENANT)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .expect("infallible");
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

/// The re-embed route cannot answer an ingest job's id (and the ingest route cannot answer a
/// re-embed's): `kind` is part of the lookup.
#[tokio::test]
async fn a_job_of_the_other_kind_is_404() {
    let (engine, db) = common::test_engine().await;
    let (root, _leaf) = tree(&engine).await;
    let ingest_job = Uuid::now_v7();
    sqlx::query(
        "INSERT INTO ingest_jobs (id, tenant, store_id, state, source, finished_at) \
         VALUES ($1, $2, $3, 'done', 'whale.txt', now())",
    )
    .bind(ingest_job)
    .bind(Uuid::parse_str(TENANT).expect("tenant uuid"))
    .bind(root)
    .execute(&db.pool)
    .await
    .unwrap();
    let app = app_of(engine);

    let resp = app
        .oneshot(common::with_tenant(get(&format!(
            "/api/stores/{root}/reembed/{ingest_job}"
        ))))
        .await
        .expect("infallible");
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}
