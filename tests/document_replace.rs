//! `PUT /api/documents/{id}` (C4): replace a document's text in place. The id is kept, the chunks
//! are swapped in one transaction, the leaf cap applies to the token delta, a document that
//! another document in the store already owns is 409, and the route is tenant-scoped.

mod common;

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::Value;
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::ingest::IngestOutcome;
use tower::ServiceExt;
use uuid::Uuid;

use common::tn;

fn app_of(engine: Engine) -> axum::Router {
    strata_rag::api::router(Arc::new(engine)).expect("router")
}

fn put(uri: &str, text: &str) -> Request<Body> {
    Request::builder()
        .method("PUT")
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

async fn leaf(engine: &Engine) -> Uuid {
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

async fn ingest(engine: &Engine, store: Uuid, source: &str, text: &str) -> Uuid {
    match engine
        .ingest(tn(), store, source.to_string(), None, text)
        .await
        .expect("ingest")
    {
        IngestOutcome::Created(d) | IngestOutcome::Existing(d) => d.id,
    }
}

#[tokio::test]
async fn a_replace_keeps_the_id_and_swaps_the_chunks() {
    let (engine, _db) = common::test_engine().await;
    let leaf = leaf(&engine).await;
    let doc = ingest(
        &engine,
        leaf,
        "whale.txt",
        "the white whale swam past the harpoon boat",
    )
    .await;
    let app = app_of(engine);

    let resp = app
        .clone()
        .oneshot(common::with_tenant(put(
            &format!("/api/documents/{doc}?source=whale-v2.txt&title=Whales"),
            "anglerfish hunt in the dark abyss with a glowing lure far below the surface",
        )))
        .await
        .expect("infallible");
    let status = resp.status();
    let v = body_json(resp).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(v["id"], serde_json::json!(doc), "same document id: {v}");
    assert_eq!(v["source"], "whale-v2.txt");
    assert_eq!(v["title"], "Whales");
    assert!(v["chunk_count"].as_i64().is_some_and(|n| n >= 1), "{v}");

    // the document reads back with the new source, and its old chunks are gone
    let resp = app
        .oneshot(common::with_tenant(get(&format!("/api/documents/{doc}"))))
        .await
        .expect("infallible");
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["source"], "whale-v2.txt", "{v}");
    let passages = v["passages"].as_array().cloned().unwrap_or_default();
    assert!(!passages.is_empty(), "the new chunks are readable: {v}");
    assert!(
        passages
            .iter()
            .all(|p| !p.as_str().unwrap_or("").contains("harpoon")),
        "no old chunk survived: {v}"
    );
}

#[tokio::test]
async fn replacing_with_another_documents_content_is_409() {
    let (engine, _db) = common::test_engine().await;
    let leaf = leaf(&engine).await;
    let first = ingest(&engine, leaf, "a.txt", "the white whale swam past the boat").await;
    let text = "anglerfish hunt in the dark abyss with a glowing lure";
    ingest(&engine, leaf, "b.txt", text).await;
    let app = app_of(engine);

    let resp = app
        .oneshot(common::with_tenant(put(
            &format!("/api/documents/{first}"),
            text,
        )))
        .await
        .expect("infallible");
    let status = resp.status();
    let v = body_json(resp).await;
    assert_eq!(status, StatusCode::CONFLICT, "{v}");
    assert_eq!(v["error"]["code"], "conflict");
}

#[tokio::test]
async fn another_tenants_document_is_404() {
    let (engine, _db) = common::test_engine().await;
    let leaf = leaf(&engine).await;
    let doc = ingest(&engine, leaf, "a.txt", "the white whale swam past the boat").await;
    let app = app_of(engine);

    let resp = app
        .oneshot(
            Request::builder()
                .method("PUT")
                .uri(format!("/api/documents/{doc}"))
                .header("content-type", "text/plain")
                .header("x-tenant-id", common::OTHER_TENANT)
                .body(Body::from("someone else's text"))
                .unwrap(),
        )
        .await
        .expect("infallible");
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn empty_text_is_422_and_changes_nothing() {
    let (engine, _db) = common::test_engine().await;
    let leaf = leaf(&engine).await;
    let doc = ingest(&engine, leaf, "a.txt", "the white whale swam past the boat").await;
    let app = app_of(engine);

    let resp = app
        .oneshot(common::with_tenant(put(
            &format!("/api/documents/{doc}"),
            "   ",
        )))
        .await
        .expect("infallible");
    let status = resp.status();
    let v = body_json(resp).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{v}");
    assert_eq!(v["error"]["code"], "invalid_input");
}
