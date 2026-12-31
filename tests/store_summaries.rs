//! `PUT/GET/DELETE /api/stores/{id}/summaries`: replace/list/delete a store node's searchable
//! summary passages, with tenant isolation, validation, atomic replacement and the DB search
//! helper used by multi-level retrieval.

mod common;

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_rag::db::search::Owners;
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::db::summaries;
use strata_rag::engine::Engine;
use tower::ServiceExt;
use uuid::Uuid;

use common::tn;

fn app_of(engine: Arc<Engine>) -> axum::Router {
    strata_rag::api::router(engine).expect("router")
}

fn json_req(method: &str, uri: &str, body: Value) -> Request<Body> {
    Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .expect("request")
}

fn empty_req(method: &str, uri: &str) -> Request<Body> {
    Request::builder()
        .method(method)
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
                name: "root".to_string(),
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
                name: "leaf".to_string(),
                description: "leaf".to_string(),
            },
        )
        .await
        .expect("leaf")
        .id
}

#[tokio::test]
async fn summaries_round_trip_replace_delete_and_are_searchable() {
    let (engine, _db) = common::test_engine().await;
    let engine = Arc::new(engine);
    let leaf = leaf(&engine).await;
    let app = app_of(Arc::clone(&engine));
    let uri = format!("/api/stores/{leaf}/summaries");

    let resp = app
        .clone()
        .oneshot(common::with_tenant(json_req(
            "PUT",
            &uri,
            json!({"summaries":[{"text":"  alpha passage  "},{"text":"beta passage"}]}),
        )))
        .await
        .expect("infallible");
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    let items = v["summaries"].as_array().expect("summaries array");
    assert_eq!(items.len(), 2, "{v}");
    assert_eq!(items[0]["text"], "alpha passage");
    assert_eq!(items[0]["ord"], 0);
    assert_eq!(items[1]["ord"], 1);
    let model = items[0]["embed_model"].as_str().expect("model").to_string();
    assert!(!model.is_empty());

    let resp = app
        .clone()
        .oneshot(common::with_tenant(empty_req("GET", &uri)))
        .await
        .expect("infallible");
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["summaries"].as_array().unwrap().len(), 2);

    // The DB search helper finds the matching passage for the authorised store.
    let inf = engine.inference(tn()).await.expect("inference");
    let q = inf
        .embed_queries(vec!["alpha passage".to_string()])
        .await
        .expect("embed")[0]
        .clone();
    let hits = summaries::search(&engine.pool, Owners::from(tn()), &[leaf], &q, &model, 5)
        .await
        .expect("search");
    assert_eq!(hits.len(), 2, "{hits:?}");
    assert_eq!(hits[0].text, "alpha passage");
    assert_eq!(hits[0].store_id, leaf);
    // Another tenant sees nothing through the owner predicate.
    let foreign = summaries::search(
        &engine.pool,
        Owners::from(common::other()),
        &[leaf],
        &q,
        &model,
        5,
    )
    .await
    .expect("search");
    assert!(foreign.is_empty(), "{foreign:?}");

    // A replacement removes the old passages atomically.
    let resp = app
        .clone()
        .oneshot(common::with_tenant(json_req(
            "PUT",
            &uri,
            json!({"summaries":[{"text":"only one"}]}),
        )))
        .await
        .expect("infallible");
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["summaries"][0]["text"], "only one");
    assert_eq!(v["summaries"].as_array().unwrap().len(), 1);

    let resp = app
        .clone()
        .oneshot(common::with_tenant(empty_req("DELETE", &uri)))
        .await
        .expect("infallible");
    assert_eq!(resp.status(), StatusCode::NO_CONTENT);
    let resp = app
        .oneshot(common::with_tenant(empty_req("GET", &uri)))
        .await
        .expect("infallible");
    let v = body_json(resp).await;
    assert_eq!(v["summaries"].as_array().unwrap().len(), 0);
}

#[tokio::test]
async fn summaries_reject_empty_text_and_are_tenant_scoped() {
    let (engine, _db) = common::test_engine().await;
    let engine = Arc::new(engine);
    let leaf = leaf(&engine).await;
    let app = app_of(Arc::clone(&engine));
    let uri = format!("/api/stores/{leaf}/summaries");

    let resp = app
        .clone()
        .oneshot(common::with_tenant(json_req(
            "PUT",
            &uri,
            json!({"summaries":[{"text":"   "}]}),
        )))
        .await
        .expect("infallible");
    assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);

    // Another tenant gets 404 on GET and PUT, never a hint that the store exists.
    let update = |req: Request<Body>| {
        let mut req = req;
        req.headers_mut().insert(
            "x-tenant-id",
            axum::http::HeaderValue::from_static(common::OTHER_TENANT),
        );
        req
    };
    let resp = app
        .clone()
        .oneshot(update(empty_req("GET", &uri)))
        .await
        .expect("infallible");
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    let resp = app
        .oneshot(update(json_req(
            "PUT",
            &uri,
            json!({"summaries":[{"text":"stolen"}]}),
        )))
        .await
        .expect("infallible");
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn generate_summaries_derives_leaf_and_router_passages() {
    let (engine, _db) = common::test_engine().await;
    let engine = Arc::new(engine);
    let leaf = leaf(&engine).await;
    let root = engine
        .get_store(tn(), leaf)
        .await
        .expect("store")
        .parent_id
        .expect("leaf has a parent");
    for (i, text) in [
        "ocean currents and marine biology",
        "violin concertos and chamber music",
        "mountain geology and glacial erosion",
    ]
    .into_iter()
    .enumerate()
    {
        engine
            .ingest(
                tn(),
                leaf,
                format!("doc-{i}.txt"),
                Some(format!("Title {i}")),
                text,
            )
            .await
            .expect("ingest");
    }
    let app = app_of(Arc::clone(&engine));
    let leaf_uri = format!("/api/stores/{leaf}/summaries/generate");
    let resp = app
        .clone()
        .oneshot(common::with_tenant(empty_req("POST", &leaf_uri)))
        .await
        .expect("infallible");
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    let items = v["summaries"].as_array().expect("summaries");
    assert!(!items.is_empty() && items.len() <= 4, "{v}");
    for item in items {
        let text = item["text"].as_str().expect("text");
        assert!(text.starts_with("Title "), "{text}");
    }

    let root_uri = format!("/api/stores/{root}/summaries/generate");
    let resp = app
        .clone()
        .oneshot(common::with_tenant(empty_req("POST", &root_uri)))
        .await
        .expect("infallible");
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    let items = v["summaries"].as_array().expect("summaries");
    assert_eq!(items.len(), 1);
    assert!(items[0]["text"].as_str().unwrap().contains("leaf:"));

    // Another tenant cannot generate summaries for this store.
    let mut req = empty_req("POST", &leaf_uri);
    req.headers_mut().insert(
        "x-tenant-id",
        axum::http::HeaderValue::from_static(common::OTHER_TENANT),
    );
    let resp = app.oneshot(req).await.expect("infallible");
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn generated_summaries_follow_their_documents_and_supplied_ones_stay() {
    let (engine, _db) = common::test_engine().await;
    let leaf = leaf(&engine).await;
    let root = engine
        .get_store(tn(), leaf)
        .await
        .unwrap()
        .parent_id
        .unwrap();
    let ingest = async |store: Uuid, name: &str, text: &str| {
        engine
            .ingest(tn(), store, name.to_string(), None, text)
            .await
            .unwrap();
    };
    let texts = async |store: Uuid| -> Vec<String> {
        engine
            .list_store_summaries(tn(), store)
            .await
            .unwrap()
            .into_iter()
            .map(|s| s.text)
            .collect()
    };
    let refresh = async || {
        engine
            .refresh_stale_summaries(std::time::Duration::ZERO)
            .await
            .unwrap()
    };
    ingest(leaf, "a.txt", "ocean currents and tides").await;
    engine.generate_store_summaries(tn(), root).await.unwrap();
    engine.generate_store_summaries(tn(), leaf).await.unwrap();
    assert_eq!(refresh().await, 0, "unchanged content keeps its passages");

    ingest(leaf, "b.txt", "violin concertos in minor keys").await;
    assert_eq!(refresh().await, 1);
    assert!(
        texts(leaf).await.iter().any(|t| t.contains("violin")),
        "the leaf now names its new subject"
    );

    // a new leaf of a summarised branch gets passages of its own
    let second = engine
        .create_store(
            tn(),
            NewStore {
                parent_id: Some(root),
                kind: StoreKind::Leaf,
                name: "second".to_string(),
                description: "second leaf".to_string(),
            },
        )
        .await
        .unwrap()
        .id;
    ingest(second, "c.txt", "glacier melt rates").await;
    refresh().await;
    assert!(texts(second).await.iter().any(|t| t.contains("glacier")));
    assert!(texts(root).await.iter().any(|t| t.contains("second")));

    // what a caller wrote is the caller's
    engine
        .put_store_summaries(tn(), leaf, vec!["my own words".to_string()])
        .await
        .unwrap();
    ingest(leaf, "d.txt", "volcanic ash layers").await;
    refresh().await;
    assert_eq!(texts(leaf).await, ["my own words"]);
}
