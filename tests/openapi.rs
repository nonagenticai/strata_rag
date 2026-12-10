//! `GET /api/openapi.json` is generated from the same `routes!` declarations that serve traffic.
//!
//! The document cannot drift into describing a route the server does not serve: both halves come
//! from `api::openapi_router()`. The reverse direction is guarded at compile time (`routes!`
//! requires `#[utoipa::path]` on every handler) and, for the one escape hatch (`OpenApiRouter`'s
//! raw `.route()`), by the source assertion below.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Method, Request, StatusCode, header::CONTENT_TYPE};
use http_body_util::BodyExt;
use serde_json::Value;
use tower::ServiceExt;

/// Every HTTP method an OpenAPI Path Item can carry.
const METHODS: [&str; 8] = [
    "get", "put", "post", "delete", "patch", "head", "options", "trace",
];

async fn app() -> (Router, common::TestDb) {
    let (engine, db) = common::test_engine().await;
    (
        strata_rag::api::router(Arc::new(engine)).expect("router"),
        db,
    )
}

async fn send(app: &Router, req: Request<Body>) -> (StatusCode, Value) {
    let resp = app
        .clone()
        .oneshot(common::with_tenant(req))
        .await
        .expect("router is infallible");
    let status = resp.status();
    let bytes = resp.into_body().collect().await.expect("body").to_bytes();
    let value = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes)
            .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&bytes).into_owned()))
    };
    (status, value)
}

/// The served document, fetched through the public route (no token, exactly like `/metrics`).
async fn served_document(app: &Router) -> Value {
    let req = Request::builder()
        .uri("/api/openapi.json")
        .body(Body::empty())
        .expect("request");
    let resp = app
        .clone()
        .oneshot(req)
        .await
        .expect("router is infallible");
    assert_eq!(resp.status(), StatusCode::OK, "GET /api/openapi.json");
    assert!(
        resp.headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.starts_with("application/json")),
        "the document is JSON"
    );
    let bytes = resp.into_body().collect().await.expect("body").to_bytes();
    serde_json::from_slice(&bytes).expect("the document parses")
}

/// `{path}` → a concrete value. UUID-shaped parameters get the nil UUID (a syntactically valid
/// `Uuid`, so a handler answers its own 404/409 instead of a path rejection).
fn concrete_uri(template: &str) -> String {
    let mut out = String::new();
    let mut rest = template;
    while let Some(start) = rest.find('{') {
        out.push_str(&rest[..start]);
        let end = rest[start..].find('}').expect("balanced template") + start;
        let name = &rest[start + 1..end];
        out.push_str(match name {
            "version" => "1",
            "key" => "example-pack",
            "source_id" => "example-source",
            _ => "00000000-0000-0000-0000-000000000000",
        });
        rest = &rest[end + 1..];
    }
    out.push_str(rest);
    out
}

/// `{path template: {method: operation}}` from an OpenAPI document.
fn operations(document: &Value) -> BTreeMap<String, BTreeSet<String>> {
    let paths = document["paths"]
        .as_object()
        .expect("the document has a paths object");
    let mut out = BTreeMap::new();
    for (path, item) in paths {
        let item = item.as_object().expect("path item");
        let methods = METHODS
            .iter()
            .filter(|m| item.contains_key(**m))
            .map(|m| m.to_ascii_lowercase())
            .collect();
        out.insert(path.clone(), methods);
    }
    out
}

/// The path+method set the server actually advertises is the one the document describes: the
/// served document (through the HTTP route) and the builder (through `routes!`) agree, and the
/// document describes itself.
#[tokio::test]
async fn served_document_matches_the_builder() {
    let (app, _db) = app().await;
    let served = served_document(&app).await;

    assert!(
        served["openapi"]
            .as_str()
            .is_some_and(|v| v.starts_with("3.")),
        "OpenAPI 3: {}",
        served["openapi"]
    );
    let served_ops = operations(&served);
    assert!(!served_ops.is_empty(), "the document lists routes");
    assert!(
        served_ops.contains_key("/api/openapi.json"),
        "the document describes its own route"
    );

    let built = strata_rag::api::openapi::document();
    let built = serde_json::to_value(&built).expect("the builder's document serialises");
    assert_eq!(
        served_ops,
        operations(&built),
        "the served document and the builder's document describe the same operations"
    );
}

/// One request per documented operation, with that operation's own method: a 405 means the
/// document named a method the router does not serve. A 404 is only accepted when it carries the
/// server's JSON error envelope — axum's unknown-route 404 is an empty body, so a documented path
/// the router does not serve fails here.
#[tokio::test]
async fn every_documented_operation_is_served() {
    let (app, _db) = app().await;
    let document = served_document(&app).await;
    let documented = operations(&document);

    for (template, methods) in &documented {
        for method in methods {
            let request = Request::builder()
                .method(Method::from_bytes(method.to_ascii_uppercase().as_bytes()).expect("method"))
                .uri(concrete_uri(template));
            // An operation that documents a body gets syntactically invalid JSON: handlers reject
            // it before doing work (no eval, no ingest), answering 4xx, not 404/405.
            let has_body = document["paths"][template.as_str()][method.as_str()]
                .get("requestBody")
                .is_some();
            let (status, body) = if has_body {
                let req = request
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from("{"))
                    .expect("request");
                send(&app, req).await
            } else {
                let req = request.body(Body::empty()).expect("request");
                send(&app, req).await
            };
            assert_ne!(
                status,
                StatusCode::METHOD_NOT_ALLOWED,
                "{method} {template}: the document names a method the router does not serve"
            );
            assert_not_router_404(template, method, status, &body);
        }
    }
}

/// axum's unknown-route 404 has an empty body; every handler 404 carries `{"error":{"code":...}}`.
fn assert_not_router_404(template: &str, method: &str, status: StatusCode, body: &Value) {
    if status == StatusCode::NOT_FOUND {
        assert!(
            body["error"]["code"].is_string(),
            "{method} {template}: a 404 without the JSON error envelope is the router's \
             not-found, so the documented route is not served: {body}"
        );
    }
}

/// `routes!` requires `#[utoipa::path]`, so a route registered through it cannot be undocumented.
/// The only way to add one silently is `OpenApiRouter::route`/`route_service`, which registers an
/// axum route without a path item; this fails the test if that appears in the API route builders.
#[test]
fn routes_are_registered_only_through_the_routes_macro() {
    let source = include_str!("../src/api/mod.rs");
    let api_routes = source
        .split("fn metrics_router")
        .next()
        .expect("metrics_router is the separately-served metrics-only router")
        .split("fn untimed_routes")
        .nth(1)
        .expect("the route-set builders exist");
    for raw in [".route(", ".route_service(", ".nest(", ".nest_service("] {
        assert!(
            !api_routes.contains(raw),
            "`{raw}` registers a route without `#[utoipa::path]`; use `.routes(routes!(...))` so \
             GET /api/openapi.json describes every served route"
        );
    }
}
