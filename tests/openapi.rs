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

/// The served document's path+method set equals the hand-verified golden set, not a second reading
/// of `openapi_router()`. Both halves of a served-vs-built comparison derive from the same
/// `routes!`/`#[utoipa::path]` declarations, so a typo in any `path = "..."` moves the public URL
/// and the document together and stays green; the hardcoded set below cannot move with it.
#[tokio::test]
async fn served_document_matches_the_hand_verified_operations() {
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
    assert!(
        served_ops.contains_key("/api/openapi.json"),
        "the document describes its own route"
    );

    assert_operations_eq(&served_ops, &golden_operations());
}

/// The public API hand-verified on this branch: every path template and the methods it serves
/// (59 operations over 43 templates).
/// Hardcoded on purpose (see [`served_document_matches_the_hand_verified_operations`]).
fn golden_operations() -> BTreeMap<String, BTreeSet<String>> {
    const GOLDEN: &[(&str, &[&str])] = &[
        ("/api/stores", &["get", "post"]),
        ("/api/stores/{id}", &["delete", "get", "patch"]),
        ("/api/stores/{id}/merge", &["post"]),
        ("/api/stores/{id}/split", &["post"]),
        ("/api/stores/{id}/summaries", &["delete", "get", "put"]),
        ("/api/stores/{id}/summaries/generate", &["post"]),
        ("/api/stores/{id}/documents", &["get", "post"]),
        ("/api/stores/{id}/documents/batch", &["post"]),
        ("/api/stores/{id}/documents/async", &["post"]),
        ("/api/stores/{id}/documents/jobs/{job}", &["get"]),
        ("/api/sources/{source_id}/documents", &["delete"]),
        ("/api/documents/{id}", &["delete", "get", "put"]),
        ("/api/query", &["post"]),
        ("/api/ask", &["post"]),
        ("/api/ask/stream", &["post"]),
        ("/api/tenant/providers", &["get", "put"]),
        ("/api/tenant/providers/test", &["post"]),
        ("/api/stores/{id}/providers", &["delete", "get", "put"]),
        ("/api/stores/{id}/reembed-copy", &["post"]),
        ("/api/stores/{id}/reembed-copy/{job}", &["get"]),
        ("/api/stores/{id}/reembed", &["post"]),
        ("/api/stores/{id}/reembed/{job}", &["get"]),
        ("/api/stores/{id}/hierarchy", &["post"]),
        ("/api/stores/{id}/hierarchy/{job}", &["get"]),
        ("/api/stores/{id}/hierarchy/{job}/resume", &["post"]),
        ("/api/stores/{id}/graph", &["post"]),
        ("/api/stores/{id}/graph/{job}", &["get"]),
        ("/api/stores/{id}/graph/{job}/resume", &["post"]),
        ("/health", &["get"]),
        ("/ready", &["get"]),
        ("/live", &["get"]),
        ("/api/tenant", &["delete"]),
        ("/api/eval", &["post"]),
        ("/api/eval/questions", &["get", "post"]),
        ("/api/eval/questions/{id}", &["delete", "patch"]),
        ("/api/eval/questions/import", &["post"]),
        ("/api/eval/runs", &["get"]),
        ("/api/eval/runs/{id}", &["get"]),
        ("/api/platform/packs", &["get", "post"]),
        ("/api/platform/packs/{key}/{version}/stores", &["get"]),
        ("/api/platform/packs/{key}/{version}/publish", &["post"]),
        ("/api/platform/packs/{key}/{version}/retire", &["post"]),
        ("/api/platform/exclusions", &["delete", "get", "put"]),
        ("/api/openapi.json", &["get"]),
        ("/metrics", &["get"]),
    ];
    GOLDEN
        .iter()
        .map(|(path, methods)| {
            (
                path.to_string(),
                methods.iter().map(|m| m.to_string()).collect(),
            )
        })
        .collect()
}

/// Fails with the offending path named for a missing path, an extra path, or a per-path method
/// difference (never one opaque map diff).
fn assert_operations_eq(
    actual: &BTreeMap<String, BTreeSet<String>>,
    expected: &BTreeMap<String, BTreeSet<String>>,
) {
    let missing: Vec<&str> = expected
        .keys()
        .filter(|p| !actual.contains_key(*p))
        .map(String::as_str)
        .collect();
    assert!(
        missing.is_empty(),
        "the served document is missing path(s) the golden set names: {missing:?}"
    );
    let extra: Vec<&str> = actual
        .keys()
        .filter(|p| !expected.contains_key(*p))
        .map(String::as_str)
        .collect();
    assert!(
        extra.is_empty(),
        "the served document has path(s) the golden set does not: {extra:?}"
    );
    for (path, expected_methods) in expected {
        let actual_methods = actual
            .get(path)
            .expect("missing paths fail above, before this loop");
        assert_eq!(
            actual_methods, expected_methods,
            "methods documented for {path} differ from the golden set"
        );
    }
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

/// The prune route's documented outcomes, pinned as a hand-verified set (the same mechanism as
/// `golden_operations`): the handler answers 200 for a prune (and an unknown source), 404 for an
/// unknown/other-tenant `store_id`, 409 `empty_sync_run`, 422 for a malformed choice, blank id/run
/// or unparseable query, and the shared 4xx/5xx envelope. Adding, removing or renumbering a
/// documented outcome fails this test instead of shipping prose the handler no longer produces.
#[tokio::test]
async fn prune_source_documents_documents_its_outcome_statuses() {
    let (app, _db) = app().await;
    let document = served_document(&app).await;
    let responses = &document["paths"]["/api/sources/{source_id}/documents"]["delete"]["responses"];
    let documented: BTreeSet<&str> = responses
        .as_object()
        .expect("the operation documents its responses")
        .keys()
        .map(String::as_str)
        .collect();
    let expected: BTreeSet<&str> = [
        "200", "400", "401", "403", "404", "408", "409", "422", "500", "503",
    ]
    .into_iter()
    .collect();
    assert_eq!(
        documented, expected,
        "the documented statuses for DELETE /api/sources/{{source_id}}/documents drifted from \
         the handler's outcomes"
    );
}

/// `routes!` requires `#[utoipa::path]`, so a route registered through it cannot be undocumented.
/// The only way to add one silently is `OpenApiRouter::route`/`route_service`, which registers an
/// axum route without a path item; this scans the whole route composition from `fn router_with`
/// (the real entry that merges `timed_routes` and `untimed_routes`, plus `openapi_router`, which
/// composes the same two) so a raw `.route()`/`.nest()` added anywhere in that composition fails,
/// not only the part of the file the old scan happened to slice. `metrics_router` is the
/// deliberately separate metrics-only router and is excluded.
#[test]
fn routes_are_registered_only_through_the_routes_macro() {
    let source = include_str!("../src/api/mod.rs");
    let api_routes = source
        .split("fn router_with")
        .nth(1)
        .expect("router_with is the real entry that composes both route halves")
        .split("fn metrics_router")
        .next()
        .expect("metrics_router is the separately-served metrics-only router");
    for raw in [".route(", ".route_service(", ".nest(", ".nest_service("] {
        assert!(
            !api_routes.contains(raw),
            "`{raw}` registers a route without `#[utoipa::path]`; use `.routes(routes!(...))` so \
             GET /api/openapi.json describes every served route"
        );
    }
}
