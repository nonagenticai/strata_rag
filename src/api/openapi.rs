//! The machine-readable API document.
//!
//! One source of truth: [`super::openapi_router`] builds the serving router with
//! `utoipa_axum::routes!`, which requires every registered handler to carry `#[utoipa::path]`.
//! `router_with` splits the same value into the axum `Router` and the `OpenApi`, so a route the
//! server serves is a route the document describes, and a route registered without an annotation
//! does not compile.
//!
//! `GET /api/openapi.json` is public, exactly like `/metrics`, `/ready` and `/live`.

use std::sync::{Arc, OnceLock};

use axum::extract::State;
use axum::http::header::{CONTENT_TYPE, HeaderValue};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use utoipa::ToSchema;
use utoipa::openapi::security::{HttpAuthScheme, HttpBuilder, SecurityScheme};
use utoipa::openapi::{Components, OpenApi};

use super::handlers::AppState;

/// The `{"error":{"code","message"}}` body every non-2xx answer uses (except `/ready` and `/live`).
#[derive(ToSchema)]
pub struct ApiError {
    pub error: ErrorDetail,
}

#[derive(ToSchema)]
pub struct ErrorDetail {
    pub code: String,
    pub message: String,
    /// Only with code `conflict`: whether the same request may succeed when it is sent again.
    pub retryable: Option<bool>,
}

static DOCUMENT: OnceLock<Arc<str>> = OnceLock::new();

/// Adds the document's fixed parts (info and the bearer scheme) to the paths the router collected.
pub(crate) fn finalize(mut openapi: OpenApi) -> OpenApi {
    openapi.info.title = "strata-rag API".to_string();
    openapi.info.description = Some(
        "Multi-layer routed RAG over Postgres + pgvector. Every route except `/health`, `/ready`, \
         `/live`, `/metrics` and `/api/openapi.json` requires a bearer token when \
         `STRATA_API_TOKENS` is set. Errors use `{\"error\":{\"code\",\"message\"}}`."
            .to_string(),
    );
    openapi.info.version = env!("CARGO_PKG_VERSION").to_string();
    let components = openapi.components.get_or_insert_with(Components::default);
    components.security_schemes.insert(
        "bearer_auth".to_string(),
        SecurityScheme::Http(
            HttpBuilder::new()
                .scheme(HttpAuthScheme::Bearer)
                .description(Some(
                    "Opaque bearer token from STRATA_API_TOKENS, or a licence token introspected \
                     against STRATA_LICENSE_INTROSPECT_URL",
                ))
                .build(),
        ),
    );
    openapi
}

/// Publishes the document the serving router was split from; `GET /api/openapi.json` reads it.
pub(crate) fn publish(openapi: &OpenApi) {
    let json = serde_json::to_string(openapi).expect("the OpenAPI document serialises");
    let _ = DOCUMENT.set(Arc::from(json));
}

/// `GET /api/openapi.json`: the OpenAPI 3 document for this server (public, like `/metrics`).
#[utoipa::path(
    get,
    path = "/api/openapi.json",
    tag = "meta",
    responses(
        (status = 200, description = "The OpenAPI 3 document for this server", body = serde_json::Value, content_type = "application/json")
    )
)]
pub async fn openapi_json() -> Response {
    let (status, body) = match DOCUMENT.get() {
        Some(json) => (StatusCode::OK, json.to_string()),
        None => (
            StatusCode::SERVICE_UNAVAILABLE,
            r#"{"error":{"code":"not_ready","message":"the OpenAPI document is not built yet"}}"#
                .to_string(),
        ),
    };
    let mut headers = HeaderMap::new();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    (status, headers, body).into_response()
}

/// `GET /metrics`: the Prometheus text exposition (public, like `/health`).
#[utoipa::path(
    get,
    path = "/metrics",
    tag = "meta",
    responses((status = 200, description = "Prometheus text exposition", body = String, content_type = "text/plain"))
)]
pub async fn metrics(State(engine): State<AppState>) -> Response {
    crate::metrics::render(State(engine)).await
}

/// The document, built through the same `routes!` declarations the server registers.
pub fn document() -> OpenApi {
    finalize(super::openapi_router().into_openapi())
}
