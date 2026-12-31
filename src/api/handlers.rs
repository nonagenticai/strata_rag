//! axum handlers. Every extractor rejection is mapped to `StrataError::InvalidInput` so all
//! client errors share the `{"error":{"code","message"}}` body.

use std::convert::Infallible;
use std::sync::Arc;

use axum::Json;
use axum::body::Bytes;
use axum::extract::rejection::{JsonRejection, PathRejection, QueryRejection};
use axum::extract::{Path, Query, State};
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::ask::{AskRequest, AskResponse, StreamedAnswer};
use crate::db::documents::{
    self, DocumentListItem, DocumentRow, Origin, decode_cursor, encode_cursor,
};
use crate::db::stores::{self, NewStore, StoreKind};
use crate::db::summaries::StoreSummary;
use crate::engine::{Engine, HealthReport, StoreView, TenantPurge};
use crate::error::{Result, StrataError};
use crate::eval::{
    EvalMode, EvalOptions, ModeReport, TreeSpec, evaluate_with, foreign_stores, parse_questions,
    resolve_tree_path, verdict_passes,
};
use crate::hierarchy::{HierarchyBuildRequest, HierarchyJob};
use crate::ingest::{
    BatchDocument, IngestOutcome, IngestRequest, KnowledgeTag, Provenance, PruneReport,
    PruneRequest, SourceTag, source_field,
};
use crate::providers::{
    ProviderTestResult, ProvidersView, PutProviders, PutStoreProviders, StoreProvidersView,
    TestProvider,
};
use crate::query::{QueryRequest, QueryResponse};
use crate::reembed_copy::ReembedCopyJob;
use crate::tenant::Tenant;
use crate::tenant_eval::QuestionInput;

pub type AppState = Arc<Engine>;

#[derive(Debug, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct CreateStoreBody {
    #[serde(default)]
    pub parent_id: Option<Uuid>,
    /// `router` or `leaf`.
    #[schema(value_type = String)]
    pub kind: StoreKind,
    pub name: String,
    pub description: String,
}

#[derive(Debug, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct UpdateStoreBody {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct StoreList {
    pub stores: Vec<StoreView>,
}

#[derive(Debug, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct StoreSummaryInput {
    pub text: String,
}

#[derive(Debug, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct PutStoreSummariesBody {
    /// Replacement summary passages, in order; an empty list clears them.
    pub summaries: Vec<StoreSummaryInput>,
}

#[derive(Debug, Serialize)]
pub struct StoreSummariesView {
    pub store_id: Uuid,
    pub summaries: Vec<StoreSummary>,
}

#[derive(Debug, Default, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct HierarchyBuildBody {
    /// Optional subset of the source root's leaves to copy; every id must be one of its leaves.
    #[serde(default)]
    pub leaf_ids: Option<Vec<Uuid>>,
    /// Leaf token budget; defaults to, and may not exceed, STRATA_LEAF_MAX_TOKENS.
    #[serde(default)]
    pub leaf_max_tokens: Option<i64>,
    /// Maximum chunks per generated leaf (default 5000).
    #[serde(default)]
    pub leaf_max_chunks: Option<i64>,
    /// Maximum children per generated router (default 8, 2..=64).
    #[serde(default)]
    pub router_fanout: Option<i32>,
    /// Deterministic clustering seed (default 7).
    #[serde(default)]
    pub seed: Option<i64>,
    /// Delete the source tree in the swap transaction (default false: retained archived).
    #[serde(default)]
    pub delete_source: bool,
}

#[derive(Debug, Default, Deserialize)]
pub struct DeleteStoreParams {
    #[serde(default)]
    pub recursive: bool,
}

#[derive(Debug, Default, Deserialize)]
pub struct ReembedParams {
    #[serde(default)]
    pub fresh: bool,
}

#[derive(Debug, Default, Deserialize)]
pub struct IngestParams {
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub source_id: Option<String>,
    #[serde(default)]
    pub source_run: Option<String>,
    #[serde(default)]
    pub item_key: Option<String>,
}

#[derive(Debug, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct IngestJson {
    text: String,
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    source_id: Option<String>,
    #[serde(default)]
    source_run: Option<String>,
    /// The item's stable name at the source (its URL or primary key); ingesting a known key
    /// replaces that document in place.
    #[serde(default)]
    item_key: Option<String>,
    /// Any JSON; `SourceTag::validate` requires an object (422 otherwise).
    #[serde(default)]
    metadata: Option<serde_json::Value>,
    /// Topic keys the document covers (platform documents).
    #[serde(default)]
    topic_keys: Option<Vec<String>>,
    /// Topic keys the document overrides (tenant documents shadowing platform ones).
    #[serde(default)]
    supersedes: Option<Vec<String>>,
    /// `{source_url, license, retrieved_at}`, stored as `metadata.provenance`; required in a
    /// platform store.
    #[serde(default)]
    #[schema(value_type = Object)]
    provenance: Option<Provenance>,
    /// `{kind, origin_at, author, container_key, thread_key, parent_item_key, sequence}`, all
    /// optional: where the document sits in its own system. Replaced as a whole; absent, a repeat
    /// keeps the stored one.
    #[serde(default)]
    #[schema(value_type = Object)]
    origin: Option<Origin>,
}

/// The request body of `POST /api/stores/{id}/documents/batch`: up to
/// [`crate::ingest::MAX_BATCH_DOCUMENTS`] documents, each with the same fields as the single
/// ingest JSON body.
#[derive(Debug, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct BatchIngestJson {
    documents: Vec<IngestJson>,
}

/// Default `source` for API ingests that name none.
pub const DEFAULT_API_SOURCE: &str = "api";

pub(crate) fn path_id(p: std::result::Result<Path<Uuid>, PathRejection>) -> Result<Uuid> {
    p.map(|Path(id)| id)
        .map_err(|e| StrataError::InvalidInput(format!("invalid id in path: {}", e.body_text())))
}

/// A body over the limit without a Content-Length (chunked) is only caught while the extractor
/// reads it; keep that 413 (rewritten to the JSON body by `json_413`) instead of calling it 422.
pub(crate) fn json_body<T>(b: std::result::Result<Json<T>, JsonRejection>) -> Result<T> {
    b.map(|Json(v)| v).map_err(|e| {
        if e.status() == StatusCode::PAYLOAD_TOO_LARGE {
            StrataError::PayloadTooLarge(e.body_text())
        } else {
            StrataError::InvalidInput(e.body_text())
        }
    })
}

pub(crate) fn query_params<T>(q: std::result::Result<Query<T>, QueryRejection>) -> Result<T> {
    q.map(|Query(v)| v)
        .map_err(|e| StrataError::InvalidInput(e.body_text()))
}

pub(crate) fn media_type(headers: &HeaderMap) -> String {
    headers
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split(';').next())
        .map(|v| v.trim().to_ascii_lowercase())
        .unwrap_or_default()
}

#[utoipa::path(
    post,
    path = "/api/stores",
    tag = "stores",
    request_body = CreateStoreBody,
    responses(
        (status = 201, description = "The created store", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "parent store not found", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 409, description = "duplicate name or other store conflict", body = super::openapi::ApiError),
        (status = 413, description = "request body exceeds 16 MiB", body = super::openapi::ApiError),
        (status = 422, description = "invalid store body", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn create_store(
    State(engine): State<AppState>,
    tenant: Tenant,
    body: std::result::Result<Json<CreateStoreBody>, JsonRejection>,
) -> Result<(StatusCode, Json<StoreView>)> {
    let b = json_body(body)?;
    let view = engine
        .create_store(
            tenant,
            NewStore {
                parent_id: b.parent_id,
                kind: b.kind,
                name: b.name,
                description: b.description,
            },
        )
        .await?;
    Ok((StatusCode::CREATED, Json(view)))
}

#[utoipa::path(
    get,
    path = "/api/stores",
    tag = "stores",
    responses(
        (status = 200, description = "The caller's store tree", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn list_stores(
    State(engine): State<AppState>,
    tenant: Tenant,
) -> Result<Json<StoreList>> {
    Ok(Json(StoreList {
        stores: engine.store_tree(tenant).await?,
    }))
}

#[utoipa::path(
    get,
    path = "/api/stores/{id}",
    tag = "stores",
    params(("id" = Uuid, Path, description = "store id")),
    responses(
        (status = 200, description = "The store", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "store not found", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 422, description = "invalid store id in path", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn get_store(
    State(engine): State<AppState>,
    tenant: Tenant,
    id: std::result::Result<Path<Uuid>, PathRejection>,
) -> Result<Json<StoreView>> {
    Ok(Json(engine.get_store(tenant, path_id(id)?).await?))
}

#[utoipa::path(
    patch,
    path = "/api/stores/{id}",
    tag = "stores",
    params(("id" = Uuid, Path, description = "store id")),
    request_body = UpdateStoreBody,
    responses(
        (status = 200, description = "The updated store", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "store not found", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 409, description = "duplicate name or other store conflict", body = super::openapi::ApiError),
        (status = 413, description = "request body exceeds 16 MiB", body = super::openapi::ApiError),
        (status = 422, description = "nothing to update, or an invalid body", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn update_store(
    State(engine): State<AppState>,
    tenant: Tenant,
    id: std::result::Result<Path<Uuid>, PathRejection>,
    body: std::result::Result<Json<UpdateStoreBody>, JsonRejection>,
) -> Result<Json<StoreView>> {
    let id = path_id(id)?;
    let b = json_body(body)?;
    if b.name.is_none() && b.description.is_none() {
        return Err(StrataError::InvalidInput(
            "nothing to update: give name and/or description".into(),
        ));
    }
    Ok(Json(
        engine
            .update_store(tenant, id, b.name, b.description)
            .await?,
    ))
}

#[utoipa::path(
    delete,
    path = "/api/stores/{id}",
    tag = "stores",
    params(
        ("id" = Uuid, Path, description = "store id"),
        ("recursive" = Option<bool>, Query, description = "delete a router's children too")
    ),
    responses(
        (status = 204, description = "The store was deleted"),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "store not found", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 409, description = "the store is a router with children, which a leaf that was split is too (recursive=false)", body = super::openapi::ApiError),
        (status = 422, description = "invalid store id or query", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn delete_store(
    State(engine): State<AppState>,
    tenant: Tenant,
    id: std::result::Result<Path<Uuid>, PathRejection>,
    params: std::result::Result<Query<DeleteStoreParams>, QueryRejection>,
) -> Result<StatusCode> {
    let id = path_id(id)?;
    let params = query_params(params)?;
    engine.delete_store(tenant, id, params.recursive).await?;
    Ok(StatusCode::NO_CONTENT)
}

#[utoipa::path(
    get,
    path = "/api/stores/{id}/summaries",
    tag = "stores",
    params(("id" = Uuid, Path, description = "store id")),
    responses(
        (status = 200, description = "The store's summary passages", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "store not found", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn get_store_summaries(
    State(engine): State<AppState>,
    tenant: Tenant,
    id: std::result::Result<Path<Uuid>, PathRejection>,
) -> Result<Json<StoreSummariesView>> {
    let id = path_id(id)?;
    let summaries = engine.list_store_summaries(tenant, id).await?;
    Ok(Json(StoreSummariesView {
        store_id: id,
        summaries,
    }))
}

#[utoipa::path(
    put,
    path = "/api/stores/{id}/summaries",
    tag = "stores",
    params(("id" = Uuid, Path, description = "store id")),
    request_body = PutStoreSummariesBody,
    responses(
        (status = 200, description = "The replaced summary passages", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "store not found", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 409, description = "store is in a published platform pack, or embed model mismatch", body = super::openapi::ApiError),
        (status = 413, description = "request body exceeds 16 MiB", body = super::openapi::ApiError),
        (status = 422, description = "invalid summary text or count", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn put_store_summaries(
    State(engine): State<AppState>,
    tenant: Tenant,
    id: std::result::Result<Path<Uuid>, PathRejection>,
    body: std::result::Result<Json<PutStoreSummariesBody>, JsonRejection>,
) -> Result<Json<StoreSummariesView>> {
    let id = path_id(id)?;
    let b = json_body(body)?;
    let texts = b.summaries.into_iter().map(|s| s.text).collect();
    let summaries = engine.put_store_summaries(tenant, id, texts).await?;
    Ok(Json(StoreSummariesView {
        store_id: id,
        summaries,
    }))
}

#[utoipa::path(
    delete,
    path = "/api/stores/{id}/summaries",
    tag = "stores",
    params(("id" = Uuid, Path, description = "store id")),
    responses(
        (status = 204, description = "The store's summary passages were deleted"),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "store not found", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 409, description = "store is in a published platform pack", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn delete_store_summaries(
    State(engine): State<AppState>,
    tenant: Tenant,
    id: std::result::Result<Path<Uuid>, PathRejection>,
) -> Result<StatusCode> {
    let id = path_id(id)?;
    engine.delete_store_summaries(tenant, id).await?;
    Ok(StatusCode::NO_CONTENT)
}

/// `POST /api/stores/{id}/summaries/generate`: replaces the store's summary passages with
/// deterministic extractive passages derived from the store's own content (representative leaf
/// chunks, or a router's children labels), embedded with the store's resolved embed model.
#[utoipa::path(
    post,
    path = "/api/stores/{id}/summaries/generate",
    tag = "stores",
    params(("id" = Uuid, Path, description = "store id")),
    responses(
        (status = 200, description = "The generated summary passages", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "store not found", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 409, description = "store is in a published platform pack, or embed model mismatch", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn generate_store_summaries(
    State(engine): State<AppState>,
    tenant: Tenant,
    id: std::result::Result<Path<Uuid>, PathRejection>,
) -> Result<Json<StoreSummariesView>> {
    let id = path_id(id)?;
    let summaries = engine.generate_store_summaries(tenant, id).await?;
    Ok(Json(StoreSummariesView {
        store_id: id,
        summaries,
    }))
}

/// `POST /api/stores/{id}/split`: divides a leaf in two by subject, now instead of when a write
/// finds it full. Documents keep their ids. A leaf a caller created becomes the router above the
/// two, so its id still names everything it held.
///
/// This works whatever `STRATA_SPLIT_FULL_LEAVES` says. Do not split a leaf that a client delivers to
/// while that client accepts only stores of kind `leaf`, as older versions of strata_ingest do: its
/// next sync fails, and a split leaf never becomes a leaf again.
#[utoipa::path(
    post,
    path = "/api/stores/{id}/split",
    tag = "stores",
    params(("id" = Uuid, Path, description = "leaf store id")),
    responses(
        (status = 200, description = "{store_id, leaves, moved}: the leaves that hold the documents now", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "store not found", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget; a split already begun still completes", body = super::openapi::ApiError),
        (status = 409, description = "fewer than two documents, a concurrent change, or a published platform pack", body = super::openapi::ApiError),
        (status = 422, description = "the store is a router", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn split_store(
    State(engine): State<AppState>,
    tenant: Tenant,
    id: std::result::Result<Path<Uuid>, PathRejection>,
) -> Result<Json<crate::layout::SplitReport>> {
    Ok(Json(engine.split_leaf(tenant, path_id(id)?).await?))
}

#[derive(Debug, Serialize)]
pub struct MergeView {
    pub merged: Vec<crate::layout::Merge>,
}

/// `POST /api/stores/{id}/merge`: joins small neighbouring leaves below the store. Only leaves
/// strata made itself; documents keep their ids, a merged leaf's id is gone.
#[utoipa::path(
    post,
    path = "/api/stores/{id}/merge",
    tag = "stores",
    params(("id" = Uuid, Path, description = "store id: the tree below it is searched")),
    responses(
        (status = 200, description = "{merged: [{from, into, documents}]}", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "store not found", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget; the merges already made stay", body = super::openapi::ApiError),
        (status = 409, description = "a concurrent change, or a published platform pack", body = super::openapi::ApiError),
        (status = 422, description = "invalid store id in path", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn merge_stores(
    State(engine): State<AppState>,
    tenant: Tenant,
    id: std::result::Result<Path<Uuid>, PathRejection>,
) -> Result<Json<MergeView>> {
    let merged = engine.merge_leaves(tenant, path_id(id)?).await?;
    Ok(Json(MergeView { merged }))
}

/// A parsed ingest body: the text plus its provenance. `POST .../documents` and its `/async` twin
/// share this parser, so both accept exactly the same request.
pub(crate) struct IngestBody {
    pub text: String,
    pub source: String,
    pub title: Option<String>,
    pub tag: SourceTag,
    pub knowledge: KnowledgeTag,
}

/// The request body of `POST /api/stores/{id}/documents` (and its `/async` twin): `text/plain` (or
/// `text/markdown`, or no content type) with `?source=&title=&source_id=&source_run=`, or
/// `application/json` `{text, source?, title?, source_id?, source_run?, item_key?, metadata?,
/// topic_keys?, supersedes?, provenance?: {source_url, license, retrieved_at}, origin?}` (JSON
/// fields win over query params; `metadata`, `origin` and the platform-knowledge fields are
/// JSON-only).
pub(crate) fn parse_ingest_body(
    params: IngestParams,
    headers: &HeaderMap,
    body: Bytes,
) -> Result<IngestBody> {
    let media = media_type(headers);
    let (text, source, title, tag, knowledge) = match media.as_str() {
        "application/json" => {
            // The body is bounded by `RequestBodyLimitLayer` (`MAX_BODY_BYTES`, 16 MiB) before any
            // handler sees it, and the target is a concrete struct with `deny_unknown_fields`.
            // CodeQL's `rust/unsafe-deserialization` flags every `serde_json::from_*` in this repo
            // (code-scanning #12, #13, #14-19, tests included) because Rust has no CodeQL
            // suppression comments and its only barriers are numeric/boolean/fieldless-enum
            // types. The alert is a false positive here, and "CodeQL" is not a required check.
            let j: IngestJson = serde_json::from_slice(&body)
                .map_err(|e| StrataError::InvalidInput(format!("invalid JSON body: {e}")))?;
            let tag = SourceTag {
                source_id: j.source_id.or(params.source_id),
                source_run: j.source_run.or(params.source_run),
                item_key: j.item_key.or(params.item_key),
                metadata: j.metadata,
                origin: j.origin,
            };
            let knowledge = KnowledgeTag {
                topic_keys: j.topic_keys,
                supersedes: j.supersedes,
                provenance: j.provenance,
            };
            (
                j.text,
                j.source.or(params.source),
                j.title.or(params.title),
                tag,
                knowledge,
            )
        }
        "" | "text/plain" | "text/markdown" => {
            let text = String::from_utf8(body.to_vec())
                .map_err(|_| StrataError::InvalidInput("request body is not valid UTF-8".into()))?;
            let tag = SourceTag {
                source_id: params.source_id,
                source_run: params.source_run,
                item_key: params.item_key,
                metadata: None,
                origin: None,
            };
            (
                text,
                params.source,
                params.title,
                tag,
                KnowledgeTag::default(),
            )
        }
        other => {
            return Err(StrataError::InvalidInput(format!(
                "unsupported content type `{other}`; use text/plain or application/json"
            )));
        }
    };
    Ok(IngestBody {
        text,
        source: source.unwrap_or_else(|| DEFAULT_API_SOURCE.to_string()),
        title,
        tag,
        knowledge,
    })
}

/// `POST /api/stores/{id}/documents`: ingest one document. A document already in the store under
/// the same `source_id` takes the new `source_run` / `metadata` / keys / title / origin and is
/// answered 200 `existing`; its text is not re-embedded. A platform store requires `provenance` with an allow-listed
/// licence (422); a store of a published pack is 409.
#[utoipa::path(
    post,
    path = "/api/stores/{id}/documents",
    tag = "documents",
    params(
        ("id" = Uuid, Path, description = "store id: a leaf, or a router whose tree finds the item or the nearest leaf"),
        ("source" = Option<String>, Query, description = "document source (default `api`)"),
        ("title" = Option<String>, Query, description = "document title"),
        ("source_id" = Option<String>, Query, description = "stable id: a repeat updates the existing document"),
        ("source_run" = Option<String>, Query, description = "sync run the document belongs to"),
        ("item_key" = Option<String>, Query, description = "the item's stable name at the source (needs source_id); a known key is replaced in place")
    ),
    request_body(
        content(
            (IngestJson = "application/json"),
            (String = "text/plain"),
            (String = "text/markdown")
        ),
        description = "`text/plain`/`text/markdown`: the raw text, with `?source=&title=&source_id=&source_run=&item_key=`. `application/json`: {text, source?, title?, source_id?, source_run?, item_key?, metadata?, topic_keys?, supersedes?, provenance?, origin?}; JSON fields win over the query."
    ),
    responses(
        (status = 201, description = "A new document was ingested", body = serde_json::Value),
        (status = 200, description = "The document already existed and its metadata was updated", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "store not found", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 409, description = "a published pack store, or an embed-model conflict", body = super::openapi::ApiError),
        (status = 413, description = "request body exceeds 16 MiB", body = super::openapi::ApiError),
        (status = 422, description = "invalid body, unsupported content type, or a platform document without provenance", body = super::openapi::ApiError),
        (status = 429, description = "the tenant's concurrent-job cap is reached; retry", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth or a provider is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn ingest_document(
    State(engine): State<AppState>,
    tenant: Tenant,
    id: std::result::Result<Path<Uuid>, PathRejection>,
    params: std::result::Result<Query<IngestParams>, QueryRejection>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<(StatusCode, Json<IngestOutcome>)> {
    let store_id = path_id(id)?;
    let params = query_params(params)?;
    let IngestBody {
        text,
        source,
        title,
        tag,
        knowledge,
    } = parse_ingest_body(params, &headers, body)?;
    let outcome = engine
        .ingest_document_with(
            tenant,
            IngestRequest {
                store_id,
                source,
                title,
                text: &text,
                tag,
            },
            knowledge,
        )
        .await?;
    let status = match outcome {
        IngestOutcome::Created(_) => StatusCode::CREATED,
        IngestOutcome::Existing(_) | IngestOutcome::Replaced(_) => StatusCode::OK,
    };
    Ok((status, Json(outcome)))
}

/// `POST /api/stores/{id}/documents/batch`: ingest up to 128 documents into one leaf with one
/// batched embed pass, one transaction and one ancestor roll-up. Answers 200 with one outcome per
/// document in request order (`status` `created`, `existing` or `replaced`, carrying `id` and the
/// document's fields). Any invalid document rejects the whole batch before a row is written.
#[utoipa::path(
    post,
    path = "/api/stores/{id}/documents/batch",
    tag = "documents",
    params(("id" = Uuid, Path, description = "store id: a leaf, or a router whose tree finds the item or the nearest leaf")),
    request_body(
        content((BatchIngestJson = "application/json")),
        description = "`{documents: [{text, source?, title?, source_id?, source_run?, item_key?, metadata?, topic_keys?, supersedes?, provenance?, origin?}]}` (1..=128 documents). A known item_key is replaced in place, as in the single ingest."
    ),
    responses(
        (status = 200, description = "One ingest outcome per document, in request order", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "store not found", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 409, description = "a published pack store, the leaf is full, or an embed-model conflict", body = super::openapi::ApiError),
        (status = 413, description = "request body exceeds 16 MiB", body = super::openapi::ApiError),
        (status = 422, description = "invalid body or document, or a platform document without provenance", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth or a provider is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn ingest_documents_batch(
    State(engine): State<AppState>,
    tenant: Tenant,
    id: std::result::Result<Path<Uuid>, PathRejection>,
    body: std::result::Result<Json<BatchIngestJson>, JsonRejection>,
) -> Result<Json<serde_json::Value>> {
    let store_id = path_id(id)?;
    let body = json_body(body)?;
    let docs = body
        .documents
        .into_iter()
        .map(|j| BatchDocument {
            source: j.source.unwrap_or_else(|| DEFAULT_API_SOURCE.to_string()),
            title: j.title,
            text: j.text,
            tag: SourceTag {
                source_id: j.source_id,
                source_run: j.source_run,
                item_key: j.item_key,
                metadata: j.metadata,
                origin: j.origin,
            },
            knowledge: KnowledgeTag {
                topic_keys: j.topic_keys,
                supersedes: j.supersedes,
                provenance: j.provenance,
            },
        })
        .collect();
    let outcomes = engine.ingest_batch(tenant, store_id, docs).await?;
    Ok(Json(serde_json::json!({ "documents": outcomes })))
}

/// `POST /api/stores/{id}/documents/async`: the same body as `POST .../documents`, answered 202
/// with the job (`{job, store_id, state: "running", source, chunks: 0, started_at}`); the chunk +
/// embed + insert runs in the background. `GET .../documents/jobs/{job}` reports the outcome (`done`
/// with `chunks`, or `failed` with `error`). A store of a published pack, or an embed-model
/// conflict, is rejected inside the background run, not by this request: it surfaces as the job's
/// `failed` state with that rejection in `error`. 429 `too_many_requests` (retryable) when
/// `STRATA_INGEST_CONCURRENCY` ingests already run, or the tenant is at `STRATA_TENANT_JOBS`.
#[utoipa::path(
    post,
    path = "/api/stores/{id}/documents/async",
    tag = "documents",
    params(
        ("id" = Uuid, Path, description = "store id: a leaf, or a router whose tree finds the item or the nearest leaf"),
        ("source" = Option<String>, Query, description = "document source (default `api`)"),
        ("title" = Option<String>, Query, description = "document title"),
        ("source_id" = Option<String>, Query, description = "stable id: a repeat updates the existing document"),
        ("source_run" = Option<String>, Query, description = "sync run the document belongs to"),
        ("item_key" = Option<String>, Query, description = "the item's stable name at the source (needs source_id); a known key is replaced in place")
    ),
    request_body(
        content(
            (IngestJson = "application/json"),
            (String = "text/plain"),
            (String = "text/markdown")
        ),
        description = "The same body as `POST /api/stores/{id}/documents`; the chunk + embed + insert runs in the background."
    ),
    responses(
        (status = 202, description = "The ingest job was started", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "store not found", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 413, description = "request body exceeds 16 MiB", body = super::openapi::ApiError),
        (status = 422, description = "invalid id or query parameter, invalid body, or unsupported content type", body = super::openapi::ApiError),
        (status = 429, description = "the per-process ingest concurrency cap (`STRATA_INGEST_CONCURRENCY`) or the tenant's concurrent-job cap (`STRATA_TENANT_JOBS`) is reached; retry", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn ingest_document_async(
    State(engine): State<AppState>,
    tenant: Tenant,
    id: std::result::Result<Path<Uuid>, PathRejection>,
    params: std::result::Result<Query<IngestParams>, QueryRejection>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<(StatusCode, Json<crate::ingest_jobs::IngestJob>)> {
    let store_id = path_id(id)?;
    let params = query_params(params)?;
    let IngestBody {
        text,
        source,
        title,
        tag,
        knowledge,
    } = parse_ingest_body(params, &headers, body)?;
    let job = engine
        .start_ingest(
            tenant,
            crate::ingest_jobs::PendingIngest {
                store_id,
                source,
                title,
                text,
                tag,
                knowledge,
            },
        )
        .await?;
    Ok((StatusCode::ACCEPTED, Json(job)))
}

/// `GET /api/stores/{id}/documents/jobs/{job}` → the job; 404 for an id that is not the caller's.
/// A running job whose process stopped beating for 60 s reads `failed` (`interrupted`).
#[utoipa::path(
    get,
    path = "/api/stores/{id}/documents/jobs/{job}",
    tag = "documents",
    params(
        ("id" = Uuid, Path, description = "store id"),
        ("job" = Uuid, Path, description = "ingest job id")
    ),
    responses(
        (status = 200, description = "The job; `failed` when its worker stopped beating", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "job not found for this tenant and store", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 422, description = "invalid id in path", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn get_ingest_job(
    State(engine): State<AppState>,
    tenant: Tenant,
    ids: std::result::Result<Path<(Uuid, Uuid)>, PathRejection>,
) -> Result<Json<crate::ingest_jobs::IngestJob>> {
    let (store, job) = ids
        .map(|Path(p)| p)
        .map_err(|e| StrataError::InvalidInput(format!("invalid id in path: {}", e.body_text())))?;
    Ok(Json(engine.ingest_job(tenant, store, job).await?))
}

#[derive(Debug, Default, Deserialize)]
pub struct PruneParams {
    #[serde(default)]
    pub except_run: Option<String>,
    #[serde(default)]
    pub all: bool,
    #[serde(default)]
    pub item_key: Option<String>,
    #[serde(default)]
    pub store_id: Option<Uuid>,
    #[serde(default)]
    pub allow_empty: bool,
}

/// `DELETE /api/sources/{source_id}/documents?except_run=|all=true&store_id=&allow_empty=`: removes
/// the source's documents (with `store_id` in that store and below it) except those of run `except_run`, or all
/// of them with `all=true` (one of the two is required, else 422); see `Engine::prune_source`.
/// 200 `{deleted, kept, stores, refused_stores}`, also for an unknown source (all zero). A leaf
/// where none of the source's documents carries `except_run` is left untouched, and then the
/// answer is 409 `empty_sync_run` with the same four fields next to `error` (unless
/// `allow_empty=true`).
#[utoipa::path(
    delete,
    path = "/api/sources/{source_id}/documents",
    tag = "documents",
    params(
        ("source_id" = String, Path, description = "source id, URL-encoded"),
        ("except_run" = Option<String>, Query, description = "keep this run's documents (one of except_run/all is required)"),
        ("all" = Option<bool>, Query, description = "remove every document of the source"),
        ("item_key" = Option<String>, Query, description = "remove this one item of the source; with store_id, wherever a delivery of it to that store would look, and its copy in a replaced tree that store_id names"),
        ("store_id" = Option<Uuid>, Query, description = "scope to this store and everything below it"),
        ("allow_empty" = Option<bool>, Query, description = "accept a leaf where no document carried except_run")
    ),
    responses(
        (status = 200, description = "{deleted, kept, stores, refused_stores}; all zero for an unknown source", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "store_id names an unknown store or another tenant's", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 409, description = "empty_sync_run: a leaf was left untouched (also carries the four report fields); conflict: store_id is in a tree that a rebuild replaced", body = super::openapi::ApiError),
        (status = 422, description = "the request was rejected: missing or conflicting except_run/all, a blank or oversized source id or run, an unparseable query parameter", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn prune_source(
    State(engine): State<AppState>,
    tenant: Tenant,
    source_id: std::result::Result<Path<String>, PathRejection>,
    params: std::result::Result<Query<PruneParams>, QueryRejection>,
) -> Result<Json<PruneReport>> {
    let Path(source_id) = source_id.map_err(|e| {
        StrataError::InvalidInput(format!("invalid source_id in path: {}", e.body_text()))
    })?;
    let p = query_params(params)?;
    Ok(Json(
        engine
            .prune_source(
                tenant,
                PruneRequest {
                    source_id,
                    except_run: p.except_run,
                    all: p.all,
                    item_key: p.item_key,
                    store_id: p.store_id,
                    allow_empty: p.allow_empty,
                },
            )
            .await?,
    ))
}

#[utoipa::path(
    delete,
    path = "/api/documents/{id}",
    tag = "documents",
    params(("id" = Uuid, Path, description = "document id")),
    responses(
        (status = 204, description = "The document was deleted"),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "document not found for this tenant", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 422, description = "invalid document id in path", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn delete_document(
    State(engine): State<AppState>,
    tenant: Tenant,
    id: std::result::Result<Path<Uuid>, PathRejection>,
) -> Result<StatusCode> {
    engine.delete_document(tenant, path_id(id)?).await?;
    Ok(StatusCode::NO_CONTENT)
}

/// `PUT /api/documents/{id}`: replaces the document's text in place, keeping its id, with the same
/// body as `POST .../documents` (`text/plain` + query params, or `application/json`). Chunking and
/// embedding run before the transaction, so a failed embed leaves the document untouched. 409
/// (not retryable) when the new text already belongs to another document in the store.
#[utoipa::path(
    put,
    path = "/api/documents/{id}",
    tag = "documents",
    params(
        ("id" = Uuid, Path, description = "document id"),
        ("source" = Option<String>, Query, description = "document source (default: unchanged)"),
        ("title" = Option<String>, Query, description = "document title"),
        ("source_id" = Option<String>, Query, description = "stable id"),
        ("source_run" = Option<String>, Query, description = "sync run the document belongs to"),
        ("item_key" = Option<String>, Query, description = "the item's stable name at the source (needs source_id); a known key is replaced in place")
    ),
    request_body(
        content(
            (IngestJson = "application/json"),
            (String = "text/plain"),
            (String = "text/markdown")
        ),
        description = "The same body as `POST /api/stores/{id}/documents`: the document's new text."
    ),
    responses(
        (status = 200, description = "The replaced document, keeping its id", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "document not found for this tenant", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 409, description = "the new text already belongs to another document in the store", body = super::openapi::ApiError),
        (status = 413, description = "request body exceeds 16 MiB", body = super::openapi::ApiError),
        (status = 422, description = "invalid body or unsupported content type", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth or a provider is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn replace_document(
    State(engine): State<AppState>,
    tenant: Tenant,
    id: std::result::Result<Path<Uuid>, PathRejection>,
    params: std::result::Result<Query<IngestParams>, QueryRejection>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<DocumentRow>> {
    let doc_id = path_id(id)?;
    let params = query_params(params)?;
    let IngestBody {
        text,
        source,
        title,
        tag,
        knowledge,
    } = parse_ingest_body(params, &headers, body)?;
    Ok(Json(
        engine
            .replace_document_with(
                tenant,
                doc_id,
                &source,
                title.as_deref(),
                &text,
                tag,
                knowledge,
            )
            .await?,
    ))
}

/// One of `tenant`'s concurrent query/ask slots (`STRATA_TENANT_QUERY_CONCURRENCY`). Held for the
/// whole request — for `ask_stream`, the whole stream — and released on drop, so a caller that
/// disconnects frees it at once. Taken before any retrieval work, so a refused request costs
/// nothing.
fn tenant_query_slot(
    engine: &crate::engine::Engine,
    tenant: Tenant,
) -> Result<tokio::sync::OwnedSemaphorePermit> {
    engine.query_slots.try_acquire(tenant).ok_or_else(|| {
        StrataError::TooManyRequests(format!(
            "{} concurrent queries are already running for this tenant; retry when one finishes",
            engine.cfg.tenant_query_concurrency
        ))
    })
}

#[utoipa::path(
    post,
    path = "/api/query",
    tag = "query",
    request_body(content = serde_json::Value, content_type = "application/json", description = "The QueryRequest fields as accepted by `query`."),
    responses(
        (status = 200, description = "QueryResponse: results, providers and timings", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "a named store or leaf is not the caller's", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 409, description = "the store's embed model or providers conflict", body = super::openapi::ApiError),
        (status = 413, description = "request body exceeds 16 MiB", body = super::openapi::ApiError),
        (status = 422, description = "invalid query body", body = super::openapi::ApiError),
        (status = 429, description = "the tenant's concurrent-query cap is reached; retry", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 502, description = "an upstream provider is unavailable; retry", body = super::openapi::ApiError),
        (status = 503, description = "licence auth, generation or a provider is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn query(
    State(engine): State<AppState>,
    tenant: Tenant,
    body: std::result::Result<Json<QueryRequest>, JsonRejection>,
) -> Result<Json<QueryResponse>> {
    let req = json_body(body)?;
    let _slot = tenant_query_slot(&engine, tenant)?;
    let resp = engine.query(tenant, &req).await?;
    crate::metrics::record_query_timings(&resp.timings_ms);
    Ok(Json(resp))
}

#[utoipa::path(
    post,
    path = "/api/ask",
    tag = "ask",
    request_body(content = serde_json::Value, content_type = "application/json", description = "The AskRequest fields as accepted by `ask`."),
    responses(
        (status = 200, description = "AskResponse: the answer, citations, routing, providers and timings", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "a named store or leaf is not the caller's", body = super::openapi::ApiError),
        (status = 409, description = "the store's embed model or providers conflict", body = super::openapi::ApiError),
        (status = 413, description = "request body exceeds 16 MiB", body = super::openapi::ApiError),
        (status = 422, description = "invalid ask body", body = super::openapi::ApiError),
        (status = 429, description = "the tenant's concurrent-query cap is reached; retry", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 502, description = "an upstream provider is unavailable; retry", body = super::openapi::ApiError),
        (status = 503, description = "licence auth, generation or a provider is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn ask(
    State(engine): State<AppState>,
    tenant: Tenant,
    body: std::result::Result<Json<AskRequest>, JsonRejection>,
) -> Result<Json<AskResponse>> {
    let req = json_body(body)?;
    let _slot = tenant_query_slot(&engine, tenant)?;
    let resp = engine.ask(tenant, &req).await?;
    crate::metrics::record_ask_timings(&resp.timings_ms);
    Ok(Json(resp))
}

/// The SSE `delta` writer. A delta goes out as its own frame when the consumer has room; text
/// produced while it does not is held in `pending` and sent with the next frame, or by
/// [`Self::flush`] before `done`. Nothing is discarded: a slow client gets fewer, larger deltas,
/// so the concatenated deltas still equal the answer `done` carries. The held text is at most one
/// answer, which the response already holds, so the buffer adds no new growth. Holding rather
/// than awaiting keeps generation from being throttled to the client's read rate.
struct DeltaSink<'a> {
    tx: &'a tokio::sync::mpsc::Sender<std::result::Result<SseEvent, Infallible>>,
    pending: String,
}

impl DeltaSink<'_> {
    fn frame(text: &str) -> std::result::Result<SseEvent, Infallible> {
        Ok(SseEvent::default()
            .event("delta")
            .data(serde_json::json!({ "text": text }).to_string()))
    }

    /// Queue `text` behind anything already held and try to send. `Full` is not an error: the
    /// text stays held for the next attempt. `Closed` means the client is gone.
    fn push(&mut self, text: &str) -> Result<()> {
        self.pending.push_str(text);
        self.try_flush()
    }

    fn try_flush(&mut self) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        match self.tx.try_send(Self::frame(&self.pending)) {
            Ok(()) => {
                self.pending.clear();
                Ok(())
            }
            Err(tokio::sync::mpsc::error::TrySendError::Full(_)) => Ok(()),
            Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => Err(StrataError::Model(
                "the stream client disconnected".to_string(),
            )),
        }
    }

    /// Send whatever is still held, waiting for room. Called only once the producer is done, so
    /// it cannot hold generation back.
    async fn flush(&mut self) -> Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let frame = Self::frame(&self.pending);
        self.pending.clear();
        self.tx
            .send(frame)
            .await
            .map_err(|_| StrataError::Model("the stream client disconnected".to_string()))
    }
}

/// `POST /api/ask/stream`: exactly `/api/ask`'s validation and retrieval, then the generation as
/// SSE. Frames: `retrieval` (documents, results, providers), one `delta` per content chunk, then
/// `done` (the whole [`AskResponse`]) — or `error`. Everything that can be a real HTTP status
/// (bad body, no provider, unknown store) still answers as a JSON error: nothing has streamed yet
/// when it happens. Under backpressure a slow client is never dropped from: deltas that do not
/// fit are held and sent with the next one (or before `done`), so the concatenated deltas equal
/// `done`'s answer. A delta carries the answer text after [`StreamedAnswer`]'s rewrite, so no
/// delta shows a citation marker that resolves to a source URL.
#[utoipa::path(
    post,
    path = "/api/ask/stream",
    tag = "ask",
    request_body(content = serde_json::Value, content_type = "application/json", description = "The same AskRequest as `POST /api/ask`."),
    responses(
        (status = 200, description = "Server-sent events: `retrieval`, one `delta` per chunk, then `done` (an AskResponse) or `error`", body = String, content_type = "text/event-stream"),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "a named store or leaf is not the caller's", body = super::openapi::ApiError),
        (status = 409, description = "the store's embed model or providers conflict", body = super::openapi::ApiError),
        (status = 413, description = "request body exceeds 16 MiB", body = super::openapi::ApiError),
        (status = 422, description = "invalid ask body (nothing has streamed yet)", body = super::openapi::ApiError),
        (status = 429, description = "the tenant's concurrent-query cap is reached; retry", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 502, description = "an upstream provider is unavailable; retry", body = super::openapi::ApiError),
        (status = 503, description = "licence auth, generation or a provider is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn ask_stream(
    State(engine): State<AppState>,
    tenant: Tenant,
    body: std::result::Result<Json<AskRequest>, JsonRejection>,
) -> Response {
    let req = match json_body(body) {
        Ok(req) => req,
        Err(e) => return e.into_response(),
    };
    let slot = match tenant_query_slot(&engine, tenant) {
        Ok(slot) => slot,
        Err(e) => return e.into_response(),
    };
    let prepared = match engine.prepare_ask(tenant, &req).await {
        Ok(prepared) => prepared,
        Err(e) => return e.into_response(),
    };
    let retrieval = serde_json::json!({
        "documents": &prepared.documents,
        "results": &prepared.resp.results,
        "providers": &prepared.resp.providers,
    });
    let (tx, rx) = tokio::sync::mpsc::channel::<std::result::Result<SseEvent, Infallible>>(64);
    // A fresh channel of capacity 64: the only error is the consumer having left already.
    if tx
        .try_send(Ok(SseEvent::default()
            .event("retrieval")
            .data(retrieval.to_string())))
        .is_err()
    {
        tracing::debug!("ask stream: client left before the retrieval frame");
    }
    tokio::spawn(async move {
        // the tenant's query permit: held for the stream's whole life, released when it ends or
        // the client disconnects (the generation below is raced against `tx.closed()`, so a
        // dropped body cancels it and drops `_slot` at once)
        let _slot = slot;
        // The scaffold plan runs before the first answer delta; racing it against the client
        // leaving releases `_slot` at once instead of after the plan call.
        let prepared = tokio::select! {
            p = engine.plan_ask(tenant, prepared) => p,
            _ = tx.closed() => {
                tracing::debug!("ask stream: client left before planning");
                return;
            }
        };
        // Deltas carry the same text `done` carries: a citation marker that resolves to a source
        // URL is rewritten as it streams, so a consumer that renders preview text (care-bus's
        // agent_delta, MCP progress) never shows the visitor a `[1]` it cannot open. The rewriter
        // holds a marker split across deltas until it is complete.
        let documents = prepared.documents.clone();
        let mut sink = DeltaSink {
            tx: &tx,
            pending: String::new(),
        };
        let mut streamed = StreamedAnswer::new(&documents);
        let result = {
            let mut on_delta = |delta: &str| -> Result<()> {
                let text = streamed.push(delta);
                if text.is_empty() {
                    Ok(())
                } else {
                    sink.push(&text)
                }
            };
            // The body owns `rx`: dropping it closes the channel. Racing the generation against
            // that means a client that leaves cancels the local generation here and releases
            // `_slot` now, rather than leaving the local future to run to completion; the provider
            // stops when it sees the connection reset, and no cost event is recorded for the
            // abandoned call.
            tokio::select! {
                r = engine.ask_prepared(prepared, &mut on_delta) => r,
                _ = tx.closed() => {
                    tracing::debug!("ask stream: client disconnected; generation cancelled");
                    return;
                }
            }
        };
        let tail = streamed.finish();
        if !tail.is_empty()
            && let Err(e) = sink.push(&tail)
        {
            tracing::debug!(error = %e, "ask stream: the held tail was not delivered");
        }
        // Whatever was held while the channel was full goes out before `done`, in order: the
        // deltas concatenate to exactly the answer `done` carries.
        if let Err(e) = sink.flush().await {
            tracing::debug!(error = %e, "ask stream: the held deltas were not flushed");
        }
        let frame = match result {
            Ok(resp) => {
                crate::metrics::record_ask_timings(&resp.timings_ms);
                SseEvent::default()
                    .event("done")
                    .data(serde_json::to_string(&resp).unwrap_or_else(|_| "{}".to_string()))
            }
            Err(e) => {
                // the same message policy as the JSON error body: a 500 never leaks internals
                let status =
                    StatusCode::from_u16(e.status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                let message = if status == StatusCode::INTERNAL_SERVER_ERROR {
                    super::error::INTERNAL_MESSAGE.to_string()
                } else {
                    e.to_string()
                };
                SseEvent::default()
                    .event("error")
                    .data(serde_json::json!({ "code": e.code(), "message": message }).to_string())
            }
        };
        if tx.send(Ok(frame)).await.is_err() {
            tracing::debug!("ask stream: client left before the final frame");
        }
    });
    let stream = futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    });
    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// `GET /api/tenant/providers`: the tenant's embed / rerank providers and where each comes from
/// (`tenant` | `default` | `unconfigured`). Never a key: only `has_api_key`.
#[utoipa::path(
    get,
    path = "/api/tenant/providers",
    tag = "providers",
    responses(
        (status = 200, description = "The tenant's embed/rerank providers and where each comes from; never a key", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn get_tenant_providers(
    State(engine): State<AppState>,
    tenant: Tenant,
) -> Result<Json<ProvidersView>> {
    Ok(Json(engine.providers.view(tenant).await?))
}

/// `PUT /api/tenant/providers`: replaces the tenant's provider set (a capability left out or `null`
/// is removed). Validated against the deployment policy and, when new or changed, probed live; 422
/// with a specific code otherwise. Answers the stored view.
#[utoipa::path(
    put,
    path = "/api/tenant/providers",
    tag = "providers",
    request_body(content = serde_json::Value, content_type = "application/json", description = "PutProviders: per capability the registration to use; a capability left out or null is removed."),
    responses(
        (status = 200, description = "The stored provider view; never a key", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 409, description = "a provider conflict such as embed_model_mismatch", body = super::openapi::ApiError),
        (status = 413, description = "request body exceeds 16 MiB", body = super::openapi::ApiError),
        (status = 422, description = "the provider was rejected by the deployment policy or a live probe", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 502, description = "an upstream provider is unavailable; retry", body = super::openapi::ApiError),
        (status = 503, description = "licence auth or the provider key store is unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn put_tenant_providers(
    State(engine): State<AppState>,
    tenant: Tenant,
    body: std::result::Result<Json<PutProviders>, JsonRejection>,
) -> Result<Json<ProvidersView>> {
    let body = json_body(body)?;
    Ok(Json(engine.providers.replace(tenant, body).await?))
}

/// `POST /api/tenant/providers/test`: tries one provider without saving it (06 §3 A3): the PUT's
/// validation, SSRF guard and live probe; nothing stored, cached or metered. 200 `{ok, ...}` for
/// any provider answer (a failing provider is `ok: false`); 422 for an invalid body, a refused
/// host, or `secret_required_for_new_host` (no `api_key`, and `base_url` differs from the stored
/// registration's).
#[utoipa::path(
    post,
    path = "/api/tenant/providers/test",
    tag = "providers",
    request_body(content = serde_json::Value, content_type = "application/json", description = "TestProvider: the registration to try; nothing is stored, cached or metered."),
    responses(
        (status = 200, description = "The provider's answer; `ok: false` is still 200", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 413, description = "request body exceeds 16 MiB", body = super::openapi::ApiError),
        (status = 422, description = "invalid body, refused host, or secret_required_for_new_host", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 502, description = "the probed provider is unavailable; retry", body = super::openapi::ApiError),
        (status = 503, description = "licence auth or the provider key store is unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn test_tenant_provider(
    State(engine): State<AppState>,
    tenant: Tenant,
    body: std::result::Result<Json<TestProvider>, JsonRejection>,
) -> Result<Json<ProviderTestResult>> {
    let body = json_body(body)?;
    Ok(Json(engine.providers.test(tenant, body).await?))
}

/// `GET /api/stores/{id}/providers`: per capability a store can bind (embed, rerank), which
/// registration a request on this store uses (`store` | `ancestor` + `from_store` | `tenant` |
/// `default` | `unconfigured`) and its settings, plus the store's `embed_model`. Never a key.
#[utoipa::path(
    get,
    path = "/api/stores/{id}/providers",
    tag = "providers",
    params(("id" = Uuid, Path, description = "store id")),
    responses(
        (status = 200, description = "The providers a request on this store uses, per capability; never a key", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "store not found", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 422, description = "invalid store id in path", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn get_store_providers(
    State(engine): State<AppState>,
    tenant: Tenant,
    id: std::result::Result<Path<Uuid>, PathRejection>,
) -> Result<Json<StoreProvidersView>> {
    Ok(Json(engine.store_providers(tenant, path_id(id)?).await?))
}

/// `PUT /api/stores/{id}/providers`: replaces the store's own registrations (left out or `null`
/// = removed, inherited again). Same body and validation as `PUT /api/tenant/providers` (minus
/// `chat`, tenant-wide), with every registration probed live, changed or not; an embed model other
/// than the store's `embed_model` is 409 `embed_model_mismatch` unless the store is empty (it is
/// then re-tagged).
#[utoipa::path(
    put,
    path = "/api/stores/{id}/providers",
    tag = "providers",
    params(("id" = Uuid, Path, description = "store id")),
    request_body(content = serde_json::Value, content_type = "application/json", description = "PutStoreProviders: the store's own registrations; a capability left out or null is removed."),
    responses(
        (status = 200, description = "The stored store provider view; never a key", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "store not found", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 409, description = "embed_model_mismatch or another provider conflict", body = super::openapi::ApiError),
        (status = 413, description = "request body exceeds 16 MiB", body = super::openapi::ApiError),
        (status = 422, description = "the provider was rejected by policy or a live probe", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 502, description = "an upstream provider is unavailable; retry", body = super::openapi::ApiError),
        (status = 503, description = "licence auth or the provider key store is unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn put_store_providers(
    State(engine): State<AppState>,
    tenant: Tenant,
    id: std::result::Result<Path<Uuid>, PathRejection>,
    body: std::result::Result<Json<PutStoreProviders>, JsonRejection>,
) -> Result<Json<StoreProvidersView>> {
    let id = path_id(id)?;
    let body = json_body(body)?;
    Ok(Json(engine.put_store_providers(tenant, id, body).await?))
}

/// `DELETE /api/stores/{id}/providers`: removes the store's own registrations; answers the view
/// (the store now inherits).
#[utoipa::path(
    delete,
    path = "/api/stores/{id}/providers",
    tag = "providers",
    params(("id" = Uuid, Path, description = "store id")),
    responses(
        (status = 200, description = "The store now inherits its providers", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "store not found", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 422, description = "invalid store id in path", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn delete_store_providers(
    State(engine): State<AppState>,
    tenant: Tenant,
    id: std::result::Result<Path<Uuid>, PathRejection>,
) -> Result<Json<StoreProvidersView>> {
    let id = path_id(id)?;
    Ok(Json(
        engine
            .put_store_providers(tenant, id, PutStoreProviders::default())
            .await?,
    ))
}

#[derive(Debug, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct ReembedCopyBody {
    pub target_store: Uuid,
    /// Copy the source's vectors instead of re-embedding (the target must resolve to the
    /// source's embed model, else 409 `embed_model_mismatch`). Default false.
    #[serde(default)]
    pub copy_vectors: bool,
}

/// `POST /api/stores/{id}/hierarchy`: start a deterministic semantic hierarchy build of the
/// store's tree (or the named leaf subset) in the background — 202 with the job.
#[utoipa::path(
    post,
    path = "/api/stores/{id}/hierarchy",
    tag = "hierarchy",
    params(("id" = Uuid, Path, description = "source root store id")),
    request_body = HierarchyBuildBody,
    responses(
        (status = 202, description = "The hierarchy build job was started", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "source store or a named leaf not found", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 409, description = "a build of this source is already running, a leaf is in another embed model (`embed_model_mismatch`), or the source is a published platform pack (`pack_published`)", body = super::openapi::ApiError),
        (status = 413, description = "request body exceeds 16 MiB", body = super::openapi::ApiError),
        (status = 422, description = "invalid options, non-root source, bad leaf set, no documents, or a document over the leaf budget", body = super::openapi::ApiError),
        (status = 429, description = "the hierarchy build concurrency cap or the tenant job cap is full", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth or a provider is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn start_hierarchy(
    State(engine): State<AppState>,
    tenant: Tenant,
    id: std::result::Result<Path<Uuid>, PathRejection>,
    body: std::result::Result<Json<HierarchyBuildBody>, JsonRejection>,
) -> Result<(StatusCode, Json<HierarchyJob>)> {
    let id = path_id(id)?;
    let b = json_body(body)?;
    let job = engine
        .start_hierarchy(
            tenant,
            id,
            HierarchyBuildRequest {
                leaf_ids: b.leaf_ids,
                leaf_max_tokens: b.leaf_max_tokens,
                leaf_max_chunks: b.leaf_max_chunks,
                router_fanout: b.router_fanout,
                seed: b.seed,
                delete_source: b.delete_source,
            },
        )
        .await?;
    Ok((StatusCode::ACCEPTED, Json(job)))
}

/// `GET /api/stores/{id}/hierarchy/{job}`: the hierarchy build job for this tenant and source.
#[utoipa::path(
    get,
    path = "/api/stores/{id}/hierarchy/{job}",
    tag = "hierarchy",
    params(
        ("id" = Uuid, Path, description = "source store id"),
        ("job" = Uuid, Path, description = "hierarchy build job id")
    ),
    responses(
        (status = 200, description = "The job: state, phase, progress, target_root?, error?", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "job not found for this tenant and source", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 422, description = "invalid id in path", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn get_hierarchy_job(
    State(engine): State<AppState>,
    tenant: Tenant,
    ids: std::result::Result<Path<(Uuid, Uuid)>, PathRejection>,
) -> Result<Json<HierarchyJob>> {
    let (id, job) = ids
        .map(|Path(p)| p)
        .map_err(|e| StrataError::InvalidInput(format!("invalid id in path: {}", e.body_text())))?;
    Ok(Json(engine.hierarchy_job(tenant, id, job).await?))
}

/// `POST /api/stores/{id}/hierarchy/{job}/resume`: resume a failed hierarchy build from its
/// persisted phase checkpoint — 202 with the running job.
#[utoipa::path(
    post,
    path = "/api/stores/{id}/hierarchy/{job}/resume",
    tag = "hierarchy",
    params(
        ("id" = Uuid, Path, description = "source store id"),
        ("job" = Uuid, Path, description = "hierarchy build job id")
    ),
    responses(
        (status = 202, description = "The hierarchy build job was resumed", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "job not found for this tenant and source", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 409, description = "the job is running or already done", body = super::openapi::ApiError),
        (status = 422, description = "invalid id in path", body = super::openapi::ApiError),
        (status = 429, description = "the hierarchy build concurrency cap or the tenant job cap is full", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth or a provider is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn resume_hierarchy_job(
    State(engine): State<AppState>,
    tenant: Tenant,
    ids: std::result::Result<Path<(Uuid, Uuid)>, PathRejection>,
) -> Result<(StatusCode, Json<HierarchyJob>)> {
    let (id, job) = ids
        .map(|Path(p)| p)
        .map_err(|e| StrataError::InvalidInput(format!("invalid id in path: {}", e.body_text())))?;
    let job = engine.resume_hierarchy_job(tenant, id, job).await?;
    Ok((StatusCode::ACCEPTED, Json(job)))
}

/// `POST /api/stores/{id}/graph`: build the deterministic entity graph for the store's subtree
/// (entities, document links, co-occurrence communities) in the background — 202 with the job.
#[utoipa::path(
    post,
    path = "/api/stores/{id}/graph",
    tag = "graph",
    params(("id" = Uuid, Path, description = "store id (a leaf, or a root for its whole subtree)")),
    responses(
        (status = 202, description = "The graph build job was started", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "store not found", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 409, description = "a graph build of this store is already running", body = super::openapi::ApiError),
        (status = 422, description = "invalid id in path", body = super::openapi::ApiError),
        (status = 429, description = "the tenant job cap is full", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn start_graph(
    State(engine): State<AppState>,
    tenant: Tenant,
    id: std::result::Result<Path<Uuid>, PathRejection>,
) -> Result<(StatusCode, Json<crate::graph::GraphJob>)> {
    let id = path_id(id)?;
    Ok((
        StatusCode::ACCEPTED,
        Json(engine.start_graph(tenant, id).await?),
    ))
}

/// `GET /api/stores/{id}/graph/{job}`: a graph build job for this tenant and store.
#[utoipa::path(
    get,
    path = "/api/stores/{id}/graph/{job}",
    tag = "graph",
    params(
        ("id" = Uuid, Path, description = "store id"),
        ("job" = Uuid, Path, description = "graph build job id")
    ),
    responses(
        (status = 200, description = "The job: state, phase, progress, error?", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "job not found for this tenant and store", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 422, description = "invalid id in path", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn get_graph_job(
    State(engine): State<AppState>,
    tenant: Tenant,
    ids: std::result::Result<Path<(Uuid, Uuid)>, PathRejection>,
) -> Result<Json<crate::graph::GraphJob>> {
    let (id, job) = ids
        .map(|Path(p)| p)
        .map_err(|e| StrataError::InvalidInput(format!("invalid id in path: {}", e.body_text())))?;
    Ok(Json(engine.graph_job(tenant, id, job).await?))
}

/// `POST /api/stores/{id}/graph/{job}/resume`: resume a failed or interrupted graph build from its
/// persisted document checkpoint.
#[utoipa::path(
    post,
    path = "/api/stores/{id}/graph/{job}/resume",
    tag = "graph",
    params(
        ("id" = Uuid, Path, description = "store id"),
        ("job" = Uuid, Path, description = "graph build job id")
    ),
    responses(
        (status = 202, description = "The graph build job was resumed", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "job not found for this tenant and store", body = super::openapi::ApiError),
        (status = 409, description = "the job is running or already done", body = super::openapi::ApiError),
        (status = 422, description = "invalid id in path", body = super::openapi::ApiError),
        (status = 429, description = "the tenant job cap is full", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn resume_graph_job(
    State(engine): State<AppState>,
    tenant: Tenant,
    ids: std::result::Result<Path<(Uuid, Uuid)>, PathRejection>,
) -> Result<(StatusCode, Json<crate::graph::GraphJob>)> {
    let (id, job) = ids
        .map(|Path(p)| p)
        .map_err(|e| StrataError::InvalidInput(format!("invalid id in path: {}", e.body_text())))?;
    Ok((
        StatusCode::ACCEPTED,
        Json(engine.resume_graph_job(tenant, id, job).await?),
    ))
}

/// `POST /api/stores/{id}/reembed-copy {target_store, copy_vectors?}` → 202 with the `running`
/// job: re-embeds every document of `id`'s subtree into the empty `target_store` with the
/// target's providers (or, with `copy_vectors`, copies the source's vectors).
#[utoipa::path(
    post,
    path = "/api/stores/{id}/reembed-copy",
    tag = "reembed",
    params(("id" = Uuid, Path, description = "source store id")),
    request_body = ReembedCopyBody,
    responses(
        (status = 202, description = "The copy job was started", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "source or target store not found", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 409, description = "the target is not empty, every copy slot / this store's re-embed is busy, or the target is inside a published platform pack (`pack_published`)", body = super::openapi::ApiError),
        (status = 413, description = "request body exceeds 16 MiB", body = super::openapi::ApiError),
        (status = 422, description = "invalid body", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth or a provider is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn start_reembed_copy(
    State(engine): State<AppState>,
    tenant: Tenant,
    id: std::result::Result<Path<Uuid>, PathRejection>,
    body: std::result::Result<Json<ReembedCopyBody>, JsonRejection>,
) -> Result<(StatusCode, Json<ReembedCopyJob>)> {
    let id = path_id(id)?;
    let body = json_body(body)?;
    let job = engine
        .start_reembed_copy(tenant, id, body.target_store, body.copy_vectors)
        .await?;
    Ok((StatusCode::ACCEPTED, Json(job)))
}

/// `GET /api/stores/{id}/reembed-copy/{job}`: `{state, chunks_done, chunks_total, error?, ...}`.
#[utoipa::path(
    get,
    path = "/api/stores/{id}/reembed-copy/{job}",
    tag = "reembed",
    params(
        ("id" = Uuid, Path, description = "source store id"),
        ("job" = Uuid, Path, description = "copy job id")
    ),
    responses(
        (status = 200, description = "The job: state, chunks_done, chunks_total, error?", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "job not found for this tenant and store", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 422, description = "invalid id in path", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn get_reembed_copy(
    State(engine): State<AppState>,
    tenant: Tenant,
    ids: std::result::Result<Path<(Uuid, Uuid)>, PathRejection>,
) -> Result<Json<ReembedCopyJob>> {
    let (id, job) = ids
        .map(|Path(p)| p)
        .map_err(|e| StrataError::InvalidInput(format!("invalid id in path: {}", e.body_text())))?;
    Ok(Json(engine.reembed_copy_job(tenant, id, job).await?))
}

/// `POST /api/stores/{id}/reembed`: re-embed the store's whole tree with the tenant's **current**
/// embed provider, in the background — 202 with the job. `{id}` must be a root. Nothing changes
/// until the run's single transaction, so queries keep answering in the old model until then.
/// 409 while a re-embed of this store (not retryable) or every re-embed slot (retryable) is busy.
#[utoipa::path(
    post,
    path = "/api/stores/{id}/reembed",
    tag = "reembed",
    params(
        ("id" = Uuid, Path, description = "root store id"),
        ("fresh" = Option<bool>, Query, description = "embed everything again, also what an unfinished re-embed with the same provider left (default false)")
    ),
    responses(
        (status = 202, description = "The re-embed job was started", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "store not found, or not a root", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 409, description = "this store's re-embed or every re-embed slot is busy", body = super::openapi::ApiError),
        (status = 422, description = "invalid store id in path or query parameter", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth or a provider is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn start_reembed(
    State(engine): State<AppState>,
    tenant: Tenant,
    id: std::result::Result<Path<Uuid>, PathRejection>,
    params: std::result::Result<Query<ReembedParams>, QueryRejection>,
) -> Result<(StatusCode, Json<crate::ingest_jobs::IngestJob>)> {
    let store_id = path_id(id)?;
    let fresh = query_params(params)?.fresh;
    Ok((
        StatusCode::ACCEPTED,
        Json(engine.start_reembed(tenant, store_id, fresh).await?),
    ))
}

/// `GET /api/stores/{id}/reembed/{job}`: the re-embed job, tenant- and store-scoped; `done`
/// carries `{stores, chunks, embed_model}` in `detail`.
#[utoipa::path(
    get,
    path = "/api/stores/{id}/reembed/{job}",
    tag = "reembed",
    params(
        ("id" = Uuid, Path, description = "store id"),
        ("job" = Uuid, Path, description = "re-embed job id")
    ),
    responses(
        (status = 200, description = "The job; a done re-embed carries {stores, chunks, embed_model} in detail", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "job not found for this tenant and store", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 422, description = "invalid id in path", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn get_reembed(
    State(engine): State<AppState>,
    tenant: Tenant,
    ids: std::result::Result<Path<(Uuid, Uuid)>, PathRejection>,
) -> Result<Json<crate::ingest_jobs::IngestJob>> {
    let (store, job) = ids
        .map(|Path(p)| p)
        .map_err(|e| StrataError::InvalidInput(format!("invalid id in path: {}", e.body_text())))?;
    Ok(Json(engine.reembed_job(tenant, store, job).await?))
}

/// Query for `GET /health`.
#[derive(Debug, Default, Deserialize)]
pub struct HealthParams {
    /// `true`: run a fresh probe when the cache TTL is due (real dependency reporting on demand).
    #[serde(default)]
    pub probe: bool,
}

/// Always 200; each component reports ok / down / unconfigured.
///
/// Without `probe=true` this answers from the cached report and starts no provider probe (the
/// very first call on a fresh process runs one initial probe): a health poll from a kubelet or
/// another service must not become recurring embed/rerank traffic, which would keep an idle
/// provider runtime from parking. `probe=true` calls [`Engine::health`], which probes when
/// `STRATA_HEALTH_CACHE_S` has elapsed.
#[utoipa::path(
    get,
    path = "/health",
    tag = "meta",
    params(("probe" = Option<bool>, Query, description = "true: run a fresh probe when the cache TTL is due; absent: answer from the cached report and start no probe")),
    responses((status = 200, description = "The listener and component report; each component says ok, down or unconfigured", body = serde_json::Value))
)]
pub async fn health(
    State(engine): State<AppState>,
    params: std::result::Result<Query<HealthParams>, QueryRejection>,
) -> Result<Json<HealthReport>> {
    let params = query_params(params)?;
    let report = if params.probe {
        engine.health().await
    } else {
        engine.health_cached().await
    };
    Ok(Json(report))
}

/// `GET /live` body: always `{"live":true}`.
#[derive(Debug, serde::Serialize, utoipa::ToSchema)]
pub struct LiveReport {
    pub live: bool,
}

/// `GET /live`: the liveness and startup probe. Always 200 `{"live":true}`: no database query and
/// no provider probe, so a kubelet probe can never become recurring embed/rerank traffic (which
/// would keep an idle provider runtime, e.g. the MLX text host on mini2, from parking). The
/// listener binds only after the engine has connected and migrated the database, so a 200 here
/// also means startup finished. `/health` stays the on-demand component report and `/ready` the
/// database readiness check.
#[utoipa::path(
    get,
    path = "/live",
    tag = "meta",
    responses((status = 200, description = "live=true; the listener is up (no dependency probe)", body = LiveReport))
)]
pub async fn live() -> Json<LiveReport> {
    Json(LiveReport { live: true })
}

/// How long `/ready` waits for its bare `SELECT 1` before calling the database down. A pod that
/// cannot answer this is not serving, and the probe's own `timeoutSeconds` is the outer bound.
const READY_DB_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);

/// `GET /ready` body. `db` is "ok" or "down"; `ready` mirrors it.
#[derive(Debug, serde::Serialize, utoipa::ToSchema)]
pub struct ReadyReport {
    pub ready: bool,
    /// `ok` or `down`.
    #[schema(value_type = String)]
    pub db: &'static str,
}

/// `GET /ready`: the readiness probe. 200 when the database answers a bare `SELECT 1` within
/// [`READY_DB_TIMEOUT`], 503 otherwise.
///
/// Deliberately **not** `Engine::health`: that probes the providers with real embed/rerank calls
/// when a probe is due, and a probe firing every 10 s must not become recurring provider traffic
/// (and a cold cache would also make the probe slow). `/health` stays the component report; this
/// answers only "can this pod reach its database right now".
#[utoipa::path(
    get,
    path = "/ready",
    tag = "meta",
    responses(
        (status = 200, description = "ready=true, db=ok", body = ReadyReport),
        (status = 503, description = "ready=false, db=down", body = ReadyReport)
    )
)]
pub async fn ready(State(engine): State<AppState>) -> Response {
    let db = match tokio::time::timeout(
        READY_DB_TIMEOUT,
        sqlx::query("SELECT 1").execute(&engine.pool),
    )
    .await
    {
        Ok(Ok(_)) => "ok",
        _ => "down",
    };
    let ready = db == "ok";
    let status = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (status, Json(ReadyReport { ready, db })).into_response()
}

#[derive(Debug, Deserialize, utoipa::ToSchema)]
pub struct PurgeTenant {
    pub confirm: String,
}

/// `DELETE /api/tenant` `{"confirm":"<your tenant uuid>"}`: erases everything the caller's tenant
/// owns — stores (and with them documents, chunks and store providers), tenant providers, eval
/// questions/runs/results, re-embed copy jobs, platform exclusions and the generation row. **Metering
/// rows are billing records and are kept.** Repeated in the body, because the route is irreversible:
/// `confirm` must name the caller's own tenant (422 otherwise).
#[utoipa::path(
    delete,
    path = "/api/tenant",
    tag = "tenant",
    request_body = PurgeTenant,
    responses(
        (status = 200, description = "What was removed; metering (billing) rows are kept", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 413, description = "request body exceeds 16 MiB", body = super::openapi::ApiError),
        (status = 422, description = "confirm must name the calling tenant's id", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn purge_tenant(
    State(engine): State<AppState>,
    tenant: Tenant,
    body: std::result::Result<Json<PurgeTenant>, JsonRejection>,
) -> Result<Json<TenantPurge>> {
    let body = json_body(body)?;
    if body.confirm.trim() != tenant.to_string() {
        return Err(StrataError::InvalidInput(
            "confirm must name the calling tenant's id".to_string(),
        ));
    }
    Ok(Json(engine.purge_tenant(tenant).await?))
}

pub const DOCUMENTS_DEFAULT_LIMIT: i64 = 50;
pub const DOCUMENTS_MAX_LIMIT: i64 = 500;

#[derive(Debug, Default, Deserialize)]
pub struct ListDocumentsParams {
    #[serde(default)]
    pub limit: Option<i64>,
    #[serde(default)]
    pub cursor: Option<String>,
    /// Only this source's documents.
    #[serde(default)]
    pub source_id: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct DocumentPage {
    pub items: Vec<DocumentListItem>,
    /// Opaque cursor for the next page; `null` on the last page.
    pub next: Option<String>,
}

/// `GET /api/stores/{id}/documents?limit=&cursor=&source_id=`: the documents in the store and
/// everything below it, newest first, keyset-paged on `(created_at, id)`. With `source_id` it lists
/// what a sync of that source has to compare itself with: that source's documents wherever a
/// delivery to `{id}` finds them, so for a store of a replaced tree those of the new tree, and for
/// a store strata made those below the nearest store a caller made. Without it the list never leaves
/// `{id}`, so an archived tree can still be read. Unknown store → 404. `limit` defaults to 50; above
/// 500 it is capped at 500.
#[utoipa::path(
    get,
    path = "/api/stores/{id}/documents",
    tag = "documents",
    params(
        ("id" = Uuid, Path, description = "store id; a router covers everything below it"),
        ("limit" = Option<i64>, Query, description = "page size, default 50, capped at 500"),
        ("cursor" = Option<String>, Query, description = "opaque next-page cursor"),
        ("source_id" = Option<String>, Query, description = "only this source's documents, wherever a delivery to the store finds them")
    ),
    responses(
        (status = 200, description = "{items, next}; next is null on the last page", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "store not found", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 422, description = "limit below 1, or an invalid cursor", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn list_documents(
    State(engine): State<AppState>,
    tenant: Tenant,
    id: std::result::Result<Path<Uuid>, PathRejection>,
    params: std::result::Result<Query<ListDocumentsParams>, QueryRejection>,
) -> Result<Json<DocumentPage>> {
    let store_id = path_id(id)?;
    let p = query_params(params)?;
    let limit = p.limit.unwrap_or(DOCUMENTS_DEFAULT_LIMIT);
    if limit < 1 {
        return Err(StrataError::InvalidInput(format!(
            "limit must be at least 1, got {limit}"
        )));
    }
    let limit = limit.min(DOCUMENTS_MAX_LIMIT);
    let after = p.cursor.as_deref().map(decode_cursor).transpose()?;
    let source_id = source_field("source_id", p.source_id)?;
    let mut conn = engine.pool.acquire().await?;
    let leaves = if source_id.is_some() {
        let target = stores::delivery_target(&mut conn, tenant, store_id).await?;
        stores::delivery_scope(&mut conn, &target).await?.leaves
    } else {
        let store = stores::get_store(&mut conn, tenant, store_id).await?;
        stores::leaves_below(&mut conn, &store).await?
    };
    let mut items =
        documents::list_documents(&mut conn, &leaves, limit + 1, after, source_id.as_deref())
            .await?;
    let more = items.len() as i64 > limit;
    items.truncate(limit as usize);
    let next = if more {
        items.last().map(|d| encode_cursor((d.created_at_ts, d.id)))
    } else {
        None
    };
    Ok(Json(DocumentPage { items, next }))
}

/// `GET /api/documents/{id}`: the document's provenance and its passages in reading order.
/// Another tenant's document, or a deleted one, is 404 `not_found` (the delete route's semantics).
#[utoipa::path(
    get,
    path = "/api/documents/{id}",
    tag = "documents",
    params(("id" = Uuid, Path, description = "document id")),
    responses(
        (status = 200, description = "The document's provenance and passages in reading order", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "document not found for this tenant", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 422, description = "invalid document id in path", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 503, description = "licence auth is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn get_document(
    State(engine): State<AppState>,
    tenant: Tenant,
    id: std::result::Result<Path<Uuid>, PathRejection>,
) -> Result<Json<documents::DocumentDetail>> {
    let doc_id = path_id(id)?;
    let mut conn = engine.pool.acquire().await?;
    let detail =
        documents::get_document(&mut conn, tenant, doc_id, documents::PASSAGES_MAX).await?;
    Ok(Json(detail))
}

/// `POST /api/eval` body; every field optional.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalBody {
    #[serde(default)]
    pub modes: Option<Vec<EvalMode>>,
    #[serde(default)]
    pub beam: Option<usize>,
    #[serde(default)]
    pub min_score: Option<f32>,
    /// Stores outside the eval tree take beam slots and change routed scores, so by default the
    /// eval refuses (409). `true` reports anyway, marked `contaminated`, with verdict
    /// `CONTAMINATED` (never `PASS`).
    #[serde(default)]
    pub allow_foreign_stores: bool,
    /// `builtin` (the default: the server's question file) | `tenant` (the tenant's stored
    /// questions, see `/api/eval/questions`). `question_ids` or `questions` imply `tenant`.
    #[serde(default)]
    pub source: Option<EvalSource>,
    /// Only these stored questions (in this order), instead of all of them.
    #[serde(default)]
    pub question_ids: Option<Vec<Uuid>>,
    /// Questions sent with the request instead of stored ones (the run is stored, they are not).
    #[serde(default)]
    pub questions: Option<Vec<QuestionInput>>,
    /// Tenant questions only: evaluate within this store's subtree (default: the whole tree).
    #[serde(default, alias = "store_id")]
    pub root_id: Option<Uuid>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EvalSource {
    Builtin,
    Tenant,
}

#[derive(Debug, Serialize)]
pub struct EvalResponse {
    pub reports: Vec<ModeReport>,
    /// `PASS` | `FAIL`, or `CONTAMINATED` when foreign stores were present.
    pub verdict: &'static str,
    pub contaminated: bool,
    /// The stores outside the eval tree (empty on a clean run).
    pub foreign_stores: Vec<ForeignStoreOut>,
}

#[derive(Debug, Serialize)]
pub struct ForeignStoreOut {
    pub path: String,
    pub id: Uuid,
    pub kind: &'static str,
}

/// Reads a server-side eval file. Unreadable → 409 `eval_not_ready` with a generic message; the
/// path and the OS error are logged only (a tenant must not learn the server's filesystem).
async fn read_eval_file(path: &std::path::Path, what: &str) -> Result<String> {
    match tokio::fs::read_to_string(path).await {
        Ok(s) => Ok(s),
        Err(e) => {
            tracing::error!(path = %path.display(), error = %e, "eval {what} file cannot be read");
            Err(eval_unconfigured(what))
        }
    }
}

/// Another eval of the tenant is running (the built-in eval's refusal).
fn eval_busy() -> StrataError {
    StrataError::Conflict {
        message: "an eval is already running; retry when it finishes".into(),
        retryable: true,
    }
}

/// The server's eval `what` (questions / tree) is unusable; details are in the log only.
fn eval_unconfigured(what: &str) -> StrataError {
    StrataError::EvalNotReady(format!(
        "the server's eval {what} file is missing or invalid (see the server log)"
    ))
}

/// `POST /api/eval`: the HTTP twin of `strata eval --json` over the server's configured questions
/// (`STRATA_EVAL_QUESTIONS`) and tree (`STRATA_EVAL_TREE`, default `tree.json` next to them).
/// Never loads or ingests the tree: when the stores or documents it names are missing it answers
/// 409 `eval_not_ready` listing them; server paths and OS errors are never in a response. Slow
/// (one query per question per mode); it holds no transaction, so ingest and queries proceed while
/// it runs. One at a time per tenant: a second concurrent request of the same tenant gets 409.
/// Scores the caller's tenant's stores only.
///
/// With `source: "tenant"` (or `question_ids` / `questions`) it scores the tenant's own questions
/// instead (`crate::tenant_eval`), asynchronously: 202 with the `running` run and `Location:
/// /api/eval/runs/{id}`, which the client polls until it is `completed` or `failed`; a second
/// tenant run meanwhile is 409 `eval_running`. See `super::eval_api::start_tenant_eval`.
#[utoipa::path(
    post,
    path = "/api/eval",
    tag = "eval",
    request_body(content = serde_json::Value, content_type = "application/json", description = "EvalBody (all fields optional): modes, beam, min_score, allow_foreign_stores, source (`builtin` | `tenant`), question_ids, questions, root_id. An empty body means all defaults."),
    responses(
        (status = 200, description = "The built-in eval: EvalResponse {reports, verdict, contaminated, foreign_stores}", body = serde_json::Value),
        (status = 202, description = "A tenant eval was started; Location names /api/eval/runs/{id}", body = serde_json::Value),
        (status = 400, description = "tenant header missing or invalid", body = super::openapi::ApiError),
        (status = 401, description = "missing or invalid bearer token", body = super::openapi::ApiError),
        (status = 403, description = "forbidden (tenant mismatch, or licence app not allowed)", body = super::openapi::ApiError),
        (status = 404, description = "a question id or root_id is not the caller's", body = super::openapi::ApiError),
        (status = 408, description = "request exceeded the server's time budget", body = super::openapi::ApiError),
        (status = 409, description = "an eval is already running, eval_not_ready, or foreign stores would contaminate the score", body = super::openapi::ApiError),
        (status = 413, description = "request body exceeds 16 MiB", body = super::openapi::ApiError),
        (status = 415, description = "a non-empty body without Content-Type: application/json", body = super::openapi::ApiError),
        (status = 422, description = "invalid eval options or tenant questions", body = super::openapi::ApiError),
        (status = 500, description = "internal error", body = super::openapi::ApiError),
        (status = 502, description = "an upstream provider is unavailable; retry", body = super::openapi::ApiError),
        (status = 503, description = "licence auth, generation or a provider is temporarily unavailable", body = super::openapi::ApiError)
    ),
    security(("bearer_auth" = []))
)]
pub async fn eval(
    State(engine): State<AppState>,
    tenant: Tenant,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response> {
    // An empty body means all defaults. A non-empty body must be JSON: the old extractor treated
    // *any* body without that content type as "no body", so a caller's modes/questions/root_id
    // were silently dropped and a costly built-in eval ran instead.
    let b: EvalBody = if body.is_empty() {
        EvalBody::default()
    } else {
        if media_type(&headers) != "application/json" {
            return Err(StrataError::UnsupportedMediaType(
                "POST /api/eval with a body needs Content-Type: application/json".to_string(),
            ));
        }
        serde_json::from_slice(&body)
            .map_err(|e| StrataError::InvalidInput(format!("invalid JSON body: {e}")))?
    };
    let defaults = EvalOptions::default();
    let opts = EvalOptions {
        modes: b.modes.unwrap_or(defaults.modes),
        beam: b.beam.unwrap_or(defaults.beam),
        min_score: b.min_score.unwrap_or(defaults.min_score),
    };
    if opts.modes.is_empty() {
        return Err(StrataError::InvalidInput(
            "modes must name at least one of embed, laya, hybrid, flat".into(),
        ));
    }
    if opts.beam == 0 {
        return Err(StrataError::InvalidInput("beam must be at least 1".into()));
    }
    if !opts.min_score.is_finite() {
        return Err(StrataError::InvalidInput(
            "min_score must be a finite number".into(),
        ));
    }
    let custom =
        b.source == Some(EvalSource::Tenant) || b.question_ids.is_some() || b.questions.is_some();
    if custom {
        if b.source == Some(EvalSource::Builtin) {
            return Err(StrataError::InvalidInput(
                "question_ids / questions need source \"tenant\" (or no source)".into(),
            ));
        }
        if b.allow_foreign_stores {
            return Err(StrataError::InvalidInput(
                "allow_foreign_stores applies to the built-in eval only".into(),
            ));
        }
    } else if b.root_id.is_some() {
        return Err(StrataError::InvalidInput(
            "root_id applies to tenant questions (source \"tenant\") only".into(),
        ));
    }
    // One eval at a time, refused rather than queued: each runs a query per question per mode
    // (paid laya calls in laya / hybrid), so N parallel requests would cost N times that.
    let Some(_slot) = engine.eval_slots.try_acquire(tenant) else {
        if custom {
            return Err(crate::db::eval::already_running());
        }
        return Err(eval_busy());
    };
    if custom {
        let actor = crate::metering::Caller::from_headers(&headers).actor_id;
        let run = super::eval_api::start_tenant_eval(
            &engine,
            tenant,
            actor,
            super::eval_api::TenantEvalRequest {
                question_ids: b.question_ids,
                questions: b.questions,
                root_id: b.root_id,
                opts,
            },
        )
        .await?;
        let location = format!("/api/eval/runs/{}", run.id);
        return Ok((
            StatusCode::ACCEPTED,
            [(axum::http::header::LOCATION, location)],
            Json(run),
        )
            .into_response());
    }
    // a tenant eval running in the background holds no slot; its stored row says it runs
    if crate::db::eval::has_running(&engine.pool, tenant).await? {
        return Err(eval_busy());
    }
    let questions_path = engine.cfg.eval_questions.clone();
    let tree_path = resolve_tree_path(&questions_path, engine.cfg.eval_tree.as_deref(), None);
    let questions =
        parse_questions(&read_eval_file(&questions_path, "questions").await?).map_err(|e| {
            tracing::error!(path = %questions_path.display(), error = %e, "eval questions invalid");
            eval_unconfigured("questions")
        })?;
    let spec: TreeSpec =
        serde_json::from_str(&read_eval_file(&tree_path, "tree").await?).map_err(|e| {
            tracing::error!(path = %tree_path.display(), error = %e, "eval tree invalid");
            eval_unconfigured("tree")
        })?;
    // Same guard as `strata eval`: a store outside the tree competes for beam slots, so routed
    // scores would not be the tree's.
    let foreign: Vec<ForeignStoreOut> = foreign_stores(&spec, &engine.store_tree(tenant).await?)
        .into_iter()
        .map(|f| ForeignStoreOut {
            path: f.path.join("/"),
            id: f.id,
            kind: f.kind.as_str(),
        })
        .collect();
    if !foreign.is_empty() && !b.allow_foreign_stores {
        let listing: Vec<String> = foreign
            .iter()
            .map(|f| format!("{} id={} kind={}", f.path, f.id, f.kind))
            .collect();
        return Err(StrataError::Conflict {
            message: format!(
                "refusing to evaluate: {} store(s) outside the eval tree would change routed \
                 scores (remove them, or send allow_foreign_stores=true for a CONTAMINATED report): {}",
                foreign.len(),
                listing.join("; ")
            ),
            retryable: false,
        });
    }
    // The built-in run stores no `eval_runs` row, so the row check above cannot see one — and
    // `eval_slots` is per process. Both kinds of eval take `eval_locks` for the run, so the lock is
    // what makes one-at-a-time hold across replicas and across the two kinds. Taken here, after the
    // questions and tree have been read and parsed and the foreign-store check has passed, so a
    // request refused by any of those never leaves a row that answers `eval_busy` to the caller's
    // next request.
    let Some(eval_lock) = crate::db::eval::EvalLock::try_acquire(&engine.pool, tenant).await?
    else {
        return Err(eval_busy());
    };
    // Options were validated above, so an InvalidInput here is evaluate's precondition list: tree
    // stores missing, files not ingested, or questions naming leaves the tree lacks. Those are
    // reported after the lock, which is released synchronously before the response is built, so
    // they leave no row behind either; the guard's Drop remains the panic/cancel fallback.
    let outcome = evaluate_with(&engine, tenant, &spec, &questions, &opts).await;
    eval_lock.release().await;
    let reports = outcome.map_err(|e| match e {
        // `problems` names the tree's stores and files (as in tree.json), never a path
        StrataError::InvalidInput(problems) => StrataError::EvalNotReady(format!(
            "the eval tree is not loaded for this tenant (run `strata eval --tenant <uuid> \
             --load <tree.json>`):\n{problems}"
        )),
        other => other,
    })?;
    let contaminated = !foreign.is_empty();
    let verdict = if contaminated {
        "CONTAMINATED"
    } else if verdict_passes(&reports) {
        "PASS"
    } else {
        "FAIL"
    };
    Ok(Json(EvalResponse {
        reports,
        verdict,
        contaminated,
        foreign_stores: foreign,
    })
    .into_response())
}

#[cfg(test)]
mod tests {
    use super::DeltaSink;

    /// The queue holds two; text past it is held, not dropped, and `flush` sends it once the
    /// consumer has made room — as the HTTP body does, concurrently, in the route.
    #[tokio::test]
    async fn held_text_is_coalesced_and_never_dropped() {
        let (tx, mut rx) = tokio::sync::mpsc::channel(2);
        let mut sink = DeltaSink {
            tx: &tx,
            pending: String::new(),
        };
        sink.push("a").unwrap();
        sink.push("b").unwrap();
        assert!(sink.pending.is_empty(), "both fit");
        sink.push("c").unwrap();
        sink.push("d").unwrap();
        assert_eq!(
            sink.pending, "cd",
            "text that does not fit is held, not dropped"
        );
        // Drain the two queued frames: `flush` waits for room, and a stalled consumer is the
        // one case where it does not get any.
        assert!(rx.recv().await.is_some());
        assert!(rx.recv().await.is_some());
        sink.flush().await.unwrap();
        assert!(sink.pending.is_empty());
        drop(tx);
        let mut frames = 0;
        while rx.recv().await.is_some() {
            frames += 1;
        }
        assert_eq!(frames, 1, "the held cd, sent as one coalesced frame");
    }

    /// A client that disconnected is an error, not a silent no-op.
    #[tokio::test]
    async fn a_disconnected_client_is_an_error() {
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        drop(rx);
        let mut sink = DeltaSink {
            tx: &tx,
            pending: String::new(),
        };
        assert!(sink.push("a").is_err());
    }
}
