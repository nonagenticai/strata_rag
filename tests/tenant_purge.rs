//! `DELETE /api/tenant`: erases everything the caller's tenant owns, keeps another tenant's data
//! and the metering/outbox rows (billing records), refuses a wrong confirm and the platform owner.

mod common;

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::tenant::Tenant;
use tower::ServiceExt;
use uuid::Uuid;

use common::{PLATFORM, TENANT, other, platform, tn};

fn app_of(engine: Engine) -> axum::Router {
    strata_rag::api::router(Arc::new(engine)).expect("router")
}

/// One root + leaf + document for `tenant`.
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

/// `DELETE /api/tenant` acting as `caller` (`X-Tenant-Id`), with `confirm` in the body.
fn delete_tenant(caller: &str, confirm: &str) -> Request<Body> {
    Request::builder()
        .method("DELETE")
        .uri("/api/tenant")
        .header("x-tenant-id", caller)
        .header("content-type", "application/json")
        .body(Body::from(json!({"confirm": confirm}).to_string()))
        .expect("request")
}

async fn stores_of(pool: &sqlx::PgPool, tenant: &str) -> i64 {
    sqlx::query_scalar("SELECT count(*) FROM stores WHERE tenant = $1")
        .bind(Uuid::parse_str(tenant).expect("tenant uuid"))
        .fetch_one(pool)
        .await
        .expect("count stores")
}

async fn body_json(resp: axum::response::Response) -> Value {
    let bytes = resp.into_body().collect().await.expect("body").to_bytes();
    serde_json::from_slice(&bytes).unwrap_or(Value::Null)
}

#[tokio::test]
async fn a_purge_erases_the_caller_and_keeps_everyone_else() {
    let (engine, db) = common::test_engine().await;
    one_tree(&engine, tn()).await;
    one_tree(&engine, other()).await;
    // a billing row of the caller's: it must survive the purge
    sqlx::query(
        "INSERT INTO metering_outbox (tenant_id, event_key, payload) \
         VALUES ($1, gen_random_uuid(), '{\"service_key\":\"strata-rag\"}'::jsonb)",
    )
    .bind(Uuid::parse_str(TENANT).unwrap())
    .execute(&db.pool)
    .await
    .unwrap();

    let app = app_of(engine);
    let resp = app
        .clone()
        .oneshot(delete_tenant(TENANT, TENANT))
        .await
        .expect("infallible");
    let status = resp.status();
    let v = body_json(resp).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(v["stores"], 2, "{v}");
    assert_eq!(v["documents"], 1, "{v}");
    assert!(v["chunks"].as_i64().is_some_and(|n| n >= 1), "{v}");

    assert_eq!(
        stores_of(&db.pool, TENANT).await,
        0,
        "the caller's stores are gone"
    );
    assert_eq!(
        stores_of(&db.pool, common::OTHER_TENANT).await,
        2,
        "the other tenant keeps its data"
    );

    let metering: i64 =
        sqlx::query_scalar("SELECT count(*) FROM metering_outbox WHERE tenant_id = $1")
            .bind(Uuid::parse_str(TENANT).unwrap())
            .fetch_one(&db.pool)
            .await
            .unwrap();
    assert_eq!(metering, 1, "metering rows are billing records: kept");
}

#[tokio::test]
async fn a_wrong_confirm_is_refused_and_deletes_nothing() {
    let (engine, db) = common::test_engine().await;
    one_tree(&engine, tn()).await;
    let app = app_of(engine);
    let resp = app
        .oneshot(delete_tenant(TENANT, common::OTHER_TENANT))
        .await
        .expect("infallible");
    let status = resp.status();
    let v = body_json(resp).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{v}");
    assert_eq!(v["error"]["code"], "invalid_input", "{v}");
    let n: i64 = sqlx::query_scalar("SELECT count(*) FROM stores WHERE tenant = $1")
        .bind(Uuid::parse_str(TENANT).unwrap())
        .fetch_one(&db.pool)
        .await
        .unwrap();
    assert_eq!(n, 2, "nothing was deleted");
}

#[tokio::test]
async fn the_platform_owner_is_refused() {
    let (mut engine, _db) = common::test_engine().await;
    engine.cfg.platform_owner = Some(platform());
    let app = app_of(engine);
    let resp = app
        .oneshot(delete_tenant(PLATFORM, PLATFORM))
        .await
        .expect("infallible");
    let status = resp.status();
    let v = body_json(resp).await;
    assert_eq!(status, StatusCode::CONFLICT, "{v}");
    assert_eq!(v["error"]["code"], "conflict", "{v}");
}
