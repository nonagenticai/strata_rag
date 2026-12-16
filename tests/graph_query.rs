//! Query-time graph augmentation (`QueryRequest::graph`): an entity linked to a retrieved seed
//! document brings a bridge document from the searched leaves into the results; tenant scoping
//! and the opt-in default are preserved.

mod common;

use std::collections::HashMap;
use std::sync::Arc;

use sqlx::PgPool;
use strata_rag::config::Config;
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::inference::{FakeEmbedder, InferenceHandle, Reranker};
use strata_rag::ingest::{IngestOutcome, IngestRequest, SourceTag};
use strata_rag::precedence::Layer;
use strata_rag::query::QueryRequest;
use strata_rag::text::WhitespaceCounter;
use uuid::Uuid;

use common::{TestDb, other, test_config, test_engine, tn};

const SEED_TEXT: &str = "quantum entanglement photon lattice coherence";
const BRIDGE_TEXT: &str = "whale anatomy migration routes";

async fn leaf_store(engine: &Engine) -> Uuid {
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
        .expect("root store")
        .id;
    engine
        .create_store(
            tn(),
            NewStore {
                parent_id: Some(root),
                kind: StoreKind::Leaf,
                name: "leaf".to_string(),
                description: "leaf documents".to_string(),
            },
        )
        .await
        .expect("leaf store")
        .id
}

async fn ingest_with_source_id(
    engine: &Engine,
    leaf: Uuid,
    source: &str,
    source_id: &str,
    title: &str,
    text: &str,
) -> Uuid {
    let outcome = engine
        .ingest_document(
            tn(),
            IngestRequest {
                store_id: leaf,
                source: source.to_string(),
                title: Some(title.to_string()),
                text,
                tag: SourceTag {
                    source_id: Some(source_id.to_string()),
                    source_run: None,
                    metadata: None,
                },
            },
        )
        .await
        .expect("ingest");
    match outcome {
        IngestOutcome::Created(doc) | IngestOutcome::Existing(doc) => doc.id,
    }
}

async fn link_entity(pool: &PgPool, entity_tenant: Uuid, entity: Uuid, docs: &[Uuid]) {
    sqlx::query(
        "INSERT INTO entities \
         (id, tenant, norm, name, kind, doc_freq, idf, community_id, degree, pagerank) \
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)",
    )
    .bind(entity)
    .bind(entity_tenant)
    .bind("shared_entity")
    .bind("Shared Entity")
    .bind("concept")
    .bind(docs.len() as i64)
    .bind(5.0f32)
    .bind(1i64)
    .bind(2i32)
    .bind(0.5f32)
    .execute(pool)
    .await
    .expect("insert entity");
    for doc in docs {
        sqlx::query(
            "INSERT INTO document_entities (document_id, entity_id, weight) VALUES ($1, $2, $3)",
        )
        .bind(doc)
        .bind(entity)
        .bind(1.0f32)
        .execute(pool)
        .await
        .expect("insert document_entities");
    }
}

async fn two_docs(engine: &Engine) -> (Uuid, Uuid, Uuid) {
    let leaf = leaf_store(engine).await;
    let seed = ingest_with_source_id(
        engine,
        leaf,
        "seed.txt",
        "seed-doc",
        "Quantum Seed",
        SEED_TEXT,
    )
    .await;
    let bridge = ingest_with_source_id(
        engine,
        leaf,
        "bridge.txt",
        "bridge-doc",
        "Bridge Document",
        BRIDGE_TEXT,
    )
    .await;
    (leaf, seed, bridge)
}

/// Prefers the unrelated bridge passage whenever it is scored, so the bridge only wins if graph
/// augmentation reaches it (the base candidate pool is filled by keyword-matching distractors).
struct BridgeFirstReranker;

impl Reranker for BridgeFirstReranker {
    fn score(&mut self, _query: &str, passages: &[String]) -> strata_rag::Result<Vec<f32>> {
        Ok(passages
            .iter()
            .map(|p| if p.contains(BRIDGE_TEXT) { 1.0 } else { 0.1 })
            .collect())
    }
}

#[tokio::test]
async fn graph_augmentation_adds_entity_linked_bridge_document() {
    let db = TestDb::start().await;
    let engine = Engine::new(
        db.pool.clone(),
        InferenceHandle::in_process(Box::new(FakeEmbedder), Box::new(BridgeFirstReranker)),
        Arc::new(WhitespaceCounter),
        test_config(),
    );
    let (leaf, seed, bridge) = two_docs(&engine).await;
    let entity = Uuid::new_v4();
    link_entity(&engine.pool, tn().id(), entity, &[seed, bridge]).await;
    // Sixty keyword-matching distractors fill the 50-row candidate pool, so the unrelated bridge
    // document is not retrieved by the base search; only graph augmentation can reach it.
    for i in 0..60u32 {
        ingest_with_source_id(
            &engine,
            leaf,
            &format!("distractor-{i}.txt"),
            &format!("distractor-{i}"),
            &format!("Distractor {i}"),
            &format!("quantum entanglement photon lattice coherence note {i}"),
        )
        .await;
    }
    let base = QueryRequest {
        leaf_ids: Some(vec![leaf]),
        top_k: 10,
        ..QueryRequest::new(SEED_TEXT)
    };
    let plain = engine.query(tn(), &base).await.expect("base query");
    assert!(
        plain.results.iter().all(|r| r.document_id != bridge),
        "the bridge document is outside the base top_k: {:?}",
        plain.results
    );
    assert!(
        plain.results.iter().any(|r| r.document_id == seed),
        "the seed document is in the base results"
    );

    let req = QueryRequest {
        graph: true,
        ..base
    };
    let resp = engine.query(tn(), &req).await.expect("graph query");
    let bridge_result = resp
        .results
        .iter()
        .find(|r| r.document_id == bridge)
        .unwrap_or_else(|| panic!("bridge document missing from {:?}", resp.results));
    assert_eq!(bridge_result.text, BRIDGE_TEXT);
    assert_eq!(bridge_result.source, "bridge.txt");
    assert_eq!(bridge_result.title.as_deref(), Some("Bridge Document"));
    assert_eq!(bridge_result.layer, Layer::Tenant);
    assert_eq!(
        bridge_result.store_path.last().map(String::as_str),
        Some("leaf")
    );
    assert!(bridge_result.scores.rerank.is_some());
    assert!(bridge_result.scores.dense.is_none());
    assert!(bridge_result.scores.lexical.is_none());
    assert!(resp.results.iter().any(|r| r.document_id == seed));
}

#[tokio::test]
async fn graph_false_leaves_results_unchanged() {
    let (engine, _db) = test_engine().await;
    let (leaf, seed, bridge) = two_docs(&engine).await;
    let entity = Uuid::new_v4();
    link_entity(&engine.pool, tn().id(), entity, &[seed, bridge]).await;

    let req = QueryRequest {
        leaf_ids: Some(vec![leaf]),
        source_ids: Some(vec!["seed-doc".to_string()]),
        top_k: 10,
        graph: false,
        ..QueryRequest::new(SEED_TEXT)
    };
    let resp = engine.query(tn(), &req).await.expect("query");
    assert_eq!(resp.results.len(), 1, "{:?}", resp.results);
    assert_eq!(resp.results[0].document_id, seed);
    assert!(resp.results.iter().all(|r| r.document_id != bridge));
}

#[tokio::test]
async fn cross_tenant_entities_are_not_followed() {
    let (engine, _db) = test_engine().await;
    let (leaf, seed, bridge) = two_docs(&engine).await;
    let entity = Uuid::new_v4();
    link_entity(&engine.pool, other().id(), entity, &[seed, bridge]).await;

    let req = QueryRequest {
        leaf_ids: Some(vec![leaf]),
        source_ids: Some(vec!["seed-doc".to_string()]),
        top_k: 10,
        graph: true,
        ..QueryRequest::new(SEED_TEXT)
    };
    let resp = engine.query(tn(), &req).await.expect("query");
    assert_eq!(resp.results.len(), 1, "{:?}", resp.results);
    assert_eq!(resp.results[0].document_id, seed);
    assert!(resp.results.iter().all(|r| r.document_id != bridge));
}

#[test]
fn graph_request_and_config_defaults() {
    let r: QueryRequest = serde_json::from_str(r#"{"query":"x"}"#).expect("request");
    assert!(!r.graph);
    assert!(!QueryRequest::new("x").graph);
    let r: QueryRequest = serde_json::from_str(r#"{"query":"x","graph":true}"#).expect("request");
    assert!(r.graph);

    let mut env = HashMap::new();
    assert!(!Config::from_map(&env).expect("config").graph_augment);
    env.insert("STRATA_GRAPH_AUGMENT".to_string(), "true".to_string());
    assert!(Config::from_map(&env).expect("config").graph_augment);
}
