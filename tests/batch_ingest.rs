//! Batch document ingest (`Engine::ingest_batch`, `POST /api/stores/{id}/documents/batch`):
//! batched embed + one transaction + one roll-up, per-document outcomes, duplicate handling,
//! validation, isolation and concurrent batches under one root.

mod common;

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::ingest::{
    BatchDocument, IngestOutcome, KnowledgeTag, MAX_BATCH_DOCUMENTS, SourceTag,
};
use tower::ServiceExt;
use uuid::Uuid;

use common::{other, test_engine, tn};

fn doc(source: &str, text: &str) -> BatchDocument {
    BatchDocument {
        source: source.to_string(),
        title: Some(source.to_string()),
        text: text.to_string(),
        tag: SourceTag::default(),
        knowledge: KnowledgeTag::default(),
    }
}

async fn tree(engine: &Engine) -> (Uuid, Uuid) {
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
        .unwrap()
        .id;
    let leaf = engine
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
        .unwrap()
        .id;
    (root, leaf)
}

#[tokio::test]
async fn batch_creates_documents_rolls_up_once_and_answers_duplicates() {
    let (engine, _db) = test_engine().await;
    let (root, leaf) = tree(&engine).await;
    // one pre-existing document
    let pre_id = match engine
        .ingest(tn(), leaf, "pre".to_string(), None, "already here")
        .await
        .unwrap()
    {
        IngestOutcome::Created(d) | IngestOutcome::Existing(d) => d.id,
    };
    let out = engine
        .ingest_batch(
            tn(),
            leaf,
            vec![
                doc("a", "first document body"),
                doc("b", "second document body"),
                doc("a-dup", "first document body"),
                doc("pre-again", "already here"),
            ],
        )
        .await
        .unwrap();
    assert_eq!(out.len(), 4);
    let first_id = match &out[0] {
        IngestOutcome::Created(d) => d.id,
        IngestOutcome::Existing(_) => panic!("a must be created"),
    };
    assert!(matches!(&out[1], IngestOutcome::Created(_)));
    match &out[2] {
        IngestOutcome::Existing(d) => {
            assert_eq!(d.id, first_id, "duplicate in batch maps to the first")
        }
        IngestOutcome::Created(_) => panic!("duplicate must be existing"),
    }
    match &out[3] {
        IngestOutcome::Existing(d) => assert_eq!(d.id, pre_id, "pre-existing maps to its id"),
        IngestOutcome::Created(_) => panic!("pre-existing must be existing"),
    }
    let leaf_view = engine.get_store(tn(), leaf).await.unwrap();
    assert_eq!(leaf_view.token_count, 2 + 3 + 3, "three unique documents");
    assert!(leaf_view.chunk_count >= 3);
    let root_view = engine.get_store(tn(), root).await.unwrap();
    assert_eq!(root_view.token_count, leaf_view.token_count);
    assert_eq!(root_view.chunk_count, leaf_view.chunk_count);
}

#[tokio::test]
async fn batch_validation_rejects_whole_batch_before_writing() {
    let (engine, _db) = test_engine().await;
    let (_root, leaf) = tree(&engine).await;
    let err = engine.ingest_batch(tn(), leaf, vec![]).await.unwrap_err();
    assert!(
        err.to_string().contains("documents must not be empty"),
        "{err}"
    );
    let too_many: Vec<BatchDocument> = (0..=MAX_BATCH_DOCUMENTS)
        .map(|i| doc(&format!("d{i}"), &format!("text {i}")))
        .collect();
    let err = engine.ingest_batch(tn(), leaf, too_many).await.unwrap_err();
    assert!(err.to_string().contains("at most"), "{err}");
    let err = engine
        .ingest_batch(tn(), leaf, vec![doc("ok", "good text"), doc("bad", "   ")])
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("empty after normalisation"),
        "{err}"
    );
    let leaf_view = engine.get_store(tn(), leaf).await.unwrap();
    assert_eq!(
        leaf_view.token_count, 0,
        "nothing written by a rejected batch"
    );
    assert_eq!(leaf_view.chunk_count, 0);
}

#[tokio::test]
async fn batch_is_tenant_isolated() {
    let (engine, _db) = test_engine().await;
    let (_root, leaf) = tree(&engine).await;
    let err = engine
        .ingest_batch(other(), leaf, vec![doc("x", "secret")])
        .await
        .unwrap_err();
    assert!(
        matches!(err, strata_rag::error::StrataError::NotFound(_)),
        "{err}"
    );
}

#[tokio::test]
async fn batch_api_returns_one_outcome_per_document() {
    let (engine, _db) = test_engine().await;
    let (_root, leaf) = tree(&engine).await;
    let app = strata_rag::api::router(Arc::new(engine)).expect("router");
    let req = Request::builder()
        .method("POST")
        .uri(format!("/api/stores/{leaf}/documents/batch"))
        .header("content-type", "application/json")
        .body(Body::from(
            json!({"documents": [{"text": "api batch one", "source": "s1", "source_id": "d1"},
                                 {"text": "api batch two", "source": "s2", "source_id": "d2"}]})
            .to_string(),
        ))
        .unwrap();
    let resp = app.clone().oneshot(common::with_tenant(req)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    let items = v["documents"].as_array().expect("documents array");
    assert_eq!(items.len(), 2);
    assert_eq!(items[0]["status"], "created");
    assert_eq!(items[0]["source"], "s1");
    assert_eq!(items[1]["status"], "created");

    let bad = Request::builder()
        .method("POST")
        .uri(format!("/api/stores/{leaf}/documents/batch"))
        .header("content-type", "application/json")
        .body(Body::from(json!({"documents": []}).to_string()))
        .unwrap();
    let resp = app.oneshot(common::with_tenant(bad)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn concurrent_batches_under_one_root_do_not_deadlock() {
    let (engine, _db) = test_engine().await;
    let (root, _leaf) = tree(&engine).await;
    let engine = Arc::new(engine);
    let mut leaves = Vec::new();
    for i in 0..4 {
        leaves.push(
            engine
                .create_store(
                    tn(),
                    NewStore {
                        parent_id: Some(root),
                        kind: StoreKind::Leaf,
                        name: format!("leaf-{i}"),
                        description: format!("leaf {i}"),
                    },
                )
                .await
                .unwrap()
                .id,
        );
    }
    let mut tasks = Vec::new();
    for i in 0..12 {
        let e = Arc::clone(&engine);
        let leaf = leaves[i % leaves.len()];
        tasks.push(tokio::spawn(async move {
            e.ingest_batch(
                tn(),
                leaf,
                vec![
                    doc(&format!("a{i}"), &format!("concurrent doc a {i}")),
                    doc(&format!("b{i}"), &format!("concurrent doc b {i}")),
                ],
            )
            .await
            .unwrap()
        }));
    }
    for t in tasks {
        let out = t.await.unwrap();
        assert_eq!(out.len(), 2);
    }
    let root_view = engine.get_store(tn(), root).await.unwrap();
    assert!(root_view.chunk_count >= 24);
}

async fn stored_vectors(
    pool: &sqlx::PgPool,
    store: Uuid,
    source_id: &str,
) -> (Vec<String>, Option<String>) {
    let chunks: Vec<String> = sqlx::query_scalar(
        "SELECT c.embedding::text FROM chunks c JOIN documents d ON d.id = c.document_id \
         WHERE c.store_id = $1 AND d.source_id = $2 ORDER BY c.ord",
    )
    .bind(store)
    .bind(source_id)
    .fetch_all(pool)
    .await
    .unwrap();
    let title: Option<String> = sqlx::query_scalar(
        "SELECT title_embedding::text FROM documents WHERE store_id = $1 AND source_id = $2",
    )
    .bind(store)
    .bind(source_id)
    .fetch_optional(pool)
    .await
    .unwrap()
    .flatten();
    (chunks, title)
}

#[tokio::test]
async fn batch_embeddings_align_with_their_own_documents_across_a_multi_document_batch() {
    let (engine, db) = test_engine().await;
    let (root, single_leaf) = tree(&engine).await;
    let batch_leaf = engine
        .create_store(
            tn(),
            NewStore {
                parent_id: Some(root),
                kind: StoreKind::Leaf,
                name: "batch-leaf".to_string(),
                description: "batch leaf".to_string(),
            },
        )
        .await
        .unwrap()
        .id;
    for (source, title, text) in [
        ("alpha", "alpha title", "alpha body text one"),
        ("beta", "beta title", "beta body text two"),
    ] {
        engine
            .ingest(
                tn(),
                single_leaf,
                source.to_string(),
                Some(title.to_string()),
                text,
            )
            .await
            .unwrap();
    }
    engine
        .ingest_batch(
            tn(),
            batch_leaf,
            vec![
                BatchDocument {
                    source: "alpha".to_string(),
                    title: Some("alpha title".to_string()),
                    text: "alpha body text one".to_string(),
                    tag: SourceTag::default(),
                    knowledge: KnowledgeTag::default(),
                },
                BatchDocument {
                    source: "beta".to_string(),
                    title: Some("beta title".to_string()),
                    text: "beta body text two".to_string(),
                    tag: SourceTag::default(),
                    knowledge: KnowledgeTag::default(),
                },
            ],
        )
        .await
        .unwrap();
    for source in ["alpha", "beta"] {
        let single = stored_vectors(&db.pool, single_leaf, source).await;
        let batched = stored_vectors(&db.pool, batch_leaf, source).await;
        assert_eq!(
            batched, single,
            "batch ingest must store the same chunk/title vectors as one-by-one ingest for {source}"
        );
    }
}
