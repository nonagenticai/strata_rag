//! Item keys (migration 0039): a source's item is one document whatever its text says, so an
//! origin update replaces it in place and an origin delete removes exactly it.
mod common;

use common::tn;

use strata_rag::db::documents::DocumentRow;
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::ingest::{IngestOutcome, IngestRequest, PruneRequest, SourceTag};
use uuid::Uuid;

async fn leaf(engine: &Engine) -> Uuid {
    engine
        .create_store(
            tn(),
            NewStore {
                parent_id: None,
                kind: StoreKind::Leaf,
                name: "leaf".to_string(),
                description: "leaf store".to_string(),
            },
        )
        .await
        .unwrap()
        .id
}

async fn deliver(
    engine: &Engine,
    store_id: Uuid,
    run: Option<&str>,
    key: Option<&str>,
    text: &str,
) -> IngestOutcome {
    engine
        .ingest_document(
            tn(),
            IngestRequest {
                store_id,
                source: "site".to_string(),
                title: None,
                text,
                tag: SourceTag {
                    source_id: Some("web-1".to_string()),
                    source_run: run.map(str::to_string),
                    item_key: key.map(str::to_string),
                    ..SourceTag::default()
                },
            },
        )
        .await
        .unwrap()
}

fn created(o: IngestOutcome) -> DocumentRow {
    match o {
        IngestOutcome::Created(d) => d,
        other => panic!("expected Created, got {other:?}"),
    }
}

async fn texts(db: &common::TestDb, store: Uuid) -> Vec<String> {
    sqlx::query_scalar("SELECT text FROM chunks WHERE store_id = $1 ORDER BY text")
        .bind(store)
        .fetch_all(&db.pool)
        .await
        .unwrap()
}

#[tokio::test]
async fn a_known_item_with_new_text_is_replaced_in_place() {
    let (engine, db) = common::test_engine().await;
    let store = leaf(&engine).await;
    let first =
        created(deliver(&engine, store, Some("r1"), Some("/a"), "opening hours nine").await);

    let IngestOutcome::Replaced(second) =
        deliver(&engine, store, Some("r2"), Some("/a"), "opening hours ten").await
    else {
        panic!("a known key with new text replaces");
    };
    assert_eq!(second.id, first.id);
    assert_eq!(second.item_key.as_deref(), Some("/a"));
    assert_eq!(second.source_run.as_deref(), Some("r2"));
    assert_eq!(texts(&db, store).await, ["opening hours ten"]);

    // unchanged text: only the run moves
    let IngestOutcome::Existing(third) =
        deliver(&engine, store, Some("r3"), Some("/a"), "opening hours ten").await
    else {
        panic!("a known key with the same text exists");
    };
    assert_eq!(
        (third.id, third.source_run.as_deref()),
        (first.id, Some("r3"))
    );
}

#[tokio::test]
async fn two_items_with_one_text_are_two_documents_and_die_apart() {
    let (engine, db) = common::test_engine().await;
    let store = leaf(&engine).await;
    let a = created(deliver(&engine, store, None, Some("/a"), "same words").await);
    let b = created(deliver(&engine, store, None, Some("/b"), "same words").await);
    assert_ne!(a.id, b.id);

    let request = |key: &str| PruneRequest {
        source_id: "web-1".to_string(),
        item_key: Some(key.to_string()),
        ..PruneRequest::default()
    };
    let report = engine.prune_source(tn(), request("/a")).await.unwrap();
    assert_eq!((report.deleted, report.kept), (1, 1));
    assert_eq!(texts(&db, store).await, ["same words"]);
    // a second delivery of the same origin delete changes nothing
    let report = engine.prune_source(tn(), request("/a")).await.unwrap();
    assert_eq!((report.deleted, report.kept), (0, 1));

    // an item key next to a whole-source selector is a contradiction, not a wider delete
    let err = engine
        .prune_source(
            tn(),
            PruneRequest {
                all: true,
                ..request("/b")
            },
        )
        .await
        .unwrap_err();
    assert_eq!(err.status(), 422);
    assert_eq!(texts(&db, store).await, ["same words"]);
}

#[tokio::test]
async fn a_document_without_a_key_is_named_by_its_first_keyed_delivery() {
    let (engine, _db) = common::test_engine().await;
    let store = leaf(&engine).await;
    let old = created(deliver(&engine, store, Some("r1"), None, "written before keys").await);
    let IngestOutcome::Existing(named) = deliver(
        &engine,
        store,
        Some("r2"),
        Some("/a"),
        "written before keys",
    )
    .await
    else {
        panic!("the source's own document is adopted");
    };
    assert_eq!((named.id, named.item_key.as_deref()), (old.id, Some("/a")));
    // the name is taken: the next item with this text is its own document
    created(
        deliver(
            &engine,
            store,
            Some("r2"),
            Some("/b"),
            "written before keys",
        )
        .await,
    );
}

#[tokio::test]
async fn a_key_needs_its_source() {
    let (engine, _db) = common::test_engine().await;
    let store = leaf(&engine).await;
    let err = engine
        .ingest_document(
            tn(),
            IngestRequest {
                store_id: store,
                source: "site".to_string(),
                title: None,
                text: "words",
                tag: SourceTag {
                    item_key: Some("/a".to_string()),
                    ..SourceTag::default()
                },
            },
        )
        .await
        .unwrap_err();
    assert_eq!(err.status(), 422);
}

#[tokio::test]
async fn a_new_document_has_its_profile_vector_from_the_start() {
    let (engine, db) = common::test_engine().await;
    let store = leaf(&engine).await;
    let doc = created(deliver(&engine, store, None, Some("/a"), "tide tables").await);
    let (text, has_vector): (Option<String>, bool) = sqlx::query_as(
        "SELECT profile_text, profile_embedding IS NOT NULL FROM documents WHERE id = $1",
    )
    .bind(doc.id)
    .fetch_one(&db.pool)
    .await
    .unwrap();
    assert!(text.unwrap().contains("tide tables"));
    assert!(has_vector);
}
