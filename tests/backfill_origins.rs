//! `strata backfill-origins`: origins read from stored documents, without an embedding call.
mod common;

use std::sync::Arc;

use strata_rag::Tenant;
use strata_rag::backfill::OriginCoverage;
use strata_rag::db::documents::Origin;
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::error::{Result, StrataError};
use strata_rag::inference::{Embedder, FakeReranker, InferenceHandle};
use strata_rag::ingest::{IngestRequest, SourceTag};
use uuid::Uuid;

use common::{other, tn};

/// Refuses every call.
struct NoEmbedder;

impl Embedder for NoEmbedder {
    fn embed(&mut self, _: &[String]) -> Result<Vec<Vec<f32>>> {
        Err(StrataError::Model("a backfill must not embed".to_string()))
    }
}

async fn leaf(engine: &Engine, tenant: Tenant) -> Uuid {
    engine
        .create_store(
            tenant,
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

async fn add(
    engine: &Engine,
    tenant: Tenant,
    store_id: Uuid,
    source: &str,
    title: &str,
    text: &str,
    origin: Option<Origin>,
) -> Uuid {
    engine
        .ingest_document(
            tenant,
            IngestRequest {
                store_id,
                source: source.to_string(),
                title: Some(title.to_string()),
                text,
                tag: SourceTag {
                    source_id: Some("import".to_string()),
                    origin,
                    ..SourceTag::default()
                },
            },
        )
        .await
        .unwrap()
        .document()
        .id
}

async fn stored(db: &common::TestDb) -> i64 {
    sqlx::query_scalar("SELECT count(*) FROM document_origins")
        .fetch_one(&db.pool)
        .await
        .unwrap()
}

/// Container, thread and date of `id`, when it has an origin.
type Stored = (Option<String>, Option<String>, Option<String>);

async fn origin(db: &common::TestDb, id: Uuid) -> Option<Stored> {
    sqlx::query_as(
        "SELECT container_key, thread_key, (origin_at AT TIME ZONE 'UTC')::text \
         FROM document_origins WHERE document_id = $1",
    )
    .bind(id)
    .fetch_optional(&db.pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn it_reports_then_fills_then_has_nothing_left_to_do() {
    let (engine, db) = common::test_engine().await;
    let store = leaf(&engine, tn()).await;
    let theirs = leaf(&engine, other()).await;
    let chat = add(
        &engine,
        tn(),
        store,
        "slack",
        "team-harbour",
        "ines: hi",
        None,
    )
    .await;
    let mail = "From: Ines <ines@quay.example>\nTo: tom@tide.example\n\
                Date: Tue, 3 Mar 2026 09:12:00 +0000\nSubject: Berth plan\n\nHi Tom,";
    let mail = add(&engine, tn(), store, "gmail", "Berth plan", mail, None).await;
    let plain = add(&engine, tn(), store, "wiki", "Tides", "high water", None).await;
    let given = Origin {
        thread_key: Some("given".to_string()),
        ..Origin::default()
    };
    let kept = add(
        &engine,
        tn(),
        store,
        "slack",
        "team-yard",
        "tom: hello",
        Some(given),
    )
    .await;
    add(&engine, other(), theirs, "slack", "team-harbour", "x", None).await;

    let engine = Engine::new(
        db.pool.clone(),
        InferenceHandle::in_process(Box::new(NoEmbedder), Box::new(FakeReranker)),
        Arc::new(strata_rag::text::WhitespaceCounter),
        common::test_config(),
    );
    let run = |size, dry| engine.backfill_origins(tn(), Some(store), size, dry);
    let dry = run(2, true).await.unwrap();
    assert_eq!((dry.written, stored(&db).await), (0, 1), "nothing written");
    let coverage = |name: &str| dry.sources[name];
    assert_eq!(
        coverage("slack"),
        OriginCoverage {
            documents: 2,
            given: 1,
            kind: 1,
            container_key: 1,
            ..OriginCoverage::default()
        }
    );
    assert_eq!(
        coverage("gmail"),
        OriginCoverage {
            documents: 1,
            kind: 1,
            origin_at: 1,
            author: 1,
            thread_key: 1,
            ..OriginCoverage::default()
        }
    );
    assert_eq!(
        coverage("other"),
        OriginCoverage {
            documents: 1,
            ..OriginCoverage::default()
        }
    );

    let filled = run(2, false).await.unwrap();
    assert_eq!((filled.written, &filled.sources), (2, &dry.sources));
    let (container, _, _) = origin(&db, chat).await.unwrap();
    assert_eq!(container.as_deref(), Some("slack:team-harbour"));
    let (_, thread, at) = origin(&db, mail).await.unwrap();
    assert!(thread.is_some());
    assert_eq!(at.as_deref(), Some("2026-03-03 09:12:00"));
    assert_eq!(origin(&db, plain).await, None);
    let (container, thread, _) = origin(&db, kept).await.unwrap();
    assert_eq!((container, thread.as_deref()), (None, Some("given")));
    assert_eq!(stored(&db).await, 3, "no other tenant's document");
    assert_eq!(run(1, false).await.unwrap().written, 0, "done");

    // a title that changed since is read again, and one that says nothing now is emptied
    sqlx::query("UPDATE documents SET title = 'Team Harbour' WHERE id = $1")
        .bind(chat)
        .execute(&db.pool)
        .await
        .unwrap();
    sqlx::query("UPDATE documents SET source = 'wiki' WHERE id = $1")
        .bind(mail)
        .execute(&db.pool)
        .await
        .unwrap();
    assert_eq!(run(8, false).await.unwrap().written, 2);
    assert_eq!(origin(&db, chat).await, Some((None, None, None)));
    assert_eq!(origin(&db, mail).await, None);
    assert_eq!(run(0, false).await.unwrap_err().status(), 422);
}

#[tokio::test]
async fn an_ingest_that_changes_the_title_drops_what_was_read_from_the_old_one() {
    let (engine, db) = common::test_engine().await;
    let store = leaf(&engine, tn()).await;
    let add = |title: &'static str| add(&engine, tn(), store, "slack", title, "ines: hi", None);
    let id = add("team-harbour").await;
    engine
        .backfill_origins(tn(), None, 10, false)
        .await
        .unwrap();
    assert_eq!(add("team-harbour").await, id);
    assert_eq!(stored(&db).await, 1, "the same title keeps it");
    assert_eq!(add("team-yard").await, id);
    assert_eq!(stored(&db).await, 0);
}
