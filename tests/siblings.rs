//! Related documents by origin (`strata_rag::db::siblings`): thread before parent before container,
//! in the order of the origin, never more than asked for, and only what the caller may read.
mod common;

use strata_rag::Tenant;
use strata_rag::db::documents::Origin;
use strata_rag::db::search::ChunkFilter;
use strata_rag::db::siblings::{Relation, siblings};
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::ingest::{IngestRequest, SourceTag};
use uuid::Uuid;

use common::{other, tn};

/// Longer than any search here takes.
const SOON: std::time::Duration = std::time::Duration::from_secs(30);

async fn leaf(engine: &Engine, tenant: Tenant, name: &str) -> Uuid {
    engine
        .create_store(
            tenant,
            NewStore {
                parent_id: None,
                kind: StoreKind::Leaf,
                name: name.to_string(),
                description: name.to_string(),
            },
        )
        .await
        .unwrap()
        .id
}

/// A document whose text, title and item key are `key`.
async fn add(engine: &Engine, tenant: Tenant, store_id: Uuid, key: &str, origin: Origin) -> Uuid {
    engine
        .ingest_document(
            tenant,
            IngestRequest {
                store_id,
                source: "chat".to_string(),
                title: Some(key.to_string()),
                text: key,
                tag: SourceTag {
                    source_id: Some("chat-1".to_string()),
                    item_key: Some(key.to_string()),
                    metadata: Some(serde_json::json!({"key": key})),
                    origin: Some(origin),
                    ..SourceTag::default()
                },
            },
        )
        .await
        .unwrap()
        .document()
        .id
}

fn in_thread(sequence: Option<i64>, day: Option<&str>) -> Origin {
    Origin {
        thread_key: Some("t-1".to_string()),
        container_key: Some("yard".to_string()),
        origin_at: day.map(str::to_string),
        sequence,
        ..Origin::default()
    }
}

fn in_yard() -> Origin {
    Origin {
        container_key: Some("yard".to_string()),
        ..Origin::default()
    }
}

#[tokio::test]
async fn a_thread_comes_first_and_in_order_then_the_parent_then_the_container() {
    let (engine, db) = common::test_engine().await;
    let store = leaf(&engine, tn(), "a").await;
    let add = |key: &'static str, origin| add(&engine, tn(), store, key, origin);
    // written out of order: by sequence, then the dated ones, then the rest
    let undated = add("undated", in_thread(None, None)).await;
    let late = add("late", in_thread(None, Some("2026-03-09"))).await;
    let second = add("second", in_thread(Some(2), Some("2026-01-01"))).await;
    let early = add("early", in_thread(None, Some("2026-03-01"))).await;
    let parent = add("parent", Origin::default()).await;
    let base = add(
        "base",
        Origin {
            parent_item_key: Some("parent".to_string()),
            ..in_thread(Some(1), None)
        },
    )
    .await;
    let child = add(
        "child",
        Origin {
            parent_item_key: Some("base".to_string()),
            ..Origin::default()
        },
    )
    .await;
    let neighbour = add("neighbour", in_yard()).await;
    let unrelated = add("unrelated", Origin::default()).await;

    let found = siblings(
        &db.pool,
        tn(),
        &[store],
        &[base, unrelated],
        20,
        &ChunkFilter::default(),
        SOON,
    )
    .await
    .unwrap();
    assert!(found.iter().all(|s| s.of == base), "{found:?}");
    let got: Vec<(Relation, Uuid)> = found.iter().map(|s| (s.relation, s.document)).collect();
    let thread = [second, early, late, undated].map(|d| (Relation::Thread, d));
    assert_eq!(got[..4], thread);
    let mut family = got[4..6].to_vec();
    family.sort();
    let mut want = vec![(Relation::Parent, parent), (Relation::Parent, child)];
    want.sort();
    assert_eq!(family, want);
    assert_eq!(got[6..], [(Relation::Container, neighbour)]);

    // bounded: the nearest of the closest relation
    let two = siblings(
        &db.pool,
        tn(),
        &[store],
        &[base],
        2,
        &ChunkFilter::default(),
        SOON,
    )
    .await
    .unwrap();
    let two: Vec<Uuid> = two.iter().map(|s| s.document).collect();
    assert_eq!(two, [second, early]);
    // a given document is never its own answer, nor another given one's
    let both = siblings(
        &db.pool,
        tn(),
        &[store],
        &[base, second],
        20,
        &ChunkFilter::default(),
        SOON,
    )
    .await
    .unwrap();
    assert!(
        both.iter()
            .all(|s| s.document != base && s.document != second)
    );
    assert!(both.iter().any(|s| s.of == second && s.document == early));
}

#[tokio::test]
async fn only_readable_leaves_the_callers_tenant_and_the_filter_count() {
    let (engine, db) = common::test_engine().await;
    let mine = leaf(&engine, tn(), "a").await;
    let closed = leaf(&engine, tn(), "b").await;
    let theirs = leaf(&engine, other(), "a").await;
    let base = add(&engine, tn(), mine, "base", in_yard()).await;
    let near = add(&engine, tn(), mine, "near", in_yard()).await;
    let hidden = add(&engine, tn(), closed, "hidden", in_yard()).await;
    let foreign = add(&engine, other(), theirs, "foreign", in_yard()).await;
    let found = async |tenant: Tenant, leaves: &[Uuid], of: Uuid, filter: &ChunkFilter| {
        let mut found: Vec<Uuid> = siblings(&db.pool, tenant, leaves, &[of], 10, filter, SOON)
            .await
            .unwrap()
            .iter()
            .map(|s| s.document)
            .collect();
        found.sort();
        found
    };
    let all = ChunkFilter::default();
    assert_eq!(found(tn(), &[mine], base, &all).await, [near]);
    // naming another tenant's leaf opens nothing
    let mut both = vec![near, hidden];
    both.sort();
    assert_eq!(found(tn(), &[mine, closed, theirs], base, &all).await, both);
    // nor does naming a document one may not read
    assert!(found(tn(), &[mine, theirs], foreign, &all).await.is_empty());
    assert!(found(tn(), &[mine], hidden, &all).await.is_empty());
    for filter in [
        ChunkFilter {
            source_ids: Some(vec!["chat-2".to_string()]),
            ..ChunkFilter::default()
        },
        ChunkFilter {
            sources: Some(vec!["mail".to_string()]),
            ..ChunkFilter::default()
        },
    ] {
        assert!(found(tn(), &[mine, closed], base, &filter).await.is_empty());
    }
    let one = ChunkFilter {
        metadata: Some(serde_json::json!({"key": "hidden"})),
        ..ChunkFilter::default()
    };
    assert_eq!(found(tn(), &[mine, closed], base, &one).await, [hidden]);
}

#[tokio::test]
async fn a_large_container_gives_the_nearest_documents_from_its_index() {
    let (engine, db) = common::test_engine().await;
    let store = leaf(&engine, tn(), "a").await;
    sqlx::query(
        "INSERT INTO documents (id, store_id, source, content_hash, token_count) \
         SELECT gen_random_uuid(), $1, 'chat', sha256(n::text::bytea), 1 \
         FROM generate_series(1, 5000) n",
    )
    .bind(store)
    .execute(&db.pool)
    .await
    .unwrap();
    sqlx::query(
        "INSERT INTO document_origins (document_id, store_id, tenant, container_key, sequence, \
           inferred) \
         SELECT id, store_id, $1, 'yard', row_number() OVER (ORDER BY id), false FROM documents",
    )
    .bind(tn().id())
    .execute(&db.pool)
    .await
    .unwrap();
    let base: Uuid =
        sqlx::query_scalar("SELECT document_id FROM document_origins WHERE sequence = 2500")
            .fetch_one(&db.pool)
            .await
            .unwrap();
    let found = siblings(
        &db.pool,
        tn(),
        &[store],
        &[base],
        4,
        &ChunkFilter::default(),
        SOON,
    )
    .await
    .unwrap();
    let got: Vec<Option<i64>> = found.iter().map(|s| s.sequence).collect();
    assert_eq!(got, [2498, 2499, 2501, 2502].map(Some));
}
