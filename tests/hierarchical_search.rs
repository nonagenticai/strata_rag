//! `route_mode: "hierarchical"`: select leaves from searchable node summaries across the tree,
//! return matched/bridge summary context, and fall back to the existing vector route when a tree
//! has no summaries.

mod common;

use common::{test_engine, tn};

use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::query::QueryRequest;
use strata_rag::routing::RouteMode;
use uuid::Uuid;

async fn tree(engine: &Engine) -> (Uuid, Uuid, Uuid) {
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
    let sea = engine
        .create_store(
            tn(),
            NewStore {
                parent_id: Some(root),
                kind: StoreKind::Leaf,
                name: "sea".to_string(),
                description: "sea documents".to_string(),
            },
        )
        .await
        .unwrap()
        .id;
    let music = engine
        .create_store(
            tn(),
            NewStore {
                parent_id: Some(root),
                kind: StoreKind::Leaf,
                name: "music".to_string(),
                description: "music documents".to_string(),
            },
        )
        .await
        .unwrap()
        .id;
    engine
        .ingest(
            tn(),
            sea,
            "whale.txt".into(),
            None,
            "the white whale swam through the ocean",
        )
        .await
        .unwrap();
    engine
        .ingest(
            tn(),
            music,
            "violin.txt".into(),
            None,
            "the violin melody rose above the orchestra",
        )
        .await
        .unwrap();
    (root, sea, music)
}

fn hier(query: &str, max_leaves: usize) -> QueryRequest {
    QueryRequest {
        route_mode: RouteMode::Hierarchical,
        max_leaves: Some(max_leaves),
        beam: 1,
        min_score: 2.0,
        ..QueryRequest::new(query)
    }
}

#[tokio::test]
async fn hierarchical_routes_by_leaf_summary_and_returns_bridge_context() {
    let (engine, _db) = test_engine().await;
    let (root, sea, music) = tree(&engine).await;
    engine
        .put_store_summaries(tn(), root, vec!["root summary of sea and music".into()])
        .await
        .unwrap();
    engine
        .put_store_summaries(tn(), sea, vec!["whale ocean swimming".into()])
        .await
        .unwrap();
    engine
        .put_store_summaries(tn(), music, vec!["violin orchestra melody".into()])
        .await
        .unwrap();

    let resp = engine.query(tn(), &hier("whale ocean", 1)).await.unwrap();
    assert_eq!(resp.routing.mode_used, Some(RouteMode::Hierarchical));
    assert_eq!(
        resp.routing.leaves,
        vec![sea],
        "summary match selects sea only"
    );
    assert!(
        !resp.routing.summary_hits.is_empty(),
        "matched summaries exposed"
    );
    assert!(
        resp.routing
            .summary_hits
            .iter()
            .any(|h| h.store_id == sea && h.text.contains("whale")),
        "{:?}",
        resp.routing.summary_hits
    );
    assert!(
        resp.routing.bridge.iter().any(|h| h.store_id == root),
        "ancestor summary is bridge context: {:?}",
        resp.routing.bridge
    );
    assert!(
        resp.results.iter().any(|r| r.text.contains("whale")),
        "chunks come from the selected leaf"
    );

    // A wider leaf budget can take both leaves when the question mentions both summaries.
    let both = engine
        .query(tn(), &hier("whale ocean violin orchestra", 2))
        .await
        .unwrap();
    assert_eq!(both.routing.leaves.len(), 2, "{:?}", both.routing.leaves);
    assert!(both.routing.leaves.contains(&sea));
    assert!(both.routing.leaves.contains(&music));
}

#[tokio::test]
async fn hierarchical_falls_back_to_vector_routing_without_summaries() {
    let (engine, _db) = test_engine().await;
    let (_root, sea, _music) = tree(&engine).await;
    let resp = engine
        .query(tn(), &hier("white whale ocean", 1))
        .await
        .unwrap();
    assert_eq!(resp.routing.mode_used, Some(RouteMode::Hierarchical));
    assert_eq!(
        resp.routing.leaves,
        vec![sea],
        "hybrid fallback reached the matching leaf"
    );
    assert!(resp.routing.summary_hits.is_empty());
    assert!(resp.routing.bridge.is_empty());
    assert!(resp.results.iter().any(|r| r.text.contains("whale")));
}
