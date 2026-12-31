//! `route_mode: "hierarchical"`: select leaves from searchable node summaries across the tree,
//! return matched/bridge summary context, and fall back to the existing vector route when a tree
//! has no summaries.

mod common;

use std::sync::{Arc, Mutex};

use common::{test_config, test_engine, tn};

use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::inference::{FakeEmbedder, InferenceHandle, Reranker};
use strata_rag::query::QueryRequest;
use strata_rag::routing::RouteMode;
use strata_rag::search::RERANK_BATCH_SIZE;
use strata_rag::text::WhitespaceCounter;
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

/// Records the passage count of every rerank provider call; scores a passage containing the
/// `goldstar` marker highest (1.0) and everything else low (0.1), so widening the candidate pool
/// deterministically promotes the deep gold document into `top_k`.
struct RecordingReranker {
    batches: Arc<Mutex<Vec<usize>>>,
}

impl Reranker for RecordingReranker {
    fn score(&mut self, _query: &str, passages: &[String]) -> strata_rag::Result<Vec<f32>> {
        self.batches.lock().unwrap().push(passages.len());
        Ok(passages
            .iter()
            .map(|p| if p.contains("goldstar") { 1.0 } else { 0.1 })
            .collect())
    }
}

fn take_batches(batches: &Arc<Mutex<Vec<usize>>>) -> Vec<usize> {
    std::mem::take(&mut *batches.lock().unwrap())
}

/// Two leaves, 60 one-chunk documents: 59 strong matches for `quasar beacon` and one weak
/// `goldstar` document that RRF ranks last. Multi-leaf hierarchical routing gets the wider
/// `hierarchical_rerank_candidates` budget (also widening the candidate pool past the 50-row
/// default), fetches and reranks the gold document, and returns it first; the exact `leaf_ids`
/// path and a single-leaf route keep the base budget.
async fn budget_tree() -> (Engine, common::TestDb, Arc<Mutex<Vec<usize>>>, Uuid, Uuid) {
    let db = common::TestDb::start().await;
    let batches = Arc::new(Mutex::new(Vec::new()));
    let mut cfg = test_config();
    cfg.rerank_candidates = 4;
    cfg.hierarchical_rerank_candidates = 60;
    let engine = Engine::new(
        db.pool.clone(),
        InferenceHandle::in_process(
            Box::new(FakeEmbedder),
            Box::new(RecordingReranker {
                batches: batches.clone(),
            }),
        ),
        Arc::new(WhitespaceCounter),
        cfg,
    );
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
    let first = engine
        .create_store(
            tn(),
            NewStore {
                parent_id: Some(root),
                kind: StoreKind::Leaf,
                name: "first".to_string(),
                description: "first leaf".to_string(),
            },
        )
        .await
        .unwrap()
        .id;
    let second = engine
        .create_store(
            tn(),
            NewStore {
                parent_id: Some(root),
                kind: StoreKind::Leaf,
                name: "second".to_string(),
                description: "second leaf".to_string(),
            },
        )
        .await
        .unwrap()
        .id;
    for leaf in [first, second] {
        engine
            .put_store_summaries(tn(), leaf, vec!["quasar beacon archive".to_string()])
            .await
            .unwrap();
    }
    for i in 0..60 {
        let leaf = if i % 2 == 0 { first } else { second };
        let text = if i == 59 {
            // No query terms: the gold document is dense-only at the bottom of the 60-chunk list,
            // below the base rerank window but inside the wider hierarchical pool.
            "goldstar notes on archive survey record southern ridge material".to_string()
        } else {
            format!("quasar beacon quasar beacon field entry number {i}")
        };
        engine
            .ingest(tn(), leaf, format!("doc{i}.txt"), None, text.as_str())
            .await
            .unwrap();
    }
    (engine, db, batches, first, second)
}

fn wide_hier(max_leaves: usize) -> QueryRequest {
    let mut req = hier("quasar beacon", max_leaves);
    req.top_k = 5;
    req.max_chunks_per_document = 0;
    req
}

#[tokio::test]
async fn multi_leaf_hierarchical_reranks_a_wider_pool_in_bounded_batches() {
    let (engine, _db, batches, first, second) = budget_tree().await;

    let resp = engine
        .query(tn(), &wide_hier(2))
        .await
        .expect("multi-leaf hierarchical query");
    assert_eq!(resp.routing.leaves.len(), 2, "{:?}", resp.routing.leaves);
    assert!(resp.routing.leaves.contains(&first));
    assert!(resp.routing.leaves.contains(&second));
    let calls = take_batches(&batches);
    assert_eq!(
        calls.iter().sum::<usize>(),
        60,
        "the wider hierarchical budget fetches and reranks every candidate, not the base 4/5, and \
         widens the dense/lexical pool past 50: {calls:?}"
    );
    assert!(
        calls.iter().all(|&n| n <= RERANK_BATCH_SIZE),
        "each provider call is bounded to {RERANK_BATCH_SIZE} passages: {calls:?}"
    );
    assert_eq!(
        calls
            .iter()
            .copied()
            .filter(|&n| n == RERANK_BATCH_SIZE)
            .count(),
        3,
        "60 candidates batch as 20 + 20 + 20: {calls:?}"
    );
    assert_eq!(resp.results.len(), 5);
    assert!(
        resp.results[0].text.contains("goldstar"),
        "the deep gold document is reranked into the top result: {:?}",
        resp.results[0].text
    );

    // The exact leaf_ids path is unchanged: base budget (floored at top_k = 5), one call, and
    // the gold document stays outside the reranked candidate window.
    let mut exact = QueryRequest::new("quasar beacon");
    exact.leaf_ids = Some(vec![first, second]);
    exact.top_k = 5;
    exact.max_chunks_per_document = 0;
    let exact_resp = engine.query(tn(), &exact).await.expect("leaf_ids query");
    assert_eq!(
        take_batches(&batches),
        vec![5],
        "leaf_ids keeps the deployment's base rerank budget"
    );
    assert!(
        exact_resp
            .results
            .iter()
            .all(|r| !r.text.contains("goldstar")),
        "base budget does not reach the deep gold document"
    );

    // A single selected leaf also keeps the base budget.
    let single = engine
        .query(tn(), &wide_hier(1))
        .await
        .expect("single-leaf hierarchical query");
    assert_eq!(single.routing.leaves.len(), 1);
    let single_calls = take_batches(&batches);
    assert_eq!(
        single_calls.iter().sum::<usize>(),
        5,
        "one selected leaf is not multi-leaf hierarchical routing: {single_calls:?}"
    );

    // A request override can lower the wider hierarchical deployment budget.
    let mut lowered = wide_hier(2);
    lowered.rerank_candidates = Some(7);
    let lowered_resp = engine
        .query(tn(), &lowered)
        .await
        .expect("lowered hierarchical query");
    assert_eq!(lowered_resp.results.len(), 5);
    assert_eq!(
        take_batches(&batches).iter().sum::<usize>(),
        7,
        "request rerank_candidates lowers the hierarchical budget to 7"
    );
}

#[tokio::test]
async fn flat_searches_every_leaf_ignoring_beam_and_min_score() {
    let (engine, _db) = test_engine().await;
    let (root, sea, music) = tree(&engine).await;
    // A strict embed route would pick one leaf; flat searches them all through the same tree.
    let req = QueryRequest {
        route_mode: RouteMode::Flat,
        root_id: Some(root),
        beam: 1,
        min_score: 2.0,
        ..QueryRequest::new("violin melody")
    };
    let resp = engine.query(tn(), &req).await.unwrap();
    assert_eq!(resp.routing.mode_used, Some(RouteMode::Flat));
    let mut leaves = resp.routing.leaves.clone();
    leaves.sort();
    let mut expected = vec![sea, music];
    expected.sort();
    assert_eq!(leaves, expected, "every leaf under the root, no routing");
    assert!(
        resp.results
            .iter()
            .any(|r| r.store_path.contains(&"music".to_string())),
        "the music-only leaf is searched and its chunk returned"
    );
}

#[tokio::test]
async fn a_document_names_its_leaf_when_the_leafs_summary_does_not() {
    let (engine, _db) = test_engine().await;
    let (root, sea, music) = tree(&engine).await;
    let misc = engine
        .create_store(
            tn(),
            NewStore {
                parent_id: Some(root),
                kind: StoreKind::Leaf,
                name: "misc".to_string(),
                description: "misc".to_string(),
            },
        )
        .await
        .unwrap()
        .id;
    engine
        .ingest(
            tn(),
            misc,
            "minutes.txt".into(),
            Some("harbour crane permit".into()),
            "approved by the board in march",
        )
        .await
        .unwrap();
    // the summaries point at the sea leaf; nothing in the misc summary mentions a crane
    for (leaf, text) in [
        (sea, "harbour crane whale"),
        (music, "violin orchestra"),
        (misc, "assorted minutes"),
    ] {
        engine
            .put_store_summaries(tn(), leaf, vec![text.into()])
            .await
            .unwrap();
    }
    let resp = engine
        .query(tn(), &hier("harbour crane permit", 2))
        .await
        .unwrap();
    assert!(
        resp.routing.leaves.contains(&misc),
        "the document's title names its leaf: {:?}",
        resp.routing.leaves
    );
    assert!(!resp.routing.leaves.contains(&music));
}
