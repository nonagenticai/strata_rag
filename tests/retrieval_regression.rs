//! Deterministic retrieval regression: a fixed corpus, the in-process fake embedder and
//! reranker, and no network.
//!
//! The point is not that these five documents are retrieved well — it is that a change to
//! routing, fusion (RRF), reranking or the per-document cap has to SHOW UP here before it
//! reaches a caller. The assertions are semantic (recall, the diversity contract, determinism)
//! rather than a pinned ordering, so they stay true for any correct retrieval and fail on a
//! regression: a lost list, a change in RRF weighting that drops the exact-match documents, or a
//! fusion whose order depends on hash iteration.

mod common;

use std::sync::Arc;

use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::query::QueryRequest;
use strata_rag::tenant::Tenant;
use uuid::Uuid;

use common::{test_config, tn};

/// Root + leaf for `tenant`; returns the leaf id.
async fn tree(engine: &Engine, tenant: Tenant) -> Uuid {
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
    engine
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
        .id
}

/// The fixed corpus. Texts are short enough to be ONE chunk each under `test_config`
/// (`chunk_target` 32 tokens), except `cranes`, which is long enough to split — that is what the
/// diversity case needs. Returns (leaf, document ids by label).
async fn corpus(engine: &Engine) -> (Uuid, Vec<(String, Uuid)>) {
    let leaf = tree(engine, tn()).await;
    let docs = [
        ("quasar", "the quasar beacon pulses once every second"),
        (
            "polar",
            "a quasar beacon was charted near the polar station",
        ),
        ("bread", "banana bread with walnuts and a little honey"),
        ("glacier", "the glacier melts faster each summer"),
        (
            "cranes",
            "harbour cranes lift containers from the quay all night \
             while the tide runs out and the lights of the terminal \
             reflect on the water and the crews change shift before \
             dawn arrives over the breakwater and the gulls circle",
        ),
    ];
    let mut ids = Vec::new();
    for (label, text) in docs {
        let outcome = engine
            .ingest(tn(), leaf, format!("{label}.txt"), None, text)
            .await
            .expect("ingest");
        let row = match outcome {
            strata_rag::ingest::IngestOutcome::Created(row)
            | strata_rag::ingest::IngestOutcome::Existing(row) => row,
        };
        ids.push((label.to_string(), row.id));
    }
    (leaf, ids)
}

fn request(query: &str, leaf: Uuid, top_k: usize) -> QueryRequest {
    let mut req = QueryRequest::new(query);
    req.leaf_ids = Some(vec![leaf]);
    req.top_k = top_k;
    req
}

#[tokio::test]
async fn the_exact_match_documents_come_back_and_every_row_is_from_the_queried_leaf() {
    let db = common::TestDb::start().await;
    let engine = Engine::new(
        db.pool.clone(),
        strata_rag::inference::InferenceHandle::fake(),
        Arc::new(strata_rag::text::WhitespaceCounter),
        test_config(),
    );
    let (leaf, docs) = corpus(&engine).await;

    let resp = engine
        .query(tn(), &request("quasar beacon", leaf, 3))
        .await
        .expect("query");

    assert_eq!(resp.results.len(), 3, "top_k is honoured");
    let ids: Vec<Uuid> = resp.results.iter().map(|r| r.chunk_id).collect();
    let unique: std::collections::HashSet<&Uuid> = ids.iter().collect();
    assert_eq!(unique.len(), ids.len(), "no chunk is returned twice");
    for r in &resp.results {
        assert_eq!(
            r.store_path.last().map(String::as_str),
            Some("books"),
            "every row comes from the queried leaf: {r:?}"
        );
        assert!(
            r.scores.dense.is_some() || r.scores.lexical.is_some(),
            "every row carries a score from at least one list: {r:?}"
        );
    }

    // Recall: both documents that contain the query terms are in the top 3 of a 5-document
    // corpus. This is the assertion that fails if lexical search stops contributing, because the
    // fake embedder's vectors carry no topical signal.
    let quasar = docs
        .iter()
        .find(|(l, _)| l == "quasar")
        .expect("quasar doc")
        .1;
    let polar = docs
        .iter()
        .find(|(l, _)| l == "polar")
        .expect("polar doc")
        .1;
    let returned: Vec<Uuid> = resp.results.iter().map(|r| r.document_id).collect();
    assert!(
        returned.contains(&quasar) && returned.contains(&polar),
        "both exact-match documents are recalled; got {returned:?}"
    );
}

#[tokio::test]
async fn the_same_query_twice_returns_the_same_order() {
    let db = common::TestDb::start().await;
    let engine = Engine::new(
        db.pool.clone(),
        strata_rag::inference::InferenceHandle::fake(),
        Arc::new(strata_rag::text::WhitespaceCounter),
        test_config(),
    );
    let (leaf, _) = corpus(&engine).await;

    let first = engine
        .query(tn(), &request("quasar beacon", leaf, 5))
        .await
        .expect("first query");
    let second = engine
        .query(tn(), &request("quasar beacon", leaf, 5))
        .await
        .expect("second query");
    let order = |r: &strata_rag::query::QueryResponse| {
        r.results.iter().map(|x| x.chunk_id).collect::<Vec<_>>()
    };
    assert_eq!(
        order(&first),
        order(&second),
        "fusion is deterministic; an order that depends on hash iteration is a regression"
    );
}

#[tokio::test]
async fn the_per_document_cap_limits_chunks_of_one_document() {
    let db = common::TestDb::start().await;
    let engine = Engine::new(
        db.pool.clone(),
        strata_rag::inference::InferenceHandle::fake(),
        Arc::new(strata_rag::text::WhitespaceCounter),
        test_config(),
    );
    let (leaf, docs) = corpus(&engine).await;
    let cranes = docs
        .iter()
        .find(|(l, _)| l == "cranes")
        .expect("cranes doc")
        .1;

    // The cranes document is the only multi-chunk one, and its own words are the query, so both
    // of its chunks rank well; with the default cap of 3, both may come back.
    let mut capped = request("harbour cranes containers quay", leaf, 5);
    capped.max_chunks_per_document = 1;
    let resp = engine.query(tn(), &capped).await.expect("query");
    let from_cranes = resp
        .results
        .iter()
        .filter(|r| r.document_id == cranes)
        .count();
    assert!(
        from_cranes <= 1,
        "max_chunks_per_document=1 admits at most one chunk of the document, got {from_cranes}"
    );
    assert!(
        !resp.results.is_empty(),
        "the cap must not empty the result set"
    );
    assert!(
        resp.results.iter().any(|r| r.document_id == cranes),
        "the capped document still wins a slot; the cap is a diversity control, not a filter"
    );
}
