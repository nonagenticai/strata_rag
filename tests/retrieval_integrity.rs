//! Retrieval integrity under the per-document cap.
//!
//! The audit item this reproduces: `search_groups_ef` fuses every list, cuts to `CANDIDATES`
//! (50), fetches that cut, and only THEN applies `max_chunks_per_document` and precedence. When
//! the fused pool is dominated by a few documents — a long document with many chunks that all
//! match the query — the cap can leave far fewer than `top_k` rows even though the leaf holds
//! many other eligible documents that never made the cut.
//!
//! The test states the contract the API documents ("Most chunks of any one document in the
//! result ... so top_k results are not several passages of the same document"): a cap must not
//! shrink the result set below `top_k` while other documents exist.

mod common;

use std::sync::Arc;

use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::query::QueryRequest;
use uuid::Uuid;

use common::{test_config, tn};

async fn leaf(engine: &Engine) -> Uuid {
    let root = engine
        .create_store(
            tn(),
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
            tn(),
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

#[tokio::test]
#[ignore = "known defect: the per-document cap is applied after the CANDIDATES cut, so it can \
            starve top_k; enable when the fill loop (re-query excluding seen chunks) lands"]
async fn the_diversity_cap_does_not_starve_top_k_when_other_documents_exist() {
    let db = common::TestDb::start().await;
    let engine = Engine::new(
        db.pool.clone(),
        strata_rag::inference::InferenceHandle::fake(),
        Arc::new(strata_rag::text::WhitespaceCounter),
        test_config(),
    );
    let leaf = leaf(&engine).await;

    // One document whose every chunk repeats the query terms, big enough to fill the whole
    // 50-candidate fused pool on its own. 60 chunks of ~32 tokens each.
    let mut flood = String::new();
    for n in 0..60 {
        flood.push_str(&format!(
            "section {n} quasar beacon quasar beacon quasar beacon quasar beacon \
             quasar beacon quasar beacon quasar beacon quasar beacon calibration\n"
        ));
    }
    engine
        .ingest(tn(), leaf, "flood.txt".to_string(), None, &flood)
        .await
        .expect("flood ingest");

    // Twelve other documents that match weakly: the term appears once, among unrelated words.
    for n in 0..12 {
        let text = format!(
            "note {n} records that a quasar was logged once during the survey of \
             the northern ridge by the field team in a notebook that also holds \
             sketches of the shoreline and a list of supplies"
        );
        engine
            .ingest(tn(), leaf, format!("note{n}.txt"), None, &text)
            .await
            .expect("note ingest");
    }

    let mut req = QueryRequest::new("quasar beacon");
    req.leaf_ids = Some(vec![leaf]);
    req.top_k = 10;
    req.max_chunks_per_document = 1;
    let resp = engine.query(tn(), &req).await.expect("query");

    let documents: std::collections::HashSet<Uuid> =
        resp.results.iter().map(|r| r.document_id).collect();
    assert!(
        resp.results.len() >= 10,
        "the cap must not shrink top_k while 13 documents are eligible: got {} row(s) \
         from {} document(s)",
        resp.results.len(),
        documents.len()
    );
    assert!(
        documents.len() >= 10,
        "max_chunks_per_document=1 means one row per document, so 10 rows must be 10 documents: \
         got {}",
        documents.len()
    );
}
