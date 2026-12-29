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

use std::collections::HashSet;
use std::sync::Arc;

use strata_rag::db::search::{ChunkFilter, DEFAULT_EF_SEARCH, DEFAULT_EXACT_SCAN_MAX_CHUNKS};
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::inference::InferenceHandle;
use strata_rag::query::QueryRequest;
use strata_rag::search::{CANDIDATES, DenseGroup, MAX_FILL_TOTAL, search_groups_ef};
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

/// Within the total fill budget, the doubling windows walk past a document larger than the OLD
/// fixed 4 x `CANDIDATES` (200-row) budget: this flood owns ~250 chunks. `MAX_FILL_TOTAL` (1,550)
/// still covers it, so `top_k` is honoured here. The guarantee is bounded, not universal: the next
/// test shows a document larger than `MAX_FILL_TOTAL` still starves `top_k`.
#[tokio::test]
async fn the_diversity_cap_fills_top_k_past_a_document_larger_than_the_old_fixed_fill_budget() {
    let db = common::TestDb::start().await;
    let engine = Engine::new(
        db.pool.clone(),
        strata_rag::inference::InferenceHandle::fake(),
        Arc::new(strata_rag::text::WhitespaceCounter),
        test_config(),
    );
    let leaf = leaf(&engine).await;

    // One document owning more than the fixed 4 x 50 fill budget: 250 sections at ~24 tokens
    // each, so the flood is > 200 chunks whether the chunker splits per section or merges them.
    let mut flood = String::new();
    for n in 0..CANDIDATES * 5 {
        flood.push_str(&format!(
            "section {n} quasar beacon quasar beacon quasar beacon quasar beacon \
             quasar beacon quasar beacon calibration tidewater breakwater lighthouse \
             harbour pilot vessel crane dock quay\n"
        ));
    }
    engine
        .ingest(tn(), leaf, "flood.txt".to_string(), None, &flood)
        .await
        .expect("flood ingest");

    // Twelve other documents that match weakly: the term appears once among unrelated words.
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

    let documents: HashSet<Uuid> = resp.results.iter().map(|r| r.document_id).collect();
    assert_eq!(
        resp.results.len(),
        10,
        "top_k is honoured even when one document owns more than the whole fill budget"
    );
    assert_eq!(
        documents.len(),
        10,
        "max_chunks_per_document=1 means ten rows are ten documents"
    );
}

/// The fill budget is TOTAL rows per list (`MAX_FILL_TOTAL`), not a pass count. A document with
/// more chunks than that budget still starves `top_k`: every window is filled by the flood, so the
/// cap admits one chunk in the first pass and no later pass can add a second (the cap counts
/// across passes). The loop spends the doubling ladder up to `MAX_FILL_TOTAL` — 50 + 100 + 200 +
/// 400 + 800, then 1,600-row steps down to the remaining budget — and returns the one row it
/// found: never an error, and never the ~19,200-row scan a pass-count-only bound allowed.
#[tokio::test]
async fn the_diversity_cap_starves_top_k_for_a_document_larger_than_the_total_fill_budget() {
    let db = common::TestDb::start().await;
    // The flood is far above the harness's 10,000-token leaf cap, so raise the cap here or the
    // ingest fails below the fill budget and the test stops proving the bound.
    let mut cfg = test_config();
    cfg.leaf_max_tokens = 1_000_000;
    let engine = Engine::new(
        db.pool.clone(),
        InferenceHandle::fake(),
        Arc::new(strata_rag::text::WhitespaceCounter),
        cfg,
    );
    let leaf = leaf(&engine).await;

    // More sections than the whole total budget; a section is ~24 tokens against a 32-token chunk
    // target, so each is its own chunk and no pair merges.
    let mut flood = String::new();
    for n in 0..(MAX_FILL_TOTAL + CANDIDATES * 5) {
        flood.push_str(&format!(
            "section {n} quasar beacon quasar beacon quasar beacon quasar beacon \
             quasar beacon quasar beacon calibration tidewater breakwater lighthouse \
             harbour pilot vessel crane dock quay\n"
        ));
    }
    engine
        .ingest(tn(), leaf, "flood.txt".to_string(), None, &flood)
        .await
        .expect("flood ingest");

    let inf = InferenceHandle::fake();
    let qv = inf
        .embed_one("quasar beacon".to_string())
        .await
        .expect("embed");
    let leaves = [leaf];
    let groups = [DenseGroup {
        leaves: &leaves,
        q_vecs: std::slice::from_ref(&qv),
    }];
    let (hits, timings, _) = search_groups_ef(
        &db.pool,
        tn().into(),
        &inf,
        &groups,
        "quasar beacon",
        10,
        CANDIDATES,
        1,
        &ChunkFilter::default(),
        DEFAULT_EF_SEARCH,
        DEFAULT_EXACT_SCAN_MAX_CHUNKS,
        false,
        None,
        0,
    )
    .await
    .expect("a starved search returns what it found, not an error");
    // With MAX_FILL_TOTAL raised above the ladder's 12-pass ceiling (12,750 rows), the fill-pass
    // ceiling is what stops the ladder: 50 + 100 + 200 + 400 + 800 + 7 x 1,600 = 12,750 rows.
    assert_eq!(
        timings.passes, 12,
        "the fill-pass ceiling (12) stops the ladder below MAX_FILL_TOTAL ({MAX_FILL_TOTAL})"
    );
    assert_eq!(
        hits.len(),
        1,
        "cap 1 admits one flood chunk and later passes cannot add a second; top_k 10 is honestly \
         unreachable here, and the search returns the one row it found"
    );
}

/// The fill loop must be inert on the paths that were already correct: a small corpus where the
/// first pass already fills `top_k` (with or without the cap) runs exactly one search pass, and
/// nothing is ever excluded — `SearchTimings::passes` is the per-call counter that proves the
/// extra query did not run.
#[tokio::test]
async fn the_fill_loop_does_not_requery_when_the_first_pass_fills_top_k() {
    let db = common::TestDb::start().await;
    let engine = Engine::new(
        db.pool.clone(),
        InferenceHandle::fake(),
        Arc::new(strata_rag::text::WhitespaceCounter),
        test_config(),
    );
    let leaf = leaf(&engine).await;
    // Three one-chunk documents that all match: the first pass yields three distinct documents,
    // more than top_k, so the cap cannot starve it.
    for n in 0..3 {
        engine
            .ingest(
                tn(),
                leaf,
                format!("doc{n}.txt"),
                None,
                &format!("note {n} about a quasar seen once during the survey"),
            )
            .await
            .expect("ingest");
    }

    let inf = InferenceHandle::fake();
    let qv = inf.embed_one("quasar".to_string()).await.expect("embed");
    let leaves = [leaf];
    let groups = [DenseGroup {
        leaves: &leaves,
        q_vecs: std::slice::from_ref(&qv),
    }];
    let filter = ChunkFilter::default();

    // The cap is on and the first pass already fills top_k: one pass, no re-query.
    let (hits, timings, _) = search_groups_ef(
        &db.pool,
        tn().into(),
        &inf,
        &groups,
        "quasar",
        2,
        CANDIDATES,
        1,
        &filter,
        DEFAULT_EF_SEARCH,
        DEFAULT_EXACT_SCAN_MAX_CHUNKS,
        false,
        None,
        0,
    )
    .await
    .expect("capped search");
    assert_eq!(
        timings.passes, 1,
        "the first pass filled top_k: the fill loop must not run another query"
    );
    assert_eq!(hits.len(), 2, "top_k");
    let documents: HashSet<Uuid> = hits.iter().map(|h| h.chunk.document_id).collect();
    assert_eq!(documents.len(), 2, "cap 1: two rows are two documents");

    // `max_per_document == 0` is exactly the pre-fix path: one pass, never an exclusion.
    let (hits, timings, _) = search_groups_ef(
        &db.pool,
        tn().into(),
        &inf,
        &groups,
        "quasar",
        2,
        CANDIDATES,
        0,
        &filter,
        DEFAULT_EF_SEARCH,
        DEFAULT_EXACT_SCAN_MAX_CHUNKS,
        false,
        None,
        0,
    )
    .await
    .expect("uncapped search");
    assert_eq!(
        timings.passes, 1,
        "max_per_document == 0 must never enter a second pass"
    );
    assert_eq!(hits.len(), 2, "top_k");
}
