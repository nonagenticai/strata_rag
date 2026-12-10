//! L10: measure `STRATA_LEXICAL_STEM` as a retrieval OUTCOME, not as a raw hit count.
//!
//! The flag (`src/config/settings.rs`) fuses an English-stemmed lexical list as a third RRF list
//! (migrations 0027/0028, `src/search.rs`). It shipped default-off and had only ever been measured
//! as raw hit counts (773 -> 1057): nothing showed what it does to the chunks a caller actually
//! gets. This test builds TWO engines over the SAME database and corpus — the shipped
//! configuration (`common::test_config`, flag off) and `Config::from_map` with
//! `STRATA_LEXICAL_STEM=true` — and runs the same queries through both.
//!
//! (a) For every query, the complete-pool result set of the stemmed engine contains every chunk
//!     the simple engine returned: a third RRF list can only add matches. At a retrieval-sized
//!     `top_k` the extra list legitimately reorders and can displace a border candidate (proven in
//!     (b), where the added plural match displaces a dense-only filler, never an unstemmed
//!     lexical match), so containment is asserted where it is well-defined: over the whole pool.
//! (b) For the plural/singular pair — the corpus says "cranes", the query says "crane" — the
//!     stemmed engine returns the plural document and the simple engine does not, while both keep
//!     the singular "crane" match.
//! (c) When the stemmed list contributes nothing (a query no document matches) the two engines
//!     return the identical order, and a repeat agrees: the fusion is deterministic.
//!
//! Determinism: `InferenceHandle::fake()` (bag-of-words embedder, exact-word-overlap reranker) and
//! `WhitespaceCounter` make every score a pure function of the text; document/chunk ids are uuid
//! v7 (time-ordered), and the exact dense statement's outer `ORDER BY dist, id` orders
//! zero-similarity ties by id. The plural document is ingested last, so it sorts last among the
//! chunks the "crane" query does not match densely.

mod common;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use strata_rag::config::Config;
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::query::{QueryRequest, QueryResponse};
use strata_rag::tenant::Tenant;
use uuid::Uuid;

use common::{test_config, tn};

/// The fixed corpus, in ingest order: fillers first, the singular-`crane` document, then the
/// plural-`cranes` document LAST (uuid v7 ids are time-ordered; see the module note).
const CORPUS: [(&str, &str); 5] = [
    ("quasar", "the quasar beacon pulses once every second"),
    ("bread", "banana bread with walnuts and a little honey"),
    ("glacier", "the glacier melts faster each summer"),
    ("singular", "a crane lifts cargo at the dock"),
    ("plural", "the cranes lift containers at the quay"),
];

/// Root + leaf for `tenant`; returns the leaf id (the same shape as `retrieval_regression.rs`).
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

/// Ingest `CORPUS` through `engine` (ingestion is identical with the flag on or off). Returns the
/// leaf and each label's document id, in corpus order.
async fn ingest_corpus(engine: &Engine) -> (Uuid, Vec<(&'static str, Uuid)>) {
    let leaf = tree(engine, tn()).await;
    let mut docs = Vec::with_capacity(CORPUS.len());
    for (label, text) in CORPUS {
        let outcome = engine
            .ingest(tn(), leaf, format!("{label}.txt"), None, text)
            .await
            .expect("ingest");
        let row = match outcome {
            strata_rag::ingest::IngestOutcome::Created(row)
            | strata_rag::ingest::IngestOutcome::Existing(row) => row,
        };
        docs.push((label, row.id));
    }
    (leaf, docs)
}

/// `test_config()` with `STRATA_LEXICAL_STEM=true`, built through `Config::from_map` so the real
/// env key and its parser are exercised. The chunk knobs are copied from `test_config` so both
/// engines describe the same corpus layout.
fn stemmed_config() -> Config {
    let mut env = HashMap::new();
    env.insert("STRATA_LEXICAL_STEM".to_string(), "true".to_string());
    let mut cfg = Config::from_map(&env).expect("stemmed config");
    cfg.chunk_target = 32;
    cfg.chunk_overlap = 4;
    cfg.leaf_max_tokens = 10_000;
    cfg
}

fn engine(pool: sqlx::PgPool, cfg: Config) -> Engine {
    Engine::new(
        pool,
        strata_rag::inference::InferenceHandle::fake(),
        Arc::new(strata_rag::text::WhitespaceCounter),
        cfg,
    )
}

/// A leaf-scoped request with the diversity cap disabled (the eval path's raw ranking) and an
/// explicit rerank budget. `max_chunks_per_document = 0` keeps the fetch budget equal to the
/// rerank budget, so a tight `top_k` is decided by the fused order alone.
fn request(query: &str, leaf: Uuid, top_k: usize, rerank: usize) -> QueryRequest {
    let mut req = QueryRequest::new(query);
    req.leaf_ids = Some(vec![leaf]);
    req.top_k = top_k;
    req.max_chunks_per_document = 0;
    req.rerank_candidates = Some(rerank);
    req
}

async fn setup() -> (
    common::TestDb,
    Engine,
    Engine,
    Uuid,
    Vec<(&'static str, Uuid)>,
) {
    let db = common::TestDb::start().await;
    let off_cfg = test_config();
    let on_cfg = stemmed_config();
    assert!(!off_cfg.lexical_stem, "the shipped default is OFF");
    assert!(on_cfg.lexical_stem, "STRATA_LEXICAL_STEM=true parses on");
    let off = engine(db.pool.clone(), off_cfg);
    let on = engine(db.pool.clone(), on_cfg);
    let (leaf, docs) = ingest_corpus(&off).await;
    (db, off, on, leaf, docs)
}

fn doc_id(docs: &[(&str, Uuid)], label: &str) -> Uuid {
    docs.iter()
        .find(|(l, _)| *l == label)
        .map(|(_, id)| *id)
        .expect("the corpus has the document")
}

fn order(resp: &QueryResponse) -> Vec<Uuid> {
    resp.results.iter().map(|r| r.chunk_id).collect()
}

#[tokio::test]
async fn the_stemmed_pool_contains_every_unstemmed_match_and_adds_the_plural() {
    let (db, off, on, leaf, docs) = setup().await;

    // --- (a) complete-pool containment ----------------------------------------------------
    let chunk_count: i64 = sqlx::query_scalar("SELECT count(*) FROM chunks WHERE store_id = $1")
        .bind(leaf)
        .fetch_one(&db.pool)
        .await
        .expect("chunk count");
    let queries = [
        "crane",
        "quasar beacon",
        "banana bread",
        "glacier melts faster",
        "dock",
        "quay",
    ];
    for q in queries {
        let off_resp = off
            .query(tn(), &request(q, leaf, 50, 50))
            .await
            .expect("simple query");
        let on_resp = on
            .query(tn(), &request(q, leaf, 50, 50))
            .await
            .expect("stemmed query");
        let off_ids: HashSet<Uuid> = off_resp.results.iter().map(|r| r.chunk_id).collect();
        let on_ids: HashSet<Uuid> = on_resp.results.iter().map(|r| r.chunk_id).collect();
        eprintln!(
            "lexical-stem complete pool: query={q:?} simple={} stemmed={}",
            off_ids.len(),
            on_ids.len()
        );
        assert_eq!(
            off_ids.len() as i64,
            chunk_count,
            "query {q:?}: a top_k above the pool returns every chunk, so containment is measured \
             over the whole pool: {off_ids:?}"
        );
        assert!(
            on_ids.is_superset(&off_ids),
            "query {q:?}: enabling the stemmed list must not remove an unstemmed match; \
             simple {off_ids:?} stemmed {on_ids:?}"
        );
    }

    // --- (b) the plural/singular pair at a retrieval-sized budget -------------------------
    let singular = doc_id(&docs, "singular");
    let plural = doc_id(&docs, "plural");
    let q = "crane";
    let off_resp = off
        .query(tn(), &request(q, leaf, 2, 2))
        .await
        .expect("simple query");
    let on_resp = on
        .query(tn(), &request(q, leaf, 2, 2))
        .await
        .expect("stemmed query");
    let off_docs: Vec<Uuid> = off_resp.results.iter().map(|r| r.document_id).collect();
    let on_docs: Vec<Uuid> = on_resp.results.iter().map(|r| r.document_id).collect();
    eprintln!(
        "lexical-stem query \"crane\" top_k=2: simple documents={off_docs:?} \
         stemmed documents={on_docs:?}"
    );
    assert_eq!(off_resp.results.len(), 2, "the simple budget is filled");
    assert_eq!(on_resp.results.len(), 2, "the stemmed budget is filled");
    assert!(
        off_docs.contains(&singular),
        "the simple engine matches the singular 'crane' document: {off_docs:?}"
    );
    assert!(
        !off_docs.contains(&plural),
        "the simple engine must NOT reach 'cranes' for query 'crane': {off_docs:?}"
    );
    assert!(
        on_docs.contains(&singular),
        "the stemmed engine keeps the singular 'crane' match: {on_docs:?}"
    );
    assert!(
        on_docs.contains(&plural),
        "the stemmed engine returns the 'cranes' document for query 'crane': {on_docs:?}"
    );
}

#[tokio::test]
async fn a_stemmed_list_that_contributes_nothing_keeps_the_order() {
    let (_db, off, on, leaf, _docs) = setup().await;
    // No document contains "xylophone": both lexical lists (unstemmed and English) are empty, so
    // the stemmed engine fuses exactly the dense list the simple one fuses.
    let q = "xylophone";
    let off_resp = off
        .query(tn(), &request(q, leaf, 50, 50))
        .await
        .expect("simple query");
    let on_first = on
        .query(tn(), &request(q, leaf, 50, 50))
        .await
        .expect("stemmed query");
    let on_second = on
        .query(tn(), &request(q, leaf, 50, 50))
        .await
        .expect("stemmed repeat");
    assert!(
        !off_resp.results.is_empty(),
        "the dense list still returns the corpus"
    );
    assert_eq!(
        order(&off_resp),
        order(&on_first),
        "a stemmed list that contributes nothing must not change the order"
    );
    assert_eq!(
        order(&on_first),
        order(&on_second),
        "the fusion is deterministic across repeats"
    );
}
