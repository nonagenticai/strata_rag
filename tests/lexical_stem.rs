//! L10: measure `STRATA_LEXICAL_STEM` as a retrieval OUTCOME, not as a raw hit count.
//!
//! The flag (`src/config/settings.rs`) fuses an English-stemmed lexical list as a third RRF list
//! (migrations 0027/0028, `src/search.rs`). It shipped default-off and had only ever been measured
//! as raw hit counts (773 -> 1057): nothing showed what it does to the chunks a caller actually
//! gets. This test builds TWO engines over the SAME database and corpus — the shipped
//! configuration (`common::test_config`, flag off) and `Config::from_map` with
//! `STRATA_LEXICAL_STEM=true` — and runs the same queries through both.
//!
//! The corpus is LARGER than `CANDIDATES` (50): 70 one-chunk documents, so a `top_k` of 50 returns
//! a STRICT SUBSET and the fused pool is genuinely cut. On the earlier 5-chunk corpus every chunk
//! was returned and any containment test was vacuous — that was the defect. Every filler carries a
//! unique token, because ingestion dedupes on `sha256(normalised text)` per store: a filler set
//! whose texts repeat (the earlier modulo-12 filler was periodic with period 12) collapses to the
//! distinct texts and the corpus silently shrinks.
//!
//! (a) Full-set containment does NOT hold at a cut pool and is not claimed: the stemmed list adds
//!     the plural, and because the pool is fixed at `CANDIDATES` that addition displaces a border
//!     filler — a ranking effect, not a loss. The property asserted (the one that is true) is
//!     narrower and failure-capable: every chunk the SIMPLE engine reached through the unstemmed
//!     lexical list is still present in the STEMMED engine's fused pool. A regression that drops
//!     or displaces an unstemmed lexical match fails it; deleting the stem-list push does not
//!     (that is (b)'s job).
//! (b) For the plural/singular pair — the corpus says "cranes", the query says "crane" — the
//!     stemmed engine returns the plural document and the simple engine does not, while both keep
//!     the singular "crane" match. This is the guard that fails when the stem-list push
//!     (`src/search.rs`) is removed.
//! (c) When the stemmed list contributes nothing (a query no document matches) the two engines
//!     return the identical order, and a repeat agrees: the fusion is deterministic.
//!
//! Determinism: `InferenceHandle::fake()` (bag-of-words embedder, exact-word-overlap reranker) and
//! `WhitespaceCounter` make every score a pure function of the text; document/chunk ids are uuid
//! v7 (time-ordered). The exact dense statement cuts to `CANDIDATES` before it orders ties by id,
//! so which of the equally distant fillers it keeps depends on where their rows lie in the table,
//! and that on which pooled connection wrote them. No assertion may rest on that choice. The plural
//! document would be one of those ties, so its chunk gets a vector farther from every query than
//! any other chunk (`setup`): the dense list never holds it, and only the stemmed list reaches it.

mod common;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use strata_rag::config::Config;
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::query::{QueryRequest, QueryResponse};
use strata_rag::tenant::Tenant;
use strata_rag::vecmath::DIM;
use uuid::Uuid;

use common::{test_config, tn};

/// The fused candidate pool the engines cut to (`CANDIDATES` in `src/search.rs:23`). The corpus
/// below must exceed it so `top_k = POOL` returns a strict subset.
const POOL: usize = 50;
/// The single query every assertion below shares: one exact lexeme whose English stem is itself.
const QUERY: &str = "crane";

/// Unrelated filler chunks. They contain none of the query lexemes, so each has zero dense
/// similarity to the "crane" query and no lexical match: a filler only ever holds a low-ranked
/// dense RRF vote — exactly the border candidates the stemmed list may displace at the pool cut.
const FILLERS: usize = 64;
const FILLER_WORDS: [&str; 12] = [
    "amber", "basalt", "cedar", "dune", "ember", "fjord", "granite", "harbor", "indigo", "juniper",
    "kelp", "lagoon",
];

/// The exact-"crane" documents: the only unstemmed lexical matches. They also carry the only
/// nonzero dense similarity to the "crane" query, so they sit at the top of the dense list and
/// must survive every cut — the assertion is that enabling the stemmed list keeps them.
const CRANE_DOCS: [(&str, &str); 5] = [
    ("singular", "a crane lifts cargo at the dock"),
    ("crane_beams", "the crane stacks steel beams by the river"),
    ("crane_crew", "a night crew runs the crane under the lights"),
    ("crane_ship", "the crane loads a ship before dawn"),
    ("crane_yard", "one crane works the whole rail yard"),
];

/// The plural-"cranes" document: it matches only the English-stemmed list, never the unstemmed
/// one, and `setup` puts its vector outside the dense top `CANDIDATES`.
const PLURAL_DOC: (&str, &str) = ("plural", "the cranes lift containers at the quay");

/// `FILLER_WORDS` selected by `i`: four distinct words per filler, all free of the query lexeme,
/// plus `unit{i}` — a token unique to `i`, so no two fillers normalise to the same text and the
/// store-scoped content-hash dedupe (`src/ingest.rs`) cannot collapse them.
fn filler_text(i: usize) -> String {
    format!(
        "{} {} {} {} notes unit{i}",
        FILLER_WORDS[i % FILLER_WORDS.len()],
        FILLER_WORDS[(i + 3) % FILLER_WORDS.len()],
        FILLER_WORDS[(i + 7) % FILLER_WORDS.len()],
        FILLER_WORDS[(i + 9) % FILLER_WORDS.len()],
    )
}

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

/// Ingest one short document (one chunk) and return its label and document id. The document MUST
/// be newly created: `Existing` means the store's content-hash dedupe matched an earlier text, so
/// the corpus is smaller than the fixture intended. Fail here, at the ingest that collapsed, not
/// later at the pool-size assertion.
async fn ingest_one(engine: &Engine, leaf: Uuid, label: String, text: String) -> (String, Uuid) {
    let outcome = engine
        .ingest(tn(), leaf, format!("{label}.txt"), None, text.as_str())
        .await
        .expect("ingest");
    let row = match outcome {
        strata_rag::ingest::IngestOutcome::Created(row) => row,
        other => panic!(
            "document {label:?} deduped onto an existing document {} (text {text:?}); the corpus \
             needs one distinct document per label",
            other.document().id
        ),
    };
    (label, row.id)
}

/// Ingest the fixed corpus (ingestion is identical with the flag on or off). Returns the leaf and
/// each label's document id, in corpus order.
async fn ingest_corpus(engine: &Engine) -> (Uuid, Vec<(String, Uuid)>) {
    let leaf = tree(engine, tn()).await;
    let mut docs: Vec<(String, Uuid)> = Vec::with_capacity(FILLERS + CRANE_DOCS.len() + 1);
    for i in 0..FILLERS {
        docs.push(ingest_one(engine, leaf, format!("filler{i}"), filler_text(i)).await);
    }
    for (label, text) in CRANE_DOCS {
        docs.push(ingest_one(engine, leaf, label.to_string(), text.to_string()).await);
    }
    let (label, text) = PLURAL_DOC;
    docs.push(ingest_one(engine, leaf, label.to_string(), text.to_string()).await);
    (leaf, docs)
}

/// `test_config()` with `STRATA_LEXICAL_STEM=true`, built through `Config::from_map` so the real
/// env key and its parser are exercised. The chunk knobs are copied from `test_config` so both
/// engines describe the same corpus layout; the leaf cap is set explicitly in `setup`.
fn stemmed_config() -> Config {
    let mut env = HashMap::new();
    env.insert("STRATA_LEXICAL_STEM".to_string(), "true".to_string());
    let mut cfg = Config::from_map(&env).expect("stemmed config");
    cfg.chunk_target = 32;
    cfg.chunk_overlap = 4;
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

async fn setup() -> (common::TestDb, Engine, Engine, Uuid, Vec<(String, Uuid)>) {
    let db = common::TestDb::start().await;
    let mut off_cfg = test_config();
    let mut on_cfg = stemmed_config();
    // The fixture needs 70 documents in one leaf. Set the cap here explicitly (the harness default
    // is 10_000) so the test states its own requirement instead of depending on a shared default,
    // and an over-cap ingest fails at the ingest that refused, not at the pool assertion.
    off_cfg.leaf_max_tokens = 100_000;
    on_cfg.leaf_max_tokens = 100_000;
    assert!(!off_cfg.lexical_stem, "the shipped default is OFF");
    assert!(on_cfg.lexical_stem, "STRATA_LEXICAL_STEM=true parses on");
    let off = engine(db.pool.clone(), off_cfg);
    let on = engine(db.pool.clone(), on_cfg);
    let (leaf, docs) = ingest_corpus(&off).await;
    // The fake embedder's vectors have no negative part, so this one is the only chunk at a
    // distance above 1 from any query: last in the exact scan, whatever order the rows are read in.
    let away = -1.0 / (DIM as f32).sqrt();
    let moved = sqlx::query("UPDATE chunks SET embedding = $1 WHERE document_id = $2")
        .bind(pgvector::Vector::from(vec![away; DIM]))
        .bind(doc_id(&docs, "plural"))
        .execute(&db.pool)
        .await
        .expect("move the plural's vector away");
    assert_eq!(moved.rows_affected(), 1, "the plural is one chunk");
    (db, off, on, leaf, docs)
}

fn doc_id(docs: &[(String, Uuid)], label: &str) -> Uuid {
    docs.iter()
        .find(|(l, _)| l.as_str() == label)
        .map(|(_, id)| *id)
        .expect("the corpus has the document")
}

fn order(resp: &QueryResponse) -> Vec<Uuid> {
    resp.results.iter().map(|r| r.chunk_id).collect()
}

#[tokio::test]
async fn the_stemmed_pool_contains_every_unstemmed_match_and_adds_the_plural() {
    let (db, off, on, leaf, docs) = setup().await;

    // --- (a) a cut pool: every unstemmed lexical match survives into the stemmed pool ----------
    let chunk_count: i64 = sqlx::query_scalar("SELECT count(*) FROM chunks WHERE store_id = $1")
        .bind(leaf)
        .fetch_one(&db.pool)
        .await
        .expect("chunk count");
    let corpus = usize::try_from(chunk_count).expect("non-negative chunk count");
    assert!(
        corpus > POOL,
        "the corpus ({corpus} chunks) must exceed CANDIDATES ({POOL}) so top_k={POOL} returns a \
         strict subset and the fused pool is actually cut"
    );

    let off_pool = off
        .query(tn(), &request(QUERY, leaf, POOL, POOL))
        .await
        .expect("simple query");
    let on_pool = on
        .query(tn(), &request(QUERY, leaf, POOL, POOL))
        .await
        .expect("stemmed query");
    let off_ids: HashSet<Uuid> = off_pool.results.iter().map(|r| r.chunk_id).collect();
    let on_ids: HashSet<Uuid> = on_pool.results.iter().map(|r| r.chunk_id).collect();
    // A chunk the simple engine reached through the unstemmed lexical tsquery carries a lexical
    // score; those are exactly the matches the stemmed list must not lose.
    let simple_lexical: HashSet<Uuid> = off_pool
        .results
        .iter()
        .filter(|r| r.scores.lexical.is_some())
        .map(|r| r.chunk_id)
        .collect();
    eprintln!(
        "lexical-stem cut pool: corpus={corpus} pool={POOL} simple_results={} \
         stemmed_results={} simple_lexical={}",
        off_pool.results.len(),
        on_pool.results.len(),
        simple_lexical.len()
    );
    assert_eq!(
        off_pool.results.len(),
        POOL,
        "the simple engine fills the whole fused pool from a corpus larger than it"
    );
    assert_eq!(
        on_pool.results.len(),
        POOL,
        "the stemmed engine fills the whole fused pool from a corpus larger than it"
    );
    assert!(
        !simple_lexical.is_empty(),
        "query {QUERY:?} must reach the exact-lexeme documents through the unstemmed list"
    );
    assert!(
        on_ids.is_superset(&simple_lexical),
        "query {QUERY:?}: every unstemmed lexical match must remain in the stemmed pool; missing {:?}",
        simple_lexical.difference(&on_ids).collect::<Vec<_>>()
    );
    // The stemmed list is active in the pool: it adds a chunk the simple pool lacks (the plural
    // only it matches) and, the pool being fixed at POOL, displaces a border filler. That real
    // non-containment is the cut; whole-set containment is deliberately not claimed.
    assert!(
        !on_ids.is_subset(&off_ids),
        "the stemmed pool must add a chunk the simple pool lacks (the plural 'cranes' document), \
         proving the stemmed list is fused and the pool is cut"
    );

    // --- (b) the plural/singular pair at a retrieval-sized budget -------------------------
    let singular = doc_id(&docs, "singular");
    let plural = doc_id(&docs, "plural");
    // `top_k = 12` is below the corpus and above the five exact-"crane" documents, so the simple
    // engine fills it with them (never the plural), while the stemmed engine's stem list lifts the
    // plural into the visible rows.
    let off_top = off
        .query(tn(), &request(QUERY, leaf, 12, 12))
        .await
        .expect("simple query");
    let on_top = on
        .query(tn(), &request(QUERY, leaf, 12, 12))
        .await
        .expect("stemmed query");
    let off_docs: Vec<Uuid> = off_top.results.iter().map(|r| r.document_id).collect();
    let on_docs: Vec<Uuid> = on_top.results.iter().map(|r| r.document_id).collect();
    eprintln!(
        "lexical-stem query {QUERY:?} top_k=12: simple documents={off_docs:?} \
         stemmed documents={on_docs:?}"
    );
    assert_eq!(off_top.results.len(), 12, "the simple budget is filled");
    assert_eq!(on_top.results.len(), 12, "the stemmed budget is filled");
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
        .query(tn(), &request(q, leaf, POOL, POOL))
        .await
        .expect("simple query");
    let on_first = on
        .query(tn(), &request(q, leaf, POOL, POOL))
        .await
        .expect("stemmed query");
    let on_second = on
        .query(tn(), &request(q, leaf, POOL, POOL))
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
