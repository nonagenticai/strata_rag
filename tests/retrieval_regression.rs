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

use strata_rag::db::search::{
    ChunkFilter, DEFAULT_EF_SEARCH, choose_dense_path, dense_search_path, fetch_chunks,
    leaf_set_chunks, lexical_search, lexical_stem_search,
};
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::query::QueryRequest;
use strata_rag::search::{CANDIDATES, LEXICAL_STEM_WEIGHT, RRF_K, rrf_weighted};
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

/// A corpus where the stem matters: one document says `crane` (singular), one `cranes` (plural).
/// The `simple` tsv (migration 0001) keeps the two lexemes apart; the `english` stemmed tsv
/// (migration 0027) does not.
async fn ingest_doc(engine: &Engine, leaf: Uuid, name: &str, text: &str) -> Uuid {
    let outcome = engine
        .ingest(tn(), leaf, name.to_string(), None, text)
        .await
        .expect("ingest");
    match outcome {
        strata_rag::ingest::IngestOutcome::Created(row)
        | strata_rag::ingest::IngestOutcome::Existing(row) => row.id,
    }
}

async fn stem_corpus(engine: &Engine) -> (Uuid, Uuid, Uuid) {
    let leaf = tree(engine, tn()).await;
    let singular = ingest_doc(
        engine,
        leaf,
        "singular.txt",
        "a crane lifts cargo at the dock",
    )
    .await;
    let plural = ingest_doc(
        engine,
        leaf,
        "plural.txt",
        "the cranes lift containers at the quay",
    )
    .await;
    (leaf, singular, plural)
}

/// The document ids behind a lexical result list (one fetch for the whole list).
async fn document_ids(
    pool: &sqlx::PgPool,
    hits: &[(Uuid, f32)],
) -> std::collections::HashSet<Uuid> {
    let ids: Vec<Uuid> = hits.iter().map(|(id, _)| *id).collect();
    fetch_chunks(pool, tn(), &ids)
        .await
        .expect("fetch")
        .into_iter()
        .map(|c| c.document_id)
        .collect()
}

/// The RRF order `search_groups_ef` should produce for one leaf, computed independently from the
/// exact same legs it fuses: the dense list (on the path the engine would choose), the unstemmed
/// lexical list, and, when `include_stem`, the English-stemmed list at `LEXICAL_STEM_WEIGHT`.
async fn fused_candidate_order(
    pool: &sqlx::PgPool,
    leaf: Uuid,
    q_vec: &[f32],
    query: &str,
    exact_max_chunks: u64,
    include_stem: bool,
) -> Vec<Uuid> {
    let limit = CANDIDATES as i64;
    let filter = ChunkFilter::default();
    let path = choose_dense_path(
        leaf_set_chunks(pool, tn(), &[leaf])
            .await
            .expect("chunk count"),
        exact_max_chunks,
    );
    let dense = dense_search_path(
        pool,
        tn(),
        &[leaf],
        q_vec,
        limit,
        &filter,
        DEFAULT_EF_SEARCH,
        path,
        0,
    )
    .await
    .expect("dense");
    let lexical = lexical_search(pool, tn(), &[leaf], query, limit, &filter)
        .await
        .expect("lexical");
    let ids = |v: &[(Uuid, f32)]| v.iter().map(|(id, _)| *id).collect::<Vec<Uuid>>();
    let mut lists = vec![ids(&dense), ids(&lexical)];
    let mut weights = vec![1.0f32, 1.0f32];
    if include_stem {
        let stem = lexical_stem_search(pool, tn(), &[leaf], query, limit, &filter)
            .await
            .expect("stemmed lexical");
        lists.push(ids(&stem));
        weights.push(LEXICAL_STEM_WEIGHT);
    }
    rrf_weighted(&lists, &weights, RRF_K)
        .expect("one weight per list")
        .into_iter()
        .map(|(id, _)| id)
        .collect()
}

/// (b) The stemmed list finds a document the unstemmed list misses: `cranes` matches only the
/// plural document under the `simple` tsv, but both documents under the English stemmer.
#[tokio::test]
async fn the_stemmed_lexical_list_finds_a_document_the_unstemmed_list_misses() {
    let db = common::TestDb::start().await;
    let engine = Engine::new(
        db.pool.clone(),
        strata_rag::inference::InferenceHandle::fake(),
        Arc::new(strata_rag::text::WhitespaceCounter),
        test_config(),
    );
    let (leaf, singular, plural) = stem_corpus(&engine).await;
    let limit = CANDIDATES as i64;
    let filter = ChunkFilter::default();

    let unstemmed = lexical_search(&db.pool, tn(), &[leaf], "cranes", limit, &filter)
        .await
        .expect("unstemmed");
    let stemmed = lexical_stem_search(&db.pool, tn(), &[leaf], "cranes", limit, &filter)
        .await
        .expect("stemmed");
    let unstemmed_docs = document_ids(&db.pool, &unstemmed).await;
    let stemmed_docs = document_ids(&db.pool, &stemmed).await;

    assert!(
        unstemmed_docs.contains(&plural),
        "the plural document matches the unstemmed tsv"
    );
    assert!(
        !unstemmed_docs.contains(&singular),
        "'cranes' must NOT match the singular 'crane' in the 'simple' tsv: {unstemmed_docs:?}"
    );
    assert!(
        stemmed_docs.contains(&singular),
        "the English stemmer makes 'cranes' find 'crane': {stemmed_docs:?}"
    );
    assert!(stemmed_docs.contains(&plural));
}

/// (a) With the flag off the engine returns exactly the pre-existing two-list (dense + unstemmed
/// lexical) RRF #1; with it on, the three-list RRF #1.
///
/// On this two-document corpus both fusions return the same #1 — the plural-crane chunk, because
/// the fake dense list returns every chunk regardless of topic and the unstemmed list also favours
/// the plural — so comparing off #1 to on #1 cannot prove the stemmed list was *fused*: a mutant
/// that computes the stemmed list but drops the `if let Some(stem)` block in `search_groups_ef`
/// still yields the same #1. The non-vacuous proof is therefore the STEM-ONLY match below: the
/// singular "crane" document has no `cranes` lexeme under the `simple` tsv, so the unstemmed list
/// cannot return it, and only the fused English-stemmed list can give it `scores.lexical`. We
/// assert that score is `Some` with the flag on and `None` with it off.
///
/// `rerank_candidates = 1` and `top_k = 1` isolate the flag's effect on the #1 itself; the
/// lexical-score check issues its own `top_k = 2` query so the stem-only chunk is inspectable.
#[tokio::test]
async fn flag_off_is_the_two_list_fusion_and_flag_on_fuses_the_stemmed_third_list() {
    let db = common::TestDb::start().await;
    let mut cfg = test_config();
    cfg.rerank_candidates = 1;
    let off = Engine::new(
        db.pool.clone(),
        strata_rag::inference::InferenceHandle::fake(),
        Arc::new(strata_rag::text::WhitespaceCounter),
        cfg.clone(),
    );
    let (leaf, singular, _plural) = stem_corpus(&off).await;
    let query = "cranes";
    let q_vec = off
        .inference(tn())
        .await
        .expect("inference")
        .embed_one(query.to_string())
        .await
        .expect("embed");

    let off_expected = fused_candidate_order(
        &db.pool,
        leaf,
        &q_vec,
        query,
        cfg.exact_scan_max_chunks,
        false,
    )
    .await;
    let off_resp = off
        .query(tn(), &request(query, leaf, 1))
        .await
        .expect("off query");
    assert_eq!(off_resp.results.len(), 1);
    assert_eq!(
        off_resp.results[0].chunk_id, off_expected[0],
        "flag off: dense + unstemmed lexical only, exactly today's fusion"
    );

    let mut on_cfg = cfg.clone();
    on_cfg.lexical_stem = true;
    let on = Engine::new(
        db.pool.clone(),
        strata_rag::inference::InferenceHandle::fake(),
        Arc::new(strata_rag::text::WhitespaceCounter),
        on_cfg,
    );
    let on_expected = fused_candidate_order(
        &db.pool,
        leaf,
        &q_vec,
        query,
        cfg.exact_scan_max_chunks,
        true,
    )
    .await;
    let on_resp = on
        .query(tn(), &request(query, leaf, 1))
        .await
        .expect("on query");
    assert_eq!(on_resp.results.len(), 1);
    assert_eq!(
        on_resp.results[0].chunk_id, on_expected[0],
        "flag on: the English-stemmed list is a third RRF list at LEXICAL_STEM_WEIGHT"
    );

    // The stemmed list carries a chunk the unstemmed list does not: this proves the stem SQL runs
    // and yields a different list. It does NOT prove that list was fused — the lexical-score check
    // below does.
    let unstemmed = lexical_search(
        &db.pool,
        tn(),
        &[leaf],
        query,
        CANDIDATES as i64,
        &ChunkFilter::default(),
    )
    .await
    .expect("unstemmed");
    let stemmed = lexical_stem_search(
        &db.pool,
        tn(),
        &[leaf],
        query,
        CANDIDATES as i64,
        &ChunkFilter::default(),
    )
    .await
    .expect("stemmed");
    let (unstemmed_n, stemmed_n) = (unstemmed.len(), stemmed.len());
    assert!(
        stemmed_n > unstemmed_n,
        "the stemmed list adds the singular-crane chunk (unstemmed {unstemmed_n}, stemmed {stemmed_n})"
    );

    // Non-vacuous FUSION criterion: a stem-only match. `singular` contains "crane" but not
    // "cranes", so the unstemmed `simple` tsv never returns it; the English-stemmed list does, and
    // `search_groups_ef` copies that list's score into `scores.lexical` when — and only when — it
    // fuses the list. The fake dense list returns every chunk, so the singular chunk can appear
    // without the stemmed list; it is the *lexical score* that proves the fusion ran. `top_k = 2`
    // fetches both single-chunk documents so the singular one is inspectable.
    let off_all = off
        .query(tn(), &request(query, leaf, 2))
        .await
        .expect("off query, both documents");
    let off_singular = off_all.results.iter().find(|r| r.document_id == singular);
    assert!(
        off_singular.and_then(|r| r.scores.lexical).is_none(),
        "flag off: 'cranes' is absent from the singular 'crane' chunk under the 'simple' tsv, so \
         the chunk must carry no lexical score (absent, or dense-only): {off_singular:?}"
    );

    let on_all = on
        .query(tn(), &request(query, leaf, 2))
        .await
        .expect("on query, both documents");
    let on_singular = on_all
        .results
        .iter()
        .find(|r| r.document_id == singular)
        .expect("flag on: the singular-crane document must be in the fused result");
    assert!(
        on_singular.scores.lexical.is_some(),
        "flag on: the singular 'crane' chunk's lexical score can only come from the fused English \
         stemmed list; a `None` here means the stemmed list was computed but not fused: {on_singular:?}"
    );
}
