//! Document title-embedding retrieval leg (migration 0036): ingest writes
//! `documents.title_embedding`, the title-dense list finds a document whose title vector matches
//! the query even when its chunk does not, and `backfill_titles` fills legacy NULL rows
//! idempotently.

mod common;

use std::sync::Arc;

use common::{TestDb, test_config, tn};

use pgvector::Vector;
use strata_rag::db::search::{ChunkFilter, title_dense_search};
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::inference::InferenceHandle;
use strata_rag::ingest::{IngestOutcome, title_embed_text};
use strata_rag::query::QueryRequest;
use strata_rag::vecmath::DIM;
use uuid::Uuid;

const QUERY: &str = "quasar beacon";

async fn tree() -> (Engine, TestDb, Uuid) {
    let db = TestDb::start().await;
    let engine = Engine::new(
        db.pool.clone(),
        InferenceHandle::fake(),
        Arc::new(strata_rag::text::WhitespaceCounter),
        test_config(),
    );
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
    let leaf = engine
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
        .id;
    (engine, db, leaf)
}

fn doc_id(out: IngestOutcome) -> Uuid {
    out.document().id
}

fn assert_close(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    for (a, b) in got.iter().zip(want) {
        assert!((a - b).abs() < 1e-4, "{a} vs {b}");
    }
}

#[tokio::test]
async fn ingest_writes_title_embedding_from_title_and_source() {
    let (engine, db, leaf) = tree().await;
    let doc = doc_id(
        engine
            .ingest(
                tn(),
                leaf,
                "notes/whale.md".to_string(),
                Some("Moby Dick".to_string()),
                "the white whale swam",
            )
            .await
            .expect("ingest"),
    );
    let stored: Option<Vector> =
        sqlx::query_scalar("SELECT title_embedding FROM documents WHERE id = $1")
            .bind(doc)
            .fetch_one(&db.pool)
            .await
            .expect("fetch title embedding");
    let stored = stored.expect("ingest stores a title embedding").to_vec();
    let text = title_embed_text(Some("Moby Dick"), "notes/whale.md").expect("title text");
    let want = InferenceHandle::fake()
        .embed_one(text)
        .await
        .expect("embed title");
    assert_close(&stored, &want);
}

#[tokio::test]
async fn title_dense_search_maps_a_match_to_its_lowest_ord_chunk_and_honours_filters() {
    let (engine, db, leaf) = tree().await;
    let bread = doc_id(
        engine
            .ingest(
                tn(),
                leaf,
                "bread.txt".to_string(),
                Some("Bread".to_string()),
                "banana bread recipe with butter and sugar",
            )
            .await
            .expect("ingest bread"),
    );
    let trail = doc_id(
        engine
            .ingest(
                tn(),
                leaf,
                "trail.txt".to_string(),
                Some("Trail".to_string()),
                "mountain trail weather forecast for the ridge",
            )
            .await
            .expect("ingest trail"),
    );
    // Control the title vectors directly: the stored auto title vectors do not match the query;
    // only `bread` matches `QUERY`, and `trail` is made orthogonal.
    sqlx::query("UPDATE documents SET title_embedding = NULL")
        .execute(&db.pool)
        .await
        .expect("clear title vectors");

    let inf = InferenceHandle::fake();
    let q_vec = inf.embed_one(QUERY.to_string()).await.expect("query embed");
    let leaves = [leaf];
    let before = title_dense_search(&db.pool, tn(), &leaves, &q_vec, 10, &ChunkFilter::default())
        .await
        .expect("title dense search before");
    assert!(before.is_empty(), "no title vectors match yet: {before:?}");

    let mut orth = vec![0.0f32; DIM];
    let zero = q_vec
        .iter()
        .position(|x| *x == 0.0)
        .expect("query vector has a zero coordinate");
    orth[zero] = 1.0;
    sqlx::query("UPDATE documents SET title_embedding = $1, source_id = 'web-1' WHERE id = $2")
        .bind(Vector::from(q_vec.clone()))
        .bind(bread)
        .execute(&db.pool)
        .await
        .expect("set bread title vector");
    sqlx::query("UPDATE documents SET title_embedding = $1, source_id = 'web-2' WHERE id = $2")
        .bind(Vector::from(orth))
        .bind(trail)
        .execute(&db.pool)
        .await
        .expect("set trail title vector");

    let first_chunk: Uuid =
        sqlx::query_scalar("SELECT id FROM chunks WHERE document_id = $1 ORDER BY ord, id LIMIT 1")
            .bind(bread)
            .fetch_one(&db.pool)
            .await
            .expect("lowest-ord chunk");

    let hits = title_dense_search(&db.pool, tn(), &leaves, &q_vec, 10, &ChunkFilter::default())
        .await
        .expect("title dense search");
    assert_eq!(hits.len(), 1, "only the matching title: {hits:?}");
    assert_eq!(hits[0].0, first_chunk);
    assert!(hits[0].1 > 0.99, "cosine similarity {}", hits[0].1);

    // The source_ids filter is applied: another source returns nothing.
    let filtered = ChunkFilter {
        source_ids: Some(vec!["web-2".to_string()]),
        ..ChunkFilter::default()
    };
    let none = title_dense_search(&db.pool, tn(), &leaves, &q_vec, 10, &filtered)
        .await
        .expect("filtered title dense search");
    assert!(
        none.is_empty(),
        "the source filter excludes bread: {none:?}"
    );
}

#[tokio::test]
async fn query_returns_a_document_only_the_title_dense_list_can_add() {
    let (engine, db, leaf) = tree().await;
    let filler = doc_id(
        engine
            .ingest(
                tn(),
                leaf,
                "filler.txt".to_string(),
                None,
                "unrelated filler text about a garden",
            )
            .await
            .expect("ingest filler"),
    );
    let bread = doc_id(
        engine
            .ingest(
                tn(),
                leaf,
                "bread.txt".to_string(),
                None,
                "banana bread recipe with butter and sugar",
            )
            .await
            .expect("ingest bread"),
    );
    let inf = InferenceHandle::fake();
    let q_vec = inf.embed_one(QUERY.to_string()).await.expect("query embed");
    let mut orth = vec![0.0f32; DIM];
    let zero = q_vec
        .iter()
        .position(|x| *x == 0.0)
        .expect("query vector has a zero coordinate");
    orth[zero] = 1.0;
    // No title vectors yet; the filler chunk is closest to the query, the bread chunk orthogonal.
    sqlx::query("UPDATE documents SET title_embedding = NULL")
        .execute(&db.pool)
        .await
        .expect("clear title vectors");
    sqlx::query("UPDATE chunks SET embedding = $1 WHERE document_id = $2")
        .bind(Vector::from(q_vec.clone()))
        .bind(filler)
        .execute(&db.pool)
        .await
        .expect("set filler chunk vector");
    sqlx::query("UPDATE chunks SET embedding = $1 WHERE document_id = $2")
        .bind(Vector::from(orth))
        .bind(bread)
        .execute(&db.pool)
        .await
        .expect("set bread chunk vector");

    let request = || {
        let mut r = QueryRequest::new(QUERY);
        r.leaf_ids = Some(vec![leaf]);
        r.top_k = 1;
        r.rerank_candidates = Some(1);
        r.max_chunks_per_document = 0;
        r
    };
    let before = engine.query(tn(), &request()).await.expect("query before");
    assert_eq!(
        before.results.len(),
        1,
        "one fused candidate is fetched: {:?}",
        before.results
    );
    assert_eq!(
        before.results[0].document_id, filler,
        "the chunk-dense list reaches only the filler document"
    );

    sqlx::query("UPDATE documents SET title_embedding = $1 WHERE id = $2")
        .bind(Vector::from(q_vec))
        .bind(bread)
        .execute(&db.pool)
        .await
        .expect("set bread title vector");

    let after = engine.query(tn(), &request()).await.expect("query after");
    assert_eq!(after.results.len(), 1, "{:?}", after.results);
    assert_eq!(
        after.results[0].document_id, bread,
        "the title-dense list lifts the bread document above the chunk-dense hit"
    );
    assert!(
        after.results[0].scores.lexical.is_some(),
        "the title-dense score is reported like the title lexical list"
    );
}

#[tokio::test]
async fn backfill_titles_fills_null_rows_and_is_idempotent() {
    let (engine, db, leaf) = tree().await;
    engine
        .ingest(
            tn(),
            leaf,
            "notes/alpha.md".to_string(),
            Some("Alpha Notes".to_string()),
            "alpha content",
        )
        .await
        .expect("ingest alpha");
    engine
        .ingest(
            tn(),
            leaf,
            "notes/beta.md".to_string(),
            None,
            "beta content",
        )
        .await
        .expect("ingest beta");
    // Simulate documents ingested before migration 0036.
    sqlx::query("UPDATE documents SET title_embedding = NULL")
        .execute(&db.pool)
        .await
        .expect("clear title vectors");

    let first = engine
        .backfill_titles(tn(), None, 1)
        .await
        .expect("backfill");
    assert_eq!(first.documents, 2);
    assert_eq!(first.stores, 1);
    assert_eq!(first.skipped, 0);
    let rows: Vec<(String, Option<String>, Option<Vector>)> =
        sqlx::query_as("SELECT source, title, title_embedding FROM documents ORDER BY id")
            .fetch_all(&db.pool)
            .await
            .expect("read backfilled rows");
    assert_eq!(rows.len(), 2);
    for (source, title, vec) in &rows {
        let text = title_embed_text(title.as_deref(), source).expect("title text");
        let want = InferenceHandle::fake()
            .embed_one(text)
            .await
            .expect("embed title");
        let got = vec.as_ref().expect("title embedding written").to_vec();
        assert_close(&got, &want);
    }

    let second = engine
        .backfill_titles(tn(), Some(leaf), 8)
        .await
        .expect("second backfill");
    assert_eq!(
        second.documents, 0,
        "only NULL title embeddings are touched"
    );
    assert_eq!(second.stores, 0);
    assert_eq!(second.skipped, 0);
}

#[tokio::test]
async fn backfill_profiles_writes_halfvec_profile_and_refresh_is_idempotent() {
    let (engine, db, leaf) = tree().await;
    engine
        .ingest(
            tn(),
            leaf,
            "notes/profile.md".to_string(),
            Some("Profile One".to_string()),
            "alpha profile content about a quasar beacon",
        )
        .await
        .expect("ingest");
    // Simulate a document ingested before ingest wrote profile vectors.
    sqlx::query("UPDATE documents SET profile_text = NULL, profile_embedding = NULL")
        .execute(&db.pool)
        .await
        .expect("clear profile vectors");
    let first = engine
        .backfill_profiles(tn(), Some(leaf), 8, false)
        .await
        .expect("backfill profiles");
    assert_eq!(first.documents, 1);
    let stored: bool =
        sqlx::query_scalar("SELECT profile_embedding IS NOT NULL FROM documents LIMIT 1")
            .fetch_one(&db.pool)
            .await
            .expect("read profile embedding flag");
    assert!(stored, "profile vector written");
    let second = engine
        .backfill_profiles(tn(), Some(leaf), 8, false)
        .await
        .expect("second backfill");
    assert_eq!(second.documents, 0, "a current profile is not touched");
    let refreshed = engine
        .backfill_profiles(tn(), Some(leaf), 8, true)
        .await
        .expect("refresh profiles");
    assert_eq!(refreshed.documents, 1);
}

#[tokio::test]
async fn backfill_profiles_repairs_a_profile_of_an_earlier_title_or_label() {
    let (engine, db, leaf) = tree().await;
    for (source, title) in [("a.md", "Alpha"), ("b.md", "Beta"), ("c.md", "Gamma")] {
        engine
            .ingest(
                tn(),
                leaf,
                source.to_string(),
                Some(title.to_string()),
                &format!("{title} content"),
            )
            .await
            .expect("ingest");
    }
    // What a rename left behind before ingest embedded the new title.
    sqlx::query(
        "UPDATE documents SET title = CASE source WHEN 'a.md' THEN 'Renamed' ELSE title END, \
         source = CASE source WHEN 'b.md' THEN 'moved.md' ELSE source END",
    )
    .execute(&db.pool)
    .await
    .expect("rename behind the ingest's back");
    let first = engine
        .backfill_profiles(tn(), None, 2, false)
        .await
        .expect("repair");
    assert_eq!(
        (first.documents, first.stores),
        (2, 1),
        "only the stale two"
    );
    let mut texts: Vec<String> = sqlx::query_scalar("SELECT profile_text FROM documents")
        .fetch_all(&db.pool)
        .await
        .expect("profile texts");
    texts.sort();
    assert_eq!(
        texts,
        [
            "Beta\nmoved.md\nBeta content",
            "Gamma\nc.md\nGamma content",
            "Renamed\na.md\nAlpha content"
        ]
    );
    let again = engine
        .backfill_profiles(tn(), None, 2, false)
        .await
        .expect("second run");
    assert_eq!(again.documents, 0);
}
