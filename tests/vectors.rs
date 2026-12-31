//! Exact nearest-document search and the compact vector table (migration 0040).
//!
//! Every fixture vector is a point on a circle in the first two dimensions, given by its angle in
//! degrees, so the right order and the similarity (the cosine of the difference) are known without
//! a second implementation of the search.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use common::{TestDb, other, test_engine, tn};
use pgvector::Vector;
use serde_json::json;
use sqlx::PgPool;
use strata_rag::Tenant;
use strata_rag::db::search::ChunkFilter;
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::db::vectors::{
    ChunkVectorReport, backfill_chunk_vectors, nearest_documents, nearest_titles_and_profiles,
};
use strata_rag::engine::Engine;
use strata_rag::funnel::DocumentHit;
use strata_rag::vecmath::DIM;
use uuid::Uuid;

/// Longer than any search here takes.
const SOON: Duration = Duration::from_secs(30);

fn at(degrees: f32) -> Vec<f32> {
    let mut v = vec![0.0; DIM];
    v[0] = degrees.to_radians().cos();
    v[1] = degrees.to_radians().sin();
    v
}

async fn leaf(engine: &Engine, tenant: Tenant, name: &str) -> Uuid {
    engine
        .create_store(
            tenant,
            NewStore {
                parent_id: None,
                kind: StoreKind::Leaf,
                name: name.to_string(),
                description: format!("{name} store"),
            },
        )
        .await
        .unwrap()
        .id
}

/// A document with one chunk per angle. Returns its id and its chunks' ids.
async fn document(pool: &PgPool, leaf: Uuid, source: &str, angles: &[f32]) -> (Uuid, Vec<Uuid>) {
    let document = Uuid::now_v7();
    let mut tx = pool.begin().await.unwrap();
    sqlx::query(
        "INSERT INTO documents (id, store_id, source, source_id, metadata, content_hash, token_count) \
         VALUES ($1, $2, $3, $3 || '-id', jsonb_build_object('kind', $3), $4, 1)",
    )
    .bind(document)
    .bind(leaf)
    .bind(source)
    .bind(document.as_bytes().to_vec())
    .execute(&mut *tx)
    .await
    .unwrap();
    let mut chunks = Vec::new();
    for (ord, angle) in angles.iter().enumerate() {
        let chunk = Uuid::now_v7();
        sqlx::query(
            "INSERT INTO chunks (id, document_id, store_id, ord, text, token_count, embedding) \
             VALUES ($1, $2, $3, $4, 'text', 1, $5)",
        )
        .bind(chunk)
        .bind(document)
        .bind(leaf)
        .bind(ord as i32)
        .bind(Vector::from(at(*angle)))
        .execute(&mut *tx)
        .await
        .unwrap();
        chunks.push(chunk);
    }
    tx.commit().await.unwrap();
    (document, chunks)
}

/// The database as an upgrade finds it: chunks from before migration 0040, nothing copied.
async fn forget_vectors(pool: &PgPool) {
    sqlx::raw_sql("TRUNCATE chunk_vectors, chunk_vectors_complete")
        .execute(pool)
        .await
        .unwrap();
}

async fn is_complete(pool: &PgPool) -> bool {
    sqlx::query_scalar("SELECT EXISTS (SELECT 1 FROM chunk_vectors_complete)")
        .fetch_one(pool)
        .await
        .unwrap()
}

/// (chunks without a vector, vectors that differ from their chunk, vectors in all)
async fn state(pool: &PgPool) -> (i64, i64, i64) {
    sqlx::query_as(
        "SELECT count(*) FILTER (WHERE v.chunk_id IS NULL), \
                count(*) FILTER (WHERE v.embedding <> c.embedding::halfvec(1024) \
                                    OR v.store_id <> c.store_id OR v.document_id <> c.document_id), \
                (SELECT count(*) FROM chunk_vectors) \
         FROM chunks c LEFT JOIN chunk_vectors v ON v.chunk_id = c.id",
    )
    .fetch_one(pool)
    .await
    .unwrap()
}

async fn search(pool: &PgPool, leaves: &[Uuid], angle: f32, depth: usize) -> Vec<DocumentHit> {
    let filter = ChunkFilter::default();
    nearest_documents(pool, tn(), leaves, &[at(angle)], depth, &filter, SOON)
        .await
        .unwrap()
        .remove(0)
}

fn ids(hits: &[DocumentHit]) -> Vec<Uuid> {
    hits.iter().map(|h| h.document).collect()
}

fn assert_similar(got: f32, degrees: f32) {
    let want = degrees.to_radians().cos();
    assert!((got - want).abs() < 1e-3, "{got} instead of {want}");
}

#[tokio::test]
async fn each_query_gets_the_documents_ordered_by_their_best_chunk() {
    let (engine, _db) = test_engine().await;
    let l = leaf(&engine, tn(), "l").await;
    let (a, a_chunks) = document(&engine.pool, l, "a", &[80.0, 10.0]).await;
    let (b, b_chunks) = document(&engine.pool, l, "b", &[20.0, 60.0]).await;
    let (c, c_chunks) = document(&engine.pool, l, "c", &[40.0]).await;

    let lists = nearest_documents(
        &engine.pool,
        tn(),
        &[l],
        &[at(0.0), at(90.0)],
        10,
        &ChunkFilter::default(),
        SOON,
    )
    .await
    .unwrap();

    assert_eq!(lists.len(), 2);
    assert_eq!(ids(&lists[0]), [a, b, c]);
    let chunks: Vec<_> = lists[0].iter().map(|h| h.chunk.unwrap()).collect();
    assert_eq!(chunks, [a_chunks[1], b_chunks[0], c_chunks[0]]);
    for (hit, angle) in lists[0].iter().zip([10.0, 20.0, 40.0]) {
        assert_similar(hit.score, angle);
    }
    assert_eq!(ids(&lists[1]), [a, b, c]);
    let chunks: Vec<_> = lists[1].iter().map(|h| h.chunk.unwrap()).collect();
    assert_eq!(chunks, [a_chunks[0], b_chunks[1], c_chunks[0]]);
    for (hit, angle) in lists[1].iter().zip([10.0, 30.0, 50.0]) {
        assert_similar(hit.score, angle);
    }
    assert_eq!(ids(&search(&engine.pool, &[l], 0.0, 2).await), [a, b]);
    assert!(search(&engine.pool, &[l], 0.0, 0).await.is_empty());
}

#[tokio::test]
async fn equal_similarities_are_ordered_by_document_id_and_a_zero_vector_finds_nothing() {
    let (engine, _db) = test_engine().await;
    let l = leaf(&engine, tn(), "l").await;
    let mut same = Vec::new();
    for _ in 0..6 {
        same.push(document(&engine.pool, l, "s", &[30.0, 30.0]).await);
    }
    // its cosine is NaN, which Postgres orders above every number
    let (zero, _) = document(&engine.pool, l, "zero", &[0.0]).await;
    sqlx::query("UPDATE chunks SET embedding = $1 WHERE document_id = $2")
        .bind(Vector::from(vec![0.0; DIM]))
        .bind(zero)
        .execute(&engine.pool)
        .await
        .unwrap();
    same.sort();
    let hits = search(&engine.pool, &[l], 0.0, 4).await;
    let want: Vec<Uuid> = same.iter().take(4).map(|d| d.0).collect();
    assert_eq!(ids(&hits), want);
    for (hit, (_, chunks)) in hits.iter().zip(&same) {
        assert_eq!(hit.chunk, chunks.iter().min().copied());
    }
    assert_eq!(search(&engine.pool, &[l], 0.0, 100).await.len(), 6);
    let none = nearest_documents(
        &engine.pool,
        tn(),
        &[l],
        &[vec![0.0; DIM]],
        5,
        &ChunkFilter::default(),
        SOON,
    )
    .await
    .unwrap();
    assert_eq!(none, [Vec::new()]);
}

#[tokio::test]
async fn only_the_callers_readable_leaves_are_searched() {
    let (engine, _db) = test_engine().await;
    let mine = leaf(&engine, tn(), "mine").await;
    let unread = leaf(&engine, tn(), "unread").await;
    let theirs = leaf(&engine, other(), "theirs").await;
    let (near, _) = document(&engine.pool, mine, "m", &[50.0]).await;
    document(&engine.pool, unread, "u", &[1.0]).await;
    document(&engine.pool, theirs, "t", &[0.0]).await;
    let hits = search(&engine.pool, &[mine, theirs], 0.0, 10).await;
    assert_eq!(ids(&hits), [near]);
    assert!(search(&engine.pool, &[theirs], 0.0, 10).await.is_empty());
    assert!(search(&engine.pool, &[], 0.0, 10).await.is_empty());
}

#[tokio::test]
async fn a_filtered_search_still_reaches_its_full_depth() {
    let (engine, _db) = test_engine().await;
    let l = leaf(&engine, tn(), "l").await;
    // the 40 nearest documents do not match
    for i in 0..40 {
        document(&engine.pool, l, "near", &[i as f32 / 10.0]).await;
    }
    let mut far = Vec::new();
    for i in 0..12 {
        far.push(document(&engine.pool, l, "far", &[40.0 + i as f32]).await);
    }
    let want: Vec<Uuid> = far.iter().take(10).map(|d| d.0).collect();
    for filter in [
        ChunkFilter {
            sources: Some(vec!["far".into()]),
            ..Default::default()
        },
        ChunkFilter {
            source_ids: Some(vec!["far-id".into()]),
            ..Default::default()
        },
        ChunkFilter {
            metadata: Some(json!({"kind": "far"})),
            ..Default::default()
        },
    ] {
        let lists = nearest_documents(&engine.pool, tn(), &[l], &[at(0.0)], 10, &filter, SOON)
            .await
            .unwrap();
        assert_eq!(ids(&lists[0]), want, "{filter:?}");
    }
    let without_the_first = ChunkFilter {
        sources: Some(vec!["far".into()]),
        exclude_chunks: far[0].1.clone(),
        ..Default::default()
    };
    let lists = nearest_documents(
        &engine.pool,
        tn(),
        &[l],
        &[at(0.0)],
        10,
        &without_the_first,
        SOON,
    )
    .await
    .unwrap();
    assert_eq!(lists[0][0].document, far[1].0);
    assert_eq!(lists[0].len(), 10);
}

/// Scans of (`chunk_vectors` as a whole, its index on `store_id`) that Postgres has counted.
async fn scans(pool: &PgPool) -> (i64, i64) {
    sqlx::query_as(
        "SELECT seq_scan, (SELECT idx_scan FROM pg_stat_user_indexes \
                           WHERE indexrelname = 'chunk_vectors_store_idx') \
         FROM pg_stat_user_tables WHERE relname = 'chunk_vectors'",
    )
    .fetch_one(pool)
    .await
    .unwrap()
}

/// Searches `leaves` and returns the scans that took. Postgres reports a session's counts at the
/// latest when it ends, so the search gets a pool of its own.
async fn scans_of(db: &TestDb, leaves: &[Uuid]) -> (i64, i64) {
    let before = scans(&db.pool).await;
    let own = PgPool::connect(&db.url).await.unwrap();
    assert!(!search(&own, leaves, 0.0, 10).await.is_empty());
    own.close().await;
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let after = scans(&db.pool).await;
        if after != before {
            return (after.0 - before.0, after.1 - before.1);
        }
        assert!(Instant::now() < deadline, "the search was never counted");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[tokio::test]
async fn a_small_leaf_is_read_through_the_store_index_and_the_whole_corpus_by_one_scan() {
    let (engine, db) = test_engine().await;
    let small = leaf(&engine, tn(), "small").await;
    let big = leaf(&engine, tn(), "big").await;
    document(&engine.pool, small, "s", &[10.0]).await;
    let angles: Vec<f32> = (0..3_000).map(|i| i as f32 / 50.0).collect();
    document(&engine.pool, big, "b", &angles).await;
    sqlx::raw_sql("VACUUM (ANALYZE) chunk_vectors")
        .execute(&db.pool)
        .await
        .unwrap();
    let (seq, index) = scans_of(&db, &[small]).await;
    assert_eq!(seq, 0);
    assert!(index > 0);
    let (seq, index) = scans_of(&db, &[small, big]).await;
    assert!(seq > 0);
    assert_eq!(index, 0);
}

#[tokio::test]
async fn every_writer_of_chunks_keeps_the_vectors() {
    let (engine, _db) = test_engine().await;
    let pool = &engine.pool;
    assert!(
        is_complete(pool).await,
        "a new database has nothing to copy"
    );
    let l = leaf(&engine, tn(), "l").await;
    let gone = leaf(&engine, tn(), "gone").await;
    let (a, _) = document(pool, l, "a", &[10.0, 20.0]).await;
    let (b, _) = document(pool, l, "b", &[30.0]).await;
    document(pool, gone, "c", &[40.0]).await;
    assert_eq!(state(pool).await, (0, 0, 4));

    sqlx::query("UPDATE chunks SET embedding = $1 WHERE document_id = $2")
        .bind(Vector::from(at(5.0)))
        .bind(b)
        .execute(pool)
        .await
        .unwrap();
    assert_eq!(state(pool).await, (0, 0, 4));
    assert_eq!(ids(&search(pool, &[l], 5.0, 10).await), [b, a]);

    sqlx::query("DELETE FROM documents WHERE id = $1")
        .bind(a)
        .execute(pool)
        .await
        .unwrap();
    sqlx::query("DELETE FROM stores WHERE id = $1")
        .bind(gone)
        .execute(pool)
        .await
        .unwrap();
    assert_eq!(state(pool).await, (0, 0, 1));
}

#[tokio::test]
async fn results_are_equal_before_and_after_the_backfill() {
    let (engine, _db) = test_engine().await;
    let pool = &engine.pool;
    let l = leaf(&engine, tn(), "l").await;
    let m = leaf(&engine, tn(), "m").await;
    for i in 0..30 {
        let near = 3.0 * i as f32;
        let leaf = if i % 3 == 0 { l } else { m };
        document(pool, leaf, "d", &[near, near + 1.0, 80.0]).await;
    }
    forget_vectors(pool).await;
    let before = (
        search(pool, &[l, m], 33.3, 20).await,
        search(pool, &[l], 80.0, 20).await,
    );
    assert_eq!(before.0.len(), 20);
    assert_eq!(before.1.len(), 10);

    let report = backfill_chunk_vectors(pool, 7).await.unwrap();
    assert_eq!(
        report,
        ChunkVectorReport {
            copied: 90,
            chunks: 90
        }
    );
    assert!(is_complete(pool).await);
    assert_eq!(state(pool).await, (0, 0, 90));
    let after = (
        search(pool, &[l, m], 33.3, 20).await,
        search(pool, &[l], 80.0, 20).await,
    );
    assert_eq!(after, before);

    let again = backfill_chunk_vectors(pool, 7).await.unwrap();
    assert_eq!(again.copied, 0);
}

#[tokio::test]
async fn a_backfill_goes_on_where_the_last_one_stopped() {
    let (engine, _db) = test_engine().await;
    let pool = &engine.pool;
    let l = leaf(&engine, tn(), "l").await;
    document(pool, l, "a", &[1.0, 2.0, 3.0, 4.0, 5.0]).await;
    sqlx::raw_sql(
        "DELETE FROM chunk_vectors WHERE chunk_id IN (SELECT id FROM chunks WHERE ord > 1); \
         DELETE FROM chunk_vectors_complete",
    )
    .execute(pool)
    .await
    .unwrap();
    let report = backfill_chunk_vectors(pool, 100).await.unwrap();
    assert_eq!(
        report,
        ChunkVectorReport {
            copied: 3,
            chunks: 5
        }
    );
    assert_eq!(state(pool).await, (0, 0, 5));
    assert!(backfill_chunk_vectors(pool, 0).await.is_err());
}

/// The backfill must not wait for a writer (it could deadlock with it) and not finish without the
/// chunk that the writer holds.
#[tokio::test]
async fn a_chunk_held_by_a_writer_is_copied_after_the_writer_ends() {
    let (engine, _db) = test_engine().await;
    let pool = &engine.pool;
    let l = leaf(&engine, tn(), "l").await;
    let (_, chunks) = document(pool, l, "a", &[1.0, 2.0, 3.0]).await;
    forget_vectors(pool).await;
    let mut writer = pool.begin().await.unwrap();
    // a lock without a new vector, so only the backfill can bring it
    sqlx::query("SELECT 1 FROM chunks WHERE id = $1 FOR UPDATE")
        .bind(chunks[1])
        .execute(&mut *writer)
        .await
        .unwrap();
    let backfill = tokio::spawn({
        let pool = pool.clone();
        async move { backfill_chunk_vectors(&pool, 10).await }
    });
    let deadline = Instant::now() + Duration::from_secs(15);
    while state(pool).await.0 > 1 {
        assert!(Instant::now() < deadline, "the free chunks were not copied");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(!is_complete(pool).await);
    writer.commit().await.unwrap();
    assert_eq!(backfill.await.unwrap().unwrap().copied, 3);
    assert_eq!(state(pool).await, (0, 0, 3));
    assert!(is_complete(pool).await);
}

#[tokio::test]
async fn writes_during_the_backfill_leave_no_gap_and_no_stale_vector() {
    let (engine, _db) = test_engine().await;
    let pool = &engine.pool;
    let l = leaf(&engine, tn(), "l").await;
    let mut documents = Vec::new();
    for i in 0..60 {
        documents.push(
            document(pool, l, "old", &[i as f32, i as f32 + 0.5])
                .await
                .0,
        );
    }
    forget_vectors(pool).await;
    let stop = Arc::new(AtomicBool::new(false));
    let writer = tokio::spawn({
        let (pool, stop) = (pool.clone(), Arc::clone(&stop));
        async move {
            for (i, id) in documents.iter().cycle().enumerate() {
                if stop.load(Ordering::SeqCst) {
                    return i;
                }
                if i % 10 == 9 {
                    sqlx::query("DELETE FROM documents WHERE id = $1")
                        .bind(id)
                        .execute(&pool)
                        .await
                        .unwrap();
                    document(&pool, l, "new", &[70.0]).await;
                } else {
                    sqlx::query("UPDATE chunks SET embedding = $1 WHERE document_id = $2")
                        .bind(Vector::from(at(i as f32 % 90.0)))
                        .bind(id)
                        .execute(&pool)
                        .await
                        .unwrap();
                }
            }
            unreachable!("the cycle has no end")
        }
    });
    backfill_chunk_vectors(pool, 3).await.unwrap();
    stop.store(true, Ordering::SeqCst);
    assert!(writer.await.unwrap() > 0);
    let (missing, stale, vectors) = state(pool).await;
    assert_eq!((missing, stale), (0, 0));
    let chunks: i64 = sqlx::query_scalar("SELECT count(*) FROM chunks")
        .fetch_one(pool)
        .await
        .unwrap();
    assert_eq!(vectors, chunks, "a vector without its chunk");
}

#[tokio::test]
async fn titles_and_profiles_are_separate_lists_and_skip_missing_vectors() {
    let (engine, _db) = test_engine().await;
    let pool = &engine.pool;
    let l = leaf(&engine, tn(), "l").await;
    let mut documents = Vec::new();
    for (source, title, profile) in [
        ("x", Some(10.0), Some(60.0)),
        ("x", Some(30.0), None),
        ("y", None, Some(20.0)),
        ("y", Some(5.0), Some(40.0)),
    ] {
        let (id, _) = document(pool, l, source, &[0.0]).await;
        sqlx::query(
            "UPDATE documents SET title_embedding = $1, profile_embedding = $2::vector::halfvec(1024) \
             WHERE id = $3",
        )
        .bind(title.map(|a| Vector::from(at(a))))
        .bind(profile.map(|a| Vector::from(at(a))))
        .bind(id)
        .execute(pool)
        .await
        .unwrap();
        documents.push(id);
    }
    let d = &documents;
    let all = ChunkFilter::default();
    let queries = [at(0.0), at(90.0)];
    let hits = nearest_titles_and_profiles(pool, tn(), &[l], &queries, 10, &all, SOON)
        .await
        .unwrap();
    assert_eq!(ids(&hits.titles[0]), [d[3], d[0], d[1]]);
    assert_eq!(ids(&hits.titles[1]), [d[1], d[0], d[3]]);
    assert_eq!(ids(&hits.profiles[0]), [d[2], d[3], d[0]]);
    assert_eq!(ids(&hits.profiles[1]), [d[0], d[3], d[2]]);
    assert_similar(hits.titles[0][0].score, 5.0);
    assert_similar(hits.profiles[1][0].score, 30.0);
    assert!(hits.titles[0].iter().all(|h| h.chunk.is_none()));

    let only_x = ChunkFilter {
        sources: Some(vec!["x".into()]),
        ..Default::default()
    };
    let hits = nearest_titles_and_profiles(pool, tn(), &[l], &queries[..1], 1, &only_x, SOON)
        .await
        .unwrap();
    assert_eq!(ids(&hits.titles[0]), [d[0]]);
    assert_eq!(ids(&hits.profiles[0]), [d[0]]);

    let hits = nearest_titles_and_profiles(pool, other(), &[l], &queries, 10, &all, SOON)
        .await
        .unwrap();
    assert_eq!(hits.titles, [Vec::new(), Vec::new()]);
    assert_eq!(hits.profiles, [Vec::new(), Vec::new()]);
}
