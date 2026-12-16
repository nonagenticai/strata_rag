//! Knowledge-graph builder: deterministic entity extraction, extraction/statistics/analytics job
//! lifecycle, tenant isolation, stale-job interruption and resumability.

mod common;

use std::time::Duration;

use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::graph::{GraphJob, extract_entities};
use strata_rag::ingest::IngestOutcome;
use uuid::Uuid;

use common::{other, test_engine, tn};

async fn ingest_doc(engine: &Engine, leaf: Uuid, name: &str, title: &str, text: &str) -> Uuid {
    match engine
        .ingest(
            tn(),
            leaf,
            format!("{name}.txt"),
            Some(title.to_string()),
            text,
        )
        .await
        .expect("ingest")
    {
        IngestOutcome::Created(doc) | IngestOutcome::Existing(doc) => doc.id,
    }
}

async fn leaf_with_docs(engine: &Engine) -> Uuid {
    let root = engine
        .create_store(
            tn(),
            NewStore {
                parent_id: None,
                kind: StoreKind::Router,
                name: "graph-root".to_string(),
                description: "graph root".to_string(),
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
                name: "graph-leaf".to_string(),
                description: "graph leaf".to_string(),
            },
        )
        .await
        .expect("leaf")
        .id;
    ingest_doc(
        engine,
        leaf,
        "whale",
        "Whale (film)",
        "Glacier-7 and GPT-4 track the White Whale Whale for alice@example.com.",
    )
    .await;
    ingest_doc(
        engine,
        leaf,
        "glacier",
        "Glacier",
        "Glacier-7 and GPT-4 study Whale Whale migration.",
    )
    .await;
    ingest_doc(
        engine,
        leaf,
        "untitled",
        "Untitled",
        "notes about drafts and files",
    )
    .await;
    leaf
}

async fn wait_job(engine: &Engine, store: Uuid, job: Uuid) -> GraphJob {
    for _ in 0..1500 {
        let current = engine.graph_job(tn(), store, job).await.expect("graph job");
        if current.state != "running" && current.state != "queued" {
            return current;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("graph job {job} never left running");
}

#[test]
fn entity_extraction_is_deterministic_and_filters_noise() {
    let text =
        "Glacier-7 and GPT-4 track the White Whale Whale for alice@example.com. #12345 issue.";
    let first = extract_entities(Some("Whale (film)"), text);
    let second = extract_entities(Some("Whale (film)"), text);
    assert_eq!(first, second, "deterministic order and weights");
    let find = |norm: &str| first.iter().find(|(n, _)| n == norm).map(|(_, w)| *w);
    assert_eq!(find("whale"), Some(2.0), "title entity: {first:?}");
    assert_eq!(find("glacier-7"), Some(2.0), "identifier: {first:?}");
    assert_eq!(find("gpt-4"), Some(2.0), "identifier: {first:?}");
    assert_eq!(find("alice@example.com"), Some(2.0), "email: {first:?}");
    assert_eq!(find("#12345"), Some(2.0), "hash id: {first:?}");
    assert!(first.len() <= 20, "entity cap: {}", first.len());
    for pair in first.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        assert!(
            a.1 > b.1 || (a.1 == b.1 && a.0 < b.0),
            "sorted by weight then name: {first:?}"
        );
    }
    let filename = extract_entities(Some("report.md"), "Notes");
    assert!(!filename.iter().any(|(n, _)| n == "report.md"));
    let generic = extract_entities(Some("Untitled"), "Nothing here");
    assert!(!generic.iter().any(|(n, _)| n == "untitled"));
    let short = extract_entities(Some("A"), "noise");
    assert!(!short.iter().any(|(n, _)| n == "a"));
}

#[tokio::test]
async fn builds_entities_stats_and_analytics_with_tenant_isolation() {
    let (engine, _db) = test_engine().await;
    let leaf = leaf_with_docs(&engine).await;

    // Another tenant's tree and document must never be extracted by this tenant's job.
    let other_root = engine
        .create_store(
            other(),
            NewStore {
                parent_id: None,
                kind: StoreKind::Router,
                name: "other-root".to_string(),
                description: "other root".to_string(),
            },
        )
        .await
        .expect("other root")
        .id;
    let other_leaf = engine
        .create_store(
            other(),
            NewStore {
                parent_id: Some(other_root),
                kind: StoreKind::Leaf,
                name: "other-leaf".to_string(),
                description: "other leaf".to_string(),
            },
        )
        .await
        .expect("other leaf")
        .id;
    let _ = engine
        .ingest(
            other(),
            other_leaf,
            "secret.txt".to_string(),
            Some("Secret".to_string()),
            "Secret-999 token",
        )
        .await
        .expect("other ingest");

    let started = engine.start_graph(tn(), leaf).await.expect("start graph");
    assert_eq!(started.store_id, leaf);
    assert_eq!(started.state, "running");
    assert_eq!(started.phase, "extract");
    assert_eq!(started.documents_total, 3);
    assert_eq!(started.documents_done, 0);
    let job_id = started.id;
    let done = wait_job(&engine, leaf, job_id).await;
    assert_eq!(done.state, "done", "{done:?}");
    assert_eq!(done.phase, "done");
    assert_eq!(done.error, None);
    assert_eq!(done.documents_done, 3);
    assert!(done.last_document_id.is_some());
    assert!(done.entities_total > 0, "{done:?}");
    assert!(done.edges_total > 0, "{done:?}");
    assert!(done.communities_total > 0, "{done:?}");

    let whale_doc: Uuid =
        sqlx::query_scalar("SELECT id FROM documents WHERE store_id = $1 AND title = $2")
            .bind(leaf)
            .bind("Whale (film)")
            .fetch_one(&engine.pool)
            .await
            .expect("whale doc");
    let whale: Option<(Uuid, i64, f32)> =
        sqlx::query_as("SELECT id, doc_freq, idf FROM entities WHERE tenant = $1 AND norm = $2")
            .bind(tn().id())
            .bind("whale")
            .fetch_optional(&engine.pool)
            .await
            .expect("whale entity");
    let (whale_id, whale_df, whale_idf) = whale.expect("title entity 'whale' stored");
    assert!(whale_df >= 2, "whale doc_freq {whale_df}");
    assert!(whale_idf > 0.0, "whale idf {whale_idf}");
    let title_weight: f32 = sqlx::query_scalar(
        "SELECT weight FROM document_entities WHERE document_id = $1 AND entity_id = $2",
    )
    .bind(whale_doc)
    .bind(whale_id)
    .fetch_one(&engine.pool)
    .await
    .expect("title link");
    assert!(
        (title_weight - 2.0).abs() < 1e-6,
        "title weight {title_weight}"
    );

    type GlacierRow = (Uuid, i64, Option<i64>, Option<i32>, Option<f32>);
    let glacier: Option<GlacierRow> = sqlx::query_as(
        "SELECT id, doc_freq, community_id, degree, pagerank \
         FROM entities WHERE tenant = $1 AND norm = $2",
    )
    .bind(tn().id())
    .bind("glacier-7")
    .fetch_optional(&engine.pool)
    .await
    .expect("glacier-7 entity");
    let (glacier_id, glacier_df, community, degree, pagerank) =
        glacier.expect("identifier entity 'glacier-7' stored");
    assert!(glacier_df >= 2, "identifier doc_freq {glacier_df}");
    assert!(community.is_some(), "community assigned");
    assert!(degree.unwrap_or(0) > 0, "degree assigned");
    assert!(pagerank.unwrap_or(0.0) > 0.0, "pagerank assigned");
    let id_weight: f32 = sqlx::query_scalar(
        "SELECT weight FROM document_entities WHERE document_id = $1 AND entity_id = $2",
    )
    .bind(whale_doc)
    .bind(glacier_id)
    .fetch_one(&engine.pool)
    .await
    .expect("identifier link");
    assert!(
        (id_weight - 2.0).abs() < 1e-6,
        "identifier weight {id_weight}"
    );

    let email_count: i64 =
        sqlx::query_scalar("SELECT count(*) FROM entities WHERE tenant = $1 AND norm = $2")
            .bind(tn().id())
            .bind("alice@example.com")
            .fetch_one(&engine.pool)
            .await
            .expect("email entity");
    assert_eq!(email_count, 1);
    let untitled_count: i64 =
        sqlx::query_scalar("SELECT count(*) FROM entities WHERE tenant = $1 AND norm = $2")
            .bind(tn().id())
            .bind("untitled")
            .fetch_one(&engine.pool)
            .await
            .expect("untitled entity");
    assert_eq!(untitled_count, 0, "generic title rejected");
    let other_entities: i64 = sqlx::query_scalar("SELECT count(*) FROM entities WHERE tenant = $1")
        .bind(other().id())
        .fetch_one(&engine.pool)
        .await
        .expect("other tenant entities");
    assert_eq!(
        other_entities, 0,
        "another tenant's document was not extracted"
    );
    let secret_count: i64 =
        sqlx::query_scalar("SELECT count(*) FROM entities WHERE tenant = $1 AND norm = $2")
            .bind(tn().id())
            .bind("secret-999")
            .fetch_one(&engine.pool)
            .await
            .expect("secret entity");
    assert_eq!(
        secret_count, 0,
        "document outside the store subtree ignored"
    );

    // Another tenant cannot start, read or resume this job; unknown ids are 404.
    let err = engine
        .start_graph(other(), leaf)
        .await
        .expect_err("foreign store");
    assert_eq!(err.code(), "not_found", "{err}");
    let err = engine
        .graph_job(other(), leaf, job_id)
        .await
        .expect_err("foreign job read");
    assert_eq!(err.code(), "not_found", "{err}");
    let err = engine
        .resume_graph_job(other(), leaf, job_id)
        .await
        .expect_err("foreign job resume");
    assert_eq!(err.code(), "not_found", "{err}");
    let unknown = Uuid::now_v7();
    let err = engine
        .start_graph(tn(), unknown)
        .await
        .expect_err("unknown store");
    assert_eq!(err.code(), "not_found", "{err}");
    let err = engine
        .graph_job(tn(), leaf, unknown)
        .await
        .expect_err("unknown job");
    assert_eq!(err.code(), "not_found", "{err}");
    let err = engine
        .resume_graph_job(tn(), leaf, unknown)
        .await
        .expect_err("unknown resume");
    assert_eq!(err.code(), "not_found", "{err}");

    // A stale running job reads interrupted and resumes from its checkpoint to done.
    let stale_job = Uuid::now_v7();
    sqlx::query(
        "INSERT INTO graph_jobs (id, tenant, store_id, state, phase, documents_total, \
                                 heartbeat_at, updated_at) \
         VALUES ($1, $2, $3, 'running', 'extract', $4, \
                 now() - interval '10 minutes', now() - interval '10 minutes')",
    )
    .bind(stale_job)
    .bind(tn().id())
    .bind(leaf)
    .bind(3_i64)
    .execute(&engine.pool)
    .await
    .expect("insert stale job");
    let seen = engine
        .graph_job(tn(), leaf, stale_job)
        .await
        .expect("stale read");
    assert_eq!(seen.state, "interrupted", "{seen:?}");
    assert!(seen.error.is_some(), "{seen:?}");
    let resumed = engine
        .resume_graph_job(tn(), leaf, stale_job)
        .await
        .expect("resume interrupted");
    assert_eq!(resumed.state, "running");
    assert_eq!(resumed.id, stale_job);
    let redone = wait_job(&engine, leaf, stale_job).await;
    assert_eq!(redone.state, "done", "{redone:?}");
    assert_eq!(redone.phase, "done");
    assert_eq!(redone.documents_done, 3);

    // A second running job of the same store is a conflict; a fresh build after done works.
    let blocking = Uuid::now_v7();
    sqlx::query(
        "INSERT INTO graph_jobs (id, tenant, store_id, state, phase, documents_total, \
                                 heartbeat_at) \
         VALUES ($1, $2, $3, 'running', 'extract', 3, now())",
    )
    .bind(blocking)
    .bind(tn().id())
    .bind(leaf)
    .execute(&engine.pool)
    .await
    .expect("insert blocking job");
    let err = engine
        .start_graph(tn(), leaf)
        .await
        .expect_err("one running job per store");
    assert_eq!(err.code(), "conflict", "{err}");
    sqlx::query("DELETE FROM graph_jobs WHERE id = $1")
        .bind(blocking)
        .execute(&engine.pool)
        .await
        .expect("delete blocking job");
    let repeated = engine
        .start_graph(tn(), leaf)
        .await
        .expect("repeat build after done");
    let repeated_done = wait_job(&engine, leaf, repeated.id).await;
    assert_eq!(repeated_done.state, "done", "{repeated_done:?}");
}
