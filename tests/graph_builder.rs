//! Knowledge-graph builder: deterministic entity extraction, extraction/statistics/analytics job
//! lifecycle, tenant isolation, stale-job interruption and resumability, and a graph that follows
//! every change to its documents.

mod common;

use std::time::Duration;

use sqlx::PgPool;
use strata_rag::db::graph::{lock_entities, relation_facts, share_entities};
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::db::{PoolSettings, connect_with};
use strata_rag::engine::Engine;
use strata_rag::graph::{GraphJob, extract_entities};
use strata_rag::ingest::{KnowledgeTag, SourceTag};
use uuid::Uuid;

use common::{backend_pid, other, test_config, test_engine, tn, wait_until_blocked_by};

async fn ingest_doc(engine: &Engine, leaf: Uuid, name: &str, title: &str, text: &str) -> Uuid {
    engine
        .ingest(
            tn(),
            leaf,
            format!("{name}.txt"),
            Some(title.to_string()),
            text,
        )
        .await
        .expect("ingest")
        .document()
        .id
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

    // A stale running job reads interrupted and resumes from its checkpoint to done. It has one
    // document to extract: the others did not change since the first job.
    ingest_doc(&engine, leaf, "late", "Late", "Glacier-7 moved again.").await;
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
    .bind(1_i64)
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
    assert_eq!(redone.documents_done, 1);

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

const OWNER_KIM: &str = "Kim Park manages Acme Corp.";
const OWNER_LEE: &str = "Lee Chen manages Acme Corp.";

async fn store(engine: &Engine, parent: Option<Uuid>, kind: StoreKind, name: &str) -> Uuid {
    engine
        .create_store(
            tn(),
            NewStore {
                parent_id: parent,
                kind,
                name: name.to_string(),
                description: name.to_string(),
            },
        )
        .await
        .expect("store")
        .id
}

async fn ingest_page(engine: &Engine, leaf: Uuid, source: &str, text: &str) -> Uuid {
    engine
        .ingest(tn(), leaf, source.to_string(), None, text)
        .await
        .expect("ingest")
        .document()
        .id
}

async fn replace_page(engine: &Engine, id: Uuid, source: &str, title: Option<&str>, text: &str) {
    engine
        .replace_document_with(
            tn(),
            id,
            source,
            title,
            text,
            SourceTag::default(),
            KnowledgeTag::default(),
        )
        .await
        .expect("replace");
}

/// Runs a graph job of `store_id` to its end and returns how many documents it extracted.
async fn build(engine: &Engine, store_id: Uuid) -> i64 {
    let started = engine.start_graph(tn(), store_id).await.expect("start");
    let done = wait_job(engine, store_id, started.id).await;
    assert_eq!(done.state, "done", "{done:?}");
    assert_eq!(done.documents_done, started.documents_total, "{done:?}");
    done.documents_done
}

/// The entities linked to `doc`, by name.
async fn linked(pool: &PgPool, doc: Uuid) -> Vec<String> {
    sqlx::query_scalar(
        "SELECT e.norm FROM document_entities de JOIN entities e ON e.id = de.entity_id \
         WHERE de.document_id = $1 ORDER BY e.norm",
    )
    .bind(doc)
    .fetch_all(pool)
    .await
    .expect("links")
}

/// `source relation target` of every relation of `doc`.
async fn related(pool: &PgPool, doc: Uuid) -> Vec<String> {
    relation_facts(pool, tn(), &[doc], 10)
        .await
        .expect("facts")
        .into_iter()
        .map(|f| format!("{} {} {}", f.source, f.relation, f.target))
        .collect()
}

async fn entity_exists(pool: &PgPool, norm: &str) -> bool {
    sqlx::query_scalar("SELECT EXISTS (SELECT 1 FROM entities WHERE tenant = $1 AND norm = $2)")
        .bind(tn().id())
        .bind(norm)
        .fetch_one(pool)
        .await
        .expect("entity")
}

#[tokio::test]
async fn a_replaced_text_takes_its_links_with_it() {
    let (engine, _db) = test_engine().await;
    let root = store(&engine, None, StoreKind::Router, "root").await;
    let leaf = store(&engine, Some(root), StoreKind::Leaf, "accounts").await;
    let page = ingest_page(&engine, leaf, "account", OWNER_KIM).await;
    build(&engine, leaf).await;
    assert_eq!(linked(&engine.pool, page).await, ["acme corp", "kim park"]);
    assert_eq!(
        related(&engine.pool, page).await,
        ["Kim Park manages Acme Corp"]
    );

    // No job has run on the new text yet: nothing of the old one may be followed.
    replace_page(&engine, page, "account", None, OWNER_LEE).await;
    assert!(linked(&engine.pool, page).await.is_empty());
    assert!(related(&engine.pool, page).await.is_empty());

    assert_eq!(build(&engine, leaf).await, 1);
    assert_eq!(linked(&engine.pool, page).await, ["acme corp", "lee chen"]);
    assert_eq!(
        related(&engine.pool, page).await,
        ["Lee Chen manages Acme Corp"]
    );
    assert!(!entity_exists(&engine.pool, "kim park").await);
}

#[tokio::test]
async fn links_go_with_every_input_of_the_extraction_and_with_nothing_else() {
    let (engine, _db) = test_engine().await;
    let root = store(&engine, None, StoreKind::Router, "root").await;
    let leaf = store(&engine, Some(root), StoreKind::Leaf, "accounts").await;
    let second = store(&engine, Some(root), StoreKind::Leaf, "more accounts").await;
    let page = ingest_page(&engine, leaf, "account", OWNER_KIM).await;
    build(&engine, root).await;

    // It refuses a move to another store; what is tested here is what a move does to the links.
    sqlx::query("DROP TRIGGER IF EXISTS documents_store_must_be_leaf ON documents")
        .execute(&engine.pool)
        .await
        .expect("allow moves");

    // The change and the removal are one transaction, and a move keeps the links.
    for (change, kept) in [
        ("content_hash = '\\x00'", 0),
        ("title = 'Lee Chen'", 0),
        ("source = 'account-9'", 0),
        ("source_run = 'run-2', metadata = '{\"a\": 1}'", 2),
        ("title_embedding = NULL", 2),
        ("store_id = $2", 2),
    ] {
        let mut tx = engine.pool.begin().await.expect("begin");
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "UPDATE documents SET {change} WHERE id = $1 AND $2::uuid IS NOT NULL"
        )))
        .bind(page)
        .bind(second)
        .execute(&mut *tx)
        .await
        .expect(change);
        let links: i64 =
            sqlx::query_scalar("SELECT count(*) FROM document_entities WHERE document_id = $1")
                .bind(page)
                .fetch_one(&mut *tx)
                .await
                .expect("links");
        assert_eq!(links, kept, "{change}");
        tx.rollback().await.expect("rollback");
        assert_eq!(linked(&engine.pool, page).await.len(), 2, "{change}");
    }

    // The moved document is not extracted again, from the leaf it moved to or from above.
    sqlx::query("UPDATE documents SET store_id = $2 WHERE id = $1")
        .bind(page)
        .bind(second)
        .execute(&engine.pool)
        .await
        .expect("move");
    assert_eq!(build(&engine, second).await, 0);
    assert_eq!(build(&engine, root).await, 0);
    assert_eq!(linked(&engine.pool, page).await, ["acme corp", "kim park"]);
}

#[tokio::test]
async fn a_job_extracts_only_what_changed_since_the_last_one() {
    let (engine, _db) = test_engine().await;
    let root = store(&engine, None, StoreKind::Router, "root").await;
    let leaf = store(&engine, Some(root), StoreKind::Leaf, "accounts").await;
    let same = ingest_page(&engine, leaf, "same", "Dana Cole manages Globex Inc.").await;
    let page = ingest_page(&engine, leaf, "account", OWNER_KIM).await;
    // It has no entity, and is not pending for that.
    ingest_page(&engine, leaf, "plain", "nothing to see in here").await;
    assert_eq!(build(&engine, leaf).await, 3);
    assert_eq!(build(&engine, leaf).await, 0);

    // A weight no extraction gives: it survives a job that leaves the document alone.
    let weights = "SELECT DISTINCT weight FROM document_entities WHERE document_id = $1";
    sqlx::query("UPDATE document_entities SET weight = 9 WHERE document_id = $1")
        .bind(same)
        .execute(&engine.pool)
        .await
        .expect("mark");
    replace_page(&engine, page, "account", None, OWNER_LEE).await;
    ingest_page(&engine, leaf, "new", "Omar Diaz manages Initech Ltd.").await;
    assert_eq!(build(&engine, leaf).await, 2);
    let kept: Vec<f32> = sqlx::query_scalar(weights)
        .bind(same)
        .fetch_all(&engine.pool)
        .await
        .expect("weights");
    assert_eq!(kept, [9.0]);

    // Links of other extraction rules, or from before migration 0063, are replaced.
    sqlx::query("UPDATE graph_documents SET extractor = -1 WHERE document_id = $1")
        .bind(same)
        .execute(&engine.pool)
        .await
        .expect("other rules");
    sqlx::query("DELETE FROM graph_documents WHERE document_id = $1")
        .bind(page)
        .execute(&engine.pool)
        .await
        .expect("no row");
    sqlx::query(
        "INSERT INTO document_entities (document_id, entity_id) \
         SELECT $1, id FROM entities WHERE tenant = $2 AND norm = 'omar diaz'",
    )
    .bind(page)
    .bind(tn().id())
    .execute(&engine.pool)
    .await
    .expect("stale link");
    assert_eq!(build(&engine, leaf).await, 2);
    let replaced: Vec<f32> = sqlx::query_scalar(weights)
        .bind(same)
        .fetch_all(&engine.pool)
        .await
        .expect("weights");
    assert!(!replaced.contains(&9.0), "{replaced:?}");
    assert_eq!(linked(&engine.pool, page).await, ["acme corp", "lee chen"]);
}

#[tokio::test]
async fn a_deleted_document_takes_its_links_and_its_own_entities_with_it() {
    let (engine, _db) = test_engine().await;
    let root = store(&engine, None, StoreKind::Router, "root").await;
    let leaf = store(&engine, Some(root), StoreKind::Leaf, "accounts").await;
    let kim = ingest_page(&engine, leaf, "kim", OWNER_KIM).await;
    let lee = ingest_page(&engine, leaf, "lee", OWNER_LEE).await;
    build(&engine, leaf).await;

    engine.delete_document(tn(), kim).await.expect("delete");
    assert!(linked(&engine.pool, kim).await.is_empty());
    assert!(related(&engine.pool, kim).await.is_empty());

    assert_eq!(build(&engine, leaf).await, 0);
    assert!(!entity_exists(&engine.pool, "kim park").await);
    // the other document still supports the shared one
    assert_eq!(linked(&engine.pool, lee).await, ["acme corp", "lee chen"]);
    let doc_freq: i64 =
        sqlx::query_scalar("SELECT doc_freq FROM entities WHERE tenant = $1 AND norm = $2")
            .bind(tn().id())
            .bind("acme corp")
            .fetch_one(&engine.pool)
            .await
            .expect("shared entity");
    assert_eq!(doc_freq, 1);
}

/// The job has read and extracted four documents when it waits here for the entities; then one is
/// replaced, one deleted and one held by a writer.
#[tokio::test]
async fn a_document_that_changes_while_a_job_reads_it_gets_none_of_its_old_links() {
    let (engine, _db) = test_engine().await;
    let root = store(&engine, None, StoreKind::Router, "root").await;
    let leaf = store(&engine, Some(root), StoreKind::Leaf, "accounts").await;
    let same = ingest_page(&engine, leaf, "same", "Dana Cole manages Globex Inc.").await;
    let held = ingest_page(&engine, leaf, "held", "Omar Diaz manages Initech Ltd.").await;
    let page = ingest_page(&engine, leaf, "account", OWNER_KIM).await;
    let gone = ingest_page(&engine, leaf, "gone", OWNER_LEE).await;

    let mut entities = engine.pool.begin().await.expect("begin");
    lock_entities(&mut entities, tn()).await.expect("lock");
    let holder = backend_pid(&mut entities).await;
    let job = engine.start_graph(tn(), leaf).await.expect("start");
    assert_eq!(job.documents_total, 4);
    wait_until_blocked_by(&engine.pool, holder).await;

    replace_page(&engine, page, "account", None, OWNER_LEE).await;
    engine.delete_document(tn(), gone).await.expect("delete");
    let mut writer = engine.pool.begin().await.expect("begin");
    sqlx::query("UPDATE documents SET title = 'Held' WHERE id = $1")
        .bind(held)
        .execute(&mut *writer)
        .await
        .expect("hold");
    entities.commit().await.expect("commit");

    let done = wait_job(&engine, leaf, job.id).await;
    assert_eq!((done.state.as_str(), done.documents_done), ("done", 1));
    assert_eq!(
        linked(&engine.pool, same).await,
        ["dana cole", "globex inc"]
    );
    for doc in [held, page, gone] {
        assert!(linked(&engine.pool, doc).await.is_empty());
        assert!(related(&engine.pool, doc).await.is_empty());
    }
    writer.commit().await.expect("commit");

    // they stayed pending, and get the links of what they are now
    assert_eq!(build(&engine, leaf).await, 2);
    assert_eq!(linked(&engine.pool, page).await, ["acme corp", "lee chen"]);
    assert!(!linked(&engine.pool, held).await.is_empty());
}

/// An entity nobody mentions gets a link in a transaction that is still open. The cleanup of
/// another store's job cannot see that link, and deleting the entity would take the link with it.
#[tokio::test]
async fn the_cleanup_waits_for_links_that_are_about_to_be_committed() {
    let (engine, _db) = test_engine().await;
    let root = store(&engine, None, StoreKind::Router, "root").await;
    let leaf = store(&engine, Some(root), StoreKind::Leaf, "accounts").await;
    let empty = store(&engine, Some(root), StoreKind::Leaf, "empty").await;
    let page = ingest_page(&engine, leaf, "account", OWNER_KIM).await;
    build(&engine, leaf).await;
    replace_page(&engine, page, "account", None, "nothing to see in here").await;
    assert!(entity_exists(&engine.pool, "kim park").await);

    let mut extraction = engine.pool.begin().await.expect("begin");
    share_entities(&mut extraction, tn()).await.expect("share");
    // two extractions do not wait for each other
    let mut second = engine.pool.begin().await.expect("begin");
    tokio::time::timeout(Duration::from_secs(10), share_entities(&mut second, tn()))
        .await
        .expect("shared")
        .expect("share");
    second.rollback().await.expect("rollback");
    sqlx::query(
        "INSERT INTO document_entities (document_id, entity_id) \
         SELECT $1, id FROM entities WHERE tenant = $2 AND norm = 'kim park'",
    )
    .bind(page)
    .bind(tn().id())
    .execute(&mut *extraction)
    .await
    .expect("link");
    let holder = backend_pid(&mut extraction).await;
    let job = engine.start_graph(tn(), empty).await.expect("start");
    wait_until_blocked_by(&engine.pool, holder).await;
    extraction.commit().await.expect("commit");

    assert_eq!(wait_job(&engine, empty, job.id).await.state, "done");
    assert_eq!(linked(&engine.pool, page).await, ["kim park"]);
}

/// Both phases, on a pool whose statements may take less long than the wait.
#[tokio::test]
async fn a_job_waits_for_another_one_longer_than_a_request_may_take() {
    let (engine, db) = test_engine().await;
    let root = store(&engine, None, StoreKind::Router, "root").await;
    let leaf = store(&engine, Some(root), StoreKind::Leaf, "accounts").await;
    ingest_page(&engine, leaf, "account", OWNER_KIM).await;
    let limit = Duration::from_secs(2);
    let pool = connect_with(
        &db.url,
        PoolSettings {
            statement_timeout: limit,
            ..PoolSettings::default()
        },
    )
    .await
    .expect("pool");
    let hurried = Engine::new(
        pool,
        strata_rag::inference::InferenceHandle::fake(),
        std::sync::Arc::new(strata_rag::text::WhitespaceCounter),
        test_config(),
    );
    // the first job waits before it writes links; the second has none to write and waits to
    // clean up
    for pending in [1, 0] {
        let mut other_job = engine.pool.begin().await.expect("begin");
        lock_entities(&mut other_job, tn()).await.expect("lock");
        let holder = backend_pid(&mut other_job).await;
        let job = hurried.start_graph(tn(), leaf).await.expect("start");
        assert_eq!(job.documents_total, pending);
        wait_until_blocked_by(&engine.pool, holder).await;
        tokio::time::sleep(limit + Duration::from_secs(1)).await;
        other_job.commit().await.expect("commit");
        let done = wait_job(&engine, leaf, job.id).await;
        assert_eq!(done.state, "done", "{done:?}");
    }
}
