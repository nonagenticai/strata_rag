//! The whole-document BM25 index (`strata_rag::lexical_index`) against a real database: it follows
//! creates, replacements and deletions, survives a restart, never crosses tenants, and brings a
//! document into a query's results that the base ranking left out.

mod common;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::inference::InferenceHandle;
use strata_rag::ingest::{KnowledgeTag, SourceTag};
use strata_rag::lexical_index::{LexicalIndexes, MovedFrom, trim_changes};
use strata_rag::query::QueryRequest;
use strata_rag::tenant::Tenant;
use uuid::Uuid;

use common::{other, test_config, tn};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        TempDir(std::env::temp_dir().join(format!("strata-lexical-{}", Uuid::now_v7())))
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

async fn leaf(engine: &Engine, tenant: Tenant) -> (Uuid, Uuid) {
    let mut parent_id = None;
    let mut ids = Vec::new();
    for (kind, name) in [(StoreKind::Router, "root"), (StoreKind::Leaf, "leaf")] {
        let id = engine
            .create_store(
                tenant,
                NewStore {
                    parent_id,
                    kind,
                    name: name.to_string(),
                    description: name.to_string(),
                },
            )
            .await
            .expect("store")
            .id;
        parent_id = Some(id);
        ids.push(id);
    }
    (ids[0], ids[1])
}

async fn ingest(engine: &Engine, tenant: Tenant, store: Uuid, source: &str, text: &str) -> Uuid {
    engine
        .ingest(tenant, store, source.to_string(), None, text)
        .await
        .expect("ingest")
        .document()
        .id
}

/// Syncs once every write made so far is final. The index applies a change only when no older
/// transaction is open on the whole server, and tests running beside this one share it.
async fn sync(ix: &LexicalIndexes, pool: &sqlx::PgPool, what: &str) {
    let written: String = sqlx::query_scalar("SELECT pg_current_xact_id()::text")
        .fetch_one(pool)
        .await
        .expect("transaction id");
    let settled = async {
        while !sqlx::query_scalar::<_, bool>(
            "SELECT pg_snapshot_xmin(pg_current_snapshot()) > $1::text::xid8",
        )
        .bind(&written)
        .fetch_one(pool)
        .await
        .expect("snapshot")
        {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(60), settled)
        .await
        .expect("older transactions end");
    ix.sync(pool).await.expect(what);
}

async fn found(ix: &LexicalIndexes, tenant: Tenant, store: Uuid, text: &str) -> Vec<Uuid> {
    ix.search(tenant, &[store], &[], text, 10)
        .await
        .expect("search")
        .expect("index is ready")
        .into_iter()
        .map(|(id, _)| id)
        .collect()
}

#[tokio::test]
async fn the_index_follows_creates_replacements_and_deletions() {
    let (engine, db) = common::test_engine().await;
    let (_, store) = leaf(&engine, tn()).await;
    let dir = TempDir::new();
    let ix = LexicalIndexes::new(dir.0.clone());
    let a = ingest(&engine, tn(), store, "a.md", "the crane lifts cargo").await;
    assert!(
        ix.search(tn(), &[store], &[], "crane", 10)
            .await
            .expect("search")
            .is_none(),
        "no index before the first sync"
    );
    sync(&ix, &db.pool, "build").await;
    assert_eq!(found(&ix, tn(), store, "cranes").await, vec![a], "stemmed");

    let b = ingest(&engine, tn(), store, "b.md", "a harbour pilot").await;
    sync(&ix, &db.pool, "sync a create").await;
    assert_eq!(found(&ix, tn(), store, "pilot").await, vec![b]);

    engine
        .replace_document_with(
            tn(),
            a,
            "a.md",
            None,
            "the forklift lifts pallets",
            SourceTag::default(),
            KnowledgeTag::default(),
        )
        .await
        .expect("replace");
    sync(&ix, &db.pool, "sync a replacement").await;
    assert!(found(&ix, tn(), store, "crane").await.is_empty());
    assert_eq!(found(&ix, tn(), store, "forklift").await, vec![a]);

    sqlx::query("DELETE FROM documents WHERE id = $1")
        .bind(b)
        .execute(&db.pool)
        .await
        .expect("delete");
    sync(&ix, &db.pool, "sync a deletion").await;
    assert!(found(&ix, tn(), store, "pilot").await.is_empty());

    // A restarted process continues the stored index: a change made while it was down is applied.
    drop(ix);
    let c = ingest(&engine, tn(), store, "c.md", "a tugboat").await;
    let ix = LexicalIndexes::new(dir.0.clone());
    sync(&ix, &db.pool, "reopen").await;
    assert_eq!(found(&ix, tn(), store, "tugboat").await, vec![c]);
    assert_eq!(found(&ix, tn(), store, "forklift").await, vec![a]);
}

#[tokio::test]
async fn a_change_still_uncommitted_during_a_sync_is_applied_by_a_later_one() {
    let (engine, db) = common::test_engine().await;
    let (_, store) = leaf(&engine, tn()).await;
    let dir = TempDir::new();
    let ix = LexicalIndexes::new(dir.0.clone());
    let a = ingest(&engine, tn(), store, "a.md", "crane").await;
    sync(&ix, &db.pool, "build").await;
    // The title change takes its xid and sequence value first and commits last.
    let mut slow = db.pool.begin().await.expect("begin");
    sqlx::query("UPDATE documents SET title = 'dredger' WHERE id = $1")
        .bind(a)
        .execute(&mut *slow)
        .await
        .expect("update");
    let other_store = leaf(&engine, other()).await.1;
    ingest(&engine, other(), other_store, "x.md", "unrelated").await;
    ix.sync(&db.pool).await.expect("sync while it is open");
    slow.commit().await.expect("commit");
    sync(&ix, &db.pool, "sync after it").await;
    assert_eq!(found(&ix, tn(), store, "dredger").await, vec![a]);
}

#[tokio::test]
async fn tenants_and_leaves_are_separate_and_an_emptied_tenant_loses_its_index() {
    let (engine, db) = common::test_engine().await;
    let (_, mine) = leaf(&engine, tn()).await;
    let (_, theirs) = leaf(&engine, other()).await;
    let dir = TempDir::new();
    let ix = LexicalIndexes::new(dir.0.clone());
    let a = ingest(&engine, tn(), mine, "a.md", "crane one").await;
    ingest(&engine, other(), theirs, "b.md", "crane two").await;
    sync(&ix, &db.pool, "build").await;
    assert_eq!(found(&ix, tn(), mine, "crane").await, vec![a]);
    assert!(
        found(&ix, tn(), theirs, "crane").await.is_empty(),
        "naming another tenant's leaf finds nothing"
    );
    sqlx::query("DELETE FROM documents WHERE store_id = $1")
        .bind(theirs)
        .execute(&db.pool)
        .await
        .expect("empty the other tenant");
    sync(&ix, &db.pool, "sync").await;
    assert!(!ix.is_ready(other()));
    assert!(!dir.0.join(other().to_string()).exists());
}

#[tokio::test]
async fn a_rare_term_outranks_a_frequent_one() {
    let (engine, db) = common::test_engine().await;
    let (_, store) = leaf(&engine, tn()).await;
    for i in 0..20 {
        ingest(
            &engine,
            tn(),
            store,
            &format!("f{i}.md"),
            &format!("deploy deploy deploy service number{i}"),
        )
        .await;
    }
    let rare = ingest(&engine, tn(), store, "rare.md", "deploy zanzibar once").await;
    let dir = TempDir::new();
    let ix = LexicalIndexes::new(dir.0.clone());
    sync(&ix, &db.pool, "build").await;
    assert_eq!(
        found(&ix, tn(), store, "deploy zanzibar").await.first(),
        Some(&rare)
    );
}

#[tokio::test]
async fn a_query_answers_through_the_index_and_honours_its_filter() {
    let db = common::TestDb::start().await;
    let dir = TempDir::new();
    let mut cfg = test_config();
    cfg.lexical_index_dir = Some(dir.0.clone());
    let engine = Engine::new(
        db.pool.clone(),
        InferenceHandle::fake(),
        Arc::new(strata_rag::text::WhitespaceCounter),
        cfg,
    );
    let (_, store) = leaf(&engine, tn()).await;
    let a = ingest(&engine, tn(), store, "a.md", "the crane lifts cargo").await;
    let b = ingest(&engine, tn(), store, "b.md", "two cranes at the quay").await;
    let request = |sources: Option<Vec<String>>| QueryRequest {
        leaf_ids: Some(vec![store]),
        top_k: 2,
        sources,
        ..QueryRequest::new("crane")
    };
    let without = engine.query(tn(), &request(None)).await.expect("query");
    assert_eq!(without.results.len(), 2, "answers before the index exists");
    let ix = engine.lexical.as_ref().expect("configured");
    sync(ix, &db.pool, "build").await;
    let got = engine.query(tn(), &request(None)).await.expect("query");
    let mut ids: Vec<Uuid> = got.results.iter().map(|r| r.document_id).collect();
    ids.sort();
    assert_eq!(ids, vec![a, b]);
    let got = engine
        .query(tn(), &request(Some(vec!["b.md".to_string()])))
        .await
        .expect("filtered query");
    assert!(got.results.iter().all(|r| r.document_id == b));
    assert_eq!(got.results.len(), 1);
}

#[tokio::test]
async fn the_index_follows_a_new_source_label() {
    let (engine, db) = common::test_engine().await;
    let (_, store) = leaf(&engine, tn()).await;
    let dir = TempDir::new();
    let ix = LexicalIndexes::new(dir.0.clone());
    let a = ingest(&engine, tn(), store, "quay", "crane").await;
    sync(&ix, &db.pool, "build").await;
    assert_eq!(found(&ix, tn(), store, "quay").await, vec![a]);
    sqlx::query("UPDATE documents SET source = 'dockside' WHERE id = $1")
        .bind(a)
        .execute(&db.pool)
        .await
        .expect("relabel");
    sync(&ix, &db.pool, "sync the label").await;
    assert_eq!(found(&ix, tn(), store, "dockside").await, vec![a]);
    assert!(found(&ix, tn(), store, "quay").await.is_empty());
}

/// Trims until the log is down to what `keep` allows. The floor waits for older transactions, and
/// tests running beside this one share the server.
async fn trim(pool: &sqlx::PgPool, keep: i64) {
    let trimmed = async {
        loop {
            trim_changes(pool, keep).await.expect("trim");
            let left: i64 = sqlx::query_scalar("SELECT count(*) FROM document_changes")
                .fetch_one(pool)
                .await
                .expect("count");
            if left <= keep {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(60), trimmed)
        .await
        .expect("the log shrinks");
}

#[tokio::test]
async fn the_change_log_stays_bounded_and_an_index_behind_it_misses_nothing() {
    let (engine, db) = common::test_engine().await;
    let (_, store) = leaf(&engine, tn()).await;
    let dir = TempDir::new();
    let ix = LexicalIndexes::new(dir.0.clone());
    let a = ingest(&engine, tn(), store, "a.md", "crane").await;
    let b = ingest(&engine, tn(), store, "b.md", "dredger").await;
    sync(&ix, &db.pool, "build").await;

    // Changes the index has not read, then so many others that the log drops them.
    sqlx::query("DELETE FROM documents WHERE id = $1")
        .bind(b)
        .execute(&db.pool)
        .await
        .expect("delete");
    let c = ingest(&engine, tn(), store, "c.md", "tugboat").await;
    for n in 0..30 {
        sqlx::query("UPDATE documents SET title = $2 WHERE id = $1")
            .bind(a)
            .bind(format!("berth {n}"))
            .execute(&db.pool)
            .await
            .expect("rename");
    }
    assert_eq!(
        trim_changes(&db.pool, 1_000).await.expect("trim"),
        0,
        "below the bound nothing goes"
    );
    trim(&db.pool, 10).await;
    let left: Vec<Uuid> = sqlx::query_scalar("SELECT DISTINCT document_id FROM document_changes")
        .fetch_all(&db.pool)
        .await
        .expect("log");
    assert_eq!(left, vec![a], "the unread changes are gone");

    sync(&ix, &db.pool, "sync behind the log").await;
    assert!(found(&ix, tn(), store, "dredger").await.is_empty());
    assert_eq!(found(&ix, tn(), store, "tugboat").await, vec![c]);
    // and it goes on from there
    let d = ingest(&engine, tn(), store, "d.md", "barge").await;
    sync(&ix, &db.pool, "sync a create").await;
    assert_eq!(found(&ix, tn(), store, "barge").await, vec![d]);
}

#[tokio::test]
async fn the_change_log_keeps_what_an_open_transaction_may_still_add_to() {
    let (engine, db) = common::test_engine().await;
    let (_, store) = leaf(&engine, tn()).await;
    let a = ingest(&engine, tn(), store, "a.md", "crane").await;
    let mut slow = db.pool.begin().await.expect("begin");
    let open: String = sqlx::query_scalar("SELECT pg_current_xact_id()::text")
        .fetch_one(&mut *slow)
        .await
        .expect("xid");
    for n in 0..30 {
        sqlx::query("UPDATE documents SET title = $2 WHERE id = $1")
            .bind(a)
            .bind(format!("berth {n}"))
            .execute(&db.pool)
            .await
            .expect("rename");
    }
    trim_changes(&db.pool, 10).await.expect("trim");
    let below: bool =
        sqlx::query_scalar("SELECT xid <= $1::text::xid8 FROM document_changes_floor")
            .bind(&open)
            .fetch_one(&db.pool)
            .await
            .expect("floor");
    assert!(
        below,
        "a change of the open transaction is not below the floor"
    );
    let kept: i64 = sqlx::query_scalar("SELECT count(*) FROM document_changes")
        .fetch_one(&db.pool)
        .await
        .expect("count");
    assert!(kept >= 30, "{kept}");
}

/// A split leaves the index some seconds behind: it still has the documents under the old leaf.
#[tokio::test]
async fn documents_that_just_moved_are_found_before_the_index_follows() {
    let (engine, db) = common::test_engine().await;
    let (_, store) = leaf(&engine, tn()).await;
    let dir = TempDir::new();
    let ix = LexicalIndexes::new(dir.0.clone());
    let mut all = Vec::new();
    for text in [
        "crane lifts cargo",
        "crane harbour pilot",
        "crane bird marsh",
        "crane bird lake",
    ] {
        all.push(ingest(&engine, tn(), store, text, text).await);
    }
    all.sort();
    sync(&ix, &db.pool, "build").await;
    let parts = engine.split_leaf(tn(), store).await.expect("split").leaves;
    let origins: Vec<(Uuid, i64)> = sqlx::query_as(
        "SELECT DISTINCT unnest(filled_from), moved_xid::text::bigint FROM stores WHERE id = ANY($1)",
    )
    .bind(&parts)
    .fetch_all(&db.pool)
    .await
    .expect("origins");
    let origins: Vec<MovedFrom> = origins
        .into_iter()
        .map(|(store, xid)| MovedFrom { store, xid })
        .collect();
    assert_eq!(origins.len(), 1);
    let search = async |leaves: &[Uuid], moved_from: &[MovedFrom]| {
        let hits = ix.search(tn(), leaves, moved_from, "crane", 2).await;
        let hits = hits.expect("search").expect("index is ready");
        let mut ids: Vec<Uuid> = hits.into_iter().map(|(id, _)| id).collect();
        ids.sort();
        ids
    };
    assert!(search(&parts, &[]).await.is_empty(), "the index is behind");
    assert_eq!(search(&parts, &origins).await, all);

    sync(&ix, &db.pool, "follow the split").await;
    let mut found = search(&parts[..1], &origins).await;
    found.extend(search(&parts[1..], &origins).await);
    found.sort();
    assert_eq!(found, all, "each under its new leaf only");
}
