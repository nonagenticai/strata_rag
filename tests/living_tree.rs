//! A tree that takes deliveries at any store, splits full leaves, merges small ones and keeps its
//! descriptions right (`strata_rag::layout`).

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use pgvector::Vector;
use sqlx::PgPool;
use strata_rag::cli::{self, SourceCommand, TenantArg};
use strata_rag::db::documents::Origin;
use strata_rag::db::stores::{self, NewStore, StoreKind, StoreRow};
use strata_rag::engine::Engine;
use strata_rag::error::StrataError;
use strata_rag::hierarchy::HierarchyBuildRequest;
use strata_rag::inference::{Embedder, FakeEmbedder, FakeReranker, InferenceHandle, Reranker};
use strata_rag::ingest::{IngestOutcome, IngestRequest, KnowledgeTag, PruneRequest, SourceTag};
use strata_rag::query::QueryRequest;
use tower::ServiceExt;
use uuid::Uuid;

use common::{test_engine, tn};

async fn store(engine: &Engine, parent: Option<Uuid>, kind: StoreKind, name: &str) -> Uuid {
    let new = NewStore {
        parent_id: parent,
        kind,
        name: name.to_string(),
        description: format!("{name} documents"),
    };
    engine.create_store(tn(), new).await.expect("store").id
}

struct Tree {
    root: Uuid,
    sea: Uuid,
    music: Uuid,
}

async fn tree(engine: &Engine) -> Tree {
    let root = store(engine, None, StoreKind::Router, "library").await;
    Tree {
        root,
        sea: store(engine, Some(root), StoreKind::Leaf, "whale ship ocean").await,
        music: store(engine, Some(root), StoreKind::Leaf, "violin concert hall").await,
    }
}

fn keyed(key: &str, run: &str) -> SourceTag {
    SourceTag {
        source_id: Some("wiki".into()),
        source_run: Some(run.into()),
        item_key: Some(key.into()),
        ..SourceTag::default()
    }
}

async fn deliver(
    engine: &Engine,
    to: Uuid,
    title: &str,
    text: &str,
    tag: SourceTag,
) -> Result<IngestOutcome, StrataError> {
    engine
        .ingest_document_with(
            tn(),
            IngestRequest {
                store_id: to,
                source: format!("{title}.txt"),
                title: Some(title.to_string()),
                text,
                tag,
            },
            KnowledgeTag::default(),
        )
        .await
}

/// `n` words about `subject`, no two texts alike.
fn text(subject: &str, i: usize, n: usize) -> String {
    let mut words = vec![format!("{subject}{i}")];
    let common: Vec<&str> = match subject {
        "sea" => vec!["whale", "ship", "ocean", "harpoon"],
        _ => vec!["violin", "concert", "hall", "orchestra"],
    };
    words.extend((1..n).map(|w| common[w % common.len()].to_string()));
    words.join(" ")
}

async fn row(engine: &Engine, id: Uuid) -> StoreRow {
    let mut conn = engine.pool.acquire().await.unwrap();
    stores::get_store(&mut conn, tn(), id).await.unwrap()
}

type Snapshot = BTreeMap<Uuid, Vec<(Uuid, i32, Vec<f32>)>>;

/// Every document with its chunk ids, places and vectors.
async fn snapshot(pool: &PgPool) -> Snapshot {
    let rows: Vec<(Uuid, Uuid, i32, Vector)> =
        sqlx::query_as("SELECT document_id, id, ord, embedding FROM chunks ORDER BY id")
            .fetch_all(pool)
            .await
            .unwrap();
    let mut out = Snapshot::new();
    for (doc, id, ord, v) in rows {
        out.entry(doc).or_default().push((id, ord, v.to_vec()));
    }
    out
}

/// Every copy of a document's store agrees, no leaf is over `cap`, and every total equals what
/// counting gives.
async fn assert_sound(engine: &Engine) {
    let odd: i64 = sqlx::query_scalar(
        "SELECT (SELECT count(*) FROM chunks c JOIN documents d ON d.id = c.document_id \
                 WHERE c.store_id <> d.store_id) \
              + (SELECT count(*) FROM chunks c LEFT JOIN chunk_vectors v ON v.chunk_id = c.id \
                 WHERE v.store_id IS DISTINCT FROM c.store_id) \
              + (SELECT count(*) FROM document_origins o JOIN documents d ON d.id = o.document_id \
                 WHERE o.store_id <> d.store_id)",
    )
    .fetch_one(&engine.pool)
    .await
    .unwrap();
    assert_eq!(odd, 0, "a copy of a document's store is wrong");
    let wrong: Vec<(String, i64, i64)> = sqlx::query_as(
        "WITH RECURSIVE below (top, id) AS ( \
             SELECT id, id FROM stores UNION ALL \
             SELECT b.top, s.id FROM stores s JOIN below b ON s.parent_id = b.id), \
         truth AS ( \
             SELECT b.top, \
                    COALESCE(sum((SELECT sum(token_count) FROM documents WHERE store_id = b.id)), 0) \
                      AS tokens, \
                    COALESCE(sum((SELECT count(*) FROM chunks WHERE store_id = b.id)), 0) AS chunks \
             FROM below b GROUP BY b.top) \
         SELECT s.name, s.token_count, t.tokens::bigint FROM stores s JOIN truth t ON t.top = s.id \
         WHERE s.token_count <> t.tokens OR s.chunk_count <> t.chunks",
    )
    .fetch_all(&engine.pool)
    .await
    .unwrap();
    assert!(wrong.is_empty(), "totals differ from a count: {wrong:?}");
    let fullest: i64 =
        sqlx::query_scalar("SELECT COALESCE(max(token_count), 0) FROM stores WHERE kind = 'leaf'")
            .fetch_one(&engine.pool)
            .await
            .unwrap();
    assert!(fullest <= engine.cfg.leaf_max_tokens, "{fullest}");
}

fn prune(run: Option<&str>, key: Option<&str>, store_id: Option<Uuid>) -> PruneRequest {
    PruneRequest {
        source_id: "wiki".into(),
        except_run: run.map(str::to_string),
        item_key: key.map(str::to_string),
        store_id,
        ..PruneRequest::default()
    }
}

#[tokio::test]
async fn the_root_places_new_items_and_finds_known_ones() {
    let (engine, _db) = test_engine().await;
    let t = tree(&engine).await;
    let a = deliver(&engine, t.root, "a", &text("sea", 1, 8), keyed("a", "r1")).await;
    let a = a.unwrap().document().clone();
    assert_eq!(a.store_id, t.sea, "the nearest leaf");
    let b = deliver(&engine, t.root, "b", &text("hall", 1, 8), keyed("b", "r1")).await;
    assert_eq!(b.unwrap().document().store_id, t.music);

    // the item changes subject: it is the same document, updated where it is
    let moved = deliver(&engine, t.root, "a", &text("hall", 2, 8), keyed("a", "r2")).await;
    match moved.unwrap() {
        IngestOutcome::Replaced(doc) => assert_eq!((doc.id, doc.store_id), (a.id, t.sea)),
        other => panic!("expected Replaced, got {other:?}"),
    }
    let again = deliver(&engine, t.root, "a", &text("hall", 2, 8), keyed("a", "r2")).await;
    assert!(matches!(again.unwrap(), IngestOutcome::Existing(d) if d.id == a.id));

    // a run seen at the root prunes the whole tree, although no document in `music` carries it
    let report = engine
        .prune_source(tn(), prune(Some("r2"), None, Some(t.root)))
        .await
        .unwrap();
    assert_eq!((report.deleted, report.kept), (1, 1));
    assert_eq!(report.stores, vec![t.music]);
    let report = engine
        .prune_source(tn(), prune(None, Some("a"), Some(t.root)))
        .await
        .unwrap();
    assert_eq!((report.deleted, report.kept), (1, 0));
    assert_sound(&engine).await;
}

#[tokio::test]
async fn an_item_in_several_leaves_is_renewed_in_each() {
    let (engine, _db) = test_engine().await;
    let t = tree(&engine).await;
    for leaf in [t.sea, t.music] {
        deliver(&engine, leaf, "a", &text("sea", 1, 8), keyed("a", "r1"))
            .await
            .unwrap();
    }
    let new = text("sea", 2, 8);
    let out = deliver(&engine, t.root, "a", &new, keyed("a", "r2")).await;
    assert!(matches!(out.unwrap(), IngestOutcome::Replaced(_)));
    let texts: Vec<String> = sqlx::query_scalar("SELECT text FROM chunks ORDER BY store_id")
        .fetch_all(&engine.pool)
        .await
        .unwrap();
    assert_eq!(texts, vec![new.clone(), new]);
    assert_sound(&engine).await;
}

#[tokio::test]
async fn a_router_without_leaves_opens_one() {
    let (engine, _db) = test_engine().await;
    let root = store(&engine, None, StoreKind::Router, "empty").await;
    let doc = deliver(&engine, root, "a", &text("sea", 1, 8), SourceTag::default()).await;
    let leaf = row(&engine, doc.unwrap().document().store_id).await;
    assert_eq!((leaf.parent_id, leaf.kind), (Some(root), StoreKind::Leaf));
    assert_sound(&engine).await;
}

/// Twenty times the size of a leaf goes in under one address, and nothing is lost, doubled or
/// embedded again.
#[tokio::test]
async fn full_leaves_split_as_writes_need_room() {
    let (mut engine, _db) = test_engine().await;
    engine.cfg.leaf_max_tokens = 100;
    engine.cfg.split_full_leaves = true;
    let t = tree(&engine).await;
    let mut before = Snapshot::new();
    for i in 0..100 {
        let subject = if i % 2 == 0 { "sea" } else { "hall" };
        let tag = keyed(&format!("k{i}"), "r1");
        deliver(
            &engine,
            t.root,
            &format!("t{i}"),
            &text(subject, i, 20),
            tag,
        )
        .await
        .unwrap();
        let now = snapshot(&engine.pool).await;
        for (doc, chunks) in &before {
            assert_eq!(now.get(doc), Some(chunks), "document {doc} after write {i}");
        }
        assert_eq!(now.len(), i + 1);
        before = now;
    }
    assert_sound(&engine).await;
    // the caller's leaves are still there and still stand for a subject
    assert_eq!(row(&engine, t.sea).await.kind, StoreKind::Router);
    assert_eq!(row(&engine, t.sea).await.name, "whale ship ocean");
    assert_eq!(row(&engine, t.root).await.token_count, 2000);

    // a delivery to a leaf's old id finds its item among the parts, also when the item grew
    let id: Uuid = sqlx::query_scalar("SELECT id FROM documents WHERE item_key = 'k0'")
        .fetch_one(&engine.pool)
        .await
        .unwrap();
    let out = deliver(
        &engine,
        t.sea,
        "t0",
        &text("sea", 500, 95),
        keyed("k0", "r1"),
    )
    .await;
    match out.unwrap() {
        IngestOutcome::Replaced(doc) => assert_eq!(doc.id, id),
        other => panic!("expected Replaced, got {other:?}"),
    }
    assert_eq!(snapshot(&engine.pool).await.len(), 100);
    assert_sound(&engine).await;
}

#[tokio::test]
async fn a_text_larger_than_a_leaf_is_refused_and_a_large_one_gets_its_own() {
    let (mut engine, _db) = test_engine().await;
    engine.cfg.leaf_max_tokens = 100;
    engine.cfg.split_full_leaves = true;
    let t = tree(&engine).await;
    let whole = deliver(
        &engine,
        t.sea,
        "x",
        &text("sea", 1, 101),
        SourceTag::default(),
    )
    .await;
    assert_eq!(whole.unwrap_err().code(), "leaf_full");
    // the last two are one text under two item keys
    for (i, n) in [0, 1, 2, 2].into_iter().enumerate() {
        let tag = keyed(&format!("k{i}"), "r1");
        deliver(&engine, t.sea, "x", &text("sea", n, 90), tag)
            .await
            .unwrap();
    }
    assert_eq!(snapshot(&engine.pool).await.len(), 4);
    // the split leaf and one leaf for each text; none was opened in vain
    assert_eq!(engine.store_tree(tn()).await.unwrap().len(), 3 + 4);
    assert_sound(&engine).await;
}

#[tokio::test]
async fn putting_a_longer_text_splits_its_leaf() {
    let (mut engine, _db) = test_engine().await;
    engine.cfg.leaf_max_tokens = 100;
    engine.cfg.split_full_leaves = true;
    let t = tree(&engine).await;
    let mut ids = Vec::new();
    for i in 0..5 {
        let doc = deliver(
            &engine,
            t.sea,
            "x",
            &text("sea", i, 20),
            SourceTag::default(),
        )
        .await;
        ids.push(doc.unwrap().document().id);
    }
    let long = text("sea", 9, 80);
    let doc = engine
        .replace_document_with(
            tn(),
            ids[0],
            "x.txt",
            Some("x"),
            &long,
            SourceTag::default(),
            KnowledgeTag::default(),
        )
        .await
        .unwrap();
    assert_eq!((doc.id, doc.token_count), (ids[0], 80));
    assert_sound(&engine).await;
}

#[tokio::test]
async fn writers_at_the_root_do_not_lose_each_others_documents() {
    let (mut engine, _db) = test_engine().await;
    engine.cfg.leaf_max_tokens = 100;
    engine.cfg.split_full_leaves = true;
    let t = tree(&engine).await;
    let engine = Arc::new(engine);
    let mut writers = tokio::task::JoinSet::new();
    for w in 0..4_usize {
        let engine = Arc::clone(&engine);
        writers.spawn(async move {
            for i in 0..12 {
                let n = w * 100 + i;
                // two writers bring each item
                let tag = keyed(&format!("k{}-{i}", w / 2), "r1");
                let words = text("sea", n % 200, 20);
                // a lost race is retried once by the engine; under four writers a caller may
                // have to ask again, as with every retryable conflict
                loop {
                    match deliver(&engine, t.root, "t", &words, tag.clone()).await {
                        Ok(_) => break,
                        Err(e) if e.is_retryable() => {}
                        Err(e) => panic!("{e:?}"),
                    }
                }
            }
        });
    }
    while let Some(done) = writers.join_next().await {
        done.unwrap();
    }
    let keys: Vec<(String, i64)> =
        sqlx::query_as("SELECT item_key, count(*) FROM documents GROUP BY 1 ORDER BY 1")
            .fetch_all(&engine.pool)
            .await
            .unwrap();
    assert_eq!(keys.len(), 24);
    assert!(keys.iter().all(|(_, n)| *n == 1), "{keys:?}");
    assert_sound(&engine).await;
}

/// A leaf with documents of two subjects, one of them with an origin.
async fn mixed_leaf(engine: &Engine, leaf: Uuid) {
    for i in 0..8 {
        let subject = if i % 2 == 0 { "sea" } else { "hall" };
        let mut tag = keyed(&format!("k{i}"), "r1");
        tag.origin = Some(Origin {
            thread_key: Some("t".into()),
            ..Origin::default()
        });
        deliver(
            engine,
            leaf,
            &format!("{subject}-{i}"),
            &text(subject, i, 20),
            tag,
        )
        .await
        .unwrap();
    }
}

#[tokio::test]
async fn split_and_merge_on_request_move_whole_documents() {
    let (engine, _db) = test_engine().await;
    let t = tree(&engine).await;
    mixed_leaf(&engine, t.sea).await;
    engine.generate_store_summaries(tn(), t.sea).await.unwrap();
    let before = snapshot(&engine.pool).await;

    // the caller's leaf keeps its id and becomes the router above the two parts
    let first = engine.split_leaf(tn(), t.sea).await.unwrap();
    assert_eq!((first.store_id, first.moved), (t.sea, 8));
    let subjects: Vec<Vec<String>> = {
        let mut out = Vec::new();
        for leaf in &first.leaves {
            assert_eq!(row(&engine, *leaf).await.parent_id, Some(t.sea));
            let passages = engine.list_store_summaries(tn(), *leaf).await.unwrap();
            assert!(
                !passages.is_empty(),
                "a part can be found by its passages at once"
            );
            out.push(
                sqlx::query_scalar(
                    "SELECT DISTINCT split_part(title, '-', 1) FROM documents WHERE store_id = $1",
                )
                .bind(leaf)
                .fetch_all(&engine.pool)
                .await
                .unwrap(),
            );
        }
        out
    };
    assert!(subjects.iter().all(|s| s.len() == 1), "{subjects:?}");
    assert_sound(&engine).await;

    // a part is strata's own: it gets a neighbour, and the larger half stays
    let second = engine.split_leaf(tn(), first.leaves[0]).await.unwrap();
    assert_eq!(second.leaves[0], first.leaves[0]);
    assert!((1..=2).contains(&second.moved), "{second:?}");
    assert_eq!(row(&engine, second.leaves[1]).await.parent_id, Some(t.sea));
    assert_sound(&engine).await;

    let merged = engine.merge_leaves(tn(), t.root).await.unwrap();
    assert_eq!(merged.len(), 2, "{merged:?}");
    let left = engine.store_tree(tn()).await.unwrap();
    assert_eq!(left.len(), 4, "root, sea, its one leaf, music");
    assert_eq!(snapshot(&engine.pool).await, before);
    assert_sound(&engine).await;
    // the caller's own leaves are never merged away
    assert!(left.iter().any(|s| s.id == t.music));

    let one = store(&engine, Some(t.root), StoreKind::Leaf, "one").await;
    let err = engine.split_leaf(tn(), one).await.unwrap_err();
    assert_eq!((err.code(), err.is_retryable()), ("conflict", false));
    let err = engine.split_leaf(tn(), t.root).await.unwrap_err();
    assert_eq!(err.code(), "invalid_target");
}

/// The last statement of a split fails: no store, document or total has changed.
#[tokio::test]
async fn a_split_that_stops_halfway_leaves_the_tree_as_it_was() {
    let (engine, _db) = test_engine().await;
    let t = tree(&engine).await;
    mixed_leaf(&engine, t.sea).await;
    let before = snapshot(&engine.pool).await;
    stop_moves(&engine.pool).await;
    engine.split_leaf(tn(), t.sea).await.unwrap_err();
    assert_eq!(engine.store_tree(tn()).await.unwrap().len(), 3);
    assert_eq!(row(&engine, t.sea).await.kind, StoreKind::Leaf);
    assert_eq!(snapshot(&engine.pool).await, before);
    assert_sound(&engine).await;
}

/// What happens to the tree while a search runs.
#[derive(Clone, Copy)]
enum Step {
    /// Splits the leaf with the most documents.
    Split,
    /// Merges what is small below this store.
    Merge(Uuid),
    /// An ordinary write to this store.
    Write(Uuid),
}

/// The model of a search under which the tree changes: `at_question` once the question is embedded,
/// which is after the tree was read, and `at_rerank` once there are candidates to score.
#[derive(Clone)]
struct Changing {
    engine: Arc<Engine>,
    handle: tokio::runtime::Handle,
    at_question: Arc<Mutex<Vec<Step>>>,
    at_rerank: Arc<Mutex<Vec<Step>>>,
    reranks: Arc<AtomicUsize>,
}

const QUESTION: &str = "where whale ship violin";

impl Changing {
    fn take(&self, steps: &Mutex<Vec<Step>>) {
        let step = steps.lock().unwrap().pop();
        let Some(step) = step else { return };
        self.handle.block_on(async {
            match step {
                Step::Split => {
                    let leaf = leaf_of(&self.engine).await;
                    self.engine.split_leaf(tn(), leaf).await.unwrap();
                }
                Step::Merge(root) => {
                    let merged = self.engine.merge_leaves(tn(), root).await.unwrap();
                    assert!(!merged.is_empty());
                }
                Step::Write(to) => {
                    let words = text("sea", 900, 8);
                    deliver(&self.engine, to, "w", &words, SourceTag::default())
                        .await
                        .unwrap();
                }
            }
        });
    }
}

impl Embedder for Changing {
    fn embed(&mut self, texts: &[String]) -> strata_rag::Result<Vec<Vec<f32>>> {
        if texts.iter().any(|t| t.contains(QUESTION)) {
            self.take(&self.at_question);
        }
        FakeEmbedder.embed(texts)
    }
}

impl Reranker for Changing {
    fn score(&mut self, query: &str, passages: &[String]) -> strata_rag::Result<Vec<f32>> {
        if !passages.is_empty() {
            self.reranks.fetch_add(1, Ordering::SeqCst);
            self.take(&self.at_rerank);
        }
        FakeReranker.score(query, passages)
    }
}

/// An engine beside `engine` whose first search meets these steps, the last of each list first.
fn searching(
    engine: &Arc<Engine>,
    funnel: bool,
    at_question: Vec<Step>,
    at_rerank: Vec<Step>,
) -> (Engine, Arc<AtomicUsize>) {
    let model = Changing {
        engine: Arc::clone(engine),
        handle: tokio::runtime::Handle::current(),
        at_question: Arc::new(Mutex::new(at_question)),
        at_rerank: Arc::new(Mutex::new(at_rerank)),
        reranks: Arc::default(),
    };
    let reranks = Arc::clone(&model.reranks);
    let mut cfg = common::test_config();
    cfg.funnel = funnel;
    let searching = Engine::new(
        engine.pool.clone(),
        InferenceHandle::in_process(Box::new(model.clone()), Box::new(model)),
        Arc::new(strata_rag::text::WhitespaceCounter),
        cfg,
    );
    (searching, reranks)
}

/// The documents a search finds, each as often as it finds it, and whether it says that some may
/// be missing.
async fn search(engine: &Engine, target: serde_json::Value) -> (Vec<Uuid>, bool) {
    let mut request = serde_json::json!({
        "query": QUESTION, "top_k": 20, "route_mode": "flat", "min_score": -1.0
    });
    for (key, value) in target.as_object().unwrap() {
        request[key] = value.clone();
    }
    let request: QueryRequest = serde_json::from_value(request).unwrap();
    let found = engine.query(tn(), &request).await.unwrap();
    let mut documents: Vec<Uuid> = found.results.iter().map(|h| h.document_id).collect();
    documents.sort();
    let moved = found.degraded.iter().any(|d| d.reason.contains("moved"));
    (documents, moved)
}

/// The leaves a search chose are emptied, or merged away, before it reads them: it still finds every
/// document, and each once.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_search_finds_each_document_once_while_they_move() {
    for funnel in [false, true] {
        let (engine, _db) = test_engine().await;
        let t = tree(&engine).await;
        mixed_leaf(&engine, t.sea).await;
        let engine = Arc::new(engine);
        let all: Vec<Uuid> = snapshot(&engine.pool).await.into_keys().collect();
        let below_root = serde_json::json!({"root_id": t.root});
        let (quiet, _) = searching(&engine, funnel, vec![], vec![]);
        assert_eq!(
            search(&quiet, below_root.clone()).await,
            (all.clone(), false)
        );

        for step in [Step::Split, Step::Split, Step::Merge(t.root)] {
            let (searching, _) = searching(&engine, funnel, vec![step], vec![]);
            let found = search(&searching, below_root.clone()).await;
            assert_eq!(found, (all.clone(), false), "funnel {funnel}");
        }
        // the split leaf's id still names what it held
        engine
            .split_leaf(tn(), leaf_of(&engine).await)
            .await
            .unwrap();
        let (quiet, _) = searching(&engine, funnel, vec![], vec![]);
        let by_leaf = serde_json::json!({"leaf_ids": [t.sea]});
        assert_eq!(search(&quiet, by_leaf).await, (all, false));
        assert_sound(&engine).await;
    }
}

/// The leaf with the most documents.
async fn leaf_of(engine: &Engine) -> Uuid {
    sqlx::query_scalar(
        "SELECT store_id FROM documents GROUP BY 1 ORDER BY count(*) DESC, store_id LIMIT 1",
    )
    .fetch_one(&engine.pool)
    .await
    .unwrap()
}

/// Documents move again during the second round: there is no third, and the answer says so.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_search_that_documents_keep_moving_under_says_so() {
    for funnel in [false, true] {
        let (engine, _db) = test_engine().await;
        let t = tree(&engine).await;
        mixed_leaf(&engine, t.sea).await;
        let engine = Arc::new(engine);
        let target = serde_json::json!({"root_id": t.root});
        // the first round finds its leaf empty, so only the second one has candidates to score
        let steps = (vec![Step::Split], vec![Step::Split]);
        let (searching, _) = searching(&engine, funnel, steps.0, steps.1);
        let (found, moved) = search(&searching, target).await;
        assert!(moved, "funnel {funnel}");
        let distinct: BTreeSet<Uuid> = found.iter().copied().collect();
        assert_eq!(distinct.len(), found.len());
        assert!(!found.is_empty());
    }
}

/// A write, or a move in leaves that are not searched, does not make a search run twice.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_search_runs_once_when_its_own_leaves_keep_their_documents() {
    for funnel in [false, true] {
        let (engine, _db) = test_engine().await;
        let t = tree(&engine).await;
        mixed_leaf(&engine, t.sea).await;
        deliver(
            &engine,
            t.music,
            "m",
            &text("hall", 50, 8),
            keyed("m", "r1"),
        )
        .await
        .unwrap();
        let engine = Arc::new(engine);
        let target = serde_json::json!({"leaf_ids": [t.music]});
        let (quiet, reranks) = searching(&engine, funnel, vec![], vec![]);
        let found = search(&quiet, target.clone()).await;
        let once = reranks.load(Ordering::SeqCst);
        for step in [Step::Split, Step::Write(t.sea)] {
            // the split makes a router of `sea`; the write then goes to one of its parts
            let (searching, reranks) = searching(&engine, funnel, vec![step], vec![]);
            assert_eq!(search(&searching, target.clone()).await, found);
            assert_eq!(reranks.load(Ordering::SeqCst), once, "funnel {funnel}");
        }
    }
}

/// The last statement of a merge fails: both leaves are as they were.
#[tokio::test]
async fn a_merge_that_stops_halfway_leaves_the_tree_as_it_was() {
    let (engine, _db) = test_engine().await;
    let t = tree(&engine).await;
    mixed_leaf(&engine, t.sea).await;
    engine.split_leaf(tn(), t.sea).await.unwrap();
    let before = snapshot(&engine.pool).await;
    let places = places(&engine).await;
    stop_moves(&engine.pool).await;
    engine.merge_leaves(tn(), t.root).await.unwrap_err();
    assert_eq!(engine.store_tree(tn()).await.unwrap().len(), 5);
    assert_eq!(snapshot(&engine.pool).await, before);
    assert_eq!(self::places(&engine).await, places);
    assert_sound(&engine).await;
}

/// The leaf of every document.
async fn places(engine: &Engine) -> Vec<(Uuid, Uuid)> {
    sqlx::query_as("SELECT id, store_id FROM documents ORDER BY id")
        .fetch_all(&engine.pool)
        .await
        .unwrap()
}

/// Makes the last statement of every split and merge fail.
async fn stop_moves(pool: &PgPool) {
    sqlx::raw_sql(
        "CREATE FUNCTION stop() RETURNS trigger LANGUAGE plpgsql AS \
           $$ BEGIN RAISE EXCEPTION 'stop'; END; $$; \
         CREATE TRIGGER stop BEFORE UPDATE OF moves ON store_generations \
           FOR EACH ROW EXECUTE FUNCTION stop();",
    )
    .execute(pool)
    .await
    .unwrap();
}

/// Texts without any content have no direction to group them by.
#[tokio::test]
async fn documents_without_a_direction_can_be_split_and_merged() {
    let (engine, _db) = test_engine().await;
    let t = tree(&engine).await;
    mixed_leaf(&engine, t.sea).await;
    sqlx::query("UPDATE chunks SET embedding = array_fill(0, ARRAY[1024])::vector")
        .execute(&engine.pool)
        .await
        .unwrap();
    let before = snapshot(&engine.pool).await;
    let split = engine.split_leaf(tn(), t.sea).await.unwrap();
    for leaf in &split.leaves {
        assert!(row(&engine, *leaf).await.chunk_count > 0);
    }
    assert_sound(&engine).await;
    engine.merge_leaves(tn(), t.root).await.unwrap();
    assert_eq!(snapshot(&engine.pool).await, before);
    assert_sound(&engine).await;
}

/// A split into neighbours that takes longer than a writer should wait commits in between, and every
/// commit leaves a sound tree.
#[tokio::test]
async fn a_long_split_gives_the_lock_back_in_between() {
    let (engine, _db) = test_engine().await;
    let t = tree(&engine).await;
    for i in 0..160 {
        let subject = if i < 70 { "sea" } else { "hall" };
        deliver(
            &engine,
            t.sea,
            "x",
            &text(subject, i, 8),
            SourceTag::default(),
        )
        .await
        .unwrap();
    }
    sqlx::raw_sql(
        "UPDATE stores SET managed = true WHERE name = 'whale ship ocean'; \
         CREATE FUNCTION slow() RETURNS trigger LANGUAGE plpgsql AS \
           $$ BEGIN PERFORM pg_sleep(2.1); RETURN NULL; END; $$; \
         CREATE TRIGGER slow AFTER UPDATE OF store_id ON documents \
           FOR EACH STATEMENT EXECUTE FUNCTION slow();",
    )
    .execute(&engine.pool)
    .await
    .unwrap();
    let before = snapshot(&engine.pool).await;
    let split = engine.split_leaf(tn(), t.sea).await.unwrap();
    assert_eq!((split.leaves[0], split.moved), (t.sea, 70));
    let moves: i64 = sqlx::query_scalar("SELECT moves FROM store_generations WHERE tenant = $1")
        .bind(tn().id())
        .fetch_one(&engine.pool)
        .await
        .unwrap();
    assert_eq!(moves, 2, "one commit for each batch of 64");
    assert_eq!(snapshot(&engine.pool).await, before);
    assert_sound(&engine).await;
}

/// Runs `call` until it does not lose a race: what a client does with a retryable conflict.
async fn insist<T, F: Future<Output = Result<T, StrataError>>>(call: impl Fn() -> F) -> T {
    loop {
        match call().await {
            Ok(done) => return done,
            Err(e) if e.is_retryable() => {}
            Err(e) => panic!("{e:?}"),
        }
    }
}

/// Splits every leaf that can be and merges again, `times` times. That a leaf is gone, a router or
/// too small by the time its turn comes is part of the race.
async fn split_and_merge(engine: &Engine, root: Uuid, times: usize) {
    let fine = |e: &StrataError| ["conflict", "not_found", "invalid_target"].contains(&e.code());
    for _ in 0..times {
        let leaves: Vec<Uuid> = sqlx::query_scalar(
            "SELECT store_id FROM documents GROUP BY 1 HAVING count(*) > 1 ORDER BY 1",
        )
        .fetch_all(&engine.pool)
        .await
        .unwrap();
        for leaf in leaves {
            if let Err(e) = engine.split_leaf(tn(), leaf).await {
                assert!(fine(&e), "{e:?}");
            }
        }
        if let Err(e) = engine.merge_leaves(tn(), root).await {
            assert!(fine(&e), "{e:?}");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn moves_beside_other_writes_lose_and_double_nothing() {
    let (engine, _db) = test_engine().await;
    let t = tree(&engine).await;
    mixed_leaf(&engine, t.sea).await;
    let mut doomed = Vec::new();
    for i in 0..6 {
        let tag = keyed(&format!("d{i}"), "r1");
        let doc = deliver(&engine, t.sea, "d", &text("sea", 100 + i, 12), tag).await;
        doomed.push(doc.unwrap().document().id);
        let tag = keyed(&format!("p{i}"), "r1");
        deliver(&engine, t.sea, "p", &text("hall", 200 + i, 12), tag)
            .await
            .unwrap();
    }
    let engine = &engine;
    let moves = split_and_merge(engine, t.root, 6);
    let replaces = async {
        for i in 0..8 {
            let (tag, words) = (keyed(&format!("k{i}"), "r2"), text("hall", 300 + i, 16));
            insist(|| deliver(engine, t.sea, "again", &words, tag.clone())).await;
        }
    };
    let creates = async {
        for i in 0..8 {
            let (tag, words) = (keyed(&format!("n{i}"), "r1"), text("sea", 400 + i, 16));
            insist(|| deliver(engine, t.sea, "new", &words, tag.clone())).await;
        }
    };
    let deletes = async {
        for id in &doomed {
            insist(|| engine.delete_document(tn(), *id)).await;
        }
    };
    let prunes = async {
        for i in 0..6 {
            let key = format!("p{i}");
            let report =
                insist(|| engine.prune_source(tn(), prune(None, Some(&key), Some(t.sea)))).await;
            assert_eq!(report.deleted, 1, "{key}");
        }
    };
    let reembeds = async {
        for _ in 0..2 {
            insist(|| engine.reembed_tree(tn(), t.root, 4)).await;
        }
    };
    tokio::join!(moves, replaces, creates, deletes, prunes, reembeds);
    let left: Vec<String> = sqlx::query_scalar("SELECT item_key FROM documents ORDER BY 1")
        .fetch_all(&engine.pool)
        .await
        .unwrap();
    let mut wanted: Vec<String> = (0..8)
        .flat_map(|i| [format!("k{i}"), format!("n{i}")])
        .collect();
    wanted.sort();
    assert_eq!(left, wanted);
    assert_sound(engine).await;
}

/// A copy or a rebuild that is made while documents move holds each of them once, or fails and
/// leaves nothing behind.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_copy_or_a_rebuild_beside_moves_is_complete_or_not_made() {
    let (engine, _db) = test_engine().await;
    let t = tree(&engine).await;
    mixed_leaf(&engine, t.sea).await;
    let engine = Arc::new(engine);
    let texts = async |root: Uuid| -> Vec<String> {
        sqlx::query_scalar(
            "WITH RECURSIVE below (id) AS ( \
                 SELECT $1::uuid UNION ALL \
                 SELECT s.id FROM stores s JOIN below b ON s.parent_id = b.id) \
             SELECT c.text FROM chunks c JOIN below b ON b.id = c.store_id ORDER BY 1",
        )
        .bind(root)
        .fetch_all(&engine.pool)
        .await
        .unwrap()
    };
    let all = texts(t.root).await;

    let target = store(&engine, None, StoreKind::Router, "copy").await;
    let copy = async {
        let job = engine
            .start_reembed_copy(tn(), t.root, target, true)
            .await
            .unwrap();
        loop {
            let now = engine
                .reembed_copy_job(tn(), t.root, job.job)
                .await
                .unwrap();
            if now.state != "running" {
                return now;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    };
    let (copy, ()) = tokio::join!(copy, split_and_merge(&engine, t.root, 3));
    let copied = texts(target).await;
    match copy.state.as_str() {
        "done" => assert_eq!(copied, all),
        _ => assert!(copied.is_empty(), "{copy:?}"),
    }
    assert_eq!(texts(t.root).await, all);

    let build = async {
        let job = Arc::clone(&engine)
            .start_hierarchy(tn(), t.root, HierarchyBuildRequest::default())
            .await
            .unwrap();
        loop {
            let now = engine.hierarchy_job(tn(), t.root, job.job).await.unwrap();
            if now.state != "running" {
                return now;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    };
    let (build, ()) = tokio::join!(build, split_and_merge(&engine, t.root, 3));
    assert_eq!(texts(t.root).await, all);
    if build.state == "done" {
        assert_eq!(texts(build.target_root.unwrap()).await, all);
    }
    assert_sound(&engine).await;
}

/// A finished ingest job is still found by the store it was started on after that store is merged
/// away, and the id of a store that exists finds no other store's job.
#[tokio::test]
async fn a_job_outlives_the_leaf_it_wrote_to() {
    let (engine, _db) = test_engine().await;
    let t = tree(&engine).await;
    mixed_leaf(&engine, t.sea).await;
    let parts = engine.split_leaf(tn(), t.sea).await.unwrap().leaves;
    let job = Uuid::now_v7();
    let merged = |id: Uuid| {
        let engine = &engine;
        async move { engine.ingest_job(tn(), id, job).await }
    };
    for (part, n) in [(parts[0], 0), (parts[1], 1)] {
        sqlx::query(
            "INSERT INTO ingest_jobs (id, tenant, store_id, source, state, finished_at) \
             VALUES ($1, $2, $3, 'x', 'done', now())",
        )
        .bind(if n == 0 { job } else { Uuid::now_v7() })
        .bind(tn().id())
        .bind(part)
        .execute(&engine.pool)
        .await
        .unwrap();
    }
    engine.merge_leaves(tn(), t.root).await.unwrap();
    assert_eq!(merged(parts[0]).await.unwrap().job, job);
    assert_eq!(merged(t.music).await.unwrap_err().code(), "not_found");
}

#[tokio::test]
async fn descriptions_follow_the_documents_and_a_callers_words_stay() {
    let (engine, _db) = test_engine().await;
    let t = tree(&engine).await;
    mixed_leaf(&engine, t.sea).await;
    let parts = engine.split_leaf(tn(), t.sea).await.unwrap().leaves;
    let sketched = row(&engine, parts[0]).await;
    assert!(
        sketched
            .description
            .starts_with("Semantic leaf of 4 documents: ")
    );

    assert_eq!(
        engine.refresh_descriptions(Duration::ZERO).await.unwrap(),
        2
    );
    let described = row(&engine, parts[0]).await;
    assert_ne!(
        described.desc_vec, sketched.desc_vec,
        "the words are embedded now"
    );
    assert_eq!(
        engine.refresh_descriptions(Duration::ZERO).await.unwrap(),
        0
    );

    let words = text(
        if described.description.contains("sea-") {
            "sea"
        } else {
            "hall"
        },
        77,
        20,
    );
    let doc = deliver(&engine, t.sea, "newcomer", &words, SourceTag::default()).await;
    assert_eq!(doc.unwrap().document().store_id, parts[0]);
    assert_eq!(
        engine.refresh_descriptions(Duration::ZERO).await.unwrap(),
        1
    );
    let now = row(&engine, parts[0]).await.description;
    assert!(
        now.contains("of 5 documents") && now.contains("newcomer"),
        "{now}"
    );
    assert_eq!(
        row(&engine, t.sea).await.description,
        "whale ship ocean documents"
    );
}

async fn rebuild(engine: &Arc<Engine>, root: Uuid) -> Uuid {
    let job = Arc::clone(engine)
        .start_hierarchy(tn(), root, HierarchyBuildRequest::default())
        .await
        .expect("start");
    for _ in 0..3000 {
        let now = engine.hierarchy_job(tn(), root, job.job).await.unwrap();
        match now.state.as_str() {
            "running" => tokio::time::sleep(Duration::from_millis(20)).await,
            "done" => return now.target_root.expect("a new root"),
            _ => panic!("{now:?}"),
        }
    }
    panic!("the build never ended");
}

/// Syncing goes on after a rebuild although the caller only knows ids of the old tree.
#[tokio::test]
async fn old_ids_lead_to_the_rebuilt_tree() {
    let (engine, _db) = test_engine().await;
    let t = tree(&engine).await;
    mixed_leaf(&engine, t.sea).await;
    let engine = Arc::new(engine);
    let second = rebuild(&engine, t.root).await;
    let third = rebuild(&engine, second).await;

    let archived: Uuid =
        sqlx::query_scalar("SELECT id FROM documents WHERE store_id = $1 AND item_key = 'k0'")
            .bind(t.sea)
            .fetch_one(&engine.pool)
            .await
            .unwrap();
    for (i, old) in [t.root, t.sea, second].into_iter().enumerate() {
        let out = deliver(
            &engine,
            old,
            "a",
            &text("sea", 50 + i, 20),
            keyed("k0", "r2"),
        )
        .await;
        let IngestOutcome::Replaced(doc) = out.unwrap() else {
            panic!("the item is known in the new tree");
        };
        assert_ne!(doc.id, archived);
        let mut at = Some(doc.store_id);
        let mut top = doc.store_id;
        while let Some(id) = at {
            top = id;
            at = row(&engine, id).await.parent_id;
        }
        assert_eq!(top, third);
    }
    // a document of the archive cannot be changed as if it were live
    let err = engine
        .replace_document_with(
            tn(),
            archived,
            "a.txt",
            None,
            "white whale",
            SourceTag::default(),
            KnowledgeTag::default(),
        )
        .await
        .unwrap_err();
    assert_eq!((err.code(), err.is_retryable()), ("conflict", false));

    // the archives carry no document of the new run, and do not stop the sync's clean-up
    let report = engine
        .prune_source(tn(), prune(Some("r2"), None, None))
        .await
        .unwrap();
    assert_eq!(report.deleted, 7);
    // but deleting an item for good reaches them too
    let report = engine
        .prune_source(tn(), prune(None, Some("k0"), None))
        .await
        .unwrap();
    assert_eq!(report.deleted, 3);
    assert_sound(&engine).await;
}

/// The item keys of the documents in `stores`, sorted.
async fn keys_in(engine: &Engine, stores: &[Uuid]) -> Vec<String> {
    sqlx::query_scalar("SELECT item_key FROM documents WHERE store_id = ANY($1) ORDER BY item_key")
        .bind(stores)
        .fetch_all(&engine.pool)
        .await
        .unwrap()
}

fn all_of(store_id: Uuid) -> PruneRequest {
    PruneRequest {
        all: true,
        ..prune(None, None, Some(store_id))
    }
}

#[tokio::test]
async fn a_prune_of_a_store_strata_made_stays_in_it() {
    let (engine, _db) = test_engine().await;
    let t = tree(&engine).await;
    mixed_leaf(&engine, t.sea).await;
    deliver(
        &engine,
        t.music,
        "m",
        &text("hall", 50, 8),
        keyed("m", "r1"),
    )
    .await
    .unwrap();
    let parts = engine.split_leaf(tn(), t.sea).await.unwrap().leaves;
    let others = keys_in(&engine, &[parts[1]]).await;

    let report = engine.prune_source(tn(), all_of(parts[0])).await.unwrap();
    assert_eq!((report.deleted, report.kept), (4, 0));
    assert_eq!(report.stores, vec![parts[0]]);
    assert_eq!(keys_in(&engine, &[parts[1]]).await, others);

    // the split leaf's own id covers its parts, and nothing beside it
    let report = engine.prune_source(tn(), all_of(t.sea)).await.unwrap();
    assert_eq!((report.deleted, report.stores), (4, vec![parts[1]]));
    assert_eq!(keys_in(&engine, &[t.music]).await, ["m"]);
    assert_sound(&engine).await;
}

/// Without a store, each address is a scope of its own: a run delivered to the root says nothing
/// about a leaf a caller made below it.
#[tokio::test]
async fn an_unscoped_prune_keeps_a_callers_leaves_apart_from_the_root() {
    let (engine, _db) = test_engine().await;
    let root = store(&engine, None, StoreKind::Router, "empty").await;
    let opened = deliver(&engine, root, "a", &text("sea", 1, 8), keyed("a", "r1")).await;
    let opened = opened.unwrap().document().store_id;
    let own = store(&engine, Some(root), StoreKind::Leaf, "violin concert hall").await;
    deliver(&engine, own, "b", &text("hall", 1, 8), keyed("b", "r2"))
        .await
        .unwrap();
    let err = engine
        .prune_source(tn(), prune(Some("r1"), None, None))
        .await
        .unwrap_err();
    assert_eq!(err.code(), "empty_sync_run");
    assert_eq!(keys_in(&engine, &[own]).await, ["b"]);
    assert_eq!(keys_in(&engine, &[opened]).await, ["a"]);
}

#[tokio::test]
async fn a_prune_of_a_replaced_store_is_refused_and_names_the_new_tree() {
    let (engine, _db) = test_engine().await;
    let t = tree(&engine).await;
    // two leaves synced by runs of their own
    for (leaf, subject, run) in [(t.sea, "sea", "ra"), (t.music, "hall", "rb")] {
        for i in 0..3 {
            let tag = keyed(&format!("{subject}{i}"), run);
            deliver(&engine, leaf, "x", &text(subject, i, 20), tag)
                .await
                .unwrap();
        }
    }
    let engine = Arc::new(engine);
    let live = rebuild(&engine, t.root).await;
    let before = snapshot(&engine.pool).await;
    for old in [t.root, t.sea] {
        for request in [all_of(old), prune(Some("ra"), None, Some(old))] {
            let err = engine.prune_source(tn(), request).await.unwrap_err();
            assert_eq!((err.code(), err.is_retryable()), ("conflict", false));
            assert!(err.to_string().contains(&live.to_string()), "{err}");
        }
    }
    let command = |store: Uuid| {
        cli::Command::Source(SourceCommand::Prune {
            tenant: TenantArg { tenant: tn() },
            source_id: "wiki".into(),
            except_run: None,
            all: true,
            store: Some(store.to_string()),
            allow_empty: false,
        })
    };
    let refused = cli::run_command(Arc::clone(&engine), command(t.sea)).await;
    assert!(format!("{:?}", refused.unwrap_err()).contains(&live.to_string()));
    assert_eq!(snapshot(&engine.pool).await, before);

    // a store of the new tree names itself; the archive's stores name it
    let views = engine.store_tree(tn()).await.unwrap();
    let view = |id: Uuid| views.iter().find(|v| v.id == id).unwrap();
    assert_eq!(view(t.sea).superseded_by, Some(live));
    assert_eq!(
        (view(live).superseded_by, view(live).managed),
        (None, false)
    );
    assert!(views.iter().any(|v| v.managed && v.superseded_by.is_none()));
    let one = engine.get_store(tn(), t.sea).await.unwrap();
    assert_eq!((one.superseded_by, one.managed), (Some(live), false));

    let _ = cli::run_command(Arc::clone(&engine), command(live))
        .await
        .unwrap();
    assert_eq!(keys_in(&engine, &[t.sea, t.music]).await.len(), 6);
    assert_eq!(snapshot(&engine.pool).await.len(), 6, "only the archive");
    assert_sound(&engine).await;
}

/// A sync removes an item under the id it delivered it to, wherever that delivery put it.
#[tokio::test]
async fn an_item_is_removed_where_a_delivery_put_it() {
    let (engine, _db) = test_engine().await;
    let t = tree(&engine).await;
    mixed_leaf(&engine, t.sea).await;
    let parts = engine.split_leaf(tn(), t.sea).await.unwrap().leaves;
    // delivered to a part, it lies in the part that is nearest
    for (i, part) in parts.iter().enumerate() {
        for (subject, key) in [("sea", format!("s{i}")), ("hall", format!("h{i}"))] {
            deliver(
                &engine,
                *part,
                "x",
                &text(subject, 70 + i, 20),
                keyed(&key, "r1"),
            )
            .await
            .unwrap();
            let report = engine
                .prune_source(tn(), prune(None, Some(&key), Some(*part)))
                .await
                .unwrap();
            assert_eq!(report.deleted, 1, "{key}");
        }
    }
    let kept = keys_in(&engine, &parts).await;
    assert_eq!(kept.len(), 8);

    // after a rebuild the old id removes the live copy, and the one it named
    let engine = Arc::new(engine);
    let live = rebuild(&engine, t.root).await;
    let report = engine
        .prune_source(tn(), prune(None, Some("k0"), Some(t.sea)))
        .await
        .unwrap();
    assert_eq!((report.deleted, report.kept), (2, 14));
    assert!(!keys_in(&engine, &parts).await.contains(&"k0".to_string()));
    // a part's id reaches its neighbours, in the archive as it did before the rebuild
    for (i, part) in parts.iter().enumerate() {
        for key in [format!("k{}", 2 * i + 1), format!("k{}", 2 * i + 2)] {
            let report = engine
                .prune_source(tn(), prune(None, Some(&key), Some(*part)))
                .await
                .unwrap();
            assert_eq!(report.deleted, 2, "{key}");
        }
    }

    // the live id names no archived tree; with the live tree gone, what was removed stays gone
    let report = engine
        .prune_source(tn(), prune(None, Some("k5"), Some(live)))
        .await
        .unwrap();
    assert_eq!(report.deleted, 1);
    assert_sound(&engine).await;
    engine.delete_store(tn(), live, true).await.unwrap();
    assert_eq!(listed(&engine, t.sea, "").await, ["k5", "k6", "k7"]);
    assert_sound(&engine).await;
}

/// The item keys `GET /api/stores/{id}/documents` lists, sorted.
async fn listed(engine: &Arc<Engine>, store: Uuid, query: &str) -> Vec<String> {
    let request = axum::http::Request::builder()
        .uri(format!("/api/stores/{store}/documents{query}"))
        .header("x-tenant-id", tn().id().to_string())
        .body(axum::body::Body::empty())
        .unwrap();
    let app = strata_rag::api::router(Arc::clone(engine)).expect("router");
    let response = app.oneshot(request).await.unwrap();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let page: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let mut keys: Vec<String> = page["items"]
        .as_array()
        .unwrap_or_else(|| panic!("{page}"))
        .iter()
        .map(|d| d["item_key"].as_str().unwrap().to_string())
        .collect();
    keys.sort();
    keys
}

#[tokio::test]
async fn a_sources_list_covers_what_a_delivery_reaches() {
    let (engine, _db) = test_engine().await;
    let t = tree(&engine).await;
    for (subject, key) in [("sea", "a"), ("hall", "b")] {
        deliver(&engine, t.root, key, &text(subject, 1, 8), keyed(key, "r1"))
            .await
            .unwrap();
    }
    let engine = Arc::new(engine);
    // both lie in leaves the caller made
    assert_eq!(listed(&engine, t.root, "?source_id=wiki").await, ["a", "b"]);
    assert_eq!(listed(&engine, t.root, "").await, ["a", "b"]);
    assert_eq!(listed(&engine, t.sea, "?source_id=wiki").await, ["a"]);

    let live = rebuild(&engine, t.root).await;
    deliver(&engine, live, "c", &text("sea", 9, 8), keyed("c", "r1"))
        .await
        .unwrap();
    let new = ["a", "b", "c"];
    assert_eq!(listed(&engine, t.sea, "?source_id=wiki").await, new);
    assert_eq!(
        listed(&engine, t.sea, "").await,
        ["a"],
        "the archive itself"
    );
}
