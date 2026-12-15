//! A2 semantic hierarchy builder: deterministic spherical-k-means leaves under the token/chunk
//! budgets, recursive routers, copied documents/chunks/embeddings (no re-embed), generated
//! summaries, tenant/platform isolation, atomic swap and resumable checkpointing.

mod common;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use pgvector::Vector;
use serde_json::{Value, json};
use sqlx::Row;
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::{Engine, StoreView};
use strata_rag::hierarchy::{HierarchyBuildRequest, HierarchyJob};
use strata_rag::inference::{Embedder, FakeEmbedder, FakeReranker, InferenceHandle};
use strata_rag::ingest::IngestOutcome;
use strata_rag::text::WhitespaceCounter;
use tower::ServiceExt;
use uuid::Uuid;

use common::{other, platform, test_config, test_engine, tn};

fn make_engine(
    pool: sqlx::PgPool,
    embedder: Box<dyn Embedder>,
    cfg: strata_rag::config::Config,
) -> Arc<Engine> {
    Arc::new(Engine::new(
        pool,
        InferenceHandle::in_process(embedder, Box::new(FakeReranker)),
        Arc::new(WhitespaceCounter),
        cfg,
    ))
}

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

struct Source {
    root: Uuid,
    leaf_a: Uuid,
}

async fn source_tree(engine: &Engine, root_name: &str) -> Source {
    let root = engine
        .create_store(
            tn(),
            NewStore {
                parent_id: None,
                kind: StoreKind::Router,
                name: root_name.to_string(),
                description: "source root".to_string(),
            },
        )
        .await
        .expect("root")
        .id;
    let leaf_a = engine
        .create_store(
            tn(),
            NewStore {
                parent_id: Some(root),
                kind: StoreKind::Leaf,
                name: "sea".to_string(),
                description: "sea documents".to_string(),
            },
        )
        .await
        .expect("leaf a")
        .id;
    let leaf_b = engine
        .create_store(
            tn(),
            NewStore {
                parent_id: Some(root),
                kind: StoreKind::Leaf,
                name: "music".to_string(),
                description: "music documents".to_string(),
            },
        )
        .await
        .expect("leaf b")
        .id;
    for (i, (name, title, text)) in [
        ("whale", "Whale", "white whale harpoon ship"),
        ("ocean", "Ocean", "ocean currents marine biology"),
        ("violin", "Violin", "violin concertos chamber music"),
        ("glacier", "Glacier", "glacier erosion mountain geology"),
        ("spray", "Whale Two", "white whale ocean spray"),
        ("orchestra", "Music", "violin chamber concert hall"),
    ]
    .into_iter()
    .enumerate()
    {
        let leaf = if i % 2 == 0 { leaf_a } else { leaf_b };
        ingest_doc(engine, leaf, name, title, text).await;
    }
    Source { root, leaf_a }
}

async fn wait_job(engine: &Engine, source: Uuid, job: Uuid) -> HierarchyJob {
    for _ in 0..3000 {
        let current = engine.hierarchy_job(tn(), source, job).await.expect("job");
        if current.state != "running" {
            return current;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("hierarchy job {job} never left running");
}

async fn subtree_views(engine: &Engine, root: Uuid) -> Vec<StoreView> {
    let all = engine.store_tree(tn()).await.expect("tree");
    let by_id: HashMap<Uuid, &StoreView> = all.iter().map(|s| (s.id, s)).collect();
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        let view = by_id[&id];
        out.push(view.clone());
        stack.extend(view.children.iter().copied());
    }
    out
}

type ChunkData = (i32, String, i32, Option<i32>, Option<i32>, Vec<f32>);

async fn chunks_by_hash(engine: &Engine, leaf_ids: &[Uuid]) -> HashMap<String, Vec<ChunkData>> {
    let rows = sqlx::query(
        "SELECT encode(d.content_hash, 'hex') AS h, c.ord, c.text, c.token_count, \
                c.page_start, c.page_end, c.embedding \
         FROM documents d JOIN chunks c ON c.document_id = d.id \
         WHERE d.store_id = ANY($1) ORDER BY h, c.ord",
    )
    .bind(leaf_ids)
    .fetch_all(&engine.pool)
    .await
    .expect("chunks");
    let mut out: HashMap<String, Vec<ChunkData>> = HashMap::new();
    for row in rows {
        let hash: String = row.get("h");
        let embedding: Vector = row.get("embedding");
        out.entry(hash).or_default().push((
            row.get("ord"),
            row.get("text"),
            row.get("token_count"),
            row.get("page_start"),
            row.get("page_end"),
            embedding.to_vec(),
        ));
    }
    out
}

async fn tree_signature(engine: &Engine, root: Uuid) -> BTreeMap<String, String> {
    let all = engine.store_tree(tn()).await.expect("tree");
    let by_id: HashMap<Uuid, &StoreView> = all.iter().map(|s| (s.id, s)).collect();
    let mut out = BTreeMap::new();
    let mut stack = vec![(root, String::new())];
    while let Some((id, prefix)) = stack.pop() {
        let view = by_id[&id];
        let name = if view.parent_id.is_none() {
            "<root>".to_string()
        } else {
            view.name.clone()
        };
        let path = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}/{name}")
        };
        let mut summaries = engine
            .list_store_summaries(tn(), id)
            .await
            .expect("summaries");
        summaries.sort_by_key(|s| s.ord);
        let texts: Vec<String> = summaries.into_iter().map(|s| s.text).collect();
        let docs: Vec<String> = if view.kind == StoreKind::Leaf {
            sqlx::query_scalar(
                "SELECT encode(content_hash, 'hex') FROM documents \
                 WHERE store_id = $1 ORDER BY content_hash",
            )
            .bind(id)
            .fetch_all(&engine.pool)
            .await
            .expect("doc hashes")
        } else {
            Vec::new()
        };
        out.insert(
            path.clone(),
            format!(
                "{}|{}|{}|{}",
                view.kind.as_str(),
                view.description,
                texts.join("~"),
                docs.join(",")
            ),
        );
        for child in &view.children {
            stack.push((*child, path.clone()));
        }
    }
    out
}

struct RejectChunkEmbedder {
    forbidden: HashSet<String>,
}

impl Embedder for RejectChunkEmbedder {
    fn embed(&mut self, texts: &[String]) -> strata_rag::Result<Vec<Vec<f32>>> {
        if let Some(found) = texts.iter().find(|text| self.forbidden.contains(*text)) {
            return Err(strata_rag::StrataError::Model(format!(
                "chunk text was re-embedded: {found}"
            )));
        }
        FakeEmbedder.embed(texts)
    }
}

#[tokio::test]
async fn builds_deterministic_tree_copies_vectors_generates_summaries_and_swaps_root() {
    let (base, db) = test_engine().await;
    let src = source_tree(&base, "library").await;
    let old_leaf_ids: Vec<Uuid> = subtree_views(&base, src.root)
        .await
        .iter()
        .filter(|s| s.kind == StoreKind::Leaf)
        .map(|s| s.id)
        .collect();
    let source_chunks = chunks_by_hash(&base, &old_leaf_ids).await;
    let forbidden: HashSet<String> =
        sqlx::query_scalar("SELECT text FROM chunks WHERE store_id = ANY($1)")
            .bind(&old_leaf_ids)
            .fetch_all(&base.pool)
            .await
            .expect("source chunk texts")
            .into_iter()
            .collect();
    let engine = make_engine(
        db.pool.clone(),
        Box::new(RejectChunkEmbedder { forbidden }),
        test_config(),
    );
    let options = HierarchyBuildRequest {
        leaf_ids: None,
        leaf_max_tokens: Some(8),
        leaf_max_chunks: Some(2),
        router_fanout: Some(2),
        seed: Some(7),
        delete_source: false,
    };
    let started = engine
        .start_hierarchy(tn(), src.root, options.clone())
        .await
        .expect("start");
    assert_eq!(started.state, "running");
    assert_eq!(started.documents_total, 6);
    let done = wait_job(&engine, src.root, started.job).await;
    assert_eq!(done.state, "done", "{done:?}");
    assert_eq!(done.phase, "done");
    assert_eq!(done.documents_done, done.documents_total);
    assert_eq!(done.nodes_done, done.nodes_total);
    let new_root = done.target_root.expect("target root");
    assert_ne!(new_root, src.root);

    // Atomic swap: the new tree holds the old name; the old tree is retained archived.
    let new_view = engine.get_store(tn(), new_root).await.expect("new root");
    assert_eq!(new_view.name, "library");
    assert_eq!(new_view.kind, StoreKind::Router);
    // The root's description vector embeds its final (swapped) name, not a temporary build key.
    let root_row = sqlx::query("SELECT description, desc_vec FROM stores WHERE id = $1")
        .bind(new_root)
        .fetch_one(&engine.pool)
        .await
        .expect("root row");
    let root_description: String = root_row.get("description");
    let root_desc_vec: Vector = root_row.get("desc_vec");
    let mut expected = FakeEmbedder
        .embed(&[strata_rag::engine::desc_text("library", &root_description)])
        .expect("embed");
    assert_eq!(root_desc_vec.to_vec(), expected.remove(0));
    let old_view = engine.get_store(tn(), src.root).await.expect("old root");
    assert!(
        old_view.name.starts_with("library (previous "),
        "{}",
        old_view.name
    );
    assert_eq!(chunks_by_hash(&engine, &old_leaf_ids).await, source_chunks);

    // Target nodes: bounded leaves, bounded routers, summaries on every node.
    let target_nodes = subtree_views(&engine, new_root).await;
    let target_leaves: Vec<&StoreView> = target_nodes
        .iter()
        .filter(|s| s.kind == StoreKind::Leaf)
        .collect();
    assert!(target_leaves.len() >= 3, "{target_leaves:?}");
    for leaf in &target_leaves {
        assert!(leaf.token_count <= 8, "leaf tokens: {}", leaf.token_count);
        assert!(leaf.chunk_count <= 2, "leaf chunks: {}", leaf.chunk_count);
        let texts = engine
            .list_store_summaries(tn(), leaf.id)
            .await
            .expect("leaf summaries");
        assert!(!texts.is_empty(), "leaf {} has summaries", leaf.id);
    }
    for router in target_nodes.iter().filter(|s| s.kind == StoreKind::Router) {
        assert!(
            router.children.len() <= 2,
            "router fanout: {:?}",
            router.children
        );
        let texts = engine
            .list_store_summaries(tn(), router.id)
            .await
            .expect("router summaries");
        assert!(!texts.is_empty(), "router {} has summaries", router.id);
    }
    let target_ids: Vec<Uuid> = target_nodes.iter().map(|s| s.id).collect();
    let with_digest: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM store_summaries WHERE store_id = ANY($1) \
         AND source_digest IS NOT NULL",
    )
    .bind(target_ids.as_slice())
    .fetch_one(&engine.pool)
    .await
    .expect("summary digests");
    let all_summaries: i64 =
        sqlx::query_scalar("SELECT count(*) FROM store_summaries WHERE store_id = ANY($1)")
            .bind(target_ids.as_slice())
            .fetch_one(&engine.pool)
            .await
            .expect("summary count");
    assert_eq!(with_digest, all_summaries);

    // Documents/chunks/embeddings copied exactly, with no re-embedding.
    let target_leaf_ids: Vec<Uuid> = target_leaves.iter().map(|s| s.id).collect();
    let target_chunks = chunks_by_hash(&engine, &target_leaf_ids).await;
    assert_eq!(target_chunks, source_chunks);
    assert_eq!(
        sqlx::query_scalar::<_, i64>("SELECT count(*) FROM documents WHERE store_id = ANY($1)")
            .bind(&target_leaf_ids)
            .fetch_one(&engine.pool)
            .await
            .unwrap(),
        6
    );

    // The same source content and options produce the same tree shape/content on a second build.
    let src2 = source_tree(&base, "library-two").await;
    let started2 = engine
        .start_hierarchy(tn(), src2.root, options)
        .await
        .expect("start 2");
    let done2 = wait_job(&engine, src2.root, started2.job).await;
    assert_eq!(done2.state, "done", "{done2:?}");
    let sig1 = tree_signature(&engine, new_root).await;
    let sig2 = tree_signature(&engine, done2.target_root.expect("root 2")).await;
    assert_eq!(sig1, sig2, "deterministic tree output");

    // Summary regeneration works on a generated leaf.
    let regenerated = engine
        .generate_store_summaries(tn(), target_leaf_ids[0])
        .await
        .expect("regenerate");
    assert!(!regenerated.is_empty());
}

#[tokio::test]
async fn enforces_budgets_and_rejects_documents_over_budget() {
    let (engine, _db) = test_engine().await;
    let engine = Arc::new(engine);
    let src = source_tree(&engine, "budget").await;
    // Chunk budget 1 with one-chunk docs forces one document per leaf.
    let started = engine
        .start_hierarchy(
            tn(),
            src.root,
            HierarchyBuildRequest {
                leaf_max_tokens: Some(100),
                leaf_max_chunks: Some(1),
                router_fanout: Some(2),
                seed: Some(3),
                leaf_ids: None,
                delete_source: false,
            },
        )
        .await
        .expect("start");
    let done = wait_job(&engine, src.root, started.job).await;
    assert_eq!(done.state, "done", "{done:?}");
    let root = done.target_root.expect("target root");
    let leaves: Vec<StoreView> = subtree_views(&engine, root)
        .await
        .into_iter()
        .filter(|s| s.kind == StoreKind::Leaf)
        .collect();
    assert_eq!(leaves.len(), 6, "one leaf per document budget");
    for leaf in &leaves {
        assert!(leaf.chunk_count <= 1, "{}", leaf.chunk_count);
        assert!(leaf.token_count <= 100, "{}", leaf.token_count);
    }

    // A document over the token budget is refused before a job row is created.
    let src2 = source_tree(&engine, "too-small").await;
    let stores_before: i64 = sqlx::query_scalar("SELECT count(*) FROM stores")
        .fetch_one(&engine.pool)
        .await
        .unwrap();
    let err = engine
        .start_hierarchy(
            tn(),
            src2.root,
            HierarchyBuildRequest {
                leaf_max_tokens: Some(2),
                leaf_max_chunks: None,
                router_fanout: None,
                seed: None,
                leaf_ids: None,
                delete_source: false,
            },
        )
        .await
        .expect_err("over-budget document");
    assert_eq!(err.code(), "invalid_input", "{err}");
    let stores_after: i64 = sqlx::query_scalar("SELECT count(*) FROM stores")
        .fetch_one(&engine.pool)
        .await
        .unwrap();
    assert_eq!(stores_before, stores_after);
    let jobs: i64 = sqlx::query_scalar("SELECT count(*) FROM hierarchy_jobs")
        .fetch_one(&engine.pool)
        .await
        .unwrap();
    assert_eq!(jobs, 1, "only the first job exists");

    // Bad options are 422 before any row is written.
    for bad in [
        HierarchyBuildRequest {
            leaf_max_tokens: Some(engine.cfg.leaf_max_tokens + 1),
            ..Default::default()
        },
        HierarchyBuildRequest {
            leaf_max_chunks: Some(0),
            ..Default::default()
        },
        HierarchyBuildRequest {
            router_fanout: Some(1),
            ..Default::default()
        },
    ] {
        let err = engine
            .start_hierarchy(tn(), src2.root, bad)
            .await
            .expect_err("bad option");
        assert_eq!(err.code(), "invalid_input", "{err}");
    }
    // A non-root source, an empty leaf set, a router in leaf_ids and a foreign leaf are refused.
    let err = engine
        .start_hierarchy(tn(), src2.leaf_a, HierarchyBuildRequest::default())
        .await
        .unwrap_err();
    assert_eq!(err.code(), "invalid_input", "{err}");
    let err = engine
        .start_hierarchy(
            tn(),
            src2.root,
            HierarchyBuildRequest {
                leaf_ids: Some(vec![]),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(err.code(), "invalid_input", "{err}");
    let err = engine
        .start_hierarchy(
            tn(),
            src2.root,
            HierarchyBuildRequest {
                leaf_ids: Some(vec![src2.root]),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(err.code(), "invalid_input", "{err}");
    let err = engine
        .start_hierarchy(
            tn(),
            src2.root,
            HierarchyBuildRequest {
                leaf_ids: Some(vec![Uuid::now_v7()]),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(err.code(), "not_found", "{err}");
}

#[tokio::test]
async fn tenant_and_platform_boundaries_are_enforced() {
    let (engine, _db) = test_engine().await;
    let engine = Arc::new(engine);
    let src = source_tree(&engine, "tenant-tree").await;
    // Another tenant's tree with its own document.
    let other_root = engine
        .create_store(
            other(),
            NewStore {
                parent_id: None,
                kind: StoreKind::Router,
                name: "other-root".to_string(),
                description: "other".to_string(),
            },
        )
        .await
        .unwrap()
        .id;
    let other_leaf = engine
        .create_store(
            other(),
            NewStore {
                parent_id: Some(other_root),
                kind: StoreKind::Leaf,
                name: "other-leaf".to_string(),
                description: "other".to_string(),
            },
        )
        .await
        .unwrap()
        .id;
    let other_text = "secret other tenant document text";
    let other_doc = engine
        .ingest(
            other(),
            other_leaf,
            "other.txt".into(),
            Some("Other".into()),
            other_text,
        )
        .await
        .unwrap();
    let other_doc_id = match other_doc {
        IngestOutcome::Created(d) | IngestOutcome::Existing(d) => d.id,
    };

    let started = engine
        .start_hierarchy(
            tn(),
            src.root,
            HierarchyBuildRequest {
                leaf_max_tokens: Some(8),
                leaf_max_chunks: Some(2),
                router_fanout: Some(2),
                seed: Some(7),
                leaf_ids: None,
                delete_source: false,
            },
        )
        .await
        .expect("start");
    let done = wait_job(&engine, src.root, started.job).await;
    assert_eq!(done.state, "done", "{done:?}");
    let root = done.target_root.unwrap();
    let leaves: Vec<Uuid> = subtree_views(&engine, root)
        .await
        .into_iter()
        .filter(|s| s.kind == StoreKind::Leaf)
        .map(|s| s.id)
        .collect();
    let other_hash: Vec<u8> =
        sqlx::query_scalar("SELECT content_hash FROM documents WHERE id = $1")
            .bind(other_doc_id)
            .fetch_one(&engine.pool)
            .await
            .unwrap();
    let copied_foreign: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM documents WHERE store_id = ANY($1) AND content_hash = $2",
    )
    .bind(&leaves)
    .bind(&other_hash)
    .fetch_one(&engine.pool)
    .await
    .unwrap();
    assert_eq!(copied_foreign, 0, "no cross-tenant copy");

    // Another tenant cannot start, read or resume a job on this source.
    let err = engine
        .start_hierarchy(other(), src.root, HierarchyBuildRequest::default())
        .await
        .unwrap_err();
    assert_eq!(err.code(), "not_found", "{err}");
    let err = engine
        .hierarchy_job(other(), src.root, started.job)
        .await
        .unwrap_err();
    assert_eq!(err.code(), "not_found", "{err}");
    let err = engine
        .resume_hierarchy_job(other(), src.root, started.job)
        .await
        .unwrap_err();
    assert_eq!(err.code(), "not_found", "{err}");
    let err = engine
        .start_hierarchy(
            tn(),
            src.root,
            HierarchyBuildRequest {
                leaf_ids: Some(vec![other_leaf]),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert_eq!(err.code(), "not_found", "{err}");

    // A published platform pack is frozen: building from it is refused as pack_published.
    let mut cfg = test_config();
    cfg.platform_owner = Some(platform());
    let platform_engine = make_engine(engine.pool.clone(), Box::new(FakeEmbedder), cfg);
    let pack_root = platform_engine
        .create_store(
            platform(),
            NewStore {
                parent_id: None,
                kind: StoreKind::Router,
                name: "pack-root".to_string(),
                description: "pack".to_string(),
            },
        )
        .await
        .unwrap()
        .id;
    platform_engine
        .create_store(
            platform(),
            NewStore {
                parent_id: Some(pack_root),
                kind: StoreKind::Leaf,
                name: "pack-leaf".to_string(),
                description: "pack leaf".to_string(),
            },
        )
        .await
        .unwrap();
    let mut conn = engine.pool.acquire().await.unwrap();
    strata_rag::db::platform::register_pack(&mut *conn, platform(), "base", 1, pack_root)
        .await
        .expect("register pack");
    drop(conn);
    strata_rag::db::platform::publish_pack(&engine.pool, "base", 1)
        .await
        .expect("publish pack");
    let err = platform_engine
        .start_hierarchy(platform(), pack_root, HierarchyBuildRequest::default())
        .await
        .unwrap_err();
    assert_eq!(err.code(), "pack_published", "{err}");
}

struct FlakyEmbedder {
    fail: Arc<AtomicBool>,
}

impl Embedder for FlakyEmbedder {
    fn embed(&mut self, texts: &[String]) -> strata_rag::Result<Vec<Vec<f32>>> {
        if self.fail.load(Ordering::SeqCst) {
            return Err(strata_rag::StrataError::Model(
                "provider temporarily unavailable".to_string(),
            ));
        }
        FakeEmbedder.embed(texts)
    }
}

#[tokio::test]
async fn failure_is_atomic_and_resume_continues_from_the_persisted_plan() {
    let (base, db) = test_engine().await;
    let src = source_tree(&base, "resume-tree").await;
    let failing = Arc::new(AtomicBool::new(true));
    let engine = make_engine(
        db.pool.clone(),
        Box::new(FlakyEmbedder {
            fail: Arc::clone(&failing),
        }),
        test_config(),
    );
    let options = HierarchyBuildRequest {
        leaf_max_tokens: Some(8),
        leaf_max_chunks: Some(2),
        router_fanout: Some(2),
        seed: Some(7),
        leaf_ids: None,
        delete_source: false,
    };
    let started = engine
        .start_hierarchy(tn(), src.root, options.clone())
        .await
        .expect("start");
    let failed = wait_job(&engine, src.root, started.job).await;
    assert_eq!(failed.state, "failed", "{failed:?}");
    assert_eq!(failed.phase, "summaries", "{failed:?}");
    assert!(failed.error.is_some(), "{failed:?}");
    assert!(
        failed.documents_done > 0 && failed.nodes_total > 0,
        "{failed:?}"
    );
    assert!(failed.target_root.is_none());

    // Atomic rollback before the final transaction: the source tree and store set are untouched.
    let old_view = engine.get_store(tn(), src.root).await.expect("old root");
    assert_eq!(old_view.name, "resume-tree");
    let store_count: i64 = sqlx::query_scalar("SELECT count(*) FROM stores")
        .fetch_one(&engine.pool)
        .await
        .unwrap();
    assert_eq!(store_count, 3, "root + two source leaves only");
    let doc_count: i64 = sqlx::query_scalar("SELECT count(*) FROM documents")
        .fetch_one(&engine.pool)
        .await
        .unwrap();
    assert_eq!(doc_count, 6);
    let staged_nodes: i64 =
        sqlx::query_scalar("SELECT count(*) FROM hierarchy_job_nodes WHERE job_id = $1")
            .bind(started.job)
            .fetch_one(&engine.pool)
            .await
            .unwrap();
    assert!(staged_nodes > 0, "plan checkpoint persisted");

    // Resume after the provider recovers; the persisted plan is completed.
    failing.store(false, Ordering::SeqCst);
    let resumed = engine
        .resume_hierarchy_job(tn(), src.root, started.job)
        .await
        .expect("resume");
    assert_eq!(resumed.state, "running");
    assert_eq!(resumed.nodes_total, failed.nodes_total);
    let done = wait_job(&engine, src.root, started.job).await;
    assert_eq!(done.state, "done", "{done:?}");
    assert_eq!(done.phase, "done");
    let new_root = done.target_root.expect("target root");
    let new_view = engine.get_store(tn(), new_root).await.expect("new root");
    assert_eq!(new_view.name, "resume-tree");
    let old_view = engine.get_store(tn(), src.root).await.expect("old root");
    assert!(old_view.name.starts_with("resume-tree (previous "));
    let staged_left: i64 =
        sqlx::query_scalar("SELECT count(*) FROM hierarchy_job_nodes WHERE job_id = $1")
            .bind(started.job)
            .fetch_one(&engine.pool)
            .await
            .unwrap();
    assert_eq!(staged_left, 0, "staging cleaned after commit");
    let err = engine
        .resume_hierarchy_job(tn(), src.root, started.job)
        .await
        .unwrap_err();
    assert_eq!(err.code(), "conflict", "a done job cannot resume");
}

#[tokio::test]
async fn source_change_after_checkpoint_prevents_resume_and_writes_nothing() {
    let (base, db) = test_engine().await;
    let src = source_tree(&base, "changed-tree").await;
    let failing = Arc::new(AtomicBool::new(true));
    let engine = make_engine(
        db.pool.clone(),
        Box::new(FlakyEmbedder {
            fail: Arc::clone(&failing),
        }),
        test_config(),
    );
    let started = engine
        .start_hierarchy(
            tn(),
            src.root,
            HierarchyBuildRequest {
                leaf_max_tokens: Some(8),
                leaf_max_chunks: Some(2),
                router_fanout: Some(2),
                seed: Some(7),
                leaf_ids: None,
                delete_source: false,
            },
        )
        .await
        .expect("start");
    let failed = wait_job(&engine, src.root, started.job).await;
    assert_eq!(failed.state, "failed");
    // The source gains a document before the resume.
    ingest_doc(
        &base,
        src.leaf_a,
        "new",
        "New",
        "new document after checkpoint",
    )
    .await;
    failing.store(false, Ordering::SeqCst);
    engine
        .resume_hierarchy_job(tn(), src.root, started.job)
        .await
        .expect("resume starts");
    let after = wait_job(&engine, src.root, started.job).await;
    assert_eq!(after.state, "failed", "{after:?}");
    assert!(
        after
            .error
            .as_deref()
            .is_some_and(|e| e.contains("changed")),
        "{after:?}"
    );
    assert!(after.target_root.is_none());
    let old_view = engine.get_store(tn(), src.root).await.expect("old root");
    assert_eq!(old_view.name, "changed-tree");
}

#[tokio::test]
async fn delete_source_flag_removes_the_old_tree_in_the_swap_transaction() {
    let (engine, _db) = test_engine().await;
    let engine = Arc::new(engine);
    let src = source_tree(&engine, "replace-me").await;
    let started = engine
        .start_hierarchy(
            tn(),
            src.root,
            HierarchyBuildRequest {
                leaf_max_tokens: Some(8),
                leaf_max_chunks: Some(2),
                router_fanout: Some(2),
                seed: Some(7),
                leaf_ids: None,
                delete_source: true,
            },
        )
        .await
        .expect("start");
    let done = wait_job(&engine, src.root, started.job).await;
    assert_eq!(done.state, "done", "{done:?}");
    let new_root = done.target_root.expect("target root");
    let new_view = engine.get_store(tn(), new_root).await.expect("new root");
    assert_eq!(new_view.name, "replace-me");
    let err = engine.get_store(tn(), src.root).await.unwrap_err();
    assert_eq!(err.code(), "not_found", "old root deleted: {err}");
    let roots: i64 =
        sqlx::query_scalar("SELECT count(*) FROM stores WHERE tenant = $1 AND parent_id IS NULL")
            .bind(tn().id())
            .fetch_one(&engine.pool)
            .await
            .unwrap();
    assert_eq!(roots, 1, "only the new root remains");
}

#[tokio::test]
async fn api_starts_polls_and_resumes_with_tenant_scoping() {
    let (engine, _db) = test_engine().await;
    let engine = Arc::new(engine);
    let src = source_tree(&engine, "api-tree").await;
    let app = strata_rag::api::router(Arc::clone(&engine)).expect("router");

    let body = json!({
        "leaf_max_tokens": 8,
        "leaf_max_chunks": 2,
        "router_fanout": 2,
        "seed": 7
    });
    let req = Request::builder()
        .method("POST")
        .uri(format!("/api/stores/{}/hierarchy", src.root))
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app
        .clone()
        .oneshot(common::with_tenant(req))
        .await
        .expect("infallible");
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let started: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(status, StatusCode::ACCEPTED, "{started}");
    let job = started["job"].as_str().expect("job id").to_string();
    assert_eq!(started["state"], "running");

    let mut done = Value::Null;
    for _ in 0..3000 {
        let resp = app
            .clone()
            .oneshot(common::with_tenant(
                Request::builder()
                    .uri(format!("/api/stores/{}/hierarchy/{job}", src.root))
                    .body(Body::empty())
                    .unwrap(),
            ))
            .await
            .expect("infallible");
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        if value["state"] != "running" {
            done = value;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(done["state"], "done", "{done}");
    assert!(done["target_root"].is_string(), "{done}");

    // Another tenant cannot read the job.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/api/stores/{}/hierarchy/{job}", src.root))
                .header("x-tenant-id", common::OTHER_TENANT)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .expect("infallible");
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);

    // Unknown body fields are 422.
    let req = Request::builder()
        .method("POST")
        .uri(format!("/api/stores/{}/hierarchy", src.root))
        .header("content-type", "application/json")
        .body(Body::from(json!({"unknown": true}).to_string()))
        .unwrap();
    let resp = app
        .oneshot(common::with_tenant(req))
        .await
        .expect("infallible");
    assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
}
