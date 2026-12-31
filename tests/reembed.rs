//! `strata reembed` (`Engine::reembed_tree`): after an embed-provider switch, a tenant's tree is
//! refused with 409 `embed_model_mismatch` until every chunk, every store's `desc_vec` and the
//! content / profile rollups are recomputed with the new provider and the tree is tagged with its
//! model; then queries answer again.

mod common;

use std::sync::{Arc, Mutex, mpsc};

use common::{other, test_engine, tn};

use pgvector::Vector;
use serde_json::json;
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::{Engine, desc_text};
use strata_rag::error::StrataError;
use strata_rag::inference::{Embedder, FakeEmbedder, FakeReranker, InferenceHandle};
use strata_rag::ingest::{
    IngestRequest, KnowledgeTag, SourceTag, profile_embed_text, title_embed_text,
};
use strata_rag::providers::Providers;
use strata_rag::query::QueryRequest;
use strata_rag::reembed::REEMBED_MAX_PASSES;
use strata_rag::vecmath::cosine;
use uuid::Uuid;

const MODEL_B: &str = "acme/reversed@1024";

/// "Model B": the fake embedder's vectors reversed. Same words still land close together, but
/// every vector differs from model A's, so a chunk that was not re-embedded is detectable.
struct Reversed;

impl Embedder for Reversed {
    fn embed(&mut self, texts: &[String]) -> strata_rag::Result<Vec<Vec<f32>>> {
        let mut v = FakeEmbedder.embed(texts)?;
        for x in &mut v {
            x.reverse();
        }
        Ok(v)
    }
}

fn model_b(text: &str) -> Vec<f32> {
    Reversed.embed(&[text.to_string()]).unwrap().remove(0)
}

fn switch_to_b(engine: &mut Engine) {
    engine.providers = Providers::fixed(
        InferenceHandle::in_process(Box::new(Reversed), Box::new(FakeReranker))
            .with_embed_model_id(MODEL_B),
    );
}

fn new_store(parent_id: Option<Uuid>, kind: StoreKind, name: &str) -> NewStore {
    NewStore {
        parent_id,
        kind,
        name: name.to_string(),
        description: format!("{name} holds documents about {name}"),
    }
}

fn query(text: &str) -> QueryRequest {
    serde_json::from_value(json!({"query": text, "route_mode": "embed", "min_score": -1.0}))
        .unwrap()
}

struct Tree {
    root: Uuid,
    deep: Uuid,
    sea: Uuid,
}

/// root router → leaf `sea`, router `deep` → leaf `abyss`; one document per leaf.
async fn tree(engine: &Engine) -> Tree {
    let root = engine
        .create_store(tn(), new_store(None, StoreKind::Router, "root"))
        .await
        .unwrap()
        .id;
    let sea = engine
        .create_store(tn(), new_store(Some(root), StoreKind::Leaf, "sea"))
        .await
        .unwrap()
        .id;
    let deep = engine
        .create_store(tn(), new_store(Some(root), StoreKind::Router, "deep"))
        .await
        .unwrap()
        .id;
    let abyss = engine
        .create_store(tn(), new_store(Some(deep), StoreKind::Leaf, "abyss"))
        .await
        .unwrap()
        .id;
    engine
        .ingest(
            tn(),
            sea,
            "sea.txt".into(),
            None,
            "The harpoon struck the white whale. The crew cheered on the deck of the ship.",
        )
        .await
        .unwrap();
    engine
        .ingest(
            tn(),
            abyss,
            "abyss.txt".into(),
            None,
            "Anglerfish hunt in the dark abyss with a glowing lure far below the surface.",
        )
        .await
        .unwrap();
    Tree { root, deep, sea }
}

async fn chunk_count(engine: &Engine) -> usize {
    let n: i64 = sqlx::query_scalar("SELECT count(*) FROM chunks")
        .fetch_one(&engine.pool)
        .await
        .unwrap();
    n as usize
}

fn close(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5)
}

#[tokio::test]
async fn a_switched_provider_is_refused_until_the_tree_is_reembedded() {
    let (mut engine, _db) = test_engine().await;
    let t = tree(&engine).await;
    let chunks = chunk_count(&engine).await;
    assert!(chunks >= 2, "both documents chunked");
    assert!(
        !engine
            .query(tn(), &query("white whale"))
            .await
            .unwrap()
            .results
            .is_empty()
    );

    switch_to_b(&mut engine);
    let err = engine.query(tn(), &query("white whale")).await.unwrap_err();
    assert_eq!((err.code(), err.status()), ("embed_model_mismatch", 409));

    let report = engine.reembed_tree(tn(), t.root, 1).await.unwrap();
    assert_eq!(report.stores, 4);
    assert_eq!(report.chunks, chunks);
    assert_eq!(report.embed_model, MODEL_B);

    // every store is tagged with model B and its desc_vec is model B's
    let stores: Vec<(String, String, String, Vector)> =
        sqlx::query_as("SELECT name, description, embed_model, desc_vec FROM stores")
            .fetch_all(&engine.pool)
            .await
            .unwrap();
    assert_eq!(stores.len(), 4);
    for (name, description, model, desc_vec) in &stores {
        assert_eq!(model, MODEL_B, "{name}");
        assert!(
            close(&desc_vec.to_vec(), &model_b(&desc_text(name, description))),
            "{name}: desc_vec re-embedded"
        );
    }
    // every chunk holds model B's vector of its own text
    let rows: Vec<(String, Vector)> = sqlx::query_as("SELECT text, embedding FROM chunks")
        .fetch_all(&engine.pool)
        .await
        .unwrap();
    assert_eq!(rows.len(), chunks);
    for (text, v) in &rows {
        assert!(close(&v.to_vec(), &model_b(text)), "chunk {text:?}");
    }
    // the rollups follow: a leaf's content_vec is the mean of its new chunk vectors, and the
    // routers above it are recomputed from their children
    let sea_content: Vector = sqlx::query_scalar("SELECT content_vec FROM stores WHERE id = $1")
        .bind(t.sea)
        .fetch_one(&engine.pool)
        .await
        .unwrap();
    let sea_chunks: Vec<Vector> =
        sqlx::query_scalar("SELECT embedding FROM chunks WHERE store_id = $1")
            .bind(t.sea)
            .fetch_all(&engine.pool)
            .await
            .unwrap();
    let mut mean = vec![0.0f32; strata_rag::vecmath::DIM];
    for c in &sea_chunks {
        for (m, x) in mean.iter_mut().zip(c.to_vec()) {
            *m += x;
        }
    }
    strata_rag::vecmath::l2_normalize(&mut mean);
    assert!(cosine(&sea_content.to_vec(), &mean) > 0.9999);
    for router in [t.root, t.deep] {
        let (content, profile): (Option<Vector>, Vector) =
            sqlx::query_as("SELECT content_vec, profile_vec FROM stores WHERE id = $1")
                .bind(router)
                .fetch_one(&engine.pool)
                .await
                .unwrap();
        let content = content.expect("router content_vec").to_vec();
        // model B's vectors are model A's reversed: the router's rollup must be in B's space
        let desc: Vector = sqlx::query_scalar("SELECT desc_vec FROM stores WHERE id = $1")
            .bind(router)
            .fetch_one(&engine.pool)
            .await
            .unwrap();
        let expected = strata_rag::vecmath::profile(
            &desc.to_vec(),
            Some(content.as_slice()),
            engine.cfg.profile_alpha,
        );
        assert!(close(&profile.to_vec(), &expected), "profile recomputed");
    }

    let resp = engine.query(tn(), &query("white whale")).await.unwrap();
    assert!(!resp.results.is_empty());
    assert!(
        resp.results[0].text.contains("whale"),
        "{:?}",
        resp.results[0].text
    );
    // and writes into the tree work again under model B
    engine
        .ingest(
            tn(),
            t.sea,
            "more.txt".into(),
            None,
            "A second whale surfaced near the ship.",
        )
        .await
        .unwrap();
}

#[tokio::test]
async fn reembed_takes_the_tenant_root_only() {
    let (mut engine, _db) = test_engine().await;
    let t = tree(&engine).await;
    switch_to_b(&mut engine);
    // a subtree re-embedded under a model-A ancestor would mix two vector spaces in the rollups
    let err = engine.reembed_tree(tn(), t.deep, 8).await.unwrap_err();
    assert!(matches!(err, StrataError::InvalidInput(_)), "{err:?}");
    // another tenant's root is not found, exactly like a missing one
    let err = engine.reembed_tree(other(), t.root, 8).await.unwrap_err();
    assert!(matches!(err, StrataError::NotFound(_)), "{err:?}");
    let err = engine.reembed_tree(tn(), t.root, 0).await.unwrap_err();
    assert!(matches!(err, StrataError::InvalidInput(_)), "{err:?}");
    // nothing was changed by the refusals
    let models: Vec<String> = sqlx::query_scalar("SELECT DISTINCT embed_model FROM stores")
        .fetch_all(&engine.pool)
        .await
        .unwrap();
    assert_eq!(models, vec!["BAAI/bge-m3@1024".to_string()]);
}

#[tokio::test]
async fn reembedding_with_the_same_model_is_a_noop_in_effect() {
    let (engine, _db) = test_engine().await;
    let t = tree(&engine).await;
    let before: Vec<(Uuid, Vector)> =
        sqlx::query_as("SELECT id, embedding FROM chunks ORDER BY id")
            .fetch_all(&engine.pool)
            .await
            .unwrap();
    let report = engine.reembed_tree(tn(), t.root, 3).await.unwrap();
    assert_eq!(report.chunks, before.len());
    let after: Vec<(Uuid, Vector)> = sqlx::query_as("SELECT id, embedding FROM chunks ORDER BY id")
        .fetch_all(&engine.pool)
        .await
        .unwrap();
    assert_eq!(before.len(), after.len());
    for ((a, va), (b, vb)) in before.iter().zip(&after) {
        assert_eq!(a, b);
        assert!(close(&va.to_vec(), &vb.to_vec()));
    }
    assert!(
        !engine
            .query(tn(), &query("anglerfish lure"))
            .await
            .unwrap()
            .results
            .is_empty()
    );
}

/// `strata reembed` runs in its own process: the serving process's routing cache must see the
/// re-embedded tree on its next query, without a restart. Two engines on one database stand in
/// for the server and the CLI (each has its own routing cache).
#[tokio::test]
async fn a_reembed_by_another_process_is_seen_by_the_server() {
    let (mut server, db) = test_engine().await;
    let t = tree(&server).await;
    switch_to_b(&mut server);
    // the server caches the model-A tree and refuses it
    let err = server.query(tn(), &query("white whale")).await.unwrap_err();
    assert_eq!(err.code(), "embed_model_mismatch");
    assert_eq!(server.cache.cached_tenants().await, vec![tn()]);

    let mut cli = Engine::new(
        db.pool.clone(),
        InferenceHandle::fake(),
        std::sync::Arc::new(strata_rag::text::WhitespaceCounter),
        common::test_config(),
    );
    switch_to_b(&mut cli);
    cli.reembed_tree(tn(), t.root, 8).await.unwrap();

    // the server never heard of it, and answers 200 on its next query
    let resp = server.query(tn(), &query("white whale")).await.unwrap();
    assert!(resp.results[0].text.contains("whale"));

    // any other store write by the other process is seen too: a new leaf is routed to
    let leaf = cli
        .create_store(tn(), new_store(Some(t.root), StoreKind::Leaf, "lake"))
        .await
        .unwrap()
        .id;
    cli.ingest(
        tn(),
        leaf,
        "lake.txt".into(),
        None,
        "Pike and perch swim in the cold lake.",
    )
    .await
    .unwrap();
    let tree = server.cache.get(&server.pool, tn()).await.unwrap();
    assert!(tree.nodes.contains_key(&leaf));
    let resp = server.query(tn(), &query("pike perch lake")).await.unwrap();
    assert!(
        resp.results.iter().any(|r| r.text.contains("Pike")),
        "{:?}",
        resp.results.iter().map(|r| &r.text).collect::<Vec<_>>()
    );
}

/// A tree far larger than one batch: chunks are embedded, staged and written `batch` at a time,
/// and still every chunk ends up with model B's vector of its own text, the leaves' running sums
/// (migration 0020) are rebuilt from the new vectors, and the run leaves no staged rows behind.
#[tokio::test]
async fn a_reembed_larger_than_one_batch_rewrites_every_chunk() {
    let (mut engine, _db) = test_engine().await;
    let t = tree(&engine).await;
    for i in 0..6 {
        let text = (0..120)
            .map(|w| format!("tide{i}w{w}{}", if w % 10 == 9 { "." } else { "" }))
            .collect::<Vec<_>>()
            .join(" ");
        engine
            .ingest(tn(), t.sea, format!("tide{i}.txt"), None, &text)
            .await
            .unwrap();
    }
    let chunks = chunk_count(&engine).await;
    let batch = 4;
    assert!(chunks > 5 * batch, "{chunks} chunks: several batches");

    switch_to_b(&mut engine);
    let report = engine.reembed_tree(tn(), t.root, batch).await.unwrap();
    assert_eq!(report.chunks, chunks);
    assert_eq!(report.stores, 4);

    let rows: Vec<(String, Vector)> = sqlx::query_as("SELECT text, embedding FROM chunks")
        .fetch_all(&engine.pool)
        .await
        .unwrap();
    assert_eq!(rows.len(), chunks);
    for (text, v) in &rows {
        assert!(close(&v.to_vec(), &model_b(text)), "chunk {text:?}");
    }
    let staged: i64 = sqlx::query_scalar("SELECT count(*) FROM reembed_staging")
        .fetch_one(&engine.pool)
        .await
        .unwrap();
    assert_eq!(staged, 0, "the run's staged vectors are removed");

    // the leaf's running sum is the sum of its new vectors, and its centroid their mean
    let (sum, n): (Option<Vec<f64>>, i64) =
        sqlx::query_as("SELECT content_sum, content_chunks FROM stores WHERE id = $1")
            .bind(t.sea)
            .fetch_one(&engine.pool)
            .await
            .unwrap();
    let sea: Vec<Vector> = sqlx::query_scalar("SELECT embedding FROM chunks WHERE store_id = $1")
        .bind(t.sea)
        .fetch_all(&engine.pool)
        .await
        .unwrap();
    assert_eq!(n, sea.len() as i64);
    let mut want = vec![0.0f64; strata_rag::vecmath::DIM];
    for c in &sea {
        for (w, x) in want.iter_mut().zip(c.to_vec()) {
            *w += f64::from(x);
        }
    }
    let sum = sum.expect("content_sum set");
    assert!(
        sum.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-4),
        "content_sum rebuilt from model B's vectors"
    );
    let content: Vector = sqlx::query_scalar("SELECT content_vec FROM stores WHERE id = $1")
        .bind(t.sea)
        .fetch_one(&engine.pool)
        .await
        .unwrap();
    let mut mean: Vec<f32> = want.iter().map(|x| *x as f32).collect();
    strata_rag::vecmath::l2_normalize(&mut mean);
    assert!(cosine(&content.to_vec(), &mean) > 0.9999);

    let resp = engine.query(tn(), &query("tide3w42")).await.unwrap();
    assert!(!resp.results.is_empty());
}

/// Store summary passages are node-level vectors; `reembed_tree` rewrites them into the new model
/// in the same transaction, so a multi-level query never mixes vector spaces.
#[tokio::test]
async fn a_reembed_rewrites_store_summaries_into_the_new_model() {
    let (mut engine, _db) = test_engine().await;
    let t = tree(&engine).await;
    let text = "root summary about the sea and the abyss";
    engine
        .put_store_summaries(tn(), t.root, vec![text.to_string()])
        .await
        .unwrap();
    let before: Vec<(Uuid, String, Vector)> =
        sqlx::query_as("SELECT id, embed_model, embedding FROM store_summaries")
            .fetch_all(&engine.pool)
            .await
            .unwrap();
    assert_eq!(before.len(), 1);
    assert_ne!(before[0].1, MODEL_B);

    switch_to_b(&mut engine);
    engine.reembed_tree(tn(), t.root, 16).await.unwrap();

    let after: Vec<(Uuid, String, String, Vector)> =
        sqlx::query_as("SELECT id, text, embed_model, embedding FROM store_summaries")
            .fetch_all(&engine.pool)
            .await
            .unwrap();
    assert_eq!(after.len(), 1);
    assert_eq!(after[0].0, before[0].0, "the summary row id is kept");
    assert_eq!(after[0].1, text);
    assert_eq!(after[0].2, MODEL_B);
    assert!(
        close(&after[0].3.to_vec(), &model_b(text)),
        "the summary has model B's vector"
    );
}

const ABYSS: &str = "Anglerfish hunt in the dark abyss with a glowing lure far below the surface.";

fn model_a(text: &str) -> Vec<f32> {
    FakeEmbedder.embed(&[text.to_string()]).unwrap().remove(0)
}

/// Model A, stopping the first time it is given exactly the text `at`: it says so on `reached` and
/// goes on after `release`. `seen` keeps every text it embeds.
struct Gated {
    at: String,
    gate: Option<(tokio::sync::oneshot::Sender<()>, mpsc::Receiver<()>)>,
    seen: Arc<Mutex<Vec<String>>>,
}

impl Embedder for Gated {
    fn embed(&mut self, texts: &[String]) -> strata_rag::Result<Vec<Vec<f32>>> {
        self.seen.lock().unwrap().extend_from_slice(texts);
        if texts.contains(&self.at)
            && let Some((reached, release)) = self.gate.take()
        {
            let _ = reached.send(());
            let _ = release.recv();
        }
        FakeEmbedder.embed(texts)
    }
}

struct Gate {
    engine: Engine,
    reached: tokio::sync::oneshot::Receiver<()>,
    release: mpsc::Sender<()>,
    seen: Arc<Mutex<Vec<String>>>,
}

fn gated(pool: &sqlx::PgPool, at: &str) -> Gate {
    let (reached_tx, reached) = tokio::sync::oneshot::channel();
    let (release, release_rx) = mpsc::channel();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let embedder = Gated {
        at: at.to_string(),
        gate: Some((reached_tx, release_rx)),
        seen: Arc::clone(&seen),
    };
    let engine = Engine::new(
        pool.clone(),
        InferenceHandle::in_process(Box::new(embedder), Box::new(FakeReranker)),
        Arc::new(strata_rag::text::WhitespaceCounter),
        common::test_config(),
    );
    Gate {
        engine,
        reached,
        release,
        seen,
    }
}

/// Every chunk, title and profile vector in the database is `embed`'s of the current text, title
/// and label. For documents of one chunk.
async fn assert_all_vectors(pool: &sqlx::PgPool, embed: fn(&str) -> Vec<f32>) {
    #[derive(sqlx::FromRow)]
    struct Row {
        source: String,
        title: Option<String>,
        text: String,
        embedding: Vector,
        title_embedding: Option<Vector>,
        profile_text: Option<String>,
        profile_embedding: Option<Vector>,
    }
    let rows: Vec<Row> = sqlx::query_as(
        "SELECT d.source, d.title, c.text, c.embedding, d.title_embedding, d.profile_text, \
                d.profile_embedding::vector AS profile_embedding \
         FROM documents d JOIN chunks c ON c.document_id = d.id",
    )
    .fetch_all(pool)
    .await
    .unwrap();
    assert!(!rows.is_empty());
    // the profile vector is stored in half precision
    let near = |got: Option<Vector>, want: Vec<f32>| {
        let got = got.expect("a vector").to_vec();
        got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-3)
    };
    for r in rows {
        let (title, source) = (r.title.as_deref(), r.source.as_str());
        assert!(near(Some(r.embedding), embed(&r.text)), "{source}: chunk");
        let want = title_embed_text(title, source).unwrap();
        assert!(near(r.title_embedding, embed(&want)), "{source}: title");
        let want = profile_embed_text(title, source, &r.text).unwrap();
        assert_eq!(r.profile_text.as_ref(), Some(&want), "{source}");
        assert!(near(r.profile_embedding, embed(&want)), "{source}: profile");
    }
}

/// A tree re-embedded in its own model takes writes meanwhile. Every document that changed after
/// its vectors were staged gets the vectors of what it is at the end, and no other is embedded again.
#[tokio::test]
async fn documents_changed_during_a_reembed_end_with_their_own_vectors() {
    let (engine, db) = test_engine().await;
    let t = tree(&engine).await;
    let tag = |key: &str| SourceTag {
        source_id: Some("log".to_string()),
        item_key: Some(key.to_string()),
        ..SourceTag::default()
    };
    let deliver = |key: &'static str, title: &'static str, text: &'static str| {
        engine.ingest_document(
            tn(),
            IngestRequest {
                store_id: t.sea,
                source: "log".to_string(),
                title: Some(title.to_string()),
                text,
                tag: tag(key),
            },
        )
    };
    let put =
        |id: Uuid, key: &str, label: &'static str, title: &'static str, text: &'static str| {
            engine.replace_document_with(
                tn(),
                id,
                label,
                Some(title),
                text,
                tag(key),
                KnowledgeTag::default(),
            )
        };
    deliver("a", "Draft a", "the anchor holds").await.unwrap();
    let b = deliver("b", "Draft b", "the bilge is dry").await.unwrap();
    let c = deliver("c", "Draft c", "the compass turns").await.unwrap();
    let sea: Uuid = sqlx::query_scalar("SELECT id FROM documents WHERE source = 'sea.txt'")
        .fetch_one(&db.pool)
        .await
        .unwrap();

    let Gate {
        engine: reembedder,
        reached,
        release,
        seen,
    } = gated(&db.pool, ABYSS);
    let (report, ()) = tokio::join!(reembedder.reembed_tree(tn(), t.root, 2), async {
        reached.await.expect("the chunks are being embedded");
        deliver("a", "Anchor", "the anchor holds").await.unwrap();
        put(b.document().id, "b", "deck", "Bilge", "the bilge is dry")
            .await
            .unwrap();
        put(
            c.document().id,
            "c",
            "log",
            "Draft c",
            "the compass is lost",
        )
        .await
        .unwrap();
        deliver("d", "Davits", "the davits creak").await.unwrap();
        engine.delete_document(tn(), sea).await.unwrap();
        release.send(()).unwrap();
    });
    assert_eq!(report.unwrap().chunks, chunk_count(&engine).await);
    assert_all_vectors(&db.pool, model_a).await;
    let titles: Vec<Option<String>> =
        sqlx::query_scalar("SELECT title FROM documents WHERE source_id = 'log' ORDER BY item_key")
            .fetch_all(&db.pool)
            .await
            .unwrap();
    let want = ["Anchor", "Bilge", "Draft c", "Davits"].map(|t| Some(t.to_string()));
    assert_eq!(titles, want);
    let seen = seen.lock().unwrap();
    assert_eq!(seen.iter().filter(|t| *t == ABYSS).count(), 1);
}

#[tokio::test]
async fn a_reembed_leaves_every_title_and_profile_in_the_new_model() {
    let (mut engine, db) = test_engine().await;
    let t = tree(&engine).await;
    // one document without a profile, one whose title changed without new vectors
    for sql in [
        "UPDATE documents SET profile_text = NULL, profile_embedding = NULL \
         WHERE source = 'abyss.txt'",
        "UPDATE documents SET title = 'Whaling' WHERE source = 'sea.txt'",
    ] {
        sqlx::query(sql).execute(&db.pool).await.unwrap();
    }
    switch_to_b(&mut engine);
    engine.reembed_tree(tn(), t.root, 1).await.unwrap();
    assert_all_vectors(&db.pool, model_b).await;
    let left = engine.backfill_profiles(tn(), None, 16, false).await;
    assert_eq!(left.unwrap().documents, 0, "nothing is left to backfill");
}

/// A leaf split while its documents are embedded: they are in stores the run did not know, and
/// still end in the new model, each text embedded once.
#[tokio::test]
async fn a_leaf_split_during_a_reembed_ends_in_the_new_model() {
    let (mut engine, db) = test_engine().await;
    let t = tree(&engine).await;
    engine
        .ingest(tn(), t.sea, "x".into(), None, "the anchor holds")
        .await
        .unwrap();
    switch_to_b(&mut engine);
    engine.reembed_tree(tn(), t.root, 8).await.unwrap();

    // `gated` embeds with model a, so this run switches the tree back
    let Gate {
        engine: reembedder,
        reached,
        release,
        seen,
    } = gated(&db.pool, ABYSS);
    let (report, ()) = tokio::join!(reembedder.reembed_tree(tn(), t.root, 2), async {
        reached.await.expect("the chunks are being embedded");
        engine.split_leaf(tn(), t.sea).await.unwrap();
        release.send(()).unwrap();
    });
    let report = report.unwrap();
    assert_eq!(report.chunks, chunk_count(&engine).await);
    let models: Vec<String> = sqlx::query_scalar("SELECT embed_model FROM stores")
        .fetch_all(&db.pool)
        .await
        .unwrap();
    assert_eq!(models.len(), report.stores);
    assert!(
        models.iter().all(|m| *m == report.embed_model),
        "{models:?}"
    );
    assert_all_vectors(&db.pool, model_a).await;
    let seen = seen.lock().unwrap();
    assert_eq!(seen.iter().filter(|t| *t == ABYSS).count(), 1);
}

/// A write that embedded its texts before the switch must not store them after it.
#[tokio::test]
async fn a_write_that_outlives_a_model_switch_is_refused() {
    for replace in [false, true] {
        let (mut engine, db) = test_engine().await;
        let t = tree(&engine).await;
        sqlx::query("DELETE FROM documents WHERE source = 'abyss.txt'")
            .execute(&db.pool)
            .await
            .unwrap();
        let sea: Uuid = sqlx::query_scalar("SELECT id FROM documents")
            .fetch_one(&db.pool)
            .await
            .unwrap();
        switch_to_b(&mut engine);
        let Gate {
            engine: writer,
            reached,
            release,
            ..
        } = gated(&db.pool, ABYSS);
        let write = async {
            if replace {
                let tag = SourceTag::default();
                writer
                    .replace_document_with(
                        tn(),
                        sea,
                        "x",
                        None,
                        ABYSS,
                        tag,
                        KnowledgeTag::default(),
                    )
                    .await
                    .map(|_| ())
            } else {
                writer
                    .ingest(tn(), t.sea, "x".to_string(), None, ABYSS)
                    .await
                    .map(|_| ())
            }
        };
        let (written, ()) = tokio::join!(write, async {
            reached.await.expect("the write embeds its text");
            engine.reembed_tree(tn(), t.root, 8).await.unwrap();
            release.send(()).unwrap();
        });
        assert_eq!(written.unwrap_err().code(), "embed_model_mismatch");
        let sources: Vec<String> = sqlx::query_scalar("SELECT source FROM documents")
            .fetch_all(&db.pool)
            .await
            .unwrap();
        assert_eq!(sources, ["sea.txt"]);
        assert_all_vectors(&db.pool, model_b).await;
    }
}

/// A backfill that embedded a batch before the switch must not store it after it. The leaf's first
/// document is written before the switch, its second is the batch in between.
#[tokio::test]
async fn a_backfill_that_outlives_a_model_switch_stops() {
    for profiles in [false, true] {
        let (mut engine, db) = test_engine().await;
        let t = tree(&engine).await;
        engine
            .ingest(tn(), t.sea, "late.txt".into(), None, "The tide turns late.")
            .await
            .unwrap();
        sqlx::query(
            "UPDATE documents SET title_embedding = NULL, profile_text = NULL, \
                                  profile_embedding = NULL WHERE store_id = $1",
        )
        .bind(t.sea)
        .execute(&db.pool)
        .await
        .unwrap();
        let at = if profiles {
            profile_embed_text(None, "late.txt", "The tide turns late.")
        } else {
            title_embed_text(None, "late.txt")
        };
        switch_to_b(&mut engine);
        let Gate {
            engine: old,
            reached,
            release,
            ..
        } = gated(&db.pool, &at.unwrap());
        let backfill = async {
            if profiles {
                old.backfill_profiles(tn(), Some(t.sea), 1, true).await
            } else {
                old.backfill_titles(tn(), Some(t.sea), 1).await
            }
        };
        let (report, ()) = tokio::join!(backfill, async {
            reached.await.expect("the second batch is being embedded");
            let written: i64 = sqlx::query_scalar(
                "SELECT count(*) FROM documents WHERE source = 'sea.txt' \
                   AND (title_embedding IS NOT NULL OR profile_embedding IS NOT NULL)",
            )
            .fetch_one(&db.pool)
            .await
            .unwrap();
            assert_eq!(written, 1, "the first batch is stored");
            engine.reembed_tree(tn(), t.root, 8).await.unwrap();
            release.send(()).unwrap();
        });
        assert_eq!(report.unwrap_err().code(), "embed_model_mismatch");
        assert_all_vectors(&db.pool, model_b).await;
    }
}

/// A store's new description that was embedded before the switch must not be stored after it.
#[tokio::test]
async fn a_store_update_that_outlives_a_model_switch_is_refused() {
    let (mut engine, db) = test_engine().await;
    let t = tree(&engine).await;
    switch_to_b(&mut engine);
    let Gate {
        engine: writer,
        reached,
        release,
        ..
    } = gated(&db.pool, &desc_text("sea", "old ships"));
    let update = writer.update_store(tn(), t.sea, None, Some("old ships".to_string()));
    let (updated, ()) = tokio::join!(update, async {
        reached.await.expect("the description is being embedded");
        engine.reembed_tree(tn(), t.root, 8).await.unwrap();
        release.send(()).unwrap();
    });
    assert_eq!(updated.unwrap_err().code(), "embed_model_mismatch");
    let stores: Vec<(String, String, Vector)> =
        sqlx::query_as("SELECT name, description, desc_vec FROM stores")
            .fetch_all(&db.pool)
            .await
            .unwrap();
    assert_eq!(stores.len(), 4);
    for (name, description, desc_vec) in stores {
        assert_ne!(description, "old ships");
        let want = model_b(&desc_text(&name, &description));
        assert!(close(&desc_vec.to_vec(), &want), "{name}");
    }
}

/// Model A, saying so on `reached` each time it is given the title of a draft of `sea.txt`, and
/// going on after a message on `release`, or at once when nobody can send one any more.
struct Overtaken {
    reached: tokio::sync::mpsc::UnboundedSender<()>,
    release: mpsc::Receiver<()>,
    seen: Arc<Mutex<Vec<String>>>,
}

impl Embedder for Overtaken {
    fn embed(&mut self, texts: &[String]) -> strata_rag::Result<Vec<Vec<f32>>> {
        self.seen.lock().unwrap().extend_from_slice(texts);
        if texts
            .iter()
            .any(|t| t.starts_with("Draft ") && t.ends_with(" sea.txt"))
        {
            let _ = self.reached.send(());
            let _ = self.release.recv();
        }
        FakeEmbedder.embed(texts)
    }
}

#[tokio::test]
async fn a_reembed_gives_up_on_steady_writers_and_the_next_run_uses_its_vectors() {
    let (engine, db) = test_engine().await;
    let t = tree(&engine).await;
    let (reached_tx, mut reached) = tokio::sync::mpsc::unbounded_channel();
    let (release, release_rx) = mpsc::channel();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let embedder = Overtaken {
        reached: reached_tx,
        release: release_rx,
        seen: Arc::clone(&seen),
    };
    let reembedder = Engine::new(
        db.pool.clone(),
        InferenceHandle::in_process(Box::new(embedder), Box::new(FakeReranker)),
        Arc::new(strata_rag::text::WhitespaceCounter),
        common::test_config(),
    );
    let rename = |n: usize| {
        sqlx::query("UPDATE documents SET title = $1 WHERE source = 'sea.txt'")
            .bind(format!("Draft {n}"))
            .execute(&db.pool)
    };
    rename(0).await.unwrap();
    let before: Vec<(Uuid, Vector)> =
        sqlx::query_as("SELECT id, title_embedding FROM documents ORDER BY id")
            .fetch_all(&db.pool)
            .await
            .unwrap();

    let (failed, ()) = tokio::join!(reembedder.reembed_tree(tn(), t.root, 8), async {
        for n in 1..=REEMBED_MAX_PASSES {
            reached.recv().await.expect("a pass embeds the title");
            rename(n).await.unwrap();
            release.send(()).unwrap();
        }
    });
    let failed = failed.unwrap_err();
    assert_eq!((failed.code(), failed.is_retryable()), ("conflict", true));
    let after: Vec<(Uuid, Vector)> =
        sqlx::query_as("SELECT id, title_embedding FROM documents ORDER BY id")
            .fetch_all(&db.pool)
            .await
            .unwrap();
    assert_eq!(before, after, "nothing was written");

    drop(release);
    reembedder.reembed_tree(tn(), t.root, 8).await.unwrap();
    assert_all_vectors(&db.pool, model_a).await;
    let embedded = |text: &str| seen.lock().unwrap().iter().filter(|t| *t == text).count();
    assert_eq!(embedded(ABYSS), 1, "in the first pass of the first run");
    assert_eq!(embedded("abyss.txt"), 1);
    let staged: i64 = sqlx::query_scalar("SELECT count(*) FROM reembed_staging")
        .fetch_one(&db.pool)
        .await
        .unwrap();
    assert_eq!(staged, 0);
}

/// A run that was killed leaves the title and profile vectors of model A. Only a run with the same
/// provider goes on with them, and not when it is told to start afresh.
#[tokio::test]
async fn vectors_an_unfinished_run_left_are_used_only_with_the_same_provider() {
    for (source, fresh, reused) in [
        ("https://one.test m", false, true),
        ("https://two.test m", false, false),
        ("https://one.test m", true, false),
    ] {
        let (mut engine, db) = test_engine().await;
        let t = tree(&engine).await;
        let Gate {
            engine: mut killed,
            reached,
            release,
            ..
        } = gated(&db.pool, ABYSS);
        killed.providers = Providers::fixed(
            killed
                .inference_for(tn(), None)
                .await
                .unwrap()
                .with_embed_source("https://one.test m"),
        );
        tokio::select! {
            _ = killed.reembed_tree(tn(), t.root, 8) => panic!("it waits for its chunks"),
            r = reached => r.expect("the titles are staged, the chunks are being embedded"),
        }
        drop(release);

        // replaced under the same model name, so the tree does not refuse it
        engine.providers = Providers::fixed(
            InferenceHandle::in_process(Box::new(Reversed), Box::new(FakeReranker))
                .with_embed_source(source),
        );
        engine
            .reembed_tree_with(tn(), t.root, 8, fresh)
            .await
            .unwrap();
        if reused {
            let title: Vector = sqlx::query_scalar(
                "SELECT title_embedding FROM documents WHERE source = 'abyss.txt'",
            )
            .fetch_one(&db.pool)
            .await
            .unwrap();
            assert!(close(&title.to_vec(), &model_a("abyss.txt")));
        } else {
            assert_all_vectors(&db.pool, model_b).await;
        }
    }
}
