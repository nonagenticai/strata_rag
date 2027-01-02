//! Passage selection of the document funnel (`funnel::passages`, `db::passages`): the chunk that
//! answers is found wherever it stands, text never leaves the caller's scope or filter, and a
//! document that gives no passage is reported.

mod common;

use std::collections::HashMap;
use std::time::{Duration, Instant};

use common::{TestDb, other, test_engine, tn};

use pgvector::Vector;
use strata_rag::Tenant;
use strata_rag::db::passages::{MAX_CHUNKS, Scope, chunk_bodies, match_chunks};
use strata_rag::db::search::{ChunkFilter, Owners};
use strata_rag::db::siblings::siblings;
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::funnel::budget::Budget;
use strata_rag::funnel::judge::{Asked, judge};
use strata_rag::funnel::passages::{Request, Selection, Shape, select};
use strata_rag::funnel::retrieve::documents_about;
use strata_rag::funnel::{Candidate, Intent, Limits, Scored, Stage, context};
use strata_rag::inference::InferenceHandle;
use strata_rag::routing::RoutingCache;
use strata_rag::search::DenseGroup;
use strata_rag::vecmath::DIM;
use uuid::Uuid;

/// Longer than any read here takes.
const SOON: Duration = Duration::from_secs(30);

const QUESTION: &str = "When does berth PORT-4821 reopen?";
const ANSWER: &str = "Berth PORT-4821 reopens on 14 March.";

/// A root and one leaf for each of `names`.
async fn leaves(engine: &Engine, tenant: Tenant, names: &[&str]) -> Vec<Uuid> {
    let store = |parent_id, kind, name: &str| NewStore {
        parent_id,
        kind,
        name: name.to_string(),
        description: name.to_string(),
    };
    let root = engine
        .create_store(tenant, store(None, StoreKind::Router, "library"))
        .await
        .expect("root")
        .id;
    let mut out = Vec::new();
    for name in names {
        let leaf = engine
            .create_store(tenant, store(Some(root), StoreKind::Leaf, name))
            .await
            .expect("leaf");
        out.push(leaf.id);
    }
    out
}

/// Ingests one document; every paragraph of about 30 words becomes one chunk.
async fn ingest(engine: &Engine, tenant: Tenant, leaf: Uuid, source: &str, text: &str) -> Uuid {
    engine
        .ingest(
            tenant,
            leaf,
            source.to_string(),
            Some(format!("Title of {source}")),
            text,
        )
        .await
        .expect("ingest")
        .document()
        .id
}

/// Eight paragraphs of 30 words; the fifth ends with `ANSWER` (6 words).
fn eight_paragraphs() -> String {
    (0..8)
        .map(|p| {
            let n = if p == 4 { 24 } else { 30 };
            let words: Vec<String> = (0..n).map(|w| format!("filler{p}x{w}")).collect();
            let tail = if p == 4 { ANSWER } else { "" };
            format!("{} {tail}", words.join(" "))
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn axis(i: usize) -> Vec<f32> {
    let mut v = vec![0.0; DIM];
    v[i] = 1.0;
    v
}

/// Puts the chunk at `ord` on axis `near` and the document's other chunks on axis 9.
async fn point_at(db: &TestDb, document: Uuid, ord: i32, near: usize) {
    sqlx::query(
        "UPDATE chunks SET embedding = CASE WHEN ord = $2 THEN $3 ELSE $4 END \
         WHERE document_id = $1",
    )
    .bind(document)
    .bind(ord)
    .bind(Vector::from(axis(near)))
    .bind(Vector::from(axis(9)))
    .execute(&db.pool)
    .await
    .expect("set vectors");
}

async fn chunk_at(db: &TestDb, document: Uuid, ord: i32) -> Uuid {
    sqlx::query_scalar("SELECT id FROM chunks WHERE document_id = $1 AND ord = $2")
        .bind(document)
        .bind(ord)
        .fetch_one(&db.pool)
        .await
        .expect("chunk")
}

fn candidates(documents: &[Uuid]) -> Vec<Candidate> {
    documents
        .iter()
        .map(|document| Candidate {
            group: 0,
            document: *document,
            retrieval: 0.0,
            ranks: Vec::new(),
            chunk: None,
        })
        .collect()
}

fn one_each() -> Shape {
    Shape {
        per_document: 1,
        ..Shape::default()
    }
}

async fn run(
    db: &TestDb,
    groups: &[DenseGroup<'_>],
    filter: &ChunkFilter,
    question: &str,
    candidates: &[Candidate],
) -> Selection {
    let request = Request {
        owners: Owners::from(tn()),
        groups,
        filter,
        question,
        rewrites: &[],
        shape: one_each(),
        until: Instant::now() + SOON,
    };
    select(&db.pool, request, candidates).await
}

#[tokio::test]
async fn the_answer_in_the_fifth_of_eight_chunks_is_chosen() {
    let (engine, db) = test_engine().await;
    let leaf = leaves(&engine, tn(), &["harbour"]).await;
    let doc = ingest(&engine, tn(), leaf[0], "log.md", &eight_paragraphs()).await;
    let chunks: i64 = sqlx::query_scalar("SELECT count(*) FROM chunks WHERE document_id = $1")
        .bind(doc)
        .fetch_one(&db.pool)
        .await
        .expect("count");
    assert_eq!(chunks, 8, "one chunk a paragraph");
    let fifth = chunk_at(&db, doc, 4).await;
    let q_vecs = [axis(0)];
    let groups = [DenseGroup {
        leaves: &leaf,
        q_vecs: &q_vecs,
    }];
    let any = ChunkFilter::default();

    // The vectors point at the first chunk; only the fifth has the identifier.
    point_at(&db, doc, 0, 0).await;
    let got = run(&db, &groups, &any, QUESTION, &candidates(&[doc])).await;
    assert_eq!(got.degraded, []);
    assert_eq!(got.passages.len(), 1);
    assert_eq!(got.passages[0].chunk, fifth);
    let text = &got.passages[0].text;
    assert!(text.starts_with("Title of log.md\n"), "{text}");
    assert!(text.contains(ANSWER), "{text}");

    // No word in common: the vector finds the chunk.
    point_at(&db, doc, 4, 0).await;
    let got = run(&db, &groups, &any, "mooring calendar", &candidates(&[doc])).await;
    assert_eq!(got.passages[0].chunk, fifth);
}

#[tokio::test]
async fn text_stays_in_the_callers_scope_and_the_order_is_the_candidates() {
    let (engine, db) = test_engine().await;
    let mine = leaves(&engine, tn(), &["open", "closed"]).await;
    let theirs = leaves(&engine, other(), &["open"]).await;
    let a = ingest(&engine, tn(), mine[0], "a.md", ANSWER).await;
    let b = ingest(&engine, tn(), mine[0], "b.md", &format!("{ANSWER} Again.")).await;
    let unread = ingest(&engine, tn(), mine[1], "c.md", ANSWER).await;
    let foreign = ingest(&engine, other(), theirs[0], "d.md", ANSWER).await;
    // Naming the other tenant's leaf and document does not open them.
    let searched = [mine[0], theirs[0]];
    let q_vecs = [axis(0)];
    let groups = [DenseGroup {
        leaves: &searched,
        q_vecs: &q_vecs,
    }];
    let any = ChunkFilter::default();
    let mut list = candidates(&[foreign, b, unread, a, b]);
    list[0].chunk = Some(chunk_at(&db, foreign, 0).await);

    let got = run(&db, &groups, &any, QUESTION, &list).await;
    let documents: Vec<Uuid> = got.passages.iter().map(|p| p.document).collect();
    assert_eq!(documents, [b, a]);
    assert_eq!(got.degraded.len(), 1, "{:?}", got.degraded);
    assert_eq!(got.degraded[0].stage, Stage::Passages);
    assert!(got.degraded[0].reason.starts_with("2 of 4 documents"));
    assert_eq!(got, run(&db, &groups, &any, QUESTION, &list).await);

    // The statement that reads text applies the scope itself.
    let scope = Scope {
        owners: Owners::from(tn()),
        leaves: &searched,
        filter: &any,
    };
    let ids = [
        chunk_at(&db, foreign, 0).await,
        chunk_at(&db, unread, 0).await,
    ];
    assert_eq!(chunk_bodies(&db.pool, scope, &ids, SOON).await.unwrap(), []);
}

#[tokio::test]
async fn the_request_filter_is_respected() {
    let (engine, db) = test_engine().await;
    let leaf = leaves(&engine, tn(), &["harbour"]).await;
    let a = ingest(&engine, tn(), leaf[0], "a.md", ANSWER).await;
    let b = ingest(&engine, tn(), leaf[0], "b.md", &format!("{ANSWER} Again.")).await;
    sqlx::query(
        "UPDATE documents SET source_id = 'wiki', metadata = '{\"kind\": \"log\"}' WHERE id = $1",
    )
    .bind(b)
    .execute(&db.pool)
    .await
    .expect("tag b");
    let q_vecs = [axis(0)];
    let groups = [DenseGroup {
        leaves: &leaf,
        q_vecs: &q_vecs,
    }];
    let only_b = [
        ChunkFilter {
            sources: Some(vec!["b.md".to_string()]),
            ..ChunkFilter::default()
        },
        ChunkFilter {
            source_ids: Some(vec!["wiki".to_string()]),
            ..ChunkFilter::default()
        },
        ChunkFilter {
            metadata: Some(serde_json::json!({"kind": "log"})),
            ..ChunkFilter::default()
        },
        ChunkFilter {
            exclude_chunks: vec![chunk_at(&db, a, 0).await],
            ..ChunkFilter::default()
        },
    ];
    for filter in only_b {
        let got = run(&db, &groups, &filter, QUESTION, &candidates(&[a, b])).await;
        let documents: Vec<Uuid> = got.passages.iter().map(|p| p.document).collect();
        assert_eq!(documents, [b], "{filter:?}");
        assert!(got.degraded[0].reason.starts_with("1 of 2 documents"));
    }
}

#[tokio::test]
async fn each_embedding_model_is_compared_with_its_own_vectors() {
    let (engine, db) = test_engine().await;
    let leaf = leaves(&engine, tn(), &["one", "two"]).await;
    let one = ingest(&engine, tn(), leaf[0], "one.md", &eight_paragraphs()).await;
    let two = ingest(&engine, tn(), leaf[1], "two.md", &eight_paragraphs()).await;
    point_at(&db, one, 2, 1).await;
    point_at(&db, two, 6, 2).await;
    let (first, second) = ([axis(1)], [axis(2)]);
    let groups = [
        DenseGroup {
            leaves: &leaf[..1],
            q_vecs: &first,
        },
        DenseGroup {
            leaves: &leaf[1..],
            q_vecs: &second,
        },
    ];
    let any = ChunkFilter::default();
    let got = run(
        &db,
        &groups,
        &any,
        "mooring calendar",
        &candidates(&[two, one]),
    )
    .await;
    let chunks: Vec<Uuid> = got.passages.iter().map(|p| p.chunk).collect();
    assert_eq!(
        chunks,
        [chunk_at(&db, two, 6).await, chunk_at(&db, one, 2).await]
    );
}

#[tokio::test]
async fn chunks_report_their_distances_and_terms() {
    let (engine, db) = test_engine().await;
    let leaf = leaves(&engine, tn(), &["harbour"]).await;
    let text = "Two cranes, see PORT-4821 of 2026-03-04, release v2.14.3.";
    let doc = ingest(&engine, tn(), leaf[0], "a.md", text).await;
    point_at(&db, doc, 0, 1).await;
    let terms = [
        "PORT-4821",
        "4821",
        "crane",
        "2026-03-04",
        "v2.14.3",
        "PORT-4822",
        "2.14.3",
        "the",
    ]
    .map(str::to_string);
    let any = ChunkFilter::default();
    let scope = Scope {
        owners: Owners::from(tn()),
        leaves: &leaf,
        filter: &any,
    };
    let vectors = [axis(0), axis(1)];
    let rows = match_chunks(&db.pool, scope, &[doc], &[], &vectors, &terms, SOON)
        .await
        .expect("match");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].distances, [1.0, 0.0]);
    assert_eq!(rows[0].terms, 0b0001_1111);
    assert!(!rows[0].cut);

    let rows = match_chunks(&db.pool, scope, &[doc], &[], &[], &[], SOON)
        .await
        .expect("match without vectors or terms");
    assert_eq!((rows[0].distances.len(), rows[0].terms), (0, 0));
}

#[tokio::test]
async fn a_very_long_document_is_bounded_and_says_so() {
    let (engine, db) = test_engine().await;
    let leaf = leaves(&engine, tn(), &["harbour"]).await;
    let doc = ingest(&engine, tn(), leaf[0], "long.md", "opening words").await;
    sqlx::query(
        "INSERT INTO chunks (id, document_id, store_id, ord, text, token_count, embedding) \
         SELECT gen_random_uuid(), $1, $2, n, 'part ' || n, 2, $3 FROM generate_series(1, $4) n",
    )
    .bind(doc)
    .bind(leaf[0])
    .bind(Vector::from(axis(9)))
    .bind(MAX_CHUNKS + 5)
    .execute(&db.pool)
    .await
    .expect("add chunks");
    let last = MAX_CHUNKS + 5;
    point_at(&db, doc, last, 0).await;
    let q_vecs = [axis(0)];
    let groups = [DenseGroup {
        leaves: &leaf,
        q_vecs: &q_vecs,
    }];
    let any = ChunkFilter::default();
    let mut list = candidates(&[doc]);
    let got = run(&db, &groups, &any, "mooring calendar", &list).await;
    assert_eq!(got.passages.len(), 1);
    assert_ne!(got.passages[0].chunk, chunk_at(&db, doc, last).await);
    assert!(
        got.degraded[0].reason.contains("too long"),
        "{:?}",
        got.degraded
    );

    // The chunk retrieval found is compared although it stands past the bound.
    list[0].chunk = Some(chunk_at(&db, doc, last).await);
    let got = run(&db, &groups, &any, "mooring calendar", &list).await;
    assert_eq!(Some(got.passages[0].chunk), list[0].chunk);
}

#[tokio::test]
async fn a_failed_read_is_reported_for_its_documents() {
    let (engine, db) = test_engine().await;
    let leaf = leaves(&engine, tn(), &["harbour"]).await;
    let a = ingest(&engine, tn(), leaf[0], "a.md", ANSWER).await;
    // A vector of another length makes the comparison fail in the database.
    let q_vecs = [vec![1.0; 3]];
    let groups = [DenseGroup {
        leaves: &leaf,
        q_vecs: &q_vecs,
    }];
    let any = ChunkFilter::default();
    let got = run(&db, &groups, &any, QUESTION, &candidates(&[a])).await;
    assert_eq!(got.passages, []);
    assert_eq!(got.degraded.len(), 1);
    assert_eq!(
        got.degraded[0].reason,
        "1 of 1 documents were not read completely: a read failed"
    );
}

#[tokio::test]
async fn the_database_itself_stops_a_read_that_takes_too_long() {
    let (engine, db) = test_engine().await;
    let leaf = leaves(&engine, tn(), &["harbour"]).await;
    let doc = ingest(&engine, tn(), leaf[0], "log.md", &eight_paragraphs()).await;
    let any = ChunkFilter::default();
    let scope = Scope {
        owners: Owners::from(tn()),
        leaves: &leaf,
        filter: &any,
    };
    let chunk = chunk_at(&db, doc, 0).await;
    let mut held = db.pool.begin().await.expect("transaction");
    let pid = common::backend_pid(&mut held).await;
    sqlx::query("LOCK TABLE chunks, documents, stores, document_origins IN ACCESS EXCLUSIVE MODE")
        .execute(&mut *held)
        .await
        .expect("lock");

    // the pool's own statement timeout is 30 s
    let within = Duration::from_millis(300);
    let started = Instant::now();
    let matched = match_chunks(&db.pool, scope, &[doc], &[], &[], &[], within).await;
    assert!(matched.is_err());
    let bodies = chunk_bodies(&db.pool, scope, &[chunk], within).await;
    assert!(bodies.is_err());
    let related = siblings(&db.pool, tn(), &leaf, &[doc], 5, &any, within).await;
    assert!(related.is_err());
    let owners = Owners::from(tn());
    let sources = context::build(&db.pool, owners, &[doc], &HashMap::new(), 1_000, within).await;
    assert!(sources.is_err());
    let topics = ["berths".to_string()];
    let about = documents_about(&db.pool, tn(), &leaf, &topics, within).await;
    assert!(about.is_err());
    let tree = RoutingCache::default();
    let tree = tree.get_within(&db.pool, tn(), Budget::new(within)).await;
    assert!(tree.is_err());
    let asked = Asked {
        question: QUESTION,
        intent: Intent::Single,
        parts: &[],
    };
    let scored = [Scored {
        document: doc,
        best: None,
        retrieval_rank: 0,
        fused: 1.0,
    }];
    let inf = InferenceHandle::fake();
    let limits = Limits::default();
    let judged = judge(&inf, &db.pool, owners, asked, &scored, &[], limits, within).await;
    assert_eq!(judged.documents[0].document, doc);
    assert_eq!(
        judged.degraded.expect("the loss is named").reason,
        "the documents could not be read in time"
    );
    assert!(started.elapsed() < Duration::from_secs(15));
    common::wait_until_none_blocked_by(&db.pool, pid).await;
    held.rollback().await.expect("rollback");

    // the limit went with its transaction
    let setting: String = sqlx::query_scalar("SHOW statement_timeout")
        .fetch_one(&db.pool)
        .await
        .expect("setting");
    assert_eq!(setting, "30s");
}
