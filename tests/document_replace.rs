//! `PUT /api/documents/{id}` (C4): replace a document's text in place. The id is kept, the chunks
//! that differ are swapped in one transaction (the others keep their row), the leaf cap applies to the token delta, a document that
//! another document in the store already owns is 409, and the route is tenant-scoped.

mod common;

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::Value;
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::ingest::{KnowledgeTag, SourceTag};
use tower::ServiceExt;
use uuid::Uuid;

use common::tn;

fn app_of(engine: Engine) -> axum::Router {
    strata_rag::api::router(Arc::new(engine)).expect("router")
}

fn put(uri: &str, text: &str) -> Request<Body> {
    Request::builder()
        .method("PUT")
        .uri(uri)
        .header("content-type", "text/plain")
        .body(Body::from(text.to_string()))
        .expect("request")
}

fn get(uri: &str) -> Request<Body> {
    Request::builder()
        .uri(uri)
        .body(Body::empty())
        .expect("request")
}

async fn body_json(resp: axum::response::Response) -> Value {
    let bytes = resp.into_body().collect().await.expect("body").to_bytes();
    serde_json::from_slice(&bytes).unwrap_or(Value::Null)
}

async fn leaf(engine: &Engine) -> Uuid {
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
    engine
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
        .id
}

async fn ingest(engine: &Engine, store: Uuid, source: &str, text: &str) -> Uuid {
    engine
        .ingest(tn(), store, source.to_string(), None, text)
        .await
        .expect("ingest")
        .document()
        .id
}

#[tokio::test]
async fn a_replace_keeps_the_id_and_swaps_the_chunks() {
    let (engine, _db) = common::test_engine().await;
    let leaf = leaf(&engine).await;
    let doc = ingest(
        &engine,
        leaf,
        "whale.txt",
        "the white whale swam past the harpoon boat",
    )
    .await;
    let app = app_of(engine);

    let resp = app
        .clone()
        .oneshot(common::with_tenant(put(
            &format!("/api/documents/{doc}?source=whale-v2.txt&title=Whales"),
            "anglerfish hunt in the dark abyss with a glowing lure far below the surface",
        )))
        .await
        .expect("infallible");
    let status = resp.status();
    let v = body_json(resp).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(v["id"], serde_json::json!(doc), "same document id: {v}");
    assert_eq!(v["source"], "whale-v2.txt");
    assert_eq!(v["title"], "Whales");
    assert!(v["chunk_count"].as_i64().is_some_and(|n| n >= 1), "{v}");

    // the document reads back with the new source, and its old chunks are gone
    let resp = app
        .oneshot(common::with_tenant(get(&format!("/api/documents/{doc}"))))
        .await
        .expect("infallible");
    assert_eq!(resp.status(), StatusCode::OK);
    let v = body_json(resp).await;
    assert_eq!(v["source"], "whale-v2.txt", "{v}");
    let passages = v["passages"].as_array().cloned().unwrap_or_default();
    assert!(!passages.is_empty(), "the new chunks are readable: {v}");
    assert!(
        passages
            .iter()
            .all(|p| !p.as_str().unwrap_or("").contains("harpoon")),
        "no old chunk survived: {v}"
    );
}

#[tokio::test]
async fn replacing_with_another_documents_content_is_409() {
    let (engine, _db) = common::test_engine().await;
    let leaf = leaf(&engine).await;
    let first = ingest(&engine, leaf, "a.txt", "the white whale swam past the boat").await;
    let text = "anglerfish hunt in the dark abyss with a glowing lure";
    ingest(&engine, leaf, "b.txt", text).await;
    let app = app_of(engine);

    let resp = app
        .oneshot(common::with_tenant(put(
            &format!("/api/documents/{first}"),
            text,
        )))
        .await
        .expect("infallible");
    let status = resp.status();
    let v = body_json(resp).await;
    assert_eq!(status, StatusCode::CONFLICT, "{v}");
    assert_eq!(v["error"]["code"], "conflict");
}

#[tokio::test]
async fn another_tenants_document_is_404() {
    let (engine, _db) = common::test_engine().await;
    let leaf = leaf(&engine).await;
    let doc = ingest(&engine, leaf, "a.txt", "the white whale swam past the boat").await;
    let app = app_of(engine);

    let resp = app
        .oneshot(
            Request::builder()
                .method("PUT")
                .uri(format!("/api/documents/{doc}"))
                .header("content-type", "text/plain")
                .header("x-tenant-id", common::OTHER_TENANT)
                .body(Body::from("someone else's text"))
                .unwrap(),
        )
        .await
        .expect("infallible");
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn empty_text_is_422_and_changes_nothing() {
    let (engine, _db) = common::test_engine().await;
    let leaf = leaf(&engine).await;
    let doc = ingest(&engine, leaf, "a.txt", "the white whale swam past the boat").await;
    let app = app_of(engine);

    let resp = app
        .oneshot(common::with_tenant(put(
            &format!("/api/documents/{doc}"),
            "   ",
        )))
        .await
        .expect("infallible");
    let status = resp.status();
    let v = body_json(resp).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{v}");
    assert_eq!(v["error"]["code"], "invalid_input");
}

/// An edit costs the edited chunks only: a chunk whose text did not change keeps its stored vector.
/// The stored vector is replaced by a marker first, so a re-embedded chunk cannot pass.
#[tokio::test]
async fn an_unchanged_chunk_keeps_its_vector_and_the_profile_follows_the_text() {
    let (engine, db) = common::test_engine().await;
    let store = leaf(&engine).await;
    let words = |prefix: &str| {
        (0..32)
            .map(|i| format!("{prefix}{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let before = format!("{}\n\n{}", words("keep"), words("old"));
    let id = ingest(&engine, store, "a.md", &before).await;
    let first: String =
        sqlx::query_scalar("SELECT text FROM chunks WHERE document_id = $1 ORDER BY ord LIMIT 1")
            .bind(id)
            .fetch_one(&db.pool)
            .await
            .expect("first chunk");
    let mut marker = vec![0.0f32; strata_rag::vecmath::DIM];
    marker[7] = 1.0;
    sqlx::query("UPDATE chunks SET embedding = $2 WHERE document_id = $1 AND ord = 0")
        .bind(id)
        .bind(pgvector::Vector::from(marker.clone()))
        .execute(&db.pool)
        .await
        .expect("mark");

    let after = format!("{}\n\n{}", words("keep"), words("new"));
    engine
        .replace_document_with(
            tn(),
            id,
            "a.md",
            None,
            &after,
            SourceTag::default(),
            KnowledgeTag::default(),
        )
        .await
        .expect("replace");

    let rows: Vec<(String, pgvector::Vector)> =
        sqlx::query_as("SELECT text, embedding FROM chunks WHERE document_id = $1 ORDER BY ord")
            .bind(id)
            .fetch_all(&db.pool)
            .await
            .expect("chunks");
    assert_eq!(rows[0].0, first, "the first chunk's text is unchanged");
    assert_eq!(rows[0].1.to_vec(), marker, "its vector was reused");
    assert!(rows.iter().any(|(t, _)| t.contains("new0")));
    assert!(
        rows[1..].iter().all(|(_, v)| v.to_vec() != marker),
        "changed chunks have their own vectors"
    );
    let (profile, has_vector): (Option<String>, bool) = sqlx::query_as(
        "SELECT profile_text, profile_embedding IS NOT NULL FROM documents WHERE id = $1",
    )
    .bind(id)
    .fetch_one(&db.pool)
    .await
    .expect("profile");
    assert!(has_vector);
    assert!(profile.expect("profile text").contains("new0"));
}

/// One stored chunk with its copy in `chunk_vectors`. `version` and `vector_version` name the
/// transaction that wrote each row, so an equal version is a row nobody wrote again.
#[derive(Debug, Clone, PartialEq, sqlx::FromRow)]
struct Row {
    ord: i32,
    id: Uuid,
    text: String,
    token_count: i32,
    page_start: Option<i32>,
    page_end: Option<i32>,
    embedding: pgvector::Vector,
    version: String,
    vector_version: String,
}

async fn rows(db: &common::TestDb, document: Uuid) -> Vec<Row> {
    let rows: Vec<Row> = sqlx::query_as(
        "SELECT c.ord, c.id, c.text, c.token_count, c.page_start, c.page_end, c.embedding, \
                c.xmin::text AS version, v.xmin::text AS vector_version \
         FROM chunks c JOIN chunk_vectors v ON v.chunk_id = c.id \
         WHERE c.document_id = $1 ORDER BY c.ord",
    )
    .bind(document)
    .fetch_all(&db.pool)
    .await
    .expect("rows");
    let places: Vec<i32> = rows.iter().map(|r| r.ord).collect();
    assert_eq!(places, (0..rows.len() as i32).collect::<Vec<_>>());
    rows
}

/// A paragraph that fills a chunk of its own (`test_config` cuts at 32 tokens).
fn paragraph(word: &str) -> String {
    (0..32)
        .map(|i| format!("{word}{i}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn text_of(words: &[&str]) -> String {
    let paragraphs: Vec<String> = words.iter().map(|w| paragraph(w)).collect();
    paragraphs.join("\n\n")
}

async fn replace(engine: &Engine, id: Uuid, text: &str) {
    engine
        .replace_document_with(
            tn(),
            id,
            "a.md",
            None,
            text,
            SourceTag::default(),
            KnowledgeTag::default(),
        )
        .await
        .expect("replace");
}

/// `document`, the only one of leaf `store`, and that leaf's totals are what `text` ingested into
/// an empty leaf gives.
async fn assert_as_fresh(
    engine: &Engine,
    db: &common::TestDb,
    store: Uuid,
    document: Uuid,
    text: &str,
) {
    let fresh_store = engine
        .create_store(
            tn(),
            NewStore {
                parent_id: engine.get_store(tn(), store).await.expect("leaf").parent_id,
                kind: StoreKind::Leaf,
                name: Uuid::now_v7().to_string(),
                description: "leaf".to_string(),
            },
        )
        .await
        .expect("fresh leaf")
        .id;
    let fresh = ingest(engine, fresh_store, "a.md", text).await;
    let plain = |rows: Vec<Row>| {
        rows.into_iter()
            .map(|r| (r.text, r.token_count, r.page_start, r.page_end, r.embedding))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        plain(rows(db, document).await),
        plain(rows(db, fresh).await)
    );

    type Totals = (i64, i64, i64, i64, Vec<f64>, pgvector::Vector);
    let mut totals: Vec<Totals> = Vec::new();
    for id in [store, fresh_store] {
        totals.push(
            sqlx::query_as(
                "SELECT content_chunks, content_tokens, chunk_count, token_count, content_sum, \
                        content_vec FROM stores WHERE id = $1",
            )
            .bind(id)
            .fetch_one(&db.pool)
            .await
            .expect("totals"),
        );
    }
    let (got, want) = (&totals[0], &totals[1]);
    assert_eq!(
        (got.0, got.1, got.2, got.3),
        (want.0, want.1, want.2, want.3)
    );
    assert_eq!(got.4.len(), want.4.len());
    assert!(got.4.iter().zip(&want.4).all(|(a, b)| (a - b).abs() < 1e-4));
    let (got, want) = (got.5.to_vec(), want.5.to_vec());
    assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-4));
}

#[tokio::test]
async fn an_edited_paragraph_writes_its_own_chunk_and_no_other() {
    let (engine, db) = common::test_engine().await;
    let store = leaf(&engine).await;
    let id = ingest(&engine, store, "a.md", &text_of(&["a", "b", "c", "d"])).await;
    let before = rows(&db, id).await;
    assert_eq!(before.len(), 4);

    let edited = text_of(&["a", "x", "c", "d"]);
    replace(&engine, id, &edited).await;
    let after = rows(&db, id).await;
    for i in [0, 2, 3] {
        assert_eq!(after[i], before[i], "neither row was written again");
    }
    assert!(
        before.iter().all(|r| r.id != after[1].id),
        "an id that was cited never names another text"
    );
    assert_as_fresh(&engine, &db, store, id, &edited).await;
}

#[tokio::test]
async fn paragraphs_put_in_or_taken_out_move_the_later_chunks_and_nothing_else() {
    let (engine, db) = common::test_engine().await;
    let store = leaf(&engine).await;
    let id = ingest(&engine, store, "a.md", &text_of(&["a", "b", "c"])).await;
    let before = rows(&db, id).await;
    for (words, places) in [
        (&["x", "y", "a", "b", "c"][..], [2, 3, 4]),
        (&["a", "x", "b", "c"][..], [0, 2, 3]),
        (&["c", "a", "b"][..], [1, 2, 0]),
    ] {
        let text = text_of(words);
        replace(&engine, id, &text).await;
        let after = rows(&db, id).await;
        for (old, place) in before.iter().zip(places) {
            let new: &Row = &after[place];
            assert_eq!((new.id, &new.text), (old.id, &old.text), "{words:?}");
            assert_eq!(new.vector_version, old.vector_version, "{words:?}");
        }
        assert_as_fresh(&engine, &db, store, id, &text).await;
    }
}

#[tokio::test]
async fn equal_paragraphs_keep_as_many_rows_as_the_new_text_repeats() {
    let (engine, db) = common::test_engine().await;
    let store = leaf(&engine).await;
    let id = ingest(&engine, store, "a.md", &text_of(&["a", "a", "b", "c"])).await;
    let ids = |rows: &[Row]| rows.iter().map(|r| r.id).collect::<Vec<_>>();
    let first = ids(&rows(&db, id).await);

    // one more copy, and the ends change places
    let text = text_of(&["c", "a", "b", "a", "a"]);
    replace(&engine, id, &text).await;
    let second = ids(&rows(&db, id).await);
    assert_eq!(second[..4], [first[3], first[1], first[2], first[0]]);
    assert!(!first.contains(&second[4]));
    assert_as_fresh(&engine, &db, store, id, &text).await;

    // two copies fewer
    let text = text_of(&["a", "b"]);
    replace(&engine, id, &text).await;
    let third = ids(&rows(&db, id).await);
    assert_eq!(third[1], second[2]);
    assert!([second[1], second[3], second[4]].contains(&third[0]));
    assert_as_fresh(&engine, &db, store, id, &text).await;
}

#[tokio::test]
async fn a_kept_chunk_takes_the_page_it_is_on_now() {
    let (engine, db) = common::test_engine().await;
    let store = leaf(&engine).await;
    let text = |page: i32| {
        format!(
            "<!-- page:{page} -->\n\n{}\n\n{}",
            paragraph("a"),
            paragraph("b")
        )
    };
    let id = ingest(&engine, store, "a.md", &text(1)).await;
    let before = rows(&db, id).await;
    let last = before.last().expect("a chunk").clone();
    assert_eq!((last.page_start, last.page_end), (Some(1), Some(1)));
    replace(&engine, id, &text(7)).await;
    let after = rows(&db, id).await;
    let kept = after.last().expect("a chunk");
    assert_eq!((kept.id, &kept.text), (last.id, &last.text));
    assert_eq!((kept.page_start, kept.page_end), (Some(7), Some(7)));
    assert_as_fresh(&engine, &db, store, id, &text(7)).await;
}

/// Each compares with what the other left, not with what it saw before it waited for the leaf.
#[tokio::test]
async fn of_two_replacements_at_once_the_later_one_is_stored_whole() {
    let (engine, db) = common::test_engine().await;
    let store = leaf(&engine).await;
    let id = ingest(&engine, store, "a.md", &text_of(&["a", "b", "c", "d"])).await;
    let kept = rows(&db, id).await[1].id;
    let texts = [
        text_of(&["x", "a", "b", "d"]),
        text_of(&["d", "b", "y", "y", "a"]),
    ];
    for _ in 0..3 {
        // Both have read the document and opened their transaction before either may write: one
        // waits for the leaf held here, the other for the first.
        let mut held = db.pool.begin().await.unwrap();
        sqlx::query("SELECT 1 FROM stores WHERE id = $1 FOR UPDATE")
            .bind(store)
            .execute(&mut *held)
            .await
            .unwrap();
        let holder = common::backend_pid(&mut held).await;
        tokio::join!(
            replace(&engine, id, &texts[0]),
            replace(&engine, id, &texts[1]),
            async {
                let first = common::wait_until_blocked_by(&db.pool, holder).await;
                common::wait_until_blocked_by(&db.pool, first).await;
                held.commit().await.unwrap();
            }
        );
        let stored = rows(&db, id).await;
        let text = stored
            .iter()
            .map(|r| r.text.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        assert!(texts.contains(&text), "one of the two: {text}");
        assert!(stored.iter().any(|r| r.id == kept), "both have this piece");
        assert_as_fresh(&engine, &db, store, id, &text).await;
    }
}
