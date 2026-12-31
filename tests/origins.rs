//! Origin fields (migration 0050): accepted by every ingest route, changed without embedding, and
//! read back; a batch document with an item key means what it means alone; a new title or label
//! brings new title and profile vectors.
mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::body::Body;
use axum::http::header::{AUTHORIZATION, CONTENT_TYPE};
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use pgvector::Vector;
use serde_json::{Value, json};
use strata_rag::config::{ApiToken, TokenScope};
use strata_rag::db::documents::{DocumentRow, Origin};
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::error::Result;
use strata_rag::inference::{Embedder, FakeEmbedder, FakeReranker, InferenceHandle};
use strata_rag::ingest::{
    BatchDocument, IngestOutcome, IngestRequest, KnowledgeTag, SourceTag, profile_embed_text,
    title_embed_text,
};
use tower::ServiceExt;
use uuid::Uuid;

use common::tn;

/// The fake embedder, counting the texts it embeds.
struct CountingEmbedder(Arc<AtomicUsize>);

impl Embedder for CountingEmbedder {
    fn embed(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.0.fetch_add(texts.len(), Ordering::SeqCst);
        FakeEmbedder.embed(texts)
    }
}

struct Fixture {
    engine: Engine,
    db: common::TestDb,
    embedded: Arc<AtomicUsize>,
    leaf: Uuid,
}

async fn fixture() -> Fixture {
    let db = common::TestDb::start().await;
    let embedded = Arc::new(AtomicUsize::new(0));
    let engine = Engine::new(
        db.pool.clone(),
        InferenceHandle::in_process(
            Box::new(CountingEmbedder(Arc::clone(&embedded))),
            Box::new(FakeReranker),
        ),
        Arc::new(strata_rag::text::WhitespaceCounter),
        common::test_config(),
    );
    let leaf = engine
        .create_store(
            tn(),
            NewStore {
                parent_id: None,
                kind: StoreKind::Leaf,
                name: "leaf".to_string(),
                description: "leaf store".to_string(),
            },
        )
        .await
        .unwrap()
        .id;
    embedded.store(0, Ordering::SeqCst);
    Fixture {
        engine,
        db,
        embedded,
        leaf,
    }
}

impl Fixture {
    /// Texts embedded since the last call.
    fn embedded(&self) -> usize {
        self.embedded.swap(0, Ordering::SeqCst)
    }

    async fn ingest(&self, title: &str, text: &str, tag: SourceTag) -> IngestOutcome {
        self.engine
            .ingest_document(
                tn(),
                IngestRequest {
                    store_id: self.leaf,
                    source: "chat".to_string(),
                    title: Some(title.to_string()),
                    text,
                    tag,
                },
            )
            .await
            .unwrap()
    }

    /// The stored title and profile vectors are the ones of `title`, `source` and `text`.
    async fn assert_head_vectors(&self, id: Uuid, title: &str, source: &str, text: &str) {
        let (title_vec, profile_text, profile_vec): (Vector, String, Vector) = sqlx::query_as(
            "SELECT title_embedding, profile_text, profile_embedding::vector FROM documents \
             WHERE id = $1",
        )
        .bind(id)
        .fetch_one(&self.db.pool)
        .await
        .unwrap();
        let fake = InferenceHandle::fake();
        let want = fake
            .embed_one(title_embed_text(Some(title), source).unwrap())
            .await
            .unwrap();
        close(&title_vec.to_vec(), &want);
        let want_text = profile_embed_text(Some(title), source, text).unwrap();
        assert_eq!(profile_text, want_text);
        let want = fake.embed_one(want_text).await.unwrap();
        close(&profile_vec.to_vec(), &want);
    }
}

fn close(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len());
    for (a, b) in got.iter().zip(want) {
        assert!((a - b).abs() < 1e-3, "{a} vs {b}");
    }
}

fn item(key: Option<&str>, origin: Option<Origin>) -> SourceTag {
    SourceTag {
        source_id: Some("chat-1".to_string()),
        item_key: key.map(str::to_string),
        origin,
        ..SourceTag::default()
    }
}

fn thread(key: &str, sequence: i64) -> Origin {
    Origin {
        kind: Some("message".to_string()),
        origin_at: Some("2026-03-05T08:00:00.000000Z".to_string()),
        author: Some("ines".to_string()),
        container_key: Some("team-harbour".to_string()),
        thread_key: Some(key.to_string()),
        parent_item_key: Some("m-0".to_string()),
        sequence: Some(sequence),
    }
}

fn existing(o: IngestOutcome) -> DocumentRow {
    match o {
        IngestOutcome::Existing(d) => d,
        other => panic!("expected Existing, got {other:?}"),
    }
}

fn replaced(o: IngestOutcome) -> DocumentRow {
    match o {
        IngestOutcome::Replaced(d) => d,
        other => panic!("expected Replaced, got {other:?}"),
    }
}

#[tokio::test]
async fn an_origin_alone_changes_without_embedding() {
    let f = fixture().await;
    let first = f
        .ingest(
            "crane",
            "the crane is back",
            item(None, Some(thread("t-1", 1))),
        )
        .await;
    assert_eq!(first.document().origin, Some(thread("t-1", 1)));
    let id = first.document().id;
    f.embedded();

    let moved = Origin {
        thread_key: Some("t-2".to_string()),
        ..Origin::default()
    };
    let again = existing(
        f.ingest(
            "crane",
            "the crane is back",
            item(None, Some(moved.clone())),
        )
        .await,
    );
    assert_eq!((again.id, &again.origin), (id, &Some(moved.clone())));
    let silent = existing(
        f.ingest("crane", "the crane is back", item(None, None))
            .await,
    );
    assert_eq!(silent.origin, Some(moved), "absent keeps the stored one");
    let cleared = f
        .ingest(
            "crane",
            "the crane is back",
            item(None, Some(Origin::default())),
        )
        .await;
    assert_eq!(cleared.document().origin, None, "an empty one clears it");
    assert_eq!(f.embedded(), 0, "nothing was embedded");
}

#[tokio::test]
async fn a_new_title_or_label_gets_new_title_and_profile_vectors_at_once() {
    let f = fixture().await;
    let text = "the crane is back";
    let id = f
        .ingest("crane", text, item(Some("m-1"), None))
        .await
        .document()
        .id;
    f.assert_head_vectors(id, "crane", "chat", text).await;
    f.embedded();
    let renamed = existing(
        f.ingest("harbour crane", text, item(Some("m-1"), None))
            .await,
    );
    assert_eq!(renamed.id, id);
    assert_eq!(f.embedded(), 2, "the title and the profile, no chunk");
    f.assert_head_vectors(id, "harbour crane", "chat", text)
        .await;

    // the same through a batch, which also changes the label
    let out = f
        .engine
        .ingest_batch(
            tn(),
            f.leaf,
            vec![BatchDocument {
                source: "messages".to_string(),
                title: None,
                text: text.to_string(),
                tag: item(Some("m-1"), None),
                knowledge: KnowledgeTag::default(),
            }],
        )
        .await
        .unwrap();
    assert_eq!(out[0].document().title.as_deref(), Some("harbour crane"));
    assert_eq!(f.embedded(), 2);
    f.assert_head_vectors(id, "harbour crane", "messages", text)
        .await;

    // and through a replacement that sends the same text: no chunk is embedded or written
    let chunk = || async {
        sqlx::query_as::<_, (Uuid, String)>(
            "SELECT id, xmin::text FROM chunks WHERE document_id = $1",
        )
        .bind(id)
        .fetch_one(&f.db.pool)
        .await
        .unwrap()
    };
    let before = chunk().await;
    f.engine
        .replace_document_with(
            tn(),
            id,
            "log",
            Some("quay crane"),
            text,
            item(Some("m-1"), None),
            KnowledgeTag::default(),
        )
        .await
        .unwrap();
    assert_eq!(f.embedded(), 2);
    assert_eq!(chunk().await, before);
    f.assert_head_vectors(id, "quay crane", "log", text).await;
}

#[tokio::test]
async fn a_batch_replaces_known_items_in_place_and_sees_its_own_earlier_documents() {
    let f = fixture().await;
    let doc = |key: Option<&str>, text: &str, origin: Option<Origin>| BatchDocument {
        source: "chat".to_string(),
        title: Some("note".to_string()),
        text: text.to_string(),
        tag: item(key, origin),
        knowledge: KnowledgeTag::default(),
    };
    let batch = |docs| f.engine.ingest_batch(tn(), f.leaf, docs);
    let first = batch(vec![
        doc(Some("m-1"), "first words", Some(thread("t-1", 1))),
        doc(Some("m-2"), "second words", None),
        doc(None, "no key at all", None),
    ])
    .await
    .unwrap();
    let ids: Vec<Uuid> = first.iter().map(|o| o.document().id).collect();
    assert!(first.iter().all(|o| matches!(o, IngestOutcome::Created(_))));

    let mut second = batch(vec![
        doc(Some("m-1"), "first words, edited", None),
        doc(Some("m-2"), "second words", None),
        // the text m-1 had until now belongs to a new item
        doc(Some("m-3"), "first words", None),
        // the same item twice: the later text wins
        doc(Some("m-3"), "third words", None),
    ])
    .await
    .unwrap()
    .into_iter();
    let edited = replaced(second.next().unwrap());
    assert_eq!(edited.id, ids[0]);
    assert_eq!(edited.origin, Some(thread("t-1", 1)), "kept: given earlier");
    assert_eq!(existing(second.next().unwrap()).id, ids[1]);
    let IngestOutcome::Created(new) = second.next().unwrap() else {
        panic!("m-3 is new")
    };
    assert_eq!(replaced(second.next().unwrap()).id, new.id);

    let mut texts: Vec<(Option<String>, String)> = sqlx::query_as(
        "SELECT d.item_key, c.text FROM documents d JOIN chunks c ON c.document_id = d.id",
    )
    .fetch_all(&f.db.pool)
    .await
    .unwrap();
    texts.sort();
    let want = [
        (None, "no key at all"),
        (Some("m-1"), "first words, edited"),
        (Some("m-2"), "second words"),
        (Some("m-3"), "third words"),
    ]
    .map(|(k, t)| (k.map(str::to_string), t.to_string()));
    assert_eq!(texts, want);
    let leaf = f.engine.get_store(tn(), f.leaf).await.unwrap();
    assert_eq!(leaf.token_count, 4 + 3 + 2 + 2, "the counts follow");
}

#[tokio::test]
async fn a_replacement_through_put_has_the_origin_it_gives_and_no_other() {
    let f = fixture().await;
    let id = f
        .ingest("a", "one", item(Some("m-1"), Some(thread("t-1", 1))))
        .await
        .document()
        .id;
    let put = |text: &'static str, origin| {
        f.engine.replace_document_with(
            tn(),
            id,
            "chat",
            Some("a"),
            text,
            item(Some("m-1"), origin),
            KnowledgeTag::default(),
        )
    };
    let row = put("two", Some(thread("t-9", 9))).await.unwrap();
    assert_eq!(row.origin, Some(thread("t-9", 9)));
    assert_eq!(put("three", None).await.unwrap().origin, None);
}

#[tokio::test]
async fn a_deleted_document_leaves_no_origin_behind() {
    let f = fixture().await;
    let id = f
        .ingest("a", "one", item(None, Some(thread("t-1", 1))))
        .await
        .document()
        .id;
    f.engine.delete_document(tn(), id).await.unwrap();
    let left: i64 = sqlx::query_scalar("SELECT count(*) FROM document_origins")
        .fetch_one(&f.db.pool)
        .await
        .unwrap();
    assert_eq!(left, 0);
}

#[tokio::test]
async fn the_api_takes_and_returns_origins_and_refuses_bad_ones() {
    const TOKEN: &str = "origins-token";
    let mut f = fixture().await;
    f.engine.cfg.api_tokens = vec![ApiToken::new(TokenScope::AnyTenant, TOKEN)];
    let leaf = f.leaf;
    let app = strata_rag::api::router(Arc::new(f.engine)).expect("router");
    let call = |method: &'static str, uri: String, body: Value| {
        let app = app.clone();
        async move {
            let request = Request::builder()
                .method(method)
                .uri(uri)
                .header(AUTHORIZATION, format!("Bearer {TOKEN}"))
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap();
            let response = app.oneshot(common::with_tenant(request)).await.unwrap();
            let status = response.status();
            let bytes = response.into_body().collect().await.unwrap().to_bytes();
            let value: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
            (status, value)
        }
    };
    let documents = format!("/api/stores/{leaf}/documents");
    let origin = json!({"thread_key": "t-1", "origin_at": "2026-03-05", "sequence": 2});
    let stored =
        json!({"thread_key": "t-1", "origin_at": "2026-03-05T00:00:00.000000Z", "sequence": 2});
    let (status, body) = call(
        "POST",
        documents.clone(),
        json!({"text": "one", "source_id": "s", "origin": origin}),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    assert_eq!(body["origin"], stored);
    let id = body["id"].as_str().unwrap().to_string();

    let (status, body) = call(
        "POST",
        format!("{documents}/batch"),
        json!({"documents": [
            {"text": "two", "source_id": "s", "item_key": "k", "origin": origin},
            {"text": "three", "source_id": "s", "item_key": "k"}
        ]}),
    )
    .await;
    assert!(status.is_success(), "{status} {body}");
    let text = body.to_string();
    assert!(text.contains("\"replaced\""), "{text}");

    let (_, one) = call("GET", format!("/api/documents/{id}"), Value::Null).await;
    assert_eq!(one["origin"], stored, "{one}");
    let (_, list) = call("GET", documents.clone(), Value::Null).await;
    assert_eq!(
        list.to_string().matches("\"thread_key\":\"t-1\"").count(),
        2,
        "{list}"
    );

    for bad in [
        json!({"origin_at": "yesterday"}),
        json!({"thread": "t-1"}),
        json!({"container_key": " "}),
        json!({"sequence": "2"}),
    ] {
        for (uri, body) in [
            (documents.clone(), json!({"text": "x", "origin": bad})),
            (
                format!("{documents}/batch"),
                json!({"documents": [{"text": "x", "origin": bad}]}),
            ),
        ] {
            let (status, answer) = call("POST", uri, body).await;
            assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{bad}: {answer}");
        }
    }
}
