//! Engine::ask end-to-end: real query against Postgres + a mock OpenAI-dialect chat provider
//! (axum on 127.0.0.1:0).

mod common;

use common::tn;

use std::sync::{Arc, Mutex};

use axum::extract::State;
use axum::http::{HeaderMap, Request, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{Value, json};
use strata_rag::ask::AskRequest;
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::error::StrataError;
use strata_rag::query::QueryRequest;
use tower::ServiceExt;
use uuid::Uuid;

use common::mock::spawn;
use common::test_engine;

const PHOTONS: &str = "quantum photons carry light energy in discrete packets";
const LEVELS: &str = "quantum photons are emitted when electrons change energy levels";

/// (Authorization header, request body)
type Call = (Option<String>, Value);

#[derive(Clone, Default)]
struct Seen(Arc<Mutex<Vec<Call>>>);

async fn chat(
    State(seen): State<Seen>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Json<Value> {
    let auth = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    seen.0.lock().unwrap().push((auth, body));
    // thinking-model shape: leading whitespace in content plus a separate reasoning field
    Json(json!({"choices": [{"index": 0, "finish_reason": "stop",
        "message": {"role": "assistant",
                    "content": "\n\nPhotons are emitted on transitions [2] and carry energy [1].",
                    "reasoning": "thinking..."}}]}))
}

async fn physics_corpus(engine: &Engine) -> Uuid {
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
        .unwrap()
        .id;
    let leaf = engine
        .create_store(
            tn(),
            NewStore {
                parent_id: Some(root),
                kind: StoreKind::Leaf,
                name: "physics".to_string(),
                description: "physics of light".to_string(),
            },
        )
        .await
        .unwrap()
        .id;
    engine
        .ingest(tn(), leaf, "photons.txt".to_string(), None, PHOTONS)
        .await
        .unwrap();
    engine
        .ingest(tn(), leaf, "levels.txt".to_string(), None, LEVELS)
        .await
        .unwrap();
    leaf
}

/// Three documents in one leaf: the original query (with `top_k: 1`) reaches a photon document;
/// only the multi-hop step query for "harbour survey" reaches the harbour document.
const HARBOUR: &str = "the harbour survey counts the fishing boats at Quillmere harbour";

async fn multihop_corpus(engine: &Engine) -> Uuid {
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
        .unwrap()
        .id;
    let leaf = engine
        .create_store(
            tn(),
            NewStore {
                parent_id: Some(root),
                kind: StoreKind::Leaf,
                name: "reference".to_string(),
                description: "reference works".to_string(),
            },
        )
        .await
        .unwrap()
        .id;
    for (source, text) in [
        ("photons.txt", PHOTONS),
        ("levels.txt", LEVELS),
        ("harbour.txt", HARBOUR),
    ] {
        engine
            .ingest(tn(), leaf, source.to_string(), None, text)
            .await
            .unwrap();
    }
    leaf
}

/// One published blog article: a sitemap/url ingest sends the page's final URL as the document
/// `source`, which is what makes its marker resolvable to a URL.
async fn site_corpus(engine: &Engine) {
    let root = engine
        .create_store(
            tn(),
            NewStore {
                parent_id: None,
                kind: StoreKind::Router,
                name: "site".to_string(),
                description: "root".to_string(),
            },
        )
        .await
        .unwrap()
        .id;
    let leaf = engine
        .create_store(
            tn(),
            NewStore {
                parent_id: Some(root),
                kind: StoreKind::Leaf,
                name: "blog".to_string(),
                description: "published articles".to_string(),
            },
        )
        .await
        .unwrap()
        .id;
    engine
        .ingest(
            tn(),
            leaf,
            "https://nonagentic.ai/blog/conveyor-as-a-game-of-life".to_string(),
            Some("Conveyor as a game of life".to_string()),
            PHOTONS,
        )
        .await
        .unwrap();
}

#[tokio::test]
async fn ask_generates_from_numbered_sources_and_maps_citations() {
    let (engine, _db) = test_engine().await;
    physics_corpus(&engine).await;
    let seen = Seen::default();
    let base = spawn(
        Router::new()
            .route("/v1/chat/completions", post(chat))
            .with_state(seen.clone()),
    )
    .await;
    let engine = engine.with_chat(common::chat_at(&base, 5));

    let req = AskRequest {
        query: QueryRequest::new("quantum photons"),
        max_tokens: 800,
        instructions: None,
        strategy: None,

        answer_mode: None,
    };
    let resp = engine.ask(tn(), &req).await.unwrap();
    assert_eq!(resp.strategy, "single");
    assert_eq!(resp.results.len(), 2);
    assert_eq!(
        resp.answer,
        "Photons are emitted on transitions [2] and carry energy [1]."
    );
    assert_eq!(
        resp.citations,
        vec![resp.results[1].chunk_id, resp.results[0].chunk_id]
    );

    let calls = seen.0.lock().unwrap();
    assert_eq!(calls.len(), 1);
    let (auth, body) = &calls[0];
    assert_eq!(auth.as_deref(), Some("Bearer vtok"));
    assert_eq!(body["model"], "local-llm");
    assert_eq!(body["max_tokens"], 800);
    assert_eq!(body["temperature"], 0.2);
    assert_eq!(body["messages"][0]["role"], "system");
    assert_eq!(body["messages"][1]["role"], "user");
    let system = body["messages"][0]["content"].as_str().unwrap();
    for rule in [
        "say that you do not know",
        "clearly state which part is missing or not fully answerable",
        "never present it as if it answered the question",
        "When the sources do contain the answer, answer directly",
        "combine facts from multiple documents into one direct, synthesized answer",
        "Do not stop after the first matching source",
        "identify each part you need to answer",
        "check every source for each part",
        "explicitly state any part the sources do not cover",
    ] {
        assert!(
            system.contains(rule),
            "the default ask prompt lacks {rule:?}: {system}"
        );
    }
    let user = body["messages"][1]["content"].as_str().unwrap();
    assert!(
        user.contains(&format!(
            "[1] (library / physics · {})\n{}",
            resp.results[0].source, resp.results[0].text
        )),
        "{user}"
    );
    assert!(
        user.contains(&format!(
            "[2] (library / physics · {})\n{}",
            resp.results[1].source, resp.results[1].text
        )),
        "{user}"
    );
    assert!(user.ends_with("Question: quantum photons"), "{user}");
}

/// A provider answering with one citation marker, for a corpus whose document came from a URL.
async fn chat_citing_one(State(_seen): State<Seen>, Json(_body): Json<Value>) -> Json<Value> {
    Json(json!({"choices": [{"index": 0, "finish_reason": "stop",
        "message": {"role": "assistant",
                    "content": "The article is about Conveyor [1]."}}]}))
}

/// The same answer streamed, with its citation marker split across deltas (`[`, `1`, `]`): the
/// shape that reached the website visitor as a bare `[1]` before the terminal answer replaced it.
async fn chat_citing_one_sse(
    State(_seen): State<Seen>,
    Json(_body): Json<Value>,
) -> impl IntoResponse {
    let frames = "data: {\"choices\":[{\"delta\":{\"content\":\"The article is about Conveyor [\"}}]}\n\n\
                  data: {\"choices\":[{\"delta\":{\"content\":\"1\"}}]}\n\n\
                  data: {\"choices\":[{\"delta\":{\"content\":\"] and its design.\"}}]}\n\n\
                  data: [DONE]\n\n";
    ([(header::CONTENT_TYPE, "text/event-stream")], frames)
}

#[tokio::test]
async fn ask_cites_a_web_document_by_its_url() {
    let (engine, _db) = test_engine().await;
    site_corpus(&engine).await;
    let base = spawn(
        Router::new()
            .route("/v1/chat/completions", post(chat_citing_one))
            .with_state(Seen::default()),
    )
    .await;
    let engine = engine.with_chat(common::chat_at(&base, 5));

    let req = AskRequest {
        query: QueryRequest::new("quantum photons"),
        max_tokens: 800,
        instructions: None,
        strategy: None,

        answer_mode: None,
    };
    let resp = engine.ask(tn(), &req).await.unwrap();
    assert_eq!(
        resp.answer,
        "The article is about Conveyor \
         (https://nonagentic.ai/blog/conveyor-as-a-game-of-life).",
        "the marker a visitor cannot follow becomes the article's real URL"
    );
    assert_eq!(
        resp.citations,
        vec![resp.results[0].chunk_id],
        "citations are extracted before the marker is rewritten"
    );
    assert_eq!(
        resp.documents[0].source, "https://nonagentic.ai/blog/conveyor-as-a-game-of-life",
        "the document's source is unchanged"
    );
}

/// The same provider, streamed: reasoning frames are dropped and the content deltas assemble into
/// the answer `ask` would have returned.
async fn chat_sse(
    State(seen): State<Seen>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> impl IntoResponse {
    let auth = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    seen.0.lock().unwrap().push((auth, body));
    let frames = "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"thinking...\"}}]}\n\n\
                  data: {\"choices\":[{\"delta\":{\"content\":\"\\n\\nPhotons are emitted on \"}}]}\n\n\
                  data: {\"choices\":[{\"delta\":{\"content\":\"transitions [2] and carry energy [1].\"}}]}\n\n\
                  data: [DONE]\n\n";
    ([(header::CONTENT_TYPE, "text/event-stream")], frames)
}

const SLOW_DELTAS: usize = 200;

/// The answer [`chat_many_deltas_sse`] streams, one word per delta.
fn many_deltas_answer() -> String {
    (0..SLOW_DELTAS)
        .map(|i| format!("w{i}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// A provider whose answer arrives as 200 content deltas in one SSE body — more than the stream
/// route's 64-frame queue, so a client that has not started reading makes it fill.
async fn chat_many_deltas_sse(
    State(seen): State<Seen>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> impl IntoResponse {
    let auth = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    seen.0.lock().unwrap().push((auth, body));
    let mut frames = String::new();
    for i in 0..SLOW_DELTAS {
        let sep = if i + 1 == SLOW_DELTAS { "" } else { " " };
        frames.push_str(&format!(
            "data: {{\"choices\":[{{\"delta\":{{\"content\":\"w{i}{sep}\"}}}}]}}\n\n"
        ));
    }
    frames.push_str("data: [DONE]\n\n");
    ([(header::CONTENT_TYPE, "text/event-stream")], frames)
}

#[tokio::test]
async fn ask_prepared_streams_content_deltas_and_returns_the_same_answer() {
    let (engine, _db) = test_engine().await;
    physics_corpus(&engine).await;
    let seen = Seen::default();
    let base = spawn(
        Router::new()
            .route("/v1/chat/completions", post(chat_sse))
            .with_state(seen.clone()),
    )
    .await;
    let engine = engine.with_chat(common::chat_at(&base, 5));
    let req = AskRequest {
        query: QueryRequest::new("quantum photons"),
        max_tokens: 800,
        instructions: None,
        strategy: None,

        answer_mode: None,
    };
    let prepared = engine.prepare_ask(tn(), &req).await.unwrap();
    let mut deltas: Vec<String> = Vec::new();
    let mut sink = |d: &str| -> strata_rag::error::Result<()> {
        deltas.push(d.to_string());
        Ok(())
    };
    let resp = engine.ask_prepared(prepared, &mut sink).await.unwrap();
    assert_eq!(
        deltas,
        vec![
            "\n\nPhotons are emitted on ",
            "transitions [2] and carry energy [1]."
        ]
    );
    assert_eq!(
        resp.answer,
        "Photons are emitted on transitions [2] and carry energy [1]."
    );
    assert_eq!(
        resp.citations,
        vec![resp.results[1].chunk_id, resp.results[0].chunk_id]
    );
    assert_eq!(resp.results.len(), 2);
    assert!(
        !resp.routing.leaves.is_empty(),
        "the ask reports the leaves it routed to"
    );
    let calls = seen.0.lock().unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].1["stream"], json!(true));
}

/// Through the real router: an ask that cannot start still answers the JSON error and its
/// status — nothing has streamed yet, so there is no SSE error frame to read.
#[tokio::test]
async fn the_stream_route_answers_a_pre_stream_failure_as_json() {
    let (engine, _db) = test_engine().await;
    let app = strata_rag::api::router(Arc::new(engine)).expect("router");
    let req = Request::builder()
        .method("POST")
        .uri("/api/ask/stream")
        .header(header::CONTENT_TYPE, "application/json")
        .body(axum::body::Body::from(
            json!({"query": "anything"}).to_string(),
        ))
        .unwrap();
    let resp = app.oneshot(common::with_tenant(req)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::CONFLICT);
    assert_eq!(
        resp.headers()[header::CONTENT_TYPE],
        "application/json",
        "a pre-stream failure is not an event stream"
    );
    let bytes = http_body_util::BodyExt::collect(resp.into_body())
        .await
        .unwrap()
        .to_bytes();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(body["error"]["code"], "provider_not_configured", "{body}");
}

/// Through the real router: the SSE frames arrive in order — the retrieval before any token,
/// one delta per content chunk, then `done` carrying the whole AskResponse.
#[tokio::test]
async fn the_stream_route_emits_retrieval_deltas_then_done() {
    let (engine, _db) = test_engine().await;
    physics_corpus(&engine).await;
    let seen = Seen::default();
    let base = spawn(
        Router::new()
            .route("/v1/chat/completions", post(chat_sse))
            .with_state(seen.clone()),
    )
    .await;
    let engine = engine.with_chat(common::chat_at(&base, 5));
    let app = strata_rag::api::router(Arc::new(engine)).expect("router");
    let req = Request::builder()
        .method("POST")
        .uri("/api/ask/stream")
        .header(header::CONTENT_TYPE, "application/json")
        .body(axum::body::Body::from(
            json!({"query": "quantum photons"}).to_string(),
        ))
        .unwrap();
    let resp = app.oneshot(common::with_tenant(req)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers()[header::CONTENT_TYPE], "text/event-stream");
    let bytes = http_body_util::BodyExt::collect(resp.into_body())
        .await
        .unwrap()
        .to_bytes();
    let text = String::from_utf8_lossy(&bytes).into_owned();
    let events: Vec<&str> = text
        .lines()
        .filter_map(|l| l.strip_prefix("event: "))
        .collect();
    assert_eq!(events.first(), Some(&"retrieval"), "{text}");
    assert_eq!(
        events.iter().filter(|e| **e == "delta").count(),
        2,
        "{text}"
    );
    assert_eq!(events.last(), Some(&"done"), "{text}");
    let done = text
        .lines()
        .skip_while(|l| *l != "event: done")
        .filter_map(|l| l.strip_prefix("data: "))
        .next()
        .expect("the done frame carries its AskResponse");
    let done: Value = serde_json::from_str(done).unwrap();
    assert_eq!(
        done["answer"],
        "Photons are emitted on transitions [2] and carry energy [1]."
    );
    assert!(
        done["routing"]["leaves"]
            .as_array()
            .is_some_and(|l| !l.is_empty()),
        "the done frame carries the routing block: {done}"
    );
    assert_eq!(done["routing"]["laya_consulted"], serde_json::json!(false));
    assert_eq!(done["strategy"], serde_json::json!("single"));
}

/// Through the real router: a marker split across deltas never reaches the client as a marker —
/// every delta carries the rewritten text, and the deltas concatenate to `done`'s answer.
#[tokio::test]
async fn the_stream_route_rewrites_a_marker_split_across_deltas() {
    let (engine, _db) = test_engine().await;
    site_corpus(&engine).await;
    let base = spawn(
        Router::new()
            .route("/v1/chat/completions", post(chat_citing_one_sse))
            .with_state(Seen::default()),
    )
    .await;
    let engine = engine.with_chat(common::chat_at(&base, 5));
    let app = strata_rag::api::router(Arc::new(engine)).expect("router");
    let req = Request::builder()
        .method("POST")
        .uri("/api/ask/stream")
        .header(header::CONTENT_TYPE, "application/json")
        .body(axum::body::Body::from(
            json!({"query": "quantum photons"}).to_string(),
        ))
        .unwrap();
    let resp = app.oneshot(common::with_tenant(req)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = http_body_util::BodyExt::collect(resp.into_body())
        .await
        .unwrap()
        .to_bytes();
    let text = String::from_utf8_lossy(&bytes).into_owned();
    let mut deltas: Vec<String> = Vec::new();
    let mut done: Option<Value> = None;
    let mut event = String::new();
    for line in text.lines() {
        if let Some(name) = line.strip_prefix("event: ") {
            event = name.to_string();
        } else if let Some(data) = line.strip_prefix("data: ") {
            match event.as_str() {
                "delta" => deltas.push(
                    serde_json::from_str::<Value>(data).unwrap()["text"]
                        .as_str()
                        .unwrap()
                        .to_string(),
                ),
                "done" => done = Some(serde_json::from_str(data).unwrap()),
                _ => {}
            }
        }
    }
    assert!(
        deltas.len() >= 2,
        "the provider streamed it in pieces: {text}"
    );
    for delta in &deltas {
        assert!(
            !delta.contains('['),
            "no preview delta shows the marker: {delta:?}"
        );
    }
    let joined = deltas.concat();
    assert_eq!(
        joined,
        "The article is about Conveyor \
         (https://nonagentic.ai/blog/conveyor-as-a-game-of-life) and its design.",
        "the visitor reads the article's real URL while the answer streams"
    );
    let done = done.expect("the stream ends with done");
    assert_eq!(
        joined,
        done["answer"].as_str().unwrap(),
        "the deltas concatenate to the answer `done` carries"
    );
}

/// Through the real router, with the consumer slow: the provider streams 200 deltas into a
/// 64-frame queue and nothing polls the body until the producer is done. Deltas that do not fit
/// are held and coalesced, never dropped, so the concatenated deltas still equal `done`'s answer.
#[tokio::test]
async fn the_stream_route_loses_no_delta_when_the_consumer_is_slow() {
    let (engine, _db) = test_engine().await;
    physics_corpus(&engine).await;
    let base = spawn(
        Router::new()
            .route("/v1/chat/completions", post(chat_many_deltas_sse))
            .with_state(Seen::default()),
    )
    .await;
    let engine = engine.with_chat(common::chat_at(&base, 5));
    let app = strata_rag::api::router(Arc::new(engine)).expect("router");
    let req = Request::builder()
        .method("POST")
        .uri("/api/ask/stream")
        .header(header::CONTENT_TYPE, "application/json")
        .body(axum::body::Body::from(
            json!({"query": "quantum photons"}).to_string(),
        ))
        .unwrap();
    let resp = app.oneshot(common::with_tenant(req)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    // Nothing polls the body yet, so the spawned producer runs to completion against the queue.
    // A second is far more than the mock provider and one local query need; the point is that the
    // producer has finished (and filled the queue) before the first poll.
    tokio::time::sleep(std::time::Duration::from_millis(1000)).await;
    let bytes = http_body_util::BodyExt::collect(resp.into_body())
        .await
        .unwrap()
        .to_bytes();
    let text = String::from_utf8_lossy(&bytes).into_owned();
    let mut deltas: Vec<String> = Vec::new();
    let mut done: Option<Value> = None;
    let mut event = String::new();
    for line in text.lines() {
        if let Some(name) = line.strip_prefix("event: ") {
            event = name.to_string();
        } else if let Some(data) = line.strip_prefix("data: ") {
            match event.as_str() {
                "delta" => deltas.push(
                    serde_json::from_str::<Value>(data).unwrap()["text"]
                        .as_str()
                        .unwrap()
                        .to_string(),
                ),
                "done" => done = Some(serde_json::from_str(data).unwrap()),
                _ => {}
            }
        }
    }
    let done = done.expect("the stream ends with done");
    let joined = deltas.concat();
    assert_eq!(
        joined,
        many_deltas_answer(),
        "every delta reaches the client"
    );
    assert_eq!(
        joined,
        done["answer"].as_str().unwrap(),
        "the deltas concatenate to the answer `done` carries"
    );
}

#[tokio::test]
async fn ask_without_a_chat_provider_is_409_provider_not_configured() {
    let (engine, _db) = test_engine().await;
    let err = engine
        .ask(
            tn(),
            &AskRequest {
                query: QueryRequest::new("anything"),
                max_tokens: 800,
                instructions: None,
                strategy: None,

                answer_mode: None,
            },
        )
        .await
        .unwrap_err();
    assert!(
        matches!(
            err,
            StrataError::ProviderNotConfigured { capability: "chat" }
        ),
        "{err:?}"
    );
    assert_eq!((err.code(), err.status()), ("provider_not_configured", 409));
}

#[tokio::test]
async fn ask_with_chat_down_is_generation_unavailable_but_query_still_works() {
    let (engine, _db) = test_engine().await;
    physics_corpus(&engine).await;
    let base = spawn(Router::new().route(
        "/v1/chat/completions",
        post(|| async { StatusCode::BAD_GATEWAY }),
    ))
    .await;
    let engine = engine.with_chat(common::chat_at(&base, 5));
    let err = engine
        .ask(
            tn(),
            &AskRequest {
                query: QueryRequest::new("quantum photons"),
                max_tokens: 800,
                instructions: None,
                strategy: None,

                answer_mode: None,
            },
        )
        .await
        .unwrap_err();
    assert!(
        matches!(err, StrataError::GenerationUnavailable(ref m) if m == "chat: retryable: status 502"),
        "{err:?}"
    );
    // /api/query without expansion never depends on chat
    assert_eq!(
        engine
            .query(tn(), &QueryRequest::new("quantum photons"))
            .await
            .unwrap()
            .results
            .len(),
        2
    );
}

/// A chat provider that takes far longer than the test's deadline to answer: generation stays in
/// flight until the stream producer cancels it. (The detached mock handler finishes into a closed
/// connection; the test runtime ends the process task with the test.)
async fn chat_never_answers(Json(_body): Json<Value>) -> Json<Value> {
    tokio::time::sleep(std::time::Duration::from_secs(30)).await;
    Json(json!({"choices": [{"index": 0, "finish_reason": "stop",
        "message": {"role": "assistant", "content": "too late"}}]}))
}

/// Dropping the SSE response body (the client leaving) cancels the local generation and releases
/// the tenant's query permit at once, not when the provider would eventually have finished. The
/// upstream provider stops only when it observes the connection reset; no cost event is recorded
/// for the abandoned call. With the tenant capped at one concurrent query, a second query is
/// admitted only if the first let go.
#[tokio::test]
async fn dropping_the_stream_cancels_generation_and_releases_the_query_permit() {
    let db = common::TestDb::start().await;
    let mut cfg = common::test_config();
    cfg.tenant_query_concurrency = 1;
    let engine = Engine::new(
        db.pool.clone(),
        strata_rag::inference::InferenceHandle::fake(),
        Arc::new(strata_rag::text::WhitespaceCounter),
        cfg,
    );
    physics_corpus(&engine).await;
    let base = spawn(Router::new().route("/v1/chat/completions", post(chat_never_answers))).await;
    let engine = engine.with_chat(common::chat_at(&base, 30));
    let app = strata_rag::api::router(Arc::new(engine)).expect("router");
    let req = Request::builder()
        .method("POST")
        .uri("/api/ask/stream")
        .header(header::CONTENT_TYPE, "application/json")
        .body(axum::body::Body::from(
            json!({"query": "quantum photons"}).to_string(),
        ))
        .unwrap();
    let resp = app.clone().oneshot(common::with_tenant(req)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    // The permit is held from here on (the handler acquired it before spawning the producer).
    drop(resp.into_body());

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let req = Request::builder()
            .method("POST")
            .uri("/api/query")
            .header(header::CONTENT_TYPE, "application/json")
            .body(axum::body::Body::from(
                json!({"query": "quantum photons"}).to_string(),
            ))
            .unwrap();
        let resp = app.clone().oneshot(common::with_tenant(req)).await.unwrap();
        if resp.status() == StatusCode::OK {
            break;
        }
        assert!(
            resp.status() == StatusCode::TOO_MANY_REQUESTS,
            "unexpected status while the permit is held: {}",
            resp.status()
        );
        assert!(
            std::time::Instant::now() < deadline,
            "the dropped stream kept the tenant's only query permit; generation was not cancelled"
        );
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
}

#[tokio::test]
async fn ask_rejects_zero_max_tokens() {
    let (engine, _db) = test_engine().await;
    let base = spawn(Router::new()).await;
    let engine = engine.with_chat(common::chat_at(&base, 5));
    let err = engine
        .ask(
            tn(),
            &AskRequest {
                query: QueryRequest::new("x"),
                max_tokens: 0,
                instructions: None,
                strategy: None,

                answer_mode: None,
            },
        )
        .await
        .unwrap_err();
    assert!(matches!(err, StrataError::InvalidInput(_)), "{err:?}");
}

// ---------------------------------------------------------------------------------------------
// Scaffold strategy (`strategy: "scaffold"`): one plan call, then the answer pass.

const SCAFFOLD_PLAN: &str = r#"{"steps":[{"question":"What emits photons?","answer":"electron transitions [2]"},{"question":"What do they carry?","answer":null}]}"#;
const SCAFFOLD_ANSWER: &str = "Photons are emitted on transitions [2] and carry energy [1].";

fn answer_frame() -> Json<Value> {
    Json(json!({"choices": [{"index": 0, "finish_reason": "stop",
        "message": {"role": "assistant", "content": SCAFFOLD_ANSWER}}]}))
}

fn plan_frame() -> Json<Value> {
    Json(json!({"choices": [{"index": 0, "finish_reason": "stop",
        "message": {"role": "assistant", "content": SCAFFOLD_PLAN}}]}))
}

/// A plan whose one step names the harbour document the original `top_k: 1` query did not reach.
const MULTI_HOP_PLAN: &str = r#"{"steps":[{"question":"harbour survey","answer":null}]}"#;

fn multi_hop_plan_frame() -> Json<Value> {
    Json(json!({"choices": [{"index": 0, "finish_reason": "stop",
        "message": {"role": "assistant", "content": MULTI_HOP_PLAN}}]}))
}

fn record(seen: &Seen, headers: &HeaderMap, body: Value) -> usize {
    let auth = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let mut calls = seen.0.lock().unwrap();
    calls.push((auth, body));
    calls.len()
}

/// Call 1 returns the plan, later calls the normal answer.
async fn chat_plan_then_answer(
    State(seen): State<Seen>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Json<Value> {
    if record(&seen, &headers, body) == 1 {
        plan_frame()
    } else {
        answer_frame()
    }
}

/// Call 1 returns the harbour-targeting plan, later calls the normal answer.
async fn chat_multi_hop_plan_then_answer(
    State(seen): State<Seen>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Json<Value> {
    if record(&seen, &headers, body) == 1 {
        multi_hop_plan_frame()
    } else {
        answer_frame()
    }
}

#[tokio::test]
async fn ask_scaffold_plans_then_answers() {
    let (engine, _db) = test_engine().await;
    physics_corpus(&engine).await;
    let seen = Seen::default();
    let base = spawn(
        Router::new()
            .route("/v1/chat/completions", post(chat_plan_then_answer))
            .with_state(seen.clone()),
    )
    .await;
    let engine = engine.with_chat(common::chat_at(&base, 5));

    let req = AskRequest {
        query: QueryRequest::new("quantum photons"),
        max_tokens: 800,
        instructions: None,
        strategy: Some("scaffold".to_string()),

        answer_mode: None,
    };
    let resp = engine.ask(tn(), &req).await.unwrap();
    assert_eq!(resp.strategy, "scaffold");
    assert!(!resp.answer.is_empty());
    assert!(
        !resp.citations.is_empty(),
        "the answer pass still cites its sources"
    );
    let scaffold = resp.scaffold.as_ref().expect("scaffold info is reported");
    assert_eq!(scaffold.steps.len(), 2);
    assert_eq!(scaffold.steps[0].question, "What emits photons?");
    assert_eq!(
        scaffold.steps[0].answer.as_deref(),
        Some("electron transitions [2]")
    );
    assert_eq!(scaffold.steps[1].answer, None);
    assert!(scaffold.fallback.is_none(), "{scaffold:?}");
    let json = serde_json::to_value(&resp).unwrap();
    assert!(
        json["timings_ms"]["plan"].as_u64().is_some(),
        "the plan timing is serialized: {json}"
    );

    let calls = seen.0.lock().unwrap();
    assert_eq!(calls.len(), 2, "one plan call, then one answer call");
    assert!(
        calls[0].1["messages"][0]["content"]
            .as_str()
            .unwrap()
            .contains("Output strict JSON"),
        "call 1 is the planning prompt: {}",
        calls[0].1
    );
    let plan_user = calls[0].1["messages"][1]["content"].as_str().unwrap();
    let first_label = format!("[1] (library / physics · {})", resp.results[0].source);
    let second_label = format!("[2] (library / physics · {})", resp.results[1].source);
    assert!(plan_user.starts_with(&format!("Sources:\n\n{first_label}")));
    assert!(
        plan_user.ends_with("Question: quantum photons"),
        "{plan_user}"
    );
    let block = plan_user.split("Question: ").next().unwrap();
    assert!(
        block.contains(&first_label) && block.contains(&second_label),
        "{block}"
    );
    let answer_system = calls[1].1["messages"][0]["content"].as_str().unwrap();
    assert!(
        answer_system.contains("clearly state which part is missing")
            && answer_system.contains("combine facts from multiple documents"),
        "the answer pass keeps the evidence-grounding rules: {answer_system}"
    );
    let answer_user = calls[1].1["messages"][1]["content"].as_str().unwrap();
    assert!(
        answer_user.contains("Reasoning notes (not sources; do not cite):"),
        "{answer_user}"
    );
    assert!(
        answer_user.starts_with(block),
        "the answer pass carries the same source block: {answer_user}"
    );
    assert!(answer_user.ends_with("Question: quantum photons"));
}

/// Call 1 fails with a provider error, call 2 is the normal answer: the ask still succeeds on the
/// single-pass prompt.
async fn chat_plan_down_then_answer(
    State(seen): State<Seen>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if record(&seen, &headers, body) == 1 {
        StatusCode::BAD_GATEWAY.into_response()
    } else {
        answer_frame().into_response()
    }
}

#[tokio::test]
async fn ask_scaffold_falls_back_to_single_pass() {
    let (engine, _db) = test_engine().await;
    physics_corpus(&engine).await;
    let seen = Seen::default();
    let base = spawn(
        Router::new()
            .route("/v1/chat/completions", post(chat_plan_down_then_answer))
            .with_state(seen.clone()),
    )
    .await;
    let engine = engine.with_chat(common::chat_at(&base, 5));

    let resp = engine
        .ask(
            tn(),
            &AskRequest {
                query: QueryRequest::new("quantum photons"),
                max_tokens: 800,
                instructions: None,
                strategy: Some("scaffold".to_string()),

                answer_mode: None,
            },
        )
        .await
        .unwrap();

    assert_eq!(resp.answer, SCAFFOLD_ANSWER);
    let scaffold = resp.scaffold.as_ref().expect("the fallback is reported");
    assert!(scaffold.steps.is_empty());
    assert!(
        scaffold
            .fallback
            .as_deref()
            .is_some_and(|f| f.contains("502")),
        "{scaffold:?}"
    );
    let calls = seen.0.lock().unwrap();
    assert_eq!(
        calls.len(),
        2,
        "the failed plan, then the single-pass answer"
    );
    let answer_user = calls[1].1["messages"][1]["content"].as_str().unwrap();
    assert!(
        !answer_user.contains("Reasoning notes"),
        "the fallback prompt is byte-identical to the single pass: {answer_user}"
    );
    assert!(answer_user.ends_with("Question: quantum photons"));
}

#[tokio::test]
async fn ask_unknown_strategy_is_invalid_input() {
    let (engine, _db) = test_engine().await;
    let base = spawn(
        Router::new()
            .route("/v1/chat/completions", post(chat))
            .with_state(Seen::default()),
    )
    .await;
    let engine = engine.with_chat(common::chat_at(&base, 5));
    let err = engine
        .ask(
            tn(),
            &AskRequest {
                query: QueryRequest::new("x"),
                max_tokens: 800,
                instructions: None,
                strategy: Some("bogus".to_string()),

                answer_mode: None,
            },
        )
        .await
        .unwrap_err();
    assert!(matches!(err, StrataError::InvalidInput(_)), "{err:?}");
    assert_eq!(err.status(), 422, "the handler answers 422");
}

#[tokio::test]
async fn ask_single_strategy_matches_absent_strategy() {
    let (engine, _db) = test_engine().await;
    physics_corpus(&engine).await;
    let seen = Seen::default();
    let base = spawn(
        Router::new()
            .route("/v1/chat/completions", post(chat))
            .with_state(seen.clone()),
    )
    .await;
    let engine = engine.with_chat(common::chat_at(&base, 5));

    for strategy in [None, Some("single".to_string())] {
        let resp = engine
            .ask(
                tn(),
                &AskRequest {
                    query: QueryRequest::new("quantum photons"),
                    max_tokens: 800,
                    instructions: None,
                    strategy,

                    answer_mode: None,
                },
            )
            .await
            .unwrap();
        assert!(resp.scaffold.is_none());
    }
    let calls = seen.0.lock().unwrap();
    assert_eq!(calls.len(), 2, "one chat call per ask");
    assert_eq!(
        serde_json::to_string(&calls[0].1).unwrap(),
        serde_json::to_string(&calls[1].1).unwrap(),
        "absent and \"single\" send byte-identical bodies"
    );
}

/// A plan call (`stream` absent/false) then the answer as SSE deltas.
async fn chat_plan_then_sse(
    State(seen): State<Seen>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let stream = body["stream"] == json!(true);
    record(&seen, &headers, body);
    if stream {
        let frames = "data: {\"choices\":[{\"delta\":{\"content\":\"Photons are emitted on \"}}]}\n\n\
                      data: {\"choices\":[{\"delta\":{\"content\":\"transitions [2] and carry energy [1].\"}}]}\n\n\
                      data: [DONE]\n\n";
        ([(header::CONTENT_TYPE, "text/event-stream")], frames).into_response()
    } else {
        plan_frame().into_response()
    }
}

#[tokio::test]
async fn the_stream_route_emits_retrieval_then_scaffold_answer() {
    let (engine, _db) = test_engine().await;
    physics_corpus(&engine).await;
    let seen = Seen::default();
    let base = spawn(
        Router::new()
            .route("/v1/chat/completions", post(chat_plan_then_sse))
            .with_state(seen.clone()),
    )
    .await;
    let engine = engine.with_chat(common::chat_at(&base, 5));
    let app = strata_rag::api::router(Arc::new(engine)).expect("router");
    let req = Request::builder()
        .method("POST")
        .uri("/api/ask/stream")
        .header(header::CONTENT_TYPE, "application/json")
        .body(axum::body::Body::from(
            json!({"query": "quantum photons", "strategy": "scaffold"}).to_string(),
        ))
        .unwrap();
    let resp = app.oneshot(common::with_tenant(req)).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = http_body_util::BodyExt::collect(resp.into_body())
        .await
        .unwrap()
        .to_bytes();
    let text = String::from_utf8_lossy(&bytes).into_owned();

    let events: Vec<&str> = text
        .lines()
        .filter_map(|l| l.strip_prefix("event: "))
        .collect();
    assert_eq!(events.first(), Some(&"retrieval"), "{text}");
    assert_eq!(
        events.iter().filter(|e| **e == "delta").count(),
        2,
        "{text}"
    );
    assert_eq!(events.last(), Some(&"done"), "{text}");

    let mut deltas: Vec<String> = Vec::new();
    let mut done: Option<Value> = None;
    let mut event = String::new();
    for line in text.lines() {
        if let Some(name) = line.strip_prefix("event: ") {
            event = name.to_string();
        } else if let Some(data) = line.strip_prefix("data: ") {
            match event.as_str() {
                "delta" => deltas.push(
                    serde_json::from_str::<Value>(data).unwrap()["text"]
                        .as_str()
                        .unwrap()
                        .to_string(),
                ),
                "done" => done = Some(serde_json::from_str(data).unwrap()),
                _ => {}
            }
        }
    }
    let done = done.expect("the stream ends with done");
    assert_eq!(deltas.concat(), SCAFFOLD_ANSWER);
    assert_eq!(deltas.concat(), done["answer"].as_str().unwrap());
    assert_eq!(
        done["scaffold"]["steps"].as_array().map(Vec::len),
        Some(2),
        "the done frame reports the plan: {done}"
    );
    assert!(done["timings_ms"]["plan"].as_u64().is_some(), "{done}");

    let calls = seen.0.lock().unwrap();
    assert_eq!(calls.len(), 2, "one plan call, one streamed answer call");
    assert_ne!(
        calls[0].1["stream"],
        json!(true),
        "the plan is a plain call"
    );
    assert_eq!(calls[1].1["stream"], json!(true));
}

#[tokio::test]
async fn ask_scaffold_with_no_results_skips_the_plan() {
    let (engine, _db) = test_engine().await;
    physics_corpus(&engine).await;
    let seen = Seen::default();
    let base = spawn(
        Router::new()
            .route("/v1/chat/completions", post(chat))
            .with_state(seen.clone()),
    )
    .await;
    let engine = engine.with_chat(common::chat_at(&base, 5));

    let mut query = QueryRequest::new("quantum photons");
    query.metadata = Some(json!({"nonexistent": "value"}));
    let resp = engine
        .ask(
            tn(),
            &AskRequest {
                query,
                max_tokens: 800,
                instructions: None,
                strategy: Some("scaffold".to_string()),

                answer_mode: None,
            },
        )
        .await
        .unwrap();

    assert!(resp.results.is_empty());
    let scaffold = resp.scaffold.as_ref().expect("the skip is reported");
    assert!(scaffold.steps.is_empty());
    assert_eq!(scaffold.fallback.as_deref(), Some("no sources retrieved"));
    let calls = seen.0.lock().unwrap();
    assert_eq!(calls.len(), 1, "no plan call without sources");
    let user = calls[0].1["messages"][1]["content"].as_str().unwrap();
    assert!(user.contains("(no sources found)"), "{user}");
    assert!(!user.contains("Reasoning notes"), "{user}");
}

/// A request that names no strategy reports neither the scaffold block nor a plan timing.
#[tokio::test]
async fn ask_scaffold_single_path() {
    let (engine, _db) = test_engine().await;
    physics_corpus(&engine).await;
    let base = spawn(
        Router::new()
            .route("/v1/chat/completions", post(chat))
            .with_state(Seen::default()),
    )
    .await;
    let engine = engine.with_chat(common::chat_at(&base, 5));
    let resp = engine
        .ask(
            tn(),
            &AskRequest {
                query: QueryRequest::new("quantum photons"),
                max_tokens: 800,
                instructions: None,
                strategy: None,

                answer_mode: None,
            },
        )
        .await
        .unwrap();
    assert!(resp.scaffold.is_none());
    let json = serde_json::to_value(&resp).unwrap();
    assert!(json.get("scaffold").is_none(), "{json}");
    assert!(
        json["timings_ms"].get("plan").is_none(),
        "no plan ran, so no plan timing: {json}"
    );
}

/// The original query reaches only one photon document; the plan's step query reaches the harbour
/// document and the answer pass sees it among the sources.
#[tokio::test]
async fn ask_multi_hop_retrieves_a_missing_source() {
    let (engine, _db) = test_engine().await;
    multihop_corpus(&engine).await;
    // The original query, on its own, never sees the harbour document.
    let mut original = QueryRequest::new("quantum photons");
    original.top_k = 1;
    let pre = engine.query(tn(), &original).await.unwrap();
    assert_eq!(pre.results.len(), 1);
    assert!(
        !pre.results.iter().any(|r| r.text == HARBOUR),
        "top_k 1 does not reach the harbour document"
    );

    let seen = Seen::default();
    let base = spawn(
        Router::new()
            .route(
                "/v1/chat/completions",
                post(chat_multi_hop_plan_then_answer),
            )
            .with_state(seen.clone()),
    )
    .await;
    let engine = engine.with_chat(common::chat_at(&base, 5));

    let resp = engine
        .ask(
            tn(),
            &AskRequest {
                query: original,
                max_tokens: 800,
                instructions: None,
                strategy: Some("multi_hop".to_string()),

                answer_mode: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(resp.strategy, "multi_hop");

    assert!(
        resp.results.iter().any(|r| r.text == HARBOUR),
        "the step query's document is among the answer's sources: {:?}",
        resp.results.iter().map(|r| &r.text).collect::<Vec<_>>()
    );
    // The mock answer cites [2] then [1]: the rebuilt numbering must resolve those markers to the
    // right documents, in first-mention order. (Citations are derived from `documents`, so a
    // subset check would be tautological; this pins the marker -> document mapping.)
    let mut expected: Vec<Uuid> = Vec::new();
    for n in [2usize, 1] {
        if let Some(d) = resp.documents.get(n - 1) {
            expected.extend(d.chunk_ids.clone());
        }
    }
    assert!(!expected.is_empty());
    assert_eq!(
        resp.citations, expected,
        "the answer's [2]/[1] resolve through the rebuilt numbering: {:?}",
        resp.citations
    );
    let harbour_doc = resp
        .results
        .iter()
        .find(|r| r.text == HARBOUR)
        .expect("the harbour document is among the sources")
        .document_id;
    let (i, numbered) = resp
        .documents
        .iter()
        .enumerate()
        .find(|(_, d)| d.document_id == harbour_doc)
        .expect("the harbour document is numbered");
    assert_eq!(numbered.number, i + 1, "numbering follows document order");
    let scaffold = resp
        .scaffold
        .as_ref()
        .expect("multi-hop reports the scaffold block");
    assert!(scaffold.retrieved >= 1, "{scaffold:?}");
    assert!(scaffold.fallback.is_none(), "{scaffold:?}");

    let calls = seen.0.lock().unwrap();
    assert_eq!(calls.len(), 2, "one plan call, then one answer call");
    let answer_user = calls[1].1["messages"][1]["content"].as_str().unwrap();
    assert!(
        answer_user.contains(HARBOUR),
        "the answer prompt carries the newly retrieved document: {answer_user}"
    );
}

/// The same corpus and plan, with `strategy: "scaffold"`: the step is reasoning only and triggers
/// no retrieval, so the harbour document stays out and `scaffold.retrieved` is absent.
#[tokio::test]
async fn ask_scaffold_does_not_requery() {
    let (engine, _db) = test_engine().await;
    multihop_corpus(&engine).await;
    let seen = Seen::default();
    let base = spawn(
        Router::new()
            .route(
                "/v1/chat/completions",
                post(chat_multi_hop_plan_then_answer),
            )
            .with_state(seen.clone()),
    )
    .await;
    let engine = engine.with_chat(common::chat_at(&base, 5));

    let mut query = QueryRequest::new("quantum photons");
    query.top_k = 1;
    let resp = engine
        .ask(
            tn(),
            &AskRequest {
                query,
                max_tokens: 800,
                instructions: None,
                strategy: Some("scaffold".to_string()),

                answer_mode: None,
            },
        )
        .await
        .unwrap();

    assert!(
        !resp.results.iter().any(|r| r.text == HARBOUR),
        "the scaffold strategy runs no step query"
    );
    let scaffold = resp.scaffold.as_ref().expect("the scaffold is reported");
    assert_eq!(scaffold.retrieved, 0);
    assert!(scaffold.fallback.is_none(), "{scaffold:?}");
    let json = serde_json::to_value(&resp).unwrap();
    assert!(
        json["scaffold"].get("retrieved").is_none(),
        "a zero count is omitted: {json}"
    );

    let calls = seen.0.lock().unwrap();
    assert_eq!(calls.len(), 2, "one plan call, then one answer call");
    let answer_user = calls[1].1["messages"][1]["content"].as_str().unwrap();
    assert!(
        !answer_user.contains(HARBOUR),
        "the harbour document was never retrieved: {answer_user}"
    );
}

#[tokio::test]
async fn ask_expands_each_retrieved_document_to_all_its_chunks() {
    // One document of 120 whitespace tokens (~4 chunks at chunk_target 32); top_k 1 retrieves one
    // chunk, and with ask_expand_documents on the prompt carries every chunk of that document.
    let db = common::TestDb::start().await;
    let mut cfg = common::test_config();
    cfg.ask_expand_documents = true;
    let engine = Engine::new(
        db.pool.clone(),
        strata_rag::inference::InferenceHandle::fake(),
        Arc::new(strata_rag::text::WhitespaceCounter),
        cfg,
    );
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
        .unwrap()
        .id;
    let leaf = engine
        .create_store(
            tn(),
            NewStore {
                parent_id: Some(root),
                kind: StoreKind::Leaf,
                name: "leaf".to_string(),
                description: "leaf".to_string(),
            },
        )
        .await
        .unwrap()
        .id;
    let body = (0..120)
        .map(|i| format!("word{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    engine
        .ingest(
            tn(),
            leaf,
            "long.txt".to_string(),
            Some("Long".into()),
            &body,
        )
        .await
        .unwrap();
    let seen = Seen::default();
    let base = spawn(
        Router::new()
            .route("/v1/chat/completions", post(chat))
            .with_state(seen.clone()),
    )
    .await;
    let engine = engine.with_chat(common::chat_at(&base, 5));
    let req = AskRequest {
        query: QueryRequest {
            top_k: 1,
            ..QueryRequest::new("word7")
        },
        max_tokens: 400,
        instructions: None,
        strategy: None,

        answer_mode: None,
    };
    let resp = engine.ask(tn(), &req).await.unwrap();
    assert_eq!(resp.documents.len(), 1);
    assert!(
        resp.documents[0].chunk_ids.len() >= 3,
        "all chunks of the retrieved document are sources: {:?}",
        resp.documents[0].chunk_ids
    );
    assert_eq!(resp.results.len(), resp.documents[0].chunk_ids.len());
    let user = seen.0.lock().unwrap()[0].1["messages"][1]["content"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(user.contains("word0") && user.contains("word119"), "{user}");
}
