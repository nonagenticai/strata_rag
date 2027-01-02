//! The document funnel (`STRATA_FUNNEL`) from the request to the answer, on a real database with
//! the fake embedder and reranker and a scripted chat model.

mod common;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use futures_util::future::join_all;
use serde_json::{Value, json};
use sqlx::postgres::PgPoolOptions;
use strata_rag::clients::chat::{ChatMessage, RouterIdentity};
use strata_rag::db::documents::Origin;
use strata_rag::db::platform::{publish_pack, register_pack, upsert_exclusion};
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::error::{Result, StrataError};
use strata_rag::inference::{
    Chat, DEFAULT_EMBED_MODEL_ID, EmbedProvider, Embedder, FakeEmbedder, InferenceHandle,
    InputType, Limits, RerankProvider, Reranker,
};
use strata_rag::ingest::{IngestRequest, SourceTag};
use strata_rag::lexical_index::LexicalIndexes;
use strata_rag::query::{QueryRequest, QueryResponse};
use strata_rag::routing::{BoxFut, RouteMode};
use strata_rag::summaries::SUMMARY_KIND;
use strata_rag::tenant::Tenant;
use strata_rag::text::WhitespaceCounter;
use tower::ServiceExt;
use uuid::Uuid;

use common::{other, platform, test_config, tn};

/// A chat model that answers each stage of the funnel by a rule and keeps every prompt.
#[derive(Default)]
struct Script {
    /// The reply to the understanding call; `None` fails it.
    understanding: Option<String>,
    /// A record that holds the first text gets the second as its verdict ("full 1").
    verdicts: Vec<(&'static str, &'static str)>,
    judge_fails: bool,
    judge_hangs: bool,
    prompts: Mutex<Vec<String>>,
}

impl Script {
    async fn wait(&self, messages: &[ChatMessage]) {
        if self.judge_hangs
            && messages[0]
                .content
                .starts_with("You compare numbered records")
        {
            std::future::pending::<()>().await;
        }
    }

    fn reply(&self, messages: &[ChatMessage]) -> Result<String> {
        let system = &messages[0].content;
        let user = &messages[messages.len() - 1].content;
        self.prompts.lock().unwrap().push(user.clone());
        if system.starts_with("You prepare a question") {
            let failed = || StrataError::Model("understanding is down".to_string());
            return self.understanding.clone().ok_or_else(failed);
        }
        if !system.starts_with("You compare numbered records") {
            return Ok("The first source says so [1].".to_string());
        }
        if self.judge_fails {
            return Err(StrataError::Model("the judge is down".to_string()));
        }
        let mut lines = Vec::new();
        for (i, record) in user.split("\n[").skip(1).enumerate() {
            let text: Vec<&str> = record.lines().filter(|l| l.starts_with("> ")).collect();
            let text = text.join("\n");
            if let Some((_, verdict)) = self.verdicts.iter().find(|(mark, _)| text.contains(mark)) {
                lines.push(format!("{} {verdict}", i + 1));
            }
        }
        if lines.is_empty() {
            lines.push("none".to_string());
        }
        Ok(lines.join("\n"))
    }

    fn prompts_with(&self, start: &str) -> usize {
        let prompts = self.prompts.lock().unwrap();
        prompts.iter().filter(|p| p.contains(start)).count()
    }
}

impl Chat for Script {
    fn complete<'a>(
        &'a self,
        messages: &'a [ChatMessage],
        _max_tokens: u32,
        _routed: Option<&'a RouterIdentity>,
    ) -> BoxFut<'a, Result<String>> {
        Box::pin(async move {
            self.wait(messages).await;
            self.reply(messages)
        })
    }

    fn complete_stream<'a>(
        &'a self,
        messages: &'a [ChatMessage],
        _max_tokens: u32,
        _routed: Option<&'a RouterIdentity>,
        on_delta: &'a mut (dyn FnMut(&str) -> Result<()> + Send),
    ) -> BoxFut<'a, Result<String>> {
        Box::pin(async move {
            self.wait(messages).await; // the judge streams
            let reply = self.reply(messages)?;
            on_delta(&reply)?;
            Ok(reply)
        })
    }

    fn health(&self) -> BoxFut<'_, Result<()>> {
        Box::pin(async { Ok(()) })
    }
}

/// A question with one answer and no other wording.
fn single() -> Option<String> {
    Some(json!({"intent": "single", "rewrites": [], "parts": []}).to_string())
}

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct World {
    engine: Engine,
    db: common::TestDb,
    script: Arc<Script>,
    _dir: TempDir,
}

/// An engine in funnel mode with a BM25 index that is still empty: [`World::index`] fills it.
async fn world(script: Script) -> World {
    let (engine, db) = common::test_engine().await;
    let script = Arc::new(script);
    let mut engine = engine.with_chat(script.clone());
    engine.cfg.funnel = true;
    let dir = TempDir(std::env::temp_dir().join(format!("strata-funnel-{}", Uuid::now_v7())));
    engine.lexical = Some(Arc::new(LexicalIndexes::new(dir.0.clone())));
    World {
        engine,
        db,
        script,
        _dir: dir,
    }
}

impl World {
    async fn store(&self, tenant: Tenant, parent_id: Option<Uuid>, name: &str) -> Uuid {
        let kind = match parent_id {
            None => StoreKind::Router,
            Some(_) => StoreKind::Leaf,
        };
        let store = NewStore {
            parent_id,
            kind,
            name: name.to_string(),
            description: name.to_string(),
        };
        self.engine
            .create_store(tenant, store)
            .await
            .expect("store")
            .id
    }

    async fn ingest(&self, tenant: Tenant, leaf: Uuid, name: &str, text: &str) -> Uuid {
        self.engine
            .ingest(
                tenant,
                leaf,
                format!("{name}.md"),
                Some(name.to_string()),
                text,
            )
            .await
            .expect("ingest")
            .document()
            .id
    }

    /// A document with an explicit source label and title.
    async fn ingest_source(
        &self,
        tenant: Tenant,
        leaf: Uuid,
        source: &str,
        title: &str,
        text: &str,
    ) -> Uuid {
        let request = IngestRequest {
            store_id: leaf,
            source: source.to_string(),
            title: Some(title.to_string()),
            text,
            tag: SourceTag::default(),
        };
        self.engine
            .ingest_document(tenant, request)
            .await
            .expect("ingest")
            .document()
            .id
    }

    /// A document with everything a request can filter on, and an origin.
    async fn ingest_tagged(&self, leaf: Uuid, name: &str, text: &str, origin: Origin) -> Uuid {
        let request = IngestRequest {
            store_id: leaf,
            source: format!("{name}.md"),
            title: Some(name.to_string()),
            text,
            tag: SourceTag {
                source_id: Some("log".to_string()),
                item_key: Some(name.to_string()),
                metadata: Some(json!({"name": name})),
                origin: Some(origin),
                ..SourceTag::default()
            },
        };
        let stored = self.engine.ingest_document(tn(), request).await;
        stored.expect("ingest").document().id
    }

    /// Brings the BM25 index up to every write made so far. It applies a change only when no older
    /// transaction is open on the whole server, and tests running beside this one share it.
    async fn index(&self) {
        let pool = &self.db.pool;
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
        let index = self.engine.lexical.as_ref().expect("an index");
        index.sync(pool).await.expect("sync");
    }

    async fn query(&self, request: &QueryRequest) -> QueryResponse {
        self.engine.query(tn(), request).await.expect("query")
    }

    async fn ask(&self, request: &QueryRequest) -> Value {
        let body = json!({"query": request.query, "root_id": request.root_id, "trace": true});
        let request = serde_json::from_value(body).expect("an ask request");
        let response = self.engine.ask(tn(), &request).await.expect("ask");
        serde_json::to_value(response).expect("json")
    }
}

fn request(question: &str, root: Uuid) -> QueryRequest {
    QueryRequest {
        root_id: Some(root),
        trace: true,
        ..QueryRequest::new(question)
    }
}

fn documents(response: &QueryResponse) -> Vec<Uuid> {
    response.results.iter().map(|r| r.document_id).collect()
}

fn reasons(response: &QueryResponse) -> String {
    let all: Vec<&str> = response
        .degraded
        .iter()
        .map(|d| d.reason.as_str())
        .collect();
    all.join("; ")
}

/// Two leaves about other things and, in the one about food, a single note on a valve.
async fn valve_world(script: Script) -> (World, Uuid, Uuid, Uuid) {
    let w = world(script).await;
    let root = w.store(tn(), None, "plant").await;
    let valves = w.store(tn(), Some(root), "valves").await;
    let food = w.store(tn(), Some(root), "canteen food").await;
    for i in 0..4 {
        let text = format!("valve V{i} opens slowly and the valve seat opens again");
        w.ingest(tn(), valves, &format!("valve {i}"), &text).await;
        let text = format!("the canteen serves soup number {i} with bread and butter");
        w.ingest(tn(), food, &format!("menu {i}"), &text).await;
    }
    let text = "valve V9 opens at seven bar";
    let hidden = w.ingest(tn(), food, "stray note", text).await;
    w.index().await;
    (w, root, food, hidden)
}

const VALVE_QUESTION: &str = "valve V9 opens at which pressure: seven bar";

fn valve_script() -> Script {
    Script {
        understanding: single(),
        verdicts: vec![("seven bar", "full")],
        ..Script::default()
    }
}

#[tokio::test]
async fn a_document_in_a_leaf_that_routing_leaves_out_is_found() {
    let (mut w, root, food, hidden) = valve_world(valve_script()).await;
    let narrow = QueryRequest {
        route_mode: RouteMode::Embed,
        beam: 1,
        max_leaves: Some(1),
        ..request(VALVE_QUESTION, root)
    };
    w.engine.cfg.funnel = false;
    let routed = w.query(&narrow).await;
    assert!(!routed.routing.leaves.contains(&food), "routing took it");

    w.engine.cfg.funnel = true;
    let found = w.query(&narrow).await;
    assert_eq!(found.results[0].document_id, hidden);
    assert!(found.results[0].text.contains("seven bar"));
    assert!(found.results[0].scores.rerank.is_some());
    assert_eq!(found.routing.leaves.len(), 2);
    assert_eq!(reasons(&found), "");
}

#[tokio::test]
async fn the_switch_off_leaves_the_present_path_alone() {
    let (mut w, root, _, _) = valve_world(valve_script()).await;
    w.engine.cfg.funnel = false;
    let response = w.query(&request(VALVE_QUESTION, root)).await;
    assert!(!response.results.is_empty());
    let body = serde_json::to_value(&response).expect("json");
    assert!(body.get("trace").is_none(), "{body}");
    assert!(body.get("degraded").is_none(), "{body}");
    assert_eq!(w.script.prompts.lock().unwrap().len(), 0, "no chat call");

    let answer = w.ask(&request(VALVE_QUESTION, root)).await;
    assert!(answer.get("trace").is_none(), "{answer}");
    assert!(answer.get("degraded").is_none(), "{answer}");
    assert_eq!(w.script.prompts.lock().unwrap().len(), 1, "only the answer");
}

#[tokio::test]
async fn results_are_one_row_per_document_and_at_most_top_k() {
    let (w, root, _, _) = valve_world(valve_script()).await;
    let response = w
        .query(&QueryRequest {
            top_k: 3,
            trace: false,
            ..request(VALVE_QUESTION, root)
        })
        .await;
    let mut documents = documents(&response);
    assert_eq!(documents.len(), 3);
    documents.sort();
    documents.dedup();
    assert_eq!(documents.len(), 3);
    assert!(response.trace.is_none(), "nobody asked for it");
}

#[tokio::test]
async fn the_cut_off_for_whole_chunks_removes_no_document() {
    let (mut w, root, _, _) = valve_world(valve_script()).await;
    let all = documents(&w.query(&request(VALVE_QUESTION, root)).await);
    assert!(all.len() > 1);
    let strict = QueryRequest {
        min_rerank_score: Some(1.0),
        ..request(VALVE_QUESTION, root)
    };
    assert_eq!(documents(&w.query(&strict).await), all);
    w.engine.cfg.min_rerank_score = 1.0;
    let by_setting = w.query(&request(VALVE_QUESTION, root)).await;
    assert_eq!(documents(&by_setting), all);
}

#[tokio::test]
async fn bm25_also_runs_when_a_platform_owner_is_configured() {
    let mut w = world(valve_script()).await;
    w.engine.cfg.platform_owner = Some(platform());
    let root = w.store(tn(), None, "acme").await;
    let leaf = w.store(tn(), Some(root), "hr").await;
    let own = w
        .ingest(tn(), leaf, "leave", "acme staff get thirty days of leave")
        .await;
    let (pack_leaf, statutory) = platform_pack(&w, true).await;
    w.index().await;

    let both = QueryRequest {
        root_id: None,
        leaf_ids: Some(vec![leaf, pack_leaf]),
        ..request("days of annual leave", root)
    };
    let response = w.query(&both).await;
    let mut found = documents(&response);
    found.sort();
    let mut expected = vec![own, statutory];
    expected.sort();
    assert_eq!(found, expected);
    assert_eq!(reasons(&response), "");

    let trace = serde_json::to_value(response.trace.expect("a trace")).expect("json");
    let by_words: u64 = trace["signals"]
        .as_array()
        .expect("signals")
        .iter()
        .filter(|s| s["signal"] == "lexical")
        .map(|s| s["found"].as_u64().expect("a count"))
        .sum();
    assert_eq!(by_words, 2, "both owners' documents: {trace}");

    // the caller's own knowledge about a topic still replaces the platform's
    let replaced = QueryRequest {
        supersedes: Some(vec!["hr/leave".to_string()]),
        ..both
    };
    assert_eq!(documents(&w.query(&replaced).await), [own]);
}

/// A pack with one document about `hr/leave`, published or a draft; returns its leaf and the
/// document. The rows are written past the API, which has tests of its own.
async fn platform_pack(w: &World, published: bool) -> (Uuid, Uuid) {
    let writer = Engine::new(
        w.db.pool.clone(),
        InferenceHandle::fake(),
        Arc::new(WhitespaceCounter),
        // without a platform owner configured it is a tenant like any other
        test_config(),
    );
    let mut ids = Vec::new();
    for (kind, name) in [
        (StoreKind::Router, "employment"),
        (StoreKind::Leaf, "leave"),
    ] {
        let store = NewStore {
            parent_id: ids.last().copied(),
            kind,
            name: name.to_string(),
            description: name.to_string(),
        };
        let store = writer.create_store(platform(), store).await.expect("store");
        ids.push(store.id);
    }
    let document = writer
        .ingest(
            platform(),
            ids[1],
            "statute.md".to_string(),
            None,
            "statutory annual leave is twenty working days",
        )
        .await
        .expect("ingest")
        .document()
        .id;
    sqlx::query("UPDATE documents SET topic_keys = '{hr/leave}' WHERE id = $1")
        .bind(document)
        .execute(&w.db.pool)
        .await
        .expect("topic");
    let mut conn = w.db.pool.acquire().await.expect("connection");
    register_pack(&mut conn, platform(), "base", 1, ids[0])
        .await
        .expect("register");
    if published {
        publish_pack(&mut *conn, "base", 1).await.expect("publish");
    }
    (ids[1], document)
}

#[tokio::test]
async fn another_tenants_document_appears_nowhere() {
    let (w, root, _, hidden) = valve_world(valve_script()).await;
    let other_root = w.store(other(), None, "rival").await;
    let other_leaf = w.store(other(), Some(other_root), "rival valves").await;
    let text = "valve V9 opens at seven bar says the rivalsecret";
    let foreign = w.ingest(other(), other_leaf, "rival note", text).await;
    w.index().await;

    let query = w.query(&request(VALVE_QUESTION, root)).await;
    assert_eq!(query.results[0].document_id, hidden);
    let query = serde_json::to_string(&query).expect("json");
    let answer = w.ask(&request(VALVE_QUESTION, root)).await.to_string();
    for seen in [&query, &answer] {
        assert!(!seen.contains("rivalsecret"), "{seen}");
        assert!(!seen.contains(&foreign.to_string()), "{seen}");
    }
    assert_eq!(w.script.prompts_with("rivalsecret"), 0);
    let foreign_root = request(VALVE_QUESTION, other_root);
    assert!(w.engine.query(tn(), &foreign_root).await.is_err());
}

struct DownReranker;

impl Reranker for DownReranker {
    fn score(&mut self, _query: &str, _passages: &[String]) -> Result<Vec<f32>> {
        Err(StrataError::Model("secret-host refused".to_string()))
    }
}

#[tokio::test]
async fn whatever_fails_the_question_is_answered_and_the_loss_is_named() {
    // the chat calls before the answer
    let script = Script {
        judge_fails: true,
        ..Script::default()
    };
    let (mut w, root, _, hidden) = valve_world(script).await;
    let response = w.query(&request(VALVE_QUESTION, root)).await;
    assert!(documents(&response).contains(&hidden));
    let stages = |response: &QueryResponse| -> Vec<Value> {
        let degraded = response.degraded.iter();
        degraded.map(|d| json!(d.stage)).collect()
    };
    assert_eq!(stages(&response), [json!("understand"), json!("judge")]);
    let answer = w.ask(&request(VALVE_QUESTION, root)).await;
    assert_eq!(answer["answer"], "The first source says so [1].");
    assert_eq!(answer["degraded"].as_array().map(Vec::len), Some(2));
    assert_eq!(answer["trace"]["degraded"], answer["degraded"]);

    // one signal
    w.engine.lexical = None;
    let response = w.query(&request(VALVE_QUESTION, root)).await;
    assert!(documents(&response).contains(&hidden));
    assert!(reasons(&response).contains("BM25 is off"));

    // the cross-encoder
    let engine = Engine::new(
        w.db.pool.clone(),
        InferenceHandle::in_process(Box::new(FakeEmbedder), Box::new(DownReranker)),
        Arc::new(WhitespaceCounter),
        w.engine.cfg.clone(),
    );
    w.engine = engine.with_chat(Arc::new(valve_script()));
    let response = w.query(&request(VALVE_QUESTION, root)).await;
    assert_eq!(response.results[0].document_id, hidden, "the judge read it");
    assert_eq!(response.results[0].scores.rerank, None);
    assert!(stages(&response).contains(&json!("score")));
    let body = serde_json::to_string(&response).expect("json");
    assert!(!body.contains("secret-host"), "{body}");
}

const SET_QUESTION: &str = "compare the crane load limit with the pump load limit and the heating";

/// Three things are asked. The document on the third shares no word with the question.
fn set_script(third_is_there: bool) -> Script {
    let mut verdicts = vec![("crane load", "full 1"), ("pump load", "full 2")];
    if third_is_there {
        verdicts.push(("furnace", "full 3"));
    }
    let parts = [
        "crane load limit",
        "pump load limit",
        "furnace ceiling kelvin",
    ];
    Script {
        understanding: Some(json!({"intent": "set", "rewrites": [], "parts": parts}).to_string()),
        verdicts,
        ..Script::default()
    }
}

async fn set_world(script: Script) -> (World, Uuid, [Uuid; 3]) {
    let mut w = world(script).await;
    // the judge reads two documents a round, so the third cannot be among the first two
    w.engine.cfg.funnel_limits.judge = 2;
    let root = w.store(tn(), None, "plant").await;
    let leaf = w.store(tn(), Some(root), "machines").await;
    let crane = "the crane load limit is nine tonnes";
    let crane = w.ingest(tn(), leaf, "crane", crane).await;
    let pump = "the pump load limit is two bar";
    let pump = w.ingest(tn(), leaf, "pump", pump).await;
    for i in 0..5 {
        let text = format!("the visitor parking plan number {i} and the gate");
        w.ingest(tn(), leaf, &format!("parking {i}"), &text).await;
    }
    let furnace = "furnace ceiling: 900 kelvin";
    let furnace = w.ingest(tn(), leaf, "burner", furnace).await;
    w.index().await;
    (w, root, [crane, pump, furnace])
}

#[tokio::test]
async fn a_missing_part_is_searched_for_once() {
    let (w, root, all) = set_world(set_script(true)).await;
    let response = w.query(&request(SET_QUESTION, root)).await;
    let mut first: Vec<Uuid> = documents(&response).into_iter().take(3).collect();
    first.sort();
    let mut expected = all.to_vec();
    expected.sort();
    assert_eq!(first, expected);
    assert_eq!(w.script.prompts_with("Records:"), 2);

    // both rounds are in the trace, each passage with its score and each document with its verdict
    let trace = serde_json::to_value(&response.trace).expect("json");
    assert_eq!(trace["parts"].as_array().expect("parts").len(), 3);
    for passage in trace["passages"].as_array().expect("passages") {
        assert!(passage["score"].is_number(), "{passage}");
        assert!(
            passage["start"].as_u64() < passage["end"].as_u64(),
            "{passage}"
        );
    }
    let judged = &trace["judged"];
    let verdicts = judged["verdicts"].as_array().expect("verdicts");
    assert_eq!(
        verdicts.len(),
        judged["shown"].as_array().expect("shown").len()
    );
    let of = |verdict: &str| verdicts.iter().filter(|v| **v == verdict).count();
    assert_eq!((of("full"), of("full") + of("none")), (3, verdicts.len()));
    assert_eq!(trace["replies"], json!([]));

    let answer = w.ask(&request(SET_QUESTION, root)).await;
    let sources = answer["documents"].as_array().expect("documents");
    for document in all {
        let id = json!(document);
        assert!(sources.iter().any(|s| s["document_id"] == id), "{answer}");
    }
    // the prompt numbers its sources as the response does
    let prompts = w.script.prompts.lock().unwrap();
    let prompt = prompts.last().expect("the answer prompt");
    for source in sources {
        let title = source["title"].as_str().expect("a title");
        let label = format!("[{}] (plant / machines · ", source["number"]);
        let line = prompt.lines().find(|line| line.starts_with(&label));
        assert!(line.expect("its source").contains(title), "{prompt}");
    }
    assert_eq!(
        answer["citations"],
        json!([answer["results"][0]["chunk_id"]])
    );
}

#[tokio::test]
async fn a_part_that_nothing_covers_does_not_start_another_round() {
    let (w, root, _) = set_world(set_script(false)).await;
    w.query(&request(SET_QUESTION, root)).await;
    assert_eq!(w.script.prompts_with("Records:"), 2);
}

#[tokio::test]
async fn the_times_of_the_stages_add_up() {
    let (w, root, _) = set_world(set_script(true)).await;
    let answer = w.ask(&request(SET_QUESTION, root)).await;
    let trace = &answer["trace"];
    let times = trace["times"].as_array().expect("times");
    let sum: u64 = times.iter().map(|t| t["us"].as_u64().expect("us")).sum();
    assert_eq!(json!(sum), trace["total_us"]);
    let steps: Vec<&str> = times.iter().filter_map(|t| t["step"].as_str()).collect();
    let expected = [
        "understand",
        "candidates",
        "passages",
        "score",
        "judge",
        "context",
        "answer",
        "other",
    ];
    assert_eq!(steps, expected);
}

#[tokio::test]
async fn a_listing_question_hands_the_whole_class_to_the_judge() {
    let listing = json!({
        "intent": "set",
        "rewrites": [],
        "parts": [],
        "listing": {
            "source": "wiki",
            "title_contains": "postmortem",
            "check": "which team got the most action items"
        }
    });
    let script = Script {
        understanding: Some(listing.to_string()),
        verdicts: vec![("action items", "full")],
        ..Script::default()
    };
    let w = world(script).await;
    let root = w.store(tn(), None, "plant").await;
    let leaf = w.store(tn(), Some(root), "incidents").await;
    let crane = w
        .ingest_source(
            tn(),
            leaf,
            "wiki",
            "Postmortem: crane outage",
            "the crane team had three action items",
        )
        .await;
    let pump = w
        .ingest_source(
            tn(),
            leaf,
            "wiki",
            "Postmortem: pump outage",
            "the pump team had one action item",
        )
        .await;
    // not in the class: another source label, or a title without the word
    let mail = w
        .ingest_source(
            tn(),
            leaf,
            "mail",
            "Postmortem: fan outage",
            "the fan team had action items",
        )
        .await;
    let review = w
        .ingest_source(
            tn(),
            leaf,
            "wiki",
            "Quarterly review",
            "the heating team had action items",
        )
        .await;
    // another tenant's document of the class is out of scope
    let rival_root = w.store(other(), None, "rival").await;
    let rival_leaf = w.store(other(), Some(rival_root), "rival incidents").await;
    let rival = w
        .ingest_source(
            other(),
            rival_leaf,
            "wiki",
            "Postmortem: rival outage",
            "the rival team had action items",
        )
        .await;
    w.index().await;

    let response = w
        .query(&request(
            "which team got the most action items across all postmortems",
            root,
        ))
        .await;
    let found = documents(&response);
    assert!(found.contains(&crane), "{found:?}");
    assert!(found.contains(&pump), "{found:?}");
    for out in [mail, review, rival] {
        assert!(!found.contains(&out), "{out} out of the class: {found:?}");
    }
    assert_eq!(reasons(&response), "");
    // the judge read both documents of the class and none outside it
    assert_eq!(
        w.script.prompts_with("crane team had three action items"),
        1
    );
    assert_eq!(w.script.prompts_with("pump team had one action item"), 1);
    assert_eq!(w.script.prompts_with("the fan team"), 0);
    assert_eq!(w.script.prompts_with("the heating team"), 0);
    assert_eq!(w.script.prompts_with("the rival team"), 0);

    let trace = serde_json::to_value(&response.trace).expect("json");
    assert_eq!(trace["listing"]["used"], json!(true));
    assert_eq!(trace["listing"]["found"], json!(2));
    let places: Vec<usize> = trace["listing"]["documents"]
        .as_array()
        .expect("documents")
        .iter()
        .map(|p| p.as_u64().expect("place") as usize)
        .collect();
    let all = trace["documents"].as_array().expect("documents");
    let mut listed: Vec<String> = places
        .iter()
        .map(|&p| all[p].as_str().expect("uuid").to_string())
        .collect();
    listed.sort();
    let mut expected = vec![crane.to_string(), pump.to_string()];
    expected.sort();
    assert_eq!(listed, expected);
}

#[tokio::test]
async fn a_listing_that_matches_nothing_leaves_the_ranked_search_alone() {
    let listing = json!({
        "intent": "set",
        "rewrites": [],
        "parts": [],
        "listing": {"source": "nowhere"}
    });
    let script = Script {
        understanding: Some(listing.to_string()),
        verdicts: vec![("seven bar", "full")],
        ..Script::default()
    };
    let (w, root, _, hidden) = valve_world(script).await;
    let response = w.query(&request(VALVE_QUESTION, root)).await;
    assert_eq!(response.results[0].document_id, hidden);
    assert_eq!(reasons(&response), "");
    let trace = serde_json::to_value(&response.trace).expect("json");
    assert_eq!(trace["listing"]["found"], json!(0));
    assert_eq!(trace["listing"]["used"], json!(false));
    assert!(trace["signals"].as_array().is_some_and(|s| !s.is_empty()));
}

#[tokio::test]
async fn a_listing_larger_than_the_judge_reads_is_reported_and_ranked() {
    let listing = json!({
        "intent": "set",
        "rewrites": [],
        "parts": [],
        "listing": {"source": "wiki", "title_contains": "postmortem"}
    });
    let script = Script {
        understanding: Some(listing.to_string()),
        verdicts: vec![("nine tonnes", "full")],
        ..Script::default()
    };
    let mut w = world(script).await;
    w.engine.cfg.funnel_limits.judge = 1;
    let root = w.store(tn(), None, "plant").await;
    let leaf = w.store(tn(), Some(root), "incidents").await;
    for i in 0..2 {
        let text = format!("the team had action items in review {i}");
        let title = format!("Postmortem {i}");
        w.ingest_source(tn(), leaf, "wiki", &title, &text).await;
    }
    let crane = "the crane load limit is nine tonnes";
    let crane = w.ingest_source(tn(), leaf, "wiki", "crane", crane).await;
    w.index().await;
    let response = w
        .query(&request("what is the crane load limit", root))
        .await;
    let why = reasons(&response);
    assert!(why.contains("the listing matched 2 documents"), "{why}");
    assert!(why.contains("the ranked search is used"), "{why}");
    assert_eq!(response.results[0].document_id, crane);
    let trace = serde_json::to_value(&response.trace).expect("json");
    assert_eq!(trace["listing"]["found"], json!(2));
    assert_eq!(trace["listing"]["used"], json!(false));
}

#[tokio::test]
async fn equal_input_gives_equal_output() {
    let (w, root, _) = set_world(set_script(true)).await;
    let mut seen: Option<(Value, Value)> = None;
    for _ in 0..4 {
        let response = w.query(&request(SET_QUESTION, root)).await;
        let results = serde_json::to_value(&response.results).expect("json");
        let mut trace = serde_json::to_value(&response.trace).expect("json");
        for clock in ["times", "total_us"] {
            trace.as_object_mut().expect("a trace").remove(clock);
        }
        let now = (results, trace);
        assert_eq!(seen.get_or_insert_with(|| now.clone()), &now);
    }
}

/// Provider doubles that wait without blocking a thread, so that a timeout can end the wait.
struct Slow;

impl EmbedProvider for Slow {
    fn embed<'a>(&'a self, texts: &'a [String], _: InputType) -> BoxFut<'a, Result<Vec<Vec<f32>>>> {
        Box::pin(async { FakeEmbedder.embed(texts) })
    }
}

impl RerankProvider for Slow {
    fn rerank<'a>(&'a self, _: &'a str, _: &'a [String]) -> BoxFut<'a, Result<Vec<f32>>> {
        Box::pin(std::future::pending())
    }
}

/// A POST through the real router, with its request timeout.
async fn post(engine: Engine, path: &str, body: Value) -> (StatusCode, String) {
    let app = strata_rag::api::router(Arc::new(engine)).expect("router");
    let request = Request::builder()
        .method("POST")
        .uri(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .expect("request");
    let response = app.oneshot(common::with_tenant(request)).await.unwrap();
    let status = response.status();
    let body = http_body_util::BodyExt::collect(response.into_body())
        .await
        .expect("body")
        .to_bytes();
    (status, String::from_utf8_lossy(&body).into_owned())
}

#[tokio::test]
async fn slow_providers_give_a_partial_result_and_never_a_timeout() {
    let script = Script {
        judge_hangs: true,
        ..valve_script()
    };
    let (w, root, _, hidden) = valve_world(script).await;
    let mut cfg = w.engine.cfg.clone();
    cfg.request_timeout_ms = 8_000;
    cfg.funnel_budget_ms = 6_000;
    let providers = InferenceHandle::new(Arc::new(Slow), Arc::new(Slow), Limits::default());
    let slow = Engine::new(
        w.db.pool.clone(),
        providers,
        Arc::new(WhitespaceCounter),
        cfg,
    );
    let mut slow = slow.with_chat(w.script.clone());
    slow.lexical = w.engine.lexical.clone();

    let body = json!({"query": VALVE_QUESTION, "root_id": root, "trace": true});
    let ask = serde_json::from_value(body.clone()).expect("an ask request");
    let answer = slow.ask(tn(), &ask).await.expect("ask");
    let answer = serde_json::to_value(answer).expect("json");
    let (status, response) = post(slow, "/api/query", body).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    let response: Value = serde_json::from_str(&response).expect("json");

    for (body, budget) in [(&response, 6_000), (&answer, 6_000)] {
        let results = body["results"].as_array().expect("results");
        let found = results.iter().any(|r| r["document_id"] == json!(hidden));
        assert!(found, "{body}");
        let degraded = body["degraded"].as_array().expect("degraded");
        let stages: Vec<&Value> = degraded.iter().map(|d| &d["stage"]).collect();
        assert_eq!(stages, ["score", "judge"], "{body}");
        assert_eq!(body["trace"]["budget_ms"], budget);
    }
    assert_eq!(answer["answer"], "The first source says so [1].");
}

#[tokio::test]
async fn an_extra_round_that_does_not_fit_is_skipped_and_named() {
    let (mut w, root, _) = set_world(set_script(true)).await;
    w.engine.cfg.request_timeout_ms = 10_000;
    let response = w.query(&request(SET_QUESTION, root)).await;
    assert_eq!(w.script.prompts_with("Records:"), 1);
    assert!(!response.results.is_empty());
    assert!(reasons(&response).contains("the extra round"));
    let trace = serde_json::to_value(&response.trace).expect("json");
    assert_eq!(trace["budget_ms"], 8_000);
    assert_eq!(trace["skipped"], json!(["extra round"]));
}

/// Holds every read of `chunk_vectors` back until the transaction ends.
async fn block_chunk_scans(w: &World) -> (sqlx::Transaction<'static, sqlx::Postgres>, i32) {
    let mut tx = w.db.pool.begin().await.expect("transaction");
    let pid = common::backend_pid(&mut tx).await;
    sqlx::query("LOCK TABLE chunk_vectors IN ACCESS EXCLUSIVE MODE")
        .execute(&mut *tx)
        .await
        .expect("lock");
    (tx, pid)
}

#[tokio::test]
async fn questions_that_wait_for_each_other_lose_no_signal() {
    let (mut w, root, _, hidden) = valve_world(valve_script()).await;
    let pool = PgPoolOptions::new()
        .max_connections(4)
        .acquire_timeout(Duration::from_secs(1))
        .connect(&w.db.url)
        .await
        .expect("a small pool");
    let engine = Engine::new(
        pool,
        InferenceHandle::fake(),
        Arc::new(WhitespaceCounter),
        w.engine.cfg.clone(),
    );
    let lexical = w.engine.lexical.take();
    w.engine = engine.with_chat(w.script.clone());
    w.engine.lexical = lexical;

    // every scan takes longer than the pool waits for a connection
    let (held, pid) = block_chunk_scans(&w).await;
    let request = request(VALVE_QUESTION, root);
    let (responses, ()) = tokio::join!(join_all((0..6).map(|_| w.query(&request))), async {
        common::wait_until_blocked_by(&w.db.pool, pid).await;
        tokio::time::sleep(Duration::from_secs(2)).await;
        held.rollback().await.expect("rollback");
    });
    for response in &responses {
        assert_eq!(reasons(response), "");
        assert_eq!(response.results[0].document_id, hidden);
    }
}

#[tokio::test]
async fn all_wordings_of_a_question_share_one_chunk_scan() {
    let rewrites = ["opening pressure of valve V9", "V9 relief setting in bar"];
    let understanding = json!({"intent": "single", "rewrites": rewrites, "parts": []});
    let script = Script {
        understanding: Some(understanding.to_string()),
        ..valve_script()
    };
    let (w, root, _, _) = valve_world(script).await;
    let (held, pid) = block_chunk_scans(&w).await;
    let request = request(VALVE_QUESTION, root);
    let (response, ()) = tokio::join!(w.query(&request), async {
        common::wait_until_blocked_by(&w.db.pool, pid).await;
        tokio::time::sleep(Duration::from_millis(500)).await;
        let scans: i64 = sqlx::query_scalar(
            "SELECT count(*) FROM pg_stat_activity WHERE $1 = ANY (pg_blocking_pids(pid))",
        )
        .bind(pid)
        .fetch_one(&w.db.pool)
        .await
        .expect("blocked scans");
        assert_eq!(scans, 1);
        held.rollback().await.expect("rollback");
    });
    let found = found_by_signal(&response);
    let chunk_lists = found.keys().filter(|(signal, _)| signal == "chunk").count();
    assert_eq!(chunk_lists, 3, "the question and both rewrites: {found:?}");
}

/// Documents per list, by signal and variant.
fn found_by_signal(response: &QueryResponse) -> BTreeMap<(String, u64), u64> {
    let trace = serde_json::to_value(&response.trace).expect("json");
    let signals = trace["signals"].as_array().expect("signals");
    signals
        .iter()
        .map(|s| {
            let signal = s["signal"].as_str().expect("a signal").to_string();
            let variant = s["variant"].as_u64().expect("a variant");
            ((signal, variant), s["found"].as_u64().expect("a count"))
        })
        .collect()
}

#[tokio::test]
async fn a_request_filter_holds_for_every_signal() {
    let w = world(valve_script()).await;
    let root = w.store(tn(), None, "plant").await;
    let leaf = w.store(tn(), Some(root), "valves").await;
    // the leaf signal needs more leaves than it looks into
    for i in 0..9 {
        let hall = w.store(tn(), Some(root), &format!("hall {i}")).await;
        let text = format!("hall {i} has a valve that opens at bar");
        w.ingest(tn(), hall, &format!("hall {i}"), &text).await;
    }
    let text = "valve V9 opens at seven bar";
    w.ingest(tn(), leaf, "valve V9 summer", text).await;
    let tagged = "valve V9 opens at seven bar in winter";
    let tagged = w
        .ingest_tagged(leaf, "valve V9 winter", tagged, Origin::default())
        .await;
    let texts = [VALVE_QUESTION.to_string()];
    let summary = FakeEmbedder.embed(&texts).expect("a vector");
    let mut tx = w.db.pool.begin().await.expect("transaction");
    strata_rag::db::summaries::replace(
        &mut tx,
        tn(),
        leaf,
        SUMMARY_KIND,
        &texts,
        &summary,
        DEFAULT_EMBED_MODEL_ID,
        None,
        None,
    )
    .await
    .expect("summary");
    tx.commit().await.expect("commit");
    w.index().await;

    let all = request(VALVE_QUESTION, root);
    let signals = ["chunk", "title", "profile", "lexical", "leaf"];
    let unfiltered = found_by_signal(&w.query(&all).await);
    for signal in signals {
        let found = unfiltered.get(&(signal.to_string(), 0));
        assert!(found.is_some_and(|n| *n > 1), "{signal}: {unfiltered:?}");
    }
    for filtered in [
        QueryRequest {
            source_ids: Some(vec!["log".to_string()]),
            ..all.clone()
        },
        QueryRequest {
            sources: Some(vec!["valve V9 winter.md".to_string()]),
            ..all.clone()
        },
        QueryRequest {
            metadata: Some(json!({"name": "valve V9 winter"})),
            ..all.clone()
        },
    ] {
        let response = w.query(&filtered).await;
        assert_eq!(documents(&response), [tagged]);
        let found = found_by_signal(&response);
        for signal in signals {
            assert_eq!(found[&(signal.to_string(), 0)], 1, "{signal}: {found:?}");
        }
    }
}

#[tokio::test]
async fn the_extra_round_reads_the_documents_related_to_an_answer() {
    let mut script = set_script(false);
    script.verdicts.push(("zebra", "full 3"));
    let (w, root, [_, pump, _]) = set_world(script).await;
    let leaf: Uuid = sqlx::query_scalar(
        "INSERT INTO document_origins (document_id, store_id, tenant, thread_key, sequence, inferred) \
         SELECT id, store_id, $2, 't-1', 1, true FROM documents WHERE id = $1 RETURNING store_id",
    )
    .bind(pump)
    .bind(tn().id())
    .fetch_one(&w.db.pool)
    .await
    .expect("origin");
    let next = Origin {
        thread_key: Some("t-1".to_string()),
        sequence: Some(2),
        ..Origin::default()
    };
    // it shares no word with the question or a part of it
    let reply = "ask zebra";
    let reply = w.ingest_tagged(leaf, "answer", reply, next).await;
    w.index().await;

    let response = w.query(&request(SET_QUESTION, root)).await;
    assert_eq!(w.script.prompts_with("Records:"), 2);
    let first: Vec<Uuid> = documents(&response).into_iter().take(3).collect();
    assert!(first.contains(&reply), "{first:?}");
}

#[tokio::test]
async fn near_duplicates_stay_and_only_identical_copies_go() {
    let mut w = world(valve_script()).await;
    w.engine.cfg.platform_owner = Some(platform());
    let root = w.store(tn(), None, "plant").await;
    let line_a = w.store(tn(), Some(root), "line a").await;
    let line_b = w.store(tn(), Some(root), "line b").await;
    let near = "valve V9 opens at seven bar and is checked every spring by the crew of line";
    let first = w.ingest(tn(), line_a, "check", &format!("{near} A")).await;
    let second = w
        .ingest(tn(), line_a, "check again", &format!("{near} B"))
        .await;
    let copy = "valve V9 opens at seven bar, says the manual";
    let copies = [
        w.ingest(tn(), line_a, "manual", copy).await,
        w.ingest(tn(), line_b, "manual", copy).await,
    ];
    // nearly the text of a platform document
    let own = "statutory annual leave is twenty working days now";
    let own = w.ingest(tn(), line_b, "leave", own).await;
    let (pack_leaf, statutory) = platform_pack(&w, true).await;
    w.index().await;

    let body = json!({
        "query": VALVE_QUESTION, "leaf_ids": [line_a, line_b, pack_leaf], "trace": true,
    });
    let ask = serde_json::from_value(body).expect("an ask request");
    let answer = w.engine.ask(tn(), &ask).await.expect("ask");
    let answer = serde_json::to_value(answer).expect("json");
    let sources = answer["documents"].as_array().expect("documents");
    let given = |id: Uuid| sources.iter().any(|s| s["document_id"] == json!(id));
    for document in [first, second, own, statutory] {
        assert!(given(document), "{document} is missing: {answer}");
    }
    let kept = copies.into_iter().filter(|id| given(*id)).count();
    assert_eq!(kept, 1, "{answer}");
}

#[tokio::test]
async fn a_pack_that_is_a_draft_or_not_granted_cannot_be_read() {
    for published in [false, true] {
        let mut w = world(valve_script()).await;
        w.engine.cfg.platform_owner = Some(platform());
        let root = w.store(tn(), None, "acme").await;
        let leaf = w.store(tn(), Some(root), "hr").await;
        let text = "acme staff get thirty days of leave";
        let own = w.ingest(tn(), leaf, "leave", text).await;
        let (pack_leaf, statutory) = platform_pack(&w, published).await;
        if published {
            upsert_exclusion(&w.db.pool, tn(), "base", "not part of the contract")
                .await
                .expect("exclusion");
        }
        w.index().await;
        let both = QueryRequest {
            root_id: None,
            leaf_ids: Some(vec![leaf, pack_leaf]),
            ..request("statutory annual leave", root)
        };
        let refused = w.engine.query(tn(), &both).await;
        assert!(matches!(refused, Err(StrataError::NotFound(_))));
        let response = w.query(&request("statutory annual leave", root)).await;
        assert_eq!(documents(&response), [own]);
        let answer = w.ask(&request("statutory annual leave", root)).await;
        assert!(!answer.to_string().contains(&statutory.to_string()));
        assert_eq!(w.script.prompts_with("twenty working days"), 0);
    }
}

#[tokio::test]
async fn the_stream_route_answers_from_the_funnel() {
    let (w, root, _, hidden) = valve_world(valve_script()).await;
    let body = json!({"query": VALVE_QUESTION, "root_id": root, "trace": true});
    let (status, text) = post(w.engine, "/api/ask/stream", body).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    let frame = |event: &str| -> Value {
        let mut lines = text.lines().skip_while(|l| *l != format!("event: {event}"));
        let data = lines.find_map(|l| l.strip_prefix("data: "));
        serde_json::from_str(data.expect("its data")).expect("json")
    };
    let retrieval = frame("retrieval");
    assert_eq!(retrieval["results"][0]["document_id"], json!(hidden));
    let done = frame("done");
    assert_eq!(done["answer"], "The first source says so [1].");
    assert_eq!(done["documents"][0]["document_id"], json!(hidden));
    assert!(done["trace"]["total_us"].is_u64(), "{done}");
}

#[tokio::test]
async fn a_failed_chunk_scan_costs_only_its_signal() {
    let (w, root, _, hidden) = valve_world(valve_script()).await;
    sqlx::query("ALTER TABLE chunk_vectors RENAME TO chunk_vectors_away")
        .execute(&w.db.pool)
        .await
        .expect("rename");
    let response = w.query(&request(VALVE_QUESTION, root)).await;
    assert_eq!(response.results[0].document_id, hidden);
    assert_eq!(reasons(&response), "the chunk search failed");
    let found = found_by_signal(&response);
    assert!(!found.contains_key(&("chunk".to_string(), 0)));
    for signal in ["title", "profile", "lexical"] {
        assert!(found.contains_key(&(signal.to_string(), 0)), "{found:?}");
    }
}

#[tokio::test]
async fn a_database_that_hangs_ends_in_an_error_and_not_in_a_timeout() {
    let (w, root, _, _) = valve_world(valve_script()).await;
    for (table, what) in [
        ("stores", "reading the stores took too long"),
        ("chunks", "reading the results took too long"),
    ] {
        let mut cfg = w.engine.cfg.clone();
        cfg.request_timeout_ms = 6_000;
        // a new engine has not read the stores yet
        let engine = Engine::new(
            w.db.pool.clone(),
            InferenceHandle::fake(),
            Arc::new(WhitespaceCounter),
            cfg,
        );
        let mut engine = engine.with_chat(w.script.clone());
        engine.lexical = w.engine.lexical.clone();
        let mut held = w.db.pool.begin().await.expect("transaction");
        let pid = common::backend_pid(&mut held).await;
        let lock = format!("LOCK TABLE {table} IN ACCESS EXCLUSIVE MODE");
        sqlx::query(sqlx::AssertSqlSafe(lock))
            .execute(&mut *held)
            .await
            .expect("lock");
        let started = std::time::Instant::now();
        let request = request(VALVE_QUESTION, root);
        let err = engine.query(tn(), &request).await.expect_err(table);
        assert!(started.elapsed() < Duration::from_secs(6), "{table}");
        assert_eq!(err.status(), 502, "{table}: {err}");
        assert!(err.to_string().contains(what), "{table}: {err}");
        common::wait_until_none_blocked_by(&w.db.pool, pid).await;
        held.rollback().await.expect("rollback");
    }
}
