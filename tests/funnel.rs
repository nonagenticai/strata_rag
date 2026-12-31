//! The document funnel (`STRATA_FUNNEL`) from the request to the answer, on a real database with
//! the fake embedder and reranker and a scripted chat model.

mod common;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use strata_rag::clients::chat::{ChatMessage, RouterIdentity};
use strata_rag::db::platform::{publish_pack, register_pack};
use strata_rag::db::stores::{NewStore, StoreKind};
use strata_rag::engine::Engine;
use strata_rag::error::{Result, StrataError};
use strata_rag::inference::{Chat, FakeEmbedder, InferenceHandle, Reranker};
use strata_rag::lexical_index::LexicalIndexes;
use strata_rag::query::{QueryRequest, QueryResponse};
use strata_rag::routing::{BoxFut, RouteMode};
use strata_rag::tenant::Tenant;
use strata_rag::text::WhitespaceCounter;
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
    prompts: Mutex<Vec<String>>,
}

impl Script {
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
        Box::pin(async move { self.reply(messages) })
    }

    fn complete_stream<'a>(
        &'a self,
        messages: &'a [ChatMessage],
        _max_tokens: u32,
        _routed: Option<&'a RouterIdentity>,
        on_delta: &'a mut (dyn FnMut(&str) -> Result<()> + Send),
    ) -> BoxFut<'a, Result<String>> {
        Box::pin(async move {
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

const VALVE_QUESTION: &str = "at which pressure does valve V9 open: seven bar";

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
async fn bm25_also_runs_when_a_platform_owner_is_configured() {
    let mut w = world(valve_script()).await;
    w.engine.cfg.platform_owner = Some(platform());
    let root = w.store(tn(), None, "acme").await;
    let leaf = w.store(tn(), Some(root), "hr").await;
    let own = w
        .ingest(tn(), leaf, "leave", "acme staff get thirty days of leave")
        .await;
    let (pack_leaf, statutory) = platform_pack(&w).await;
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

/// A published pack with one document about `hr/leave`; returns its leaf and the document. The
/// rows are written past the API, which has tests of its own.
async fn platform_pack(w: &World) -> (Uuid, Uuid) {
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
    publish_pack(&mut *conn, "base", 1).await.expect("publish");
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
