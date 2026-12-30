use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use axum::http::{HeaderMap, HeaderValue};
use serde_json::{Value, json};
use sqlx::types::chrono::{DateTime, Utc};
use uuid::Uuid;

use super::drainer::{Pace, xadd_fields};
use super::writer::{
    GuardedWrite, PANIC_ON_NEXT_WRITE, guarded_write, insert_one_by_one, is_poison_code,
};
use super::*;

use crate::error::StrataError;
use crate::tenant::Tenant;
use crate::text::TokenCounter;

fn tenant() -> Tenant {
    Tenant::parse("0195f48b-d000-7000-8000-000000000100").unwrap()
}

/// The injected panic is a process-wide flag: the two tests that use it take this lock, so one
/// cannot consume the other's injection.
static PANIC_SEAM: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// The writer must never be the thing a panic in the write path kills. `guarded_write` is the
/// mechanism: the write runs in its own task and its panic comes back as a value the loop can
/// log, count and retry. Before this, `write_batches` awaited the write directly and its
/// `JoinHandle` was dropped, so one panic stopped billing writes for the life of the process
/// with nothing logged.
#[tokio::test]
async fn a_panic_in_the_write_is_caught_and_does_not_unwind_the_writer() {
    let _seam = PANIC_SEAM.lock().await;
    PANIC_ON_NEXT_WRITE.store(true, Ordering::SeqCst);
    // Never reached: the injected panic fires before the first pool use.
    let pool = sqlx::postgres::PgPoolOptions::new()
        .connect_lazy("postgres://u@127.0.0.1:1/db")
        .expect("lazy pool");
    match guarded_write(pool, vec![CostEvent(vec![("event_key", "k".to_string())])]).await {
        GuardedWrite::Panicked(message) => {
            assert!(message.contains("injected outbox write panic"), "{message}");
        }
        GuardedWrite::Wrote(result) => panic!("the injected panic was not caught: {result:?}"),
    }
    assert!(
        !PANIC_ON_NEXT_WRITE.load(Ordering::SeqCst),
        "the injection fires once, so a retry writes for real"
    );
}

/// A panic while a refused batch is being retried row by row is still a panic the writer survives:
/// it increments the same counter as the batch-level arm, and the event is kept for retry. Before
/// the fix only the batch-level arm counted it, so this path retried silently.
#[tokio::test]
async fn a_panic_in_a_row_by_row_write_is_counted_and_keeps_the_batch() {
    let _seam = PANIC_SEAM.lock().await;
    let handle = crate::metrics::handle();
    let before = panic_count(&handle.render());
    PANIC_ON_NEXT_WRITE.store(true, Ordering::SeqCst);
    // Never reached: the injected panic fires before the first pool use.
    let pool = sqlx::postgres::PgPoolOptions::new()
        .connect_lazy("postgres://u@127.0.0.1:1/db")
        .expect("lazy pool");
    let batch = vec![
        CostEvent(vec![("event_key", "k1".to_string())]),
        CostEvent(vec![("event_key", "k2".to_string())]),
    ];
    let pending = AtomicUsize::new(batch.len());
    let dropped = AtomicU64::new(0);
    let (done, transient) = insert_one_by_one(&pool, &batch, &pending, &dropped).await;
    assert_eq!(done, 0, "the panicking event is kept, not settled");
    assert!(
        transient.unwrap_or_default().contains("write panicked"),
        "the writer must retry the batch"
    );
    assert_eq!(
        pending.load(Ordering::SeqCst),
        batch.len(),
        "the batch is kept"
    );
    assert_eq!(dropped.load(Ordering::SeqCst), 0, "nothing was dropped");
    assert_eq!(
        panic_count(&handle.render()),
        before + 1.0,
        "the row-by-row panic must increment the panic counter"
    );
    assert!(!PANIC_ON_NEXT_WRITE.load(Ordering::SeqCst));
}

/// The counter's sample value in a Prometheus exposition, or 0 while it has no sample yet.
fn panic_count(exposition: &str) -> f64 {
    exposition
        .lines()
        .find_map(|line| line.strip_prefix("strata_metering_writer_panics_total "))
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(0.0)
}

#[test]
fn tenant_level_project_id_matches_billings_vector() {
    let t = Uuid::parse_str("0195f48b-d000-7000-8000-000000000100").unwrap();
    let p = tenant_level_project_id(t);
    assert_eq!(p.to_string(), "00100000-0000-0008-0007-000db84f5910");
    assert_eq!(tenant_level_project_id(p), t, "an involution");
    // the definition itself: the hex digits reversed
    let other = Uuid::now_v7();
    let rev: String = other.simple().to_string().chars().rev().collect();
    assert_eq!(tenant_level_project_id(other).simple().to_string(), rev);
}

fn usage(call: CallKind) -> Usage {
    Usage {
        call,
        input: 12,
        output: 3,
        unit: QuantityUnit::Tokens,
        latency_ms: 41,
        extra: extra(&[("texts", json!(2))], true),
    }
}

#[test]
fn the_field_map_follows_the_emitter_guide() {
    let attr = Attribution {
        tenant: tenant(),
        caller: Caller::default(),
    };
    let meta = ProviderMeta::deployment_default("http://mlx-api:9131/v1", "bge-m3");
    let key = Uuid::now_v7();
    let at = DateTime::parse_from_rfc3339("2026-10-16T12:00:00.5Z")
        .unwrap()
        .with_timezone(&Utc);
    let e = cost_event(&attr, &meta, &usage(CallKind::Embed), key, at);
    let want: [(&str, &str); 17] = [
        ("tenant_id", "0195f48b-d000-7000-8000-000000000100"),
        // no X-Project-Id: the tenant-level project, never the tenant id itself
        ("project_id", "00100000-0000-0008-0007-000db84f5910"),
        ("app_id", ""),
        ("actor_id", ""),
        ("license_id", ""),
        ("subject_id", ""),
        ("service_key", "strata-rag-embed"),
        ("cost_source", "strata-rag"),
        ("provider", "mlx-api"),
        ("model", "bge-m3"),
        ("served_model", "bge-m3"),
        ("input_tokens", "12"),
        ("output_tokens", "3"),
        ("quantity_unit", "tokens"),
        ("funding", "local_gpu"),
        ("latency_ms", "41"),
        ("timestamp", "2026-10-16T12:00:00.500000Z"),
    ];
    for (k, v) in want {
        assert_eq!(e.get(k), Some(v), "{k}");
    }
    assert_eq!(e.get("event_key"), Some(key.to_string().as_str()));
    assert_eq!(e.get("provider_request_id"), Some(""));
    let extra: Value = serde_json::from_str(e.get("usage_extra").unwrap()).unwrap();
    assert_eq!(
        extra,
        json!({"call": "embed", "texts": 2, "tokens_counted_by": TOKENS_COUNTED_BY})
    );
    // every key once, every value a string the stream can carry
    let mut keys: Vec<&str> = e.0.iter().map(|(k, _)| *k).collect();
    keys.sort_unstable();
    keys.dedup();
    assert_eq!(keys.len(), e.0.len());
    assert_eq!(e.0.len(), 20);
}

#[test]
fn a_tenant_registered_provider_is_byo_and_caller_headers_win() {
    let project = Uuid::now_v7();
    let (actor, licence) = (Uuid::now_v7(), Uuid::now_v7());
    let attr = Attribution {
        tenant: tenant(),
        caller: Caller {
            project_id: Some(project),
            app_id: Some("agent".to_string()),
            actor_id: Some(actor),
            license_id: Some(licence),
        },
    };
    let meta = ProviderMeta::tenant_registered("https://api.voyageai.com/v1", "rerank-2");
    let mut u = usage(CallKind::Rerank);
    u.unit = QuantityUnit::Passages;
    let e = cost_event(&attr, &meta, &u, Uuid::now_v7(), Utc::now());
    assert_eq!(e.get("project_id"), Some(project.to_string().as_str()));
    assert_eq!(e.get("app_id"), Some("agent"));
    assert_eq!(e.get("actor_id"), Some(actor.to_string().as_str()));
    assert_eq!(e.get("license_id"), Some(licence.to_string().as_str()));
    assert_eq!(e.get("funding"), Some("tenant_byo"));
    assert_eq!(e.get("provider"), Some("voyageai"));
    assert_eq!(e.get("service_key"), Some("strata-rag-rerank"));
    assert_eq!(e.get("quantity_unit"), Some("passages"));
    let extra: Value = serde_json::from_str(e.get("usage_extra").unwrap()).unwrap();
    assert_eq!(extra["byo"], json!(true));
    let ts = e.get("timestamp").unwrap();
    assert!(
        DateTime::parse_from_rfc3339(ts).is_ok() && ts.ends_with('Z'),
        "{ts}"
    );
}

/// The inference-router bills a call to the licence it carries, so a tenant that registers it gets
/// no second event for the same tokens, whatever the capability. Every other endpoint, the
/// gateway's other services included, keeps its event.
#[tokio::test]
async fn a_tenant_registered_inference_router_is_not_metered_twice() {
    let attr = Attribution {
        tenant: tenant(),
        caller: Caller::default(),
    };
    for (url, events) in [
        ("https://api.nonagentic.ai/inference-router/v1", 0),
        ("https://api.nonagentic.ai/inference-router", 0),
        ("https://api.nonagentic.ai/vllm/v1", 1),
        ("https://api.nonagentic.ai/inference-router-x/v1", 1),
        ("https://api.nonagentic.ai.evil.com/inference-router/v1", 1),
        ("https://xapi.nonagentic.ai/inference-router/v1", 1),
        ("http://api.nonagentic.ai/inference-router/v1", 1),
        ("https://api.nonagentic.ai:8443/inference-router/v1", 1),
        ("https://api.voyageai.com/v1", 1),
    ] {
        let meta = ProviderMeta::tenant_registered(url, "m");
        for kind in [CallKind::Embed, CallKind::Rerank, CallKind::Chat] {
            let (m, mut rx) = Metering::capture(Arc::new(crate::text::WhitespaceCounter));
            m.emit(&attr, &meta, usage(kind));
            m.emit(&attr, &meta.platform_funded(), usage(kind));
            let mut n = 0;
            while rx.try_recv().is_ok() {
                n += 1;
            }
            assert_eq!(n, 2 * events, "{url} {kind:?}");
        }
        // an operator default says so itself (`routed`), so its events do not change
        assert!(!ProviderMeta::deployment_default(url, "m").metered_upstream);
    }
}

#[test]
fn funding_and_provider_names_from_the_endpoint() {
    for (url, name, local) in [
        ("http://provider.example.internal:9131/v1", "provider", true),
        ("http://127.0.0.1:9130", "127.0.0.1", true),
        ("http://100.64.0.9:9131/v1", "100.64.0.9", true),
        ("http://10.0.0.5/v1", "10.0.0.5", true),
        ("http://[::1]:9130", "::1", true),
        ("http://embed-svc:8080", "embed-svc", true),
        ("http://tei.example.svc.cluster.local/v1", "tei", true),
        ("https://api.voyageai.com/v1", "voyageai", false),
        ("https://api.cohere.com/v2", "cohere", false),
        ("https://user:pw@api.openai.com/v1", "openai", false),
        ("https://8.8.8.8/v1", "8.8.8.8", false),
        ("https://api.nonagentic.ai/vllm/v1", "vllm", true),
        ("https://api.nonagentic.ai/v1", "nonagentic", true),
        ("https://nonagentic.ai.evil.com/vllm", "evil", false),
        ("not a url", "unknown", false),
    ] {
        assert_eq!(provider_name(url), name, "{url}");
        assert_eq!(is_local_endpoint(url), local, "{url}");
        let want = if local {
            Funding::LocalGpu
        } else {
            Funding::PlatformExternal
        };
        assert_eq!(
            ProviderMeta::deployment_default(url, "m").funding,
            want,
            "{url}"
        );
        assert_eq!(
            ProviderMeta::tenant_registered(url, "m").funding,
            Funding::TenantByo,
            "{url}"
        );
        // the platform pays for its own registrations' platform-knowledge embeds
        assert_eq!(
            ProviderMeta::tenant_registered(url, "m")
                .platform_funded()
                .funding,
            want,
            "{url}"
        );
        assert_eq!(
            ProviderMeta::deployment_default(url, "m")
                .platform_funded()
                .funding,
            want,
            "{url}"
        );
    }
}

#[test]
fn caller_headers_are_single_non_nil_uuids() {
    let p = Uuid::now_v7();
    let mut h = HeaderMap::new();
    h.insert(
        "x-project-id",
        HeaderValue::from_str(&p.to_string()).unwrap(),
    );
    h.insert("x-app-id", HeaderValue::from_static(" care-bus "));
    h.insert(
        "x-actor-id",
        HeaderValue::from_static("00000000-0000-0000-0000-000000000000"),
    );
    h.append(
        "x-license-id",
        HeaderValue::from_str(&p.to_string()).unwrap(),
    );
    h.append(
        "x-license-id",
        HeaderValue::from_str(&p.to_string()).unwrap(),
    );
    let c = Caller::from_headers(&h);
    assert_eq!(
        c,
        Caller {
            project_id: Some(p),
            app_id: Some("care-bus".to_string()),
            actor_id: None,
            license_id: None,
        }
    );
    assert_eq!(Caller::from_headers(&HeaderMap::new()), Caller::default());
}

/// `X-App-Id` is the caller's registry key, relayed verbatim; what cannot ride a header (or is
/// not one value) is an absence, never repaired.
#[test]
fn an_app_key_is_relayed_only_when_it_is_one_header_safe_value() {
    let app = |values: &[&str]| {
        let mut h = HeaderMap::new();
        for v in values {
            h.append("x-app-id", HeaderValue::from_bytes(v.as_bytes()).unwrap());
        }
        Caller::from_headers(&h).app_id
    };
    assert_eq!(app(&["agent"]), Some("agent".to_string()));
    let id = Uuid::now_v7().to_string();
    assert_eq!(app(&[id.as_str()]), Some(id.clone()));
    assert_eq!(app(&["   "]), None);
    assert_eq!(app(&["agent", "agent"]), None);
    let (long, longest) = ("a".repeat(129), "a".repeat(128));
    assert_eq!(app(&[long.as_str()]), None);
    assert_eq!(app(&[longest.as_str()]), Some(longest.clone()));
    assert_eq!(app(&["caf\u{e9}"]), None);
    // a tab passes HeaderValue::to_str; only the printable-ASCII screen refuses it
    assert_eq!(app(&["care\tbus"]), None);
    assert_eq!(app(&["00000000-0000-0000-0000-000000000000"]), None);
}

#[tokio::test]
async fn the_caller_is_scoped_to_the_request() {
    assert_eq!(current_caller(), Caller::default());
    let c = Caller {
        project_id: Some(Uuid::now_v7()),
        ..Caller::default()
    };
    let seen = with_caller(c.clone(), async {
        tokio::task::yield_now().await;
        current_caller()
    })
    .await;
    assert_eq!(seen, c);
    assert_eq!(current_caller(), Caller::default());
}

#[test]
fn the_drainer_backs_off_while_idle_and_resets_on_work() {
    let cfg = DrainerConfig {
        interval: Duration::from_secs(1),
        idle_max: Duration::from_secs(30),
        batch: 10,
        retry_min: Duration::from_secs(1),
        retry_max: Duration::from_secs(300),
        ..DrainerConfig::default()
    };
    let report = |sent: usize, failed: usize| DrainReport {
        sent,
        failed,
        redis_error: None,
    };
    let secs = |s: u64| Duration::from_secs(s);
    let mut pace = Pace::new(cfg);
    let idle: Vec<Duration> = (0..7).map(|_| pace.delivered(&report(0, 0))).collect();
    assert_eq!(
        idle,
        [
            secs(1),
            secs(2),
            secs(4),
            secs(8),
            secs(16),
            secs(30),
            secs(30)
        ]
    );
    // work (sent or rescheduled rows) resets the idle wait to `interval`
    assert_eq!(pace.delivered(&report(3, 0)), secs(1));
    assert_eq!(pace.delivered(&report(0, 0)), secs(1));
    assert_eq!(pace.delivered(&report(0, 0)), secs(2));
    assert_eq!(pace.delivered(&report(0, 2)), secs(1));
    assert_eq!(pace.delivered(&report(0, 0)), secs(1));
    // a full batch: the next pass at once, and the idle wait starts over
    pace.delivered(&report(0, 0));
    assert_eq!(pace.delivered(&report(10, 0)), Duration::ZERO);
    assert_eq!(pace.delivered(&report(0, 0)), secs(1));
    // failures back off on their own and a delivered pass resets them
    assert_eq!(
        (pace.failed(), pace.failed(), pace.failed()),
        (secs(1), secs(2), secs(4))
    );
    pace.delivered(&report(0, 0));
    assert_eq!(pace.failed(), secs(1));
}

#[tokio::test]
async fn a_bad_redis_url_is_a_config_error_that_does_not_echo_it() {
    let err = check_redis_url("nope://user:secret@host").unwrap_err();
    assert!(matches!(err, StrataError::Config(_)), "{err:?}");
    assert!(!err.to_string().contains("secret"));
    assert!(check_redis_url("redis://127.0.0.1:6379/").is_ok());
    let pool = sqlx::postgres::PgPoolOptions::new()
        .connect_lazy("postgres://u:p@127.0.0.1:1/db")
        .unwrap();
    assert!(Drainer::new(pool, "nope://x", DEFAULT_STREAM, DrainerConfig::default()).is_err());
}

#[tokio::test]
async fn emit_never_blocks_and_capture_sees_the_event() {
    let tc: Arc<dyn TokenCounter> = Arc::new(crate::text::WhitespaceCounter);
    let (m, mut rx) = Metering::capture(tc);
    assert_eq!(m.tokens(["one two", "three"]), 3);
    let attr = Attribution {
        tenant: tenant(),
        caller: Caller::default(),
    };
    m.emit(
        &attr,
        &ProviderMeta::vllm("local-llm"),
        usage(CallKind::Chat),
    );
    let e = rx.recv().await.unwrap();
    assert_eq!(e.get("service_key"), Some("strata-rag-chat"));
    assert_eq!(e.get("provider"), Some("vllm"));
    assert_eq!(e.get("funding"), Some("local_gpu"));
    assert_eq!(
        Uuid::parse_str(e.get("event_key").unwrap())
            .unwrap()
            .get_version_num(),
        7
    );
}

#[test]
fn the_throttle_logs_once_per_interval_with_the_dropped_count() {
    let mut t = Throttle::new(Duration::from_secs(30));
    let t0 = Instant::now();
    assert_eq!(t.hit(t0), Some(1), "the first drop is logged");
    assert_eq!(t.hit(t0 + Duration::from_secs(1)), None);
    assert_eq!(t.hit(t0 + Duration::from_secs(29)), None);
    assert_eq!(
        t.hit(t0 + Duration::from_secs(31)),
        Some(3),
        "two suppressed plus this one"
    );
    assert_eq!(t.hit(t0 + Duration::from_secs(32)), None);
}

/// The metering writer's liveness is the task's own flag, read at scrape time — not the gauge the
/// task sets when it starts. That `set(1.0)` happens before the process installs its metrics
/// recorder (`metrics::handle()` is installed lazily by the router), and a gauge written against
/// the default no-op recorder never reaches the exposition: measured 2026-12-10, the alert read
/// `absent(strata_metering_writer_alive)` on a writer that was draining normally.
#[tokio::test]
async fn the_writer_flag_reads_the_task_and_clears_when_it_stops() {
    let tc: Arc<dyn TokenCounter> = Arc::new(crate::text::WhitespaceCounter);
    let pool = sqlx::postgres::PgPoolOptions::new()
        .connect_lazy("postgres://u:p@127.0.0.1:1/db")
        .unwrap();
    let m = Metering::start(pool, tc);
    let flag = Arc::clone(&m.alive);
    let mut alive = false;
    for _ in 0..200 {
        if m.writer_alive() {
            alive = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(alive, "the writer task did not report itself alive");
    // The only sender lives in `m`: dropping it closes the channel, the loop breaks, and the flag
    // clears — a stopped writer is a different reading from a dead one.
    drop(m);
    let mut stopped = false;
    for _ in 0..200 {
        if !flag.load(Ordering::SeqCst) {
            stopped = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        stopped,
        "the writer did not clear its flag when the queue closed"
    );
}

/// Postgres down: `emit` still never waits (the request path does not touch the database),
/// and `flush` gives up at its timeout and reports what was not written.
#[tokio::test]
async fn database_down_never_blocks_emit_and_flush_is_bounded() {
    let tc: Arc<dyn TokenCounter> = Arc::new(crate::text::WhitespaceCounter);
    // nothing listens on port 1
    let pool = sqlx::postgres::PgPoolOptions::new()
        .acquire_timeout(Duration::from_millis(200))
        .connect_lazy("postgres://u:p@127.0.0.1:1/db")
        .unwrap();
    let m = Metering::start(pool, tc);
    let attr = Attribution {
        tenant: tenant(),
        caller: Caller::default(),
    };
    let t = Instant::now();
    for _ in 0..50 {
        m.emit(
            &attr,
            &ProviderMeta::in_process("m"),
            usage(CallKind::Embed),
        );
    }
    assert!(t.elapsed() < Duration::from_millis(500), "emit never waits");
    let t = Instant::now();
    let left = m.flush(Duration::from_millis(500)).await;
    assert_eq!(left, 50, "nothing reached the outbox");
    assert!(t.elapsed() < Duration::from_secs(2), "{:?}", t.elapsed());
}

#[test]
fn the_payload_is_the_field_map_as_a_json_object() {
    let attr = Attribution {
        tenant: tenant(),
        caller: Caller::default(),
    };
    let e = record(
        &attr,
        &ProviderMeta::vllm("local-llm"),
        &usage(CallKind::Chat),
    );
    let v: Value = serde_json::from_str(&e.payload()).unwrap();
    let m = v.as_object().unwrap();
    assert_eq!(m.len(), 20);
    for (k, val) in &e.0 {
        assert_eq!(m[*k], json!(val), "{k}");
    }
    assert_eq!(e.tenant_id(), Some(tenant().id()));
    assert_eq!(e.event_key().unwrap().get_version_num(), 7);
}

#[test]
fn only_bad_data_sqlstates_are_poison() {
    for code in ["22P05", "22001", "22P02", "23502", "23514"] {
        assert!(is_poison_code(code), "{code}");
    }
    for code in [
        "42501", "42P01", "42804", "08006", "53300", "57P01", "40P01", "XX000",
    ] {
        assert!(!is_poison_code(code), "{code}");
    }
}

#[test]
fn an_unreadable_payload_yields_no_xadd_fields() {
    assert_eq!(xadd_fields("[1, 2]"), None);
    assert_eq!(xadd_fields("not json"), None);
    assert_eq!(
        xadd_fields(r#"{"a": "x", "n": 3}"#),
        Some(vec![
            ("a".to_string(), "x".to_string()),
            ("n".to_string(), "3".to_string())
        ])
    );
}

#[tokio::test]
async fn flush_without_a_writer_returns_at_once() {
    let tc: Arc<dyn TokenCounter> = Arc::new(crate::text::WhitespaceCounter);
    let (m, _rx) = Metering::capture(tc);
    assert_eq!(m.flush(Duration::from_secs(10)).await, 0);
}
