use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use crate::error::StrataError;
use crate::tenant::Tenant;

use super::env::{licenses_path, merge_env};
use super::*;

fn map(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn temp_file(contents: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("strata-cfg-{}.env", uuid::Uuid::now_v7()));
    std::fs::write(&p, contents).expect("write temp env file");
    // The loader refuses a licences file readable by group/others; make the fixture the way a
    // correct file is (mode 600), and give one test below the loose mode on purpose.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600))
            .expect("chmod temp env file");
    }
    p
}

#[test]
fn metrics_bind_is_optional_and_validated() {
    for unset in [None, Some(""), Some("  ")] {
        let m = match unset {
            Some(v) => map(&[("STRATA_METRICS_BIND", v)]),
            None => HashMap::new(),
        };
        assert_eq!(Config::from_map(&m).unwrap().metrics_bind, None);
    }
    let c = Config::from_map(&map(&[("STRATA_METRICS_BIND", "0.0.0.0:8093")])).unwrap();
    assert_eq!(c.metrics_bind, Some("0.0.0.0:8093".parse().unwrap()));
    assert_eq!(c.bind.port(), 8092, "STRATA_BIND is unaffected");
    assert!(Config::from_map(&map(&[("STRATA_METRICS_BIND", "nope")])).is_err());
    assert!(Config::from_map(&map(&[("STRATA_METRICS_BIND", DEFAULT_BIND)])).is_err());
}

#[test]
fn defaults_match_contract() {
    let c = Config::from_map(&HashMap::new()).expect("defaults are valid");
    assert_eq!(
        c.database_url,
        "postgres://strata_rag:strata_rag@127.0.0.1:5440/strata_rag"
    );
    assert_eq!(c.bind, "127.0.0.1:8092".parse::<SocketAddr>().unwrap());
    assert_eq!(c.metrics_bind, None);
    assert_eq!(c.leaf_max_tokens, 1_000_000);
    assert!((c.profile_alpha - 0.7).abs() < f32::EPSILON);
    assert_eq!(c.chunk_target, 384);
    assert_eq!(c.chunk_overlap, 48);
    assert_eq!(c.rerank_candidates, 20);
    assert_eq!(c.hierarchical_rerank_candidates, 100);
    assert_eq!(c.candidate_pool, 50);
    assert_eq!(
        c.providers_file,
        PathBuf::from("/etc/strata/providers.toml")
    );
    assert!(c.deployment.is_none(), "from_map never reads the file");
    assert!(c.provider_key.is_none());
    assert_eq!((c.embed_batch, c.provider_bulk_concurrency), (32, 2));
    assert_eq!(c.hierarchy_concurrency, 1);
    assert_eq!(c.laya_url, "https://api.nonagentic.ai/laya");
    assert!(c.laya_token.is_none());
    assert_eq!(c.laya_model, "jev-latest");
    assert_eq!(c.laya_timeout_ms, 800);
    assert_eq!(c.laya_query_budget_ms, 1200);
    assert_eq!(
        c.laya_query_budget_ms,
        crate::routing::DEFAULT_LAYA_QUERY_BUDGET_MS
    );
    assert_eq!(c.pool_settings(), crate::db::PoolSettings::default());
    assert!(
        c.platform_owner.is_none(),
        "platform knowledge is off by default"
    );
    assert_eq!(
        c.platform_licenses,
        [
            "CC0-1.0",
            "PDDL-1.0",
            "public-domain",
            "CC-BY-4.0",
            "CC-BY-SA-4.0",
            "OGL-UK-3.0",
            "ODC-BY-1.0"
        ]
    );
    assert!((c.platform_penalty - 0.05).abs() < f32::EPSILON);
}

#[test]
fn platform_settings_are_parsed_and_validated() {
    let owner = "0192f0c8-0000-7000-8000-0000000000ff";
    let c = Config::from_map(&map(&[
        ("STRATA_PLATFORM_OWNER", owner),
        ("STRATA_PLATFORM_LICENSES", " CC0-1.0 , ,CC-BY-4.0"),
        ("STRATA_PLATFORM_PENALTY", "0.2"),
    ]))
    .expect("valid platform settings");
    assert_eq!(c.platform_owner, Some(Tenant::parse(owner).unwrap()));
    assert_eq!(c.platform_licenses, ["CC0-1.0", "CC-BY-4.0"]);
    assert!((c.platform_penalty - 0.2).abs() < f32::EPSILON);
    for (key, value) in [
        ("STRATA_PLATFORM_OWNER", "not-a-uuid"),
        (
            "STRATA_PLATFORM_OWNER",
            "00000000-0000-0000-0000-000000000000",
        ),
        ("STRATA_PLATFORM_LICENSES", " , "),
        ("STRATA_PLATFORM_PENALTY", "1.5"),
        ("STRATA_PLATFORM_PENALTY", "-0.1"),
        ("STRATA_PLATFORM_PENALTY", "x"),
    ] {
        let err = Config::from_map(&map(&[(key, value)])).unwrap_err();
        assert!(
            matches!(err, StrataError::Config(_)),
            "{key}={value}: {err}"
        );
    }
}

#[test]
fn overrides_are_parsed() {
    let c = Config::from_map(&map(&[
        ("STRATA_DATABASE_URL", "postgres://u:p@db:5440/x"),
        ("STRATA_BIND", "0.0.0.0:9999"),
        ("STRATA_LEAF_MAX_TOKENS", "5000"),
        ("STRATA_PROFILE_ALPHA", "0.25"),
        ("STRATA_CHUNK_TARGET", "128"),
        ("STRATA_CHUNK_OVERLAP", "16"),
        ("STRATA_RERANK_CANDIDATES", "16"),
        ("STRATA_HIERARCHICAL_RERANK_CANDIDATES", "120"),
        ("STRATA_PROVIDERS_FILE", "/srv/providers.toml"),
        ("STRATA_PROVIDER_KEY", KEY_B64),
        ("STRATA_BULK_EMBED_BATCH", "8"),
        ("STRATA_PROVIDER_BULK_CONCURRENCY", "1"),
        ("STRATA_LAYA_URL", "http://localhost:9000/laya/"),
        ("STRATA_LAYA_MODEL", "jev-test"),
        ("STRATA_LAYA_TIMEOUT_MS", "100"),
        ("STRATA_LAYA_QUERY_BUDGET_MS", "250"),
        ("STRATA_DB_MAX_CONNECTIONS", "4"),
        ("STRATA_DB_IDLE_TIMEOUT_S", "30"),
        ("STRATA_DB_MAX_LIFETIME_S", "600"),
        ("STRATA_DB_STATEMENT_TIMEOUT_MS", "250"),
        ("STRATA_REQUEST_TIMEOUT_MS", "1500"),
        ("STRATA_TENANT_QUERY_CONCURRENCY", "3"),
        ("STRATA_TENANT_JOBS", "2"),
        ("STRATA_HIERARCHY_CONCURRENCY", "3"),
        ("LAYA_LICENSE_TOKEN", "laya-secret-value"),
    ]))
    .expect("valid overrides");
    assert_eq!(c.database_url, "postgres://u:p@db:5440/x");
    assert_eq!(c.bind.port(), 9999);
    assert_eq!(c.leaf_max_tokens, 5000);
    assert!((c.profile_alpha - 0.25).abs() < f32::EPSILON);
    assert_eq!((c.chunk_target, c.chunk_overlap), (128, 16));
    assert_eq!(c.rerank_candidates, 16);
    assert_eq!(c.hierarchical_rerank_candidates, 120);
    assert_eq!((c.tenant_query_concurrency, c.tenant_jobs), (3, 2));
    assert_eq!(c.hierarchy_concurrency, 3);
    assert_eq!(c.providers_file, PathBuf::from("/srv/providers.toml"));
    assert_eq!(c.provider_key.as_ref().map(Secret::expose), Some(KEY_B64));
    assert_eq!((c.embed_batch, c.provider_bulk_concurrency), (8, 1));
    assert_eq!(c.laya_url, "http://localhost:9000/laya");
    assert_eq!(c.laya_model, "jev-test");
    assert_eq!(c.laya_timeout_ms, 100);
    assert_eq!(c.laya_query_budget_ms, 250);
    assert_eq!(
        c.pool_settings(),
        crate::db::PoolSettings {
            max_connections: 4,
            idle_timeout: std::time::Duration::from_secs(30),
            max_lifetime: std::time::Duration::from_secs(600),
            statement_timeout: std::time::Duration::from_millis(250),
        }
    );
    assert_eq!(c.request_timeout_ms, 1500);
    assert_eq!(
        c.laya_token.as_ref().map(Secret::expose),
        Some("laya-secret-value")
    );
}

#[test]
fn empty_values_count_as_unset() {
    let c = Config::from_map(&map(&[
        ("STRATA_CHUNK_TARGET", ""),
        ("LAYA_LICENSE_TOKEN", "   "),
        ("STRATA_LAYA_URL", ""),
    ]))
    .unwrap();
    assert_eq!(c.chunk_target, 384);
    assert!(c.laya_token.is_none());
    assert_eq!(c.laya_url, "https://api.nonagentic.ai/laya");
}

#[test]
fn invalid_values_are_config_errors() {
    let bad: &[(&str, &str)] = &[
        ("STRATA_PROFILE_ALPHA", "1.5"),
        ("STRATA_PROFILE_ALPHA", "NaN"),
        ("STRATA_CHUNK_OVERLAP", "384"),
        ("STRATA_CHUNK_TARGET", "0"),
        ("STRATA_LEAF_MAX_TOKENS", "0"),
        ("STRATA_BULK_EMBED_BATCH", "0"),
        ("STRATA_RERANK_CANDIDATES", "0"),
        ("STRATA_HIERARCHICAL_RERANK_CANDIDATES", "0"),
        ("STRATA_HIERARCHICAL_RERANK_CANDIDATES", "24001"),
        ("STRATA_CANDIDATE_POOL", "0"),
        ("STRATA_CANDIDATE_POOL", "24001"),
        ("STRATA_PROVIDER_BULK_CONCURRENCY", "0"),
        ("STRATA_PROVIDER_KEY", "c2hvcnQ="),
        ("STRATA_PROVIDER_KEY", "not base64!"),
        ("STRATA_BIND", "not-an-addr"),
        ("STRATA_LEAF_MAX_TOKENS", "lots"),
        ("STRATA_LAYA_URL", "ftp://x"),
        ("STRATA_LAYA_TIMEOUT_MS", "0"),
        ("STRATA_LAYA_QUERY_BUDGET_MS", "0"),
        ("STRATA_LAYA_QUERY_BUDGET_MS", "-5"),
        ("STRATA_DB_MAX_CONNECTIONS", "0"),
        ("STRATA_DB_IDLE_TIMEOUT_S", "0"),
        ("STRATA_DB_MAX_LIFETIME_S", "60"),
        ("STRATA_TENANT_QUERY_CONCURRENCY", "0"),
        ("STRATA_TENANT_JOBS", "0"),
        ("STRATA_HIERARCHY_CONCURRENCY", "0"),
    ];
    for (k, v) in bad {
        let err = match Config::from_map(&map(&[(*k, *v)])) {
            Ok(_) => panic!("{k}={v} must be rejected"),
            Err(e) => e,
        };
        assert!(
            matches!(err, StrataError::Config(_)),
            "{k}={v} gave {err:?}"
        );
        assert_eq!(err.code(), "internal");
    }
}

const TENANT_A: &str = "0192f0c8-0000-7000-8000-00000000000a";
/// base64 of 32 bytes of 0x01.
const KEY_B64: &str = "AQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQE=";

#[test]
fn api_tokens_are_trimmed_and_empty_entries_dropped() {
    let raw = format!(" {TENANT_A}:tok-a , ,*: tok-b ,");
    let c = Config::from_map(&map(&[("STRATA_API_TOKENS", raw.as_str())])).unwrap();
    let toks: Vec<&str> = c.api_tokens.iter().map(|t| t.token.expose()).collect();
    assert_eq!(toks, ["tok-a", "tok-b"]);
    let scopes: Vec<TokenScope> = c.api_tokens.iter().map(|t| t.scope).collect();
    assert_eq!(
        scopes,
        [
            TokenScope::Tenant(Tenant::parse(TENANT_A).unwrap()),
            TokenScope::AnyTenant
        ]
    );
    let dbg = format!("{c:?}");
    assert!(!dbg.contains("tok-a") && !dbg.contains("tok-b"), "{dbg}");
    for empty in ["", " , ,", ","] {
        let c = Config::from_map(&map(&[("STRATA_API_TOKENS", empty)])).unwrap();
        assert!(c.api_tokens.is_empty(), "{empty:?}");
    }
}

/// A malformed entry is a startup error naming STRATA_API_TOKENS and the entry's position, and
/// never echoing the entry: a bare token without a tenant is still a secret.
#[test]
fn malformed_api_tokens_are_config_errors_without_the_secret() {
    for (raw, why) in [
        ("s3cret-bare-token", "no `:`"),
        (
            "00000000-0000-0000-0000-000000000000:s3cret-nil",
            "tenant uuid",
        ),
        ("not-a-uuid:s3cret-garbage", "tenant uuid"),
        ("Bearer s3cret-bearer:x", "tenant uuid"),
        ("*:", "empty token"),
        ("*:s3cret-dup,*:s3cret-dup", "repeats"),
    ] {
        let err = Config::from_map(&map(&[("STRATA_API_TOKENS", raw)])).unwrap_err();
        assert!(matches!(err, StrataError::Config(_)), "{raw}: {err:?}");
        let msg = err.to_string();
        assert!(msg.contains("STRATA_API_TOKENS"), "{msg}");
        assert!(msg.contains(why), "{raw}: {msg}");
        assert!(!msg.contains("s3cret"), "secret leaked: {msg}");
    }
    // the second entry is the bad one, and is named by position
    let raw = format!("{TENANT_A}:ok,s3cret-bare");
    let err = Config::from_map(&map(&[("STRATA_API_TOKENS", raw.as_str())])).unwrap_err();
    assert!(err.to_string().contains("entry 2"), "{err}");
    // a token may itself contain `:` (only the first separates the tenant)
    let raw = format!("{TENANT_A}:a:b");
    let c = Config::from_map(&map(&[("STRATA_API_TOKENS", raw.as_str())])).unwrap();
    assert_eq!(c.api_tokens[0].token.expose(), "a:b");
}

#[test]
fn licence_auth_settings() {
    let c = Config::from_map(&map(&[])).unwrap();
    assert_eq!(c.license_introspect_url, None);
    assert_eq!(c.license_app_keys, ["strata-rag"]);
    assert_eq!(c.license_cache_s, 30);
    assert!(!c.auth_enabled());
    let c = Config::from_map(&map(&[
        (
            "STRATA_LICENSE_INTROSPECT_URL",
            " http://licenses.example.com/license/introspect/ ",
        ),
        ("STRATA_LICENSE_APP_KEYS", " strata-rag , ,care-bus "),
        ("STRATA_LICENSE_CACHE_S", "0"),
    ]))
    .unwrap();
    assert_eq!(
        c.license_introspect_url.as_deref(),
        Some("http://licenses.example.com/license/introspect")
    );
    assert_eq!(c.license_app_keys, ["strata-rag", "care-bus"]);
    assert_eq!(c.license_cache_s, 0);
    assert!(c.auth_enabled());
    for (k, v) in [
        (
            "STRATA_LICENSE_INTROSPECT_URL",
            "licenses.example.com/license/introspect",
        ),
        ("STRATA_LICENSE_APP_KEYS", " , "),
        ("STRATA_LICENSE_CACHE_S", "61"),
        ("STRATA_LICENSE_TIMEOUT_MS", "0"),
    ] {
        let err = Config::from_map(&map(&[(k, v)])).unwrap_err();
        assert!(err.to_string().contains(k), "{k}={v}: {err}");
    }
}

#[test]
fn serve_refuses_an_open_non_loopback_bind() {
    for bind in ["0.0.0.0:8092", "192.168.1.5:8092", "[::]:8092"] {
        let c = Config::from_map(&map(&[("STRATA_BIND", bind)])).unwrap();
        let err = c.check_serve_auth().unwrap_err();
        assert!(matches!(err, StrataError::Config(_)), "{err:?}");
        assert!(err.to_string().contains("STRATA_API_TOKENS"), "{err}");
        let c =
            Config::from_map(&map(&[("STRATA_BIND", bind), ("STRATA_API_TOKENS", "*:t")])).unwrap();
        c.check_serve_auth().expect("tokens set");
        let c = Config::from_map(&map(&[
            ("STRATA_BIND", bind),
            (
                "STRATA_LICENSE_INTROSPECT_URL",
                "http://licenses.example.com/license/introspect",
            ),
        ]))
        .unwrap();
        c.check_serve_auth().expect("licence auth set");
    }
    for bind in ["127.0.0.1:8092", "[::1]:8092"] {
        let c = Config::from_map(&map(&[("STRATA_BIND", bind)])).unwrap();
        c.check_serve_auth().expect("loopback stays open");
        assert!(c.api_tokens.is_empty());
    }
}

#[test]
fn eval_paths_default_and_override() {
    let c = Config::from_map(&HashMap::new()).unwrap();
    assert_eq!(c.eval_questions, PathBuf::from("eval/questions.jsonl"));
    assert_eq!(c.eval_tree, None);
    let c = Config::from_map(&map(&[
        ("STRATA_EVAL_QUESTIONS", "/srv/q.jsonl"),
        ("STRATA_EVAL_TREE", "/srv/tree.json"),
    ]))
    .unwrap();
    assert_eq!(c.eval_questions, PathBuf::from("/srv/q.jsonl"));
    assert_eq!(c.eval_tree, Some(PathBuf::from("/srv/tree.json")));
}

#[test]
fn health_cache_defaults_to_10s_and_0_disables() {
    let c = Config::from_map(&HashMap::new()).unwrap();
    assert_eq!(c.health_cache_s, 10);
    let c = Config::from_map(&map(&[("STRATA_HEALTH_CACHE_S", "0")])).unwrap();
    assert_eq!(c.health_cache_s, 0);
    assert!(Config::from_map(&map(&[("STRATA_HEALTH_CACHE_S", "-1")])).is_err());
}

#[test]
fn exact_scan_max_chunks_defaults_to_5000_and_0_disables() {
    let c = Config::from_map(&HashMap::new()).unwrap();
    assert_eq!(
        c.exact_scan_max_chunks,
        crate::db::search::DEFAULT_EXACT_SCAN_MAX_CHUNKS
    );
    assert_eq!(c.exact_scan_max_chunks, 5_000);
    let c = Config::from_map(&map(&[("STRATA_EXACT_SCAN_MAX_CHUNKS", "0")])).unwrap();
    assert_eq!(c.exact_scan_max_chunks, 0);
    let c = Config::from_map(&map(&[("STRATA_EXACT_SCAN_MAX_CHUNKS", "1000000")])).unwrap();
    assert_eq!(c.exact_scan_max_chunks, 1_000_000);
    for bad in ["1000001", "-1", "lots"] {
        assert!(
            Config::from_map(&map(&[("STRATA_EXACT_SCAN_MAX_CHUNKS", bad)])).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn lexical_stem_defaults_off_and_parses_a_bool() {
    let c = Config::from_map(&HashMap::new()).unwrap();
    assert!(
        !c.lexical_stem,
        "the stemmed lexical list stays off by default"
    );
    let c = Config::from_map(&map(&[("STRATA_LEXICAL_STEM", "true")])).unwrap();
    assert!(c.lexical_stem);
    let c = Config::from_map(&map(&[("STRATA_LEXICAL_STEM", "false")])).unwrap();
    assert!(!c.lexical_stem);
    for bad in ["1", "yes", "on", ""] {
        // "" is treated as unset, so it takes the default rather than erroring.
        let got = Config::from_map(&map(&[("STRATA_LEXICAL_STEM", bad)]));
        if bad.is_empty() {
            assert!(!got.unwrap().lexical_stem);
        } else {
            assert!(got.is_err(), "{bad}");
        }
    }
}

#[test]
fn hnsw_ef_search_defaults_to_100_within_pgvector_bounds() {
    let c = Config::from_map(&HashMap::new()).unwrap();
    assert_eq!(c.hnsw_ef_search, 100);
    let c = Config::from_map(&map(&[("STRATA_HNSW_EF_SEARCH", "400")])).unwrap();
    assert_eq!(c.hnsw_ef_search, 400);
    for bad in ["0", "1001", "-1", "many"] {
        assert!(
            Config::from_map(&map(&[("STRATA_HNSW_EF_SEARCH", bad)])).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn query_embed_cache_defaults_to_1024_and_0_disables() {
    let c = Config::from_map(&HashMap::new()).unwrap();
    assert_eq!(c.query_embed_cache, 1024);
    let c = Config::from_map(&map(&[("STRATA_QUERY_EMBED_CACHE", "0")])).unwrap();
    assert_eq!(c.query_embed_cache, 0);
    assert!(Config::from_map(&map(&[("STRATA_QUERY_EMBED_CACHE", "-1")])).is_err());
}

#[test]
fn metering_is_off_by_default_and_its_url_is_never_printed() {
    let c = Config::from_map(&HashMap::new()).unwrap();
    assert!(c.metering_redis_url.is_none());
    assert_eq!(c.metering_stream, "billing:costs");
    let c = Config::from_map(&map(&[
        (
            "METERING_REDIS_URL",
            "redis://:hunter2@billing-redis.billing:6379/0",
        ),
        ("METERING_STREAM", "billing:costs:test"),
    ]))
    .unwrap();
    assert_eq!(
        c.metering_redis_url.as_ref().map(|s| s.expose()),
        Some("redis://:hunter2@billing-redis.billing:6379/0")
    );
    assert_eq!(c.metering_stream, "billing:costs:test");
    assert!(!format!("{c:?}").contains("hunter2"));
}

/// The pre-providers.toml env vars are gone: setting one changes nothing (forward-only).
#[test]
fn the_flat_provider_env_vars_are_not_read() {
    let c = Config::from_map(&map(&[
        ("STRATA_EMBED_BASE_URL", "not-a-url"),
        ("STRATA_EMBED_DIMS", "768"),
        ("STRATA_RERANK_BASE_URL", "ftp://x"),
    ]))
    .expect("ignored");
    assert!(c.deployment.is_none());
}

#[test]
fn a_bad_provider_key_is_refused_without_echoing_it() {
    let err = Config::from_map(&map(&[("STRATA_PROVIDER_KEY", "s3cret-not-b64!")])).unwrap_err();
    assert!(err.to_string().contains("STRATA_PROVIDER_KEY"), "{err}");
    assert!(!err.to_string().contains("s3cret"), "{err}");
}

#[test]
fn secrets_never_appear_in_debug_output() {
    let c = Config::from_map(&map(&[
        ("LAYA_LICENSE_TOKEN", "tok-laya-123"),
        ("VLLM_LICENSE_TOKEN", "tok-vllm-456"),
        ("STRATA_PROVIDER_KEY", KEY_B64),
    ]))
    .unwrap();
    let dbg = format!("{c:?}");
    assert!(!dbg.contains("tok-laya-123"), "{dbg}");
    assert!(!dbg.contains("tok-vllm-456"), "{dbg}");
    assert!(!dbg.contains(KEY_B64), "{dbg}");
    assert!(dbg.contains("Secret(***)"), "{dbg}");
    assert_eq!(format!("{:?}", Secret::new("x")), "Secret(***)");
}

#[test]
fn ask_strategy_defaults_to_single_and_parses_scaffold() {
    let c = Config::from_map(&HashMap::new()).unwrap();
    assert_eq!(c.ask_strategy, crate::scaffold::Strategy::Single);
    let c = Config::from_map(&map(&[("STRATA_ASK_STRATEGY", "scaffold")])).unwrap();
    assert_eq!(c.ask_strategy, crate::scaffold::Strategy::Scaffold);
    let c = Config::from_map(&map(&[("STRATA_ASK_STRATEGY", "single")])).unwrap();
    assert_eq!(c.ask_strategy, crate::scaffold::Strategy::Single);
    let err = Config::from_map(&map(&[("STRATA_ASK_STRATEGY", "bogus")])).unwrap_err();
    assert!(matches!(err, StrataError::Config(_)), "{err:?}");
    assert!(err.to_string().contains("STRATA_ASK_STRATEGY"), "{err}");
}

#[test]
fn parse_env_file_handles_comments_quotes_export_and_equals() {
    let parsed = parse_env_file(
        "# a comment\n\
         \n\
         LAYA_LICENSE_TOKEN=abc.def\n\
         export VLLM_LICENSE_TOKEN=\"quoted value\"\r\n\
         SINGLE='single'\n\
         WITH_EQ=a=b=c\n\
           SPACED  =  padded  \n\
         NO_EQUALS_LINE\n\
         =no_key\n\
         LONE_QUOTE=\"\n",
    );
    assert_eq!(
        parsed.get("LAYA_LICENSE_TOKEN").map(String::as_str),
        Some("abc.def")
    );
    assert_eq!(
        parsed.get("VLLM_LICENSE_TOKEN").map(String::as_str),
        Some("quoted value")
    );
    assert_eq!(parsed.get("SINGLE").map(String::as_str), Some("single"));
    assert_eq!(parsed.get("WITH_EQ").map(String::as_str), Some("a=b=c"));
    assert_eq!(parsed.get("SPACED").map(String::as_str), Some("padded"));
    assert_eq!(parsed.get("LONE_QUOTE").map(String::as_str), Some("\""));
    assert!(!parsed.contains_key("NO_EQUALS_LINE"));
    assert!(!parsed.contains_key(""));
    assert_eq!(parsed.len(), 6);
}

#[test]
fn merge_env_process_overrides_file_but_empty_process_value_does_not() {
    let p = temp_file("LAYA_LICENSE_TOKEN=file-laya\nVLLM_LICENSE_TOKEN='file-vllm'\n");
    let process = map(&[
        ("VLLM_LICENSE_TOKEN", "env-vllm"),
        ("LAYA_LICENSE_TOKEN", ""),
    ]);
    let merged = merge_env(process, Some(&p)).unwrap();
    std::fs::remove_file(&p).unwrap();
    assert_eq!(merged["LAYA_LICENSE_TOKEN"], "file-laya");
    assert_eq!(merged["VLLM_LICENSE_TOKEN"], "env-vllm");
}

#[test]
fn merge_env_missing_file_is_not_an_error() {
    let merged = merge_env(
        map(&[("A", "1")]),
        Some(Path::new("/nonexistent/strata-rag/licenses.env")),
    )
    .unwrap();
    assert_eq!(merged["A"], "1");
    assert_eq!(merged.len(), 1);
}

#[test]
fn merge_env_unreadable_path_is_a_config_error() {
    // A directory exists but cannot be read as a file.
    let err = merge_env(HashMap::new(), Some(&std::env::temp_dir())).unwrap_err();
    assert!(matches!(err, StrataError::Config(_)), "{err:?}");
}

/// The file holds bearer tokens; a mode any local account can read is a leak, and the error says
/// what to run. 600 (the only other mode the fixtures use) loads normally.
#[cfg(unix)]
#[test]
fn merge_env_refuses_a_licences_file_readable_by_others() {
    use std::os::unix::fs::PermissionsExt;
    let p = temp_file("VLLM_LICENSE_TOKEN=secret\n");
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644)).unwrap();
    let err = merge_env(HashMap::new(), Some(&p)).unwrap_err();
    std::fs::remove_file(&p).unwrap();
    assert!(matches!(err, StrataError::Config(_)), "{err:?}");
    assert!(err.to_string().contains("chmod 600"), "{err}");
}

#[test]
fn licenses_path_resolution() {
    assert_eq!(
        licenses_path(&map(&[
            ("STRATA_LICENSES_FILE", "/x/l.env"),
            ("HOME", "/home/u")
        ])),
        Some(PathBuf::from("/x/l.env"))
    );
    assert_eq!(
        licenses_path(&map(&[("STRATA_LICENSES_FILE", " "), ("HOME", "/home/u")])),
        Some(PathBuf::from("/home/u/.config/strata-rag/licenses.env"))
    );
    assert_eq!(licenses_path(&HashMap::new()), None);
}

#[test]
fn tokens_flow_from_file_into_config() {
    let p = temp_file("LAYA_LICENSE_TOKEN=from-file\n");
    let merged = merge_env(HashMap::new(), Some(&p)).unwrap();
    std::fs::remove_file(&p).unwrap();
    let c = Config::from_map(&merged).unwrap();
    assert_eq!(c.laya_token.as_ref().map(Secret::expose), Some("from-file"));
}

#[test]
fn redact_url_hides_password() {
    assert_eq!(
        redact_url("postgres://strata_rag:s3cret@127.0.0.1:5440/strata_rag"),
        "postgres://strata_rag:***@127.0.0.1:5440/strata_rag"
    );
}

#[test]
fn redact_url_handles_at_in_password() {
    assert_eq!(
        redact_url("postgres://u:p@ss@h:1/db?x=1"),
        "postgres://u:***@h:1/db?x=1"
    );
}

#[test]
fn redact_url_hides_passwords_with_unencoded_delimiters() {
    for (raw, want) in [
        ("postgres://u:p/ss@h:1/db", "postgres://u:***@h:1/db"),
        ("postgres://u:p?ss@h:1/db", "postgres://u:***@h:1/db"),
        ("postgres://u:p#ss@h:1/db", "postgres://u:***@h:1/db"),
        ("postgres://u:a/b?c#d@h/db?x=1", "postgres://u:***@h/db?x=1"),
        ("postgres://u:123/abc@h/db", "postgres://u:***@h/db"),
    ] {
        assert_eq!(redact_url(raw), want, "{raw}");
    }
}

#[test]
fn redact_url_masks_password_query_parameters() {
    assert_eq!(
        redact_url("postgres://u@h/db?password=secret"),
        "postgres://u@h/db?password=***"
    );
    assert_eq!(
        redact_url("postgres://h/db?sslmode=require&sslpassword=k3y&PASSWORD=x&a=b"),
        "postgres://h/db?sslmode=require&sslpassword=***&PASSWORD=***&a=b"
    );
    assert_eq!(
        redact_url("postgres://u:p@h/db?password=q"),
        "postgres://u:***@h/db?password=***"
    );
    // a key that merely ends in "password" is not a password parameter
    assert_eq!(
        redact_url("postgres://h/db?mypassword=v"),
        "postgres://h/db?mypassword=v"
    );
}

#[test]
fn config_debug_redacts_the_database_password() {
    let c = Config::from_map(&map(&[(
        "STRATA_DATABASE_URL",
        "postgres://u:db-pass-789@h:5440/x?sslpassword=ssl-pass-012",
    )]))
    .unwrap();
    let dbg = format!("{c:?}");
    assert!(!dbg.contains("db-pass-789"), "{dbg}");
    assert!(!dbg.contains("ssl-pass-012"), "{dbg}");
    assert!(dbg.contains("postgres://u:***@h:5440/x"), "{dbg}");
}

#[test]
fn redact_url_leaves_passwordless_urls_alone() {
    assert_eq!(redact_url("postgres://u@h:1/db"), "postgres://u@h:1/db");
    assert_eq!(redact_url("postgres://h:1/db"), "postgres://h:1/db");
    assert_eq!(redact_url("not a url"), "not a url");
    assert_eq!(redact_url("postgres://h/db?u=a@b"), "postgres://h/db?u=a@b");
    assert_eq!(
        redact_url("postgres://h:5432/db?u=a@b"),
        "postgres://h:5432/db?u=a@b"
    );
}

#[test]
fn min_rerank_score_defaults_off_and_validates() {
    let cfg = Config::from_map(&HashMap::new()).unwrap();
    assert_eq!(cfg.min_rerank_score, 0.0);
    let cfg = Config::from_map(&map(&[("STRATA_MIN_RERANK_SCORE", "0.75")])).unwrap();
    assert!((cfg.min_rerank_score - 0.75).abs() < 1e-6);
    for bad in ["1.5", "-0.1", "NaN"] {
        assert!(
            Config::from_map(&map(&[("STRATA_MIN_RERANK_SCORE", bad)])).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn doc_rerank_settings_default_off_and_validate_bounds() {
    let cfg = Config::from_map(&HashMap::new()).unwrap();
    assert!(!cfg.doc_rerank);
    assert_eq!(cfg.doc_rerank_docs, crate::search::DOC_RERANK_DEFAULT_DOCS);
    assert_eq!(
        cfg.doc_rerank_chunks,
        crate::search::DOC_RERANK_DEFAULT_CHUNKS
    );
    let cfg = Config::from_map(&map(&[
        ("STRATA_DOC_RERANK", "true"),
        ("STRATA_DOC_RERANK_DOCS", "30"),
        ("STRATA_DOC_RERANK_CHUNKS", "8"),
    ]))
    .unwrap();
    assert!(cfg.doc_rerank);
    assert_eq!(cfg.doc_rerank_docs, 30);
    assert_eq!(cfg.doc_rerank_chunks, 8);
    for bad in [
        map(&[("STRATA_DOC_RERANK", "maybe")]),
        map(&[("STRATA_DOC_RERANK_DOCS", "201")]),
        map(&[("STRATA_DOC_RERANK_CHUNKS", "0")]),
        map(&[("STRATA_DOC_RERANK_CHUNKS", "65")]),
    ] {
        assert!(Config::from_map(&bad).is_err(), "{bad:?}");
    }
}

#[test]
fn ask_verify_defaults_off_and_parses() {
    let cfg = Config::from_map(&HashMap::new()).unwrap();
    assert_eq!(cfg.ask_verify, crate::ask::AskVerify::Off);
    let cfg = Config::from_map(&map(&[("STRATA_ASK_VERIFY", "true")])).unwrap();
    assert_eq!(cfg.ask_verify, crate::ask::AskVerify::Supplement);
    let cfg = Config::from_map(&map(&[("STRATA_ASK_VERIFY", "supplement")])).unwrap();
    assert_eq!(cfg.ask_verify, crate::ask::AskVerify::Supplement);
    let cfg = Config::from_map(&map(&[("STRATA_ASK_VERIFY", "additive")])).unwrap();
    assert_eq!(cfg.ask_verify, crate::ask::AskVerify::Additive);
    assert!(Config::from_map(&map(&[("STRATA_ASK_VERIFY", "maybe")])).is_err());
}

#[test]
fn ask_checklist_defaults_off_and_parses() {
    let cfg = Config::from_map(&HashMap::new()).unwrap();
    assert_eq!(cfg.ask_checklist, crate::ask::AskChecklist::Off);
    let cfg = Config::from_map(&map(&[("STRATA_ASK_CHECKLIST", "off")])).unwrap();
    assert_eq!(cfg.ask_checklist, crate::ask::AskChecklist::Off);
    let cfg = Config::from_map(&map(&[("STRATA_ASK_CHECKLIST", "quotes")])).unwrap();
    assert_eq!(cfg.ask_checklist, crate::ask::AskChecklist::Quotes);
    let cfg = Config::from_map(&map(&[("STRATA_ASK_CHECKLIST", "repair")])).unwrap();
    assert_eq!(cfg.ask_checklist, crate::ask::AskChecklist::Repair);
    for bad in ["maybe", "true", "1"] {
        assert!(
            Config::from_map(&map(&[("STRATA_ASK_CHECKLIST", bad)])).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn ask_fact_quotes_defaults_off_and_parses() {
    let cfg = Config::from_map(&HashMap::new()).unwrap();
    assert!(!cfg.ask_fact_quotes);
    let cfg = Config::from_map(&map(&[("STRATA_ASK_FACT_QUOTES", "true")])).unwrap();
    assert!(cfg.ask_fact_quotes);
    let cfg = Config::from_map(&map(&[("STRATA_ASK_FACT_QUOTES", "false")])).unwrap();
    assert!(!cfg.ask_fact_quotes);
    assert!(Config::from_map(&map(&[("STRATA_ASK_FACT_QUOTES", "maybe")])).is_err());
}

#[test]
fn ask_tally_grounding_abstain_guard_default_off_and_parse() {
    let cfg = Config::from_map(&HashMap::new()).unwrap();
    assert!(!cfg.ask_tally);
    assert!(!cfg.ask_grounding);
    assert!(!cfg.ask_abstain_guard);
    for key in [
        "STRATA_ASK_TALLY",
        "STRATA_ASK_GROUNDING",
        "STRATA_ASK_ABSTAIN_GUARD",
    ] {
        let on = Config::from_map(&map(&[(key, "true")])).unwrap();
        let off = Config::from_map(&map(&[(key, "false")])).unwrap();
        let (on_value, off_value) = match key {
            "STRATA_ASK_TALLY" => (on.ask_tally, off.ask_tally),
            "STRATA_ASK_GROUNDING" => (on.ask_grounding, off.ask_grounding),
            _ => (on.ask_abstain_guard, off.ask_abstain_guard),
        };
        assert!(on_value, "{key}=true");
        assert!(!off_value, "{key}=false");
        assert!(
            Config::from_map(&map(&[(key, "maybe")])).is_err(),
            "{key}=maybe must be rejected"
        );
    }
}

#[test]
fn ask_agg_retrieval_defaults_off_and_parses() {
    let cfg = Config::from_map(&HashMap::new()).unwrap();
    assert_eq!(cfg.ask_agg_retrieval, crate::ask::AskAggRetrieval::Off);
    assert_eq!(cfg.ask_agg_max_documents, 60);
    assert_eq!(cfg.ask_agg_step_top_k, 5);
    assert_eq!(cfg.ask_agg_score_delta, 0.05);
    let cfg = Config::from_map(&map(&[("STRATA_ASK_AGG_RETRIEVAL", "off")])).unwrap();
    assert_eq!(cfg.ask_agg_retrieval, crate::ask::AskAggRetrieval::Off);
    let cfg = Config::from_map(&map(&[
        ("STRATA_ASK_AGG_RETRIEVAL", "topics"),
        ("STRATA_ASK_AGG_MAX_DOCUMENTS", "80"),
        ("STRATA_ASK_AGG_STEP_TOP_K", "8"),
        ("STRATA_ASK_AGG_SCORE_DELTA", "0.1"),
    ]))
    .unwrap();
    assert_eq!(cfg.ask_agg_retrieval, crate::ask::AskAggRetrieval::Topics);
    assert_eq!(cfg.ask_agg_max_documents, 80);
    assert_eq!(cfg.ask_agg_step_top_k, 8);
    assert_eq!(cfg.ask_agg_score_delta, 0.1);
    for bad in [
        map(&[("STRATA_ASK_AGG_RETRIEVAL", "maybe")]),
        map(&[("STRATA_ASK_AGG_RETRIEVAL", "true")]),
        map(&[("STRATA_ASK_AGG_MAX_DOCUMENTS", "49")]),
        map(&[("STRATA_ASK_AGG_MAX_DOCUMENTS", "101")]),
        map(&[("STRATA_ASK_AGG_STEP_TOP_K", "0")]),
        map(&[("STRATA_ASK_AGG_STEP_TOP_K", "11")]),
        map(&[("STRATA_ASK_AGG_SCORE_DELTA", "1.5")]),
        map(&[("STRATA_ASK_AGG_SCORE_DELTA", "-0.1")]),
    ] {
        assert!(Config::from_map(&bad).is_err(), "{bad:?}");
    }
}

#[test]
fn short_answer_extract_defaults_off_and_parses() {
    let cfg = Config::from_map(&HashMap::new()).unwrap();
    assert!(!cfg.short_answer_extract);
    let cfg = Config::from_map(&map(&[("STRATA_SHORT_ANSWER_EXTRACT", "true")])).unwrap();
    assert!(cfg.short_answer_extract);
    assert!(Config::from_map(&map(&[("STRATA_SHORT_ANSWER_EXTRACT", "maybe")])).is_err());
}

#[test]
fn ask_expansion_fair_and_continue_truncated_default_off_and_parse() {
    let cfg = Config::from_map(&HashMap::new()).unwrap();
    assert!(!cfg.ask_expansion_fair);
    assert!(!cfg.ask_continue_truncated);
    assert_eq!(cfg.ask_document_context_max_chars, 160_000);
    let cfg = Config::from_map(&map(&[
        ("STRATA_ASK_EXPANSION_FAIR", "true"),
        ("STRATA_ASK_CONTINUE_TRUNCATED", "true"),
    ]))
    .unwrap();
    assert!(cfg.ask_expansion_fair);
    assert!(cfg.ask_continue_truncated);
    for bad in [
        map(&[("STRATA_ASK_EXPANSION_FAIR", "maybe")]),
        map(&[("STRATA_ASK_CONTINUE_TRUNCATED", "maybe")]),
    ] {
        assert!(Config::from_map(&bad).is_err(), "{bad:?}");
    }
}

#[test]
fn ask_source_match_and_max_documents_default_off_and_parse() {
    let cfg = Config::from_map(&HashMap::new()).unwrap();
    assert_eq!(cfg.ask_source_match, crate::ask::AskSourceMatch::Off);
    assert_eq!(cfg.ask_source_match_docs, 20);
    assert_eq!(cfg.ask_max_documents, 0);
    let cfg = Config::from_map(&map(&[
        ("STRATA_ASK_SOURCE_MATCH", "rank"),
        ("STRATA_ASK_SOURCE_MATCH_DOCS", "12"),
        ("STRATA_ASK_MAX_DOCUMENTS", "10"),
    ]))
    .unwrap();
    assert_eq!(cfg.ask_source_match, crate::ask::AskSourceMatch::Rank);
    assert_eq!(cfg.ask_source_match_docs, 12);
    assert_eq!(cfg.ask_max_documents, 10);
    let cfg = Config::from_map(&map(&[("STRATA_ASK_SOURCE_MATCH", "select")])).unwrap();
    assert_eq!(cfg.ask_source_match, crate::ask::AskSourceMatch::Select);
    let cfg = Config::from_map(&map(&[("STRATA_ASK_SOURCE_MATCH", "off")])).unwrap();
    assert_eq!(cfg.ask_source_match, crate::ask::AskSourceMatch::Off);
    let cfg = Config::from_map(&map(&[("STRATA_ASK_SOURCE_MATCH", "false")])).unwrap();
    assert_eq!(cfg.ask_source_match, crate::ask::AskSourceMatch::Off);
    for bad in [
        map(&[("STRATA_ASK_SOURCE_MATCH", "maybe")]),
        map(&[("STRATA_ASK_SOURCE_MATCH_DOCS", "0")]),
        map(&[("STRATA_ASK_SOURCE_MATCH_DOCS", "51")]),
        map(&[("STRATA_ASK_MAX_DOCUMENTS", "51")]),
    ] {
        assert!(Config::from_map(&bad).is_err(), "{bad:?}");
    }
}

#[test]
fn llm_rerank_screen_defaults_off_and_validate_bounds() {
    let cfg = Config::from_map(&HashMap::new()).unwrap();
    assert_eq!(cfg.llm_rerank_screen_docs, 0);
    assert_eq!(
        cfg.llm_rerank_shortlist_docs,
        crate::search::SCREEN_DEFAULT_SHORTLIST_DOCS
    );
    assert_eq!(
        cfg.llm_rerank_head_docs,
        crate::search::SCREEN_DEFAULT_HEAD_DOCS
    );
    assert_eq!(
        cfg.llm_rerank_screen_chars,
        crate::search::SCREEN_DEFAULT_CHARS
    );
    let cfg = Config::from_map(&map(&[
        ("STRATA_LLM_RERANK_SCREEN_DOCS", "1000"),
        ("STRATA_LLM_RERANK_SHORTLIST_DOCS", "40"),
        ("STRATA_LLM_RERANK_HEAD_DOCS", "30"),
        ("STRATA_LLM_RERANK_SCREEN_CHARS", "240"),
    ]))
    .unwrap();
    assert_eq!(cfg.llm_rerank_screen_docs, 1000);
    assert_eq!(cfg.llm_rerank_shortlist_docs, 40);
    assert_eq!(cfg.llm_rerank_head_docs, 30);
    assert_eq!(cfg.llm_rerank_screen_chars, 240);
    assert_eq!(cfg.llm_rerank_full_chars, 0);
    let cfg = Config::from_map(&map(&[("STRATA_LLM_RERANK_SHORTLIST_DOCS", "1500")])).unwrap();
    assert_eq!(cfg.llm_rerank_shortlist_docs, 1500);
    let cfg = Config::from_map(&map(&[("STRATA_LLM_RERANK_FULL_CHARS", "1500")])).unwrap();
    assert_eq!(cfg.llm_rerank_full_chars, 1500);
    let cfg = Config::from_map(&HashMap::new()).unwrap();
    assert_eq!(
        cfg.llm_rerank_batch_docs,
        crate::search::LLM_RERANK_BATCH_DOCS
    );
    assert_eq!(
        cfg.llm_rerank_screen_pick,
        crate::search::LLM_RERANK_SCREEN_PICK
    );
    assert_eq!(
        cfg.llm_rerank_final_docs,
        crate::search::LLM_RERANK_FINAL_DOCS
    );
    assert_eq!(
        cfg.llm_rerank_screen_max_tokens,
        crate::search::LLM_RERANK_SCREEN_MAX_TOKENS
    );
    assert_eq!(
        cfg.llm_rerank_max_tokens,
        crate::search::LLM_RERANK_MAX_TOKENS
    );
    assert_eq!(
        cfg.llm_rerank_title_chars,
        crate::search::LLM_RERANK_TITLE_CHARS
    );
    assert!(!cfg.llm_rerank_final_inclusive);
    assert!(!cfg.llm_rerank_skip_final);
    assert_eq!(cfg.llm_rerank_final_head_docs, 0);
    assert!(!cfg.candidate_min_rank);
    assert_eq!(cfg.llm_rerank_screen_concurrency, 1);
    assert!(!cfg.llm_rerank_final_ce);
    assert_eq!(cfg.llm_rerank_orig_dense_docs, 0);
    assert_eq!(cfg.llm_rerank_ce_nearest_chunks, 0);
    assert!(!cfg.llm_rerank_screen_dense_chunk);
    assert!(!cfg.llm_rerank_ce_rich_floor);
    assert_eq!(cfg.llm_rerank_screen_deep_docs, 0);
    assert_eq!(cfg.llm_rerank_screen_deep_keep, 0);
    assert_eq!(cfg.llm_rerank_screen_deep_chars, 200);
    assert!(!cfg.llm_rerank_screen_direct);
    assert!(!cfg.candidate_min_rank_weighted);
    assert_eq!(cfg.ivfflat_probes, 0);
    assert_eq!(cfg.graph_max_bridge_docs, 8);
    assert_eq!(cfg.llm_rerank_ce_max_chunks, 0);
    assert!(!cfg.llm_rerank_doc_prefix);
    let cfg = Config::from_map(&map(&[
        ("STRATA_LLM_RERANK_BATCH_DOCS", "200"),
        ("STRATA_LLM_RERANK_SCREEN_PICK", "30"),
        ("STRATA_LLM_RERANK_FINAL_DOCS", "200"),
        ("STRATA_LLM_RERANK_SCREEN_MAX_TOKENS", "300"),
        ("STRATA_LLM_RERANK_MAX_TOKENS", "400"),
        ("STRATA_LLM_RERANK_TITLE_CHARS", "200"),
        ("STRATA_LLM_RERANK_FINAL_INCLUSIVE", "true"),
        ("STRATA_LLM_RERANK_SKIP_FINAL", "true"),
        ("STRATA_LLM_RERANK_FINAL_HEAD_DOCS", "400"),
        ("STRATA_CANDIDATE_MIN_RANK", "true"),
        ("STRATA_CANDIDATE_MIN_RANK_WEIGHTED", "true"),
        ("STRATA_LLM_RERANK_SCREEN_DIRECT", "true"),
        ("STRATA_LLM_RERANK_SCREEN_CONCURRENCY", "3"),
        ("STRATA_LLM_RERANK_FINAL_CE", "true"),
        ("STRATA_LLM_RERANK_ORIG_DENSE_DOCS", "400"),
        ("STRATA_LLM_RERANK_CE_NEAREST_CHUNKS", "2"),
        ("STRATA_LLM_RERANK_SCREEN_DENSE_CHUNK", "true"),
        ("STRATA_LLM_RERANK_CE_RICH_FLOOR", "true"),
        ("STRATA_LLM_RERANK_SCREEN_DEEP_DOCS", "3000"),
        ("STRATA_LLM_RERANK_SCREEN_DEEP_KEEP", "40"),
        ("STRATA_LLM_RERANK_SCREEN_DEEP_CHARS", "240"),
        ("STRATA_IVFFLAT_PROBES", "128"),
        ("STRATA_GRAPH_MAX_BRIDGE_DOCS", "12"),
        ("STRATA_LLM_RERANK_CE_MAX_CHUNKS", "2"),
        ("STRATA_LLM_RERANK_DOC_PREFIX", "true"),
    ]))
    .unwrap();
    assert_eq!(cfg.llm_rerank_batch_docs, 200);
    assert_eq!(cfg.llm_rerank_screen_pick, 30);
    assert_eq!(cfg.llm_rerank_final_docs, 200);
    assert_eq!(cfg.llm_rerank_screen_max_tokens, 300);
    assert_eq!(cfg.llm_rerank_max_tokens, 400);
    assert_eq!(cfg.llm_rerank_title_chars, 200);
    assert!(cfg.llm_rerank_final_inclusive);
    assert!(cfg.llm_rerank_skip_final);
    assert_eq!(cfg.llm_rerank_final_head_docs, 400);
    assert!(cfg.candidate_min_rank);
    assert!(cfg.candidate_min_rank_weighted);
    assert!(cfg.llm_rerank_screen_direct);
    assert_eq!(cfg.llm_rerank_screen_concurrency, 3);
    assert!(cfg.llm_rerank_final_ce);
    assert_eq!(cfg.llm_rerank_orig_dense_docs, 400);
    assert_eq!(cfg.llm_rerank_ce_nearest_chunks, 2);
    assert!(cfg.llm_rerank_screen_dense_chunk);
    assert!(cfg.llm_rerank_ce_rich_floor);
    assert_eq!(cfg.llm_rerank_screen_deep_docs, 3000);
    assert_eq!(cfg.llm_rerank_screen_deep_keep, 40);
    assert_eq!(cfg.llm_rerank_screen_deep_chars, 240);
    assert_eq!(cfg.ivfflat_probes, 128);
    assert_eq!(cfg.graph_max_bridge_docs, 12);
    assert_eq!(cfg.llm_rerank_ce_max_chunks, 2);
    assert!(cfg.llm_rerank_doc_prefix);
    let cfg = Config::from_map(&HashMap::new()).unwrap();
    assert_eq!(cfg.rerank_batch_concurrency, 8);
    let cfg = Config::from_map(&map(&[("STRATA_RERANK_BATCH_CONCURRENCY", "2")])).unwrap();
    assert_eq!(cfg.rerank_batch_concurrency, 2);
    for bad in [
        map(&[("STRATA_LLM_RERANK_SCREEN_DOCS", "4001")]),
        map(&[("STRATA_LLM_RERANK_ORIG_DENSE_DOCS", "4001")]),
        map(&[("STRATA_LLM_RERANK_CE_NEAREST_CHUNKS", "9")]),
        map(&[("STRATA_LLM_RERANK_SHORTLIST_DOCS", "0")]),
        map(&[("STRATA_LLM_RERANK_SHORTLIST_DOCS", "4001")]),
        map(&[("STRATA_LLM_RERANK_HEAD_DOCS", "401")]),
        map(&[("STRATA_LLM_RERANK_SCREEN_CHARS", "39")]),
        map(&[("STRATA_LLM_RERANK_SCREEN_CHARS", "1001")]),
        map(&[("STRATA_LLM_RERANK_FULL_CHARS", "4001")]),
        map(&[("STRATA_LLM_RERANK_BATCH_DOCS", "0")]),
        map(&[("STRATA_LLM_RERANK_BATCH_DOCS", "2001")]),
        map(&[("STRATA_LLM_RERANK_SCREEN_PICK", "0")]),
        map(&[("STRATA_LLM_RERANK_SCREEN_PICK", "101")]),
        map(&[("STRATA_LLM_RERANK_FINAL_DOCS", "0")]),
        map(&[("STRATA_LLM_RERANK_FINAL_DOCS", "2001")]),
        map(&[("STRATA_LLM_RERANK_SCREEN_MAX_TOKENS", "31")]),
        map(&[("STRATA_LLM_RERANK_MAX_TOKENS", "2049")]),
        map(&[("STRATA_LLM_RERANK_TITLE_CHARS", "19")]),
        map(&[("STRATA_LLM_RERANK_TITLE_CHARS", "1001")]),
        map(&[("STRATA_LLM_RERANK_FINAL_INCLUSIVE", "maybe")]),
        map(&[("STRATA_LLM_RERANK_SKIP_FINAL", "maybe")]),
        map(&[("STRATA_RERANK_BATCH_CONCURRENCY", "0")]),
        map(&[("STRATA_RERANK_BATCH_CONCURRENCY", "65")]),
        map(&[("STRATA_LLM_RERANK_SCREEN_DEEP_DOCS", "16001")]),
        map(&[("STRATA_LLM_RERANK_SCREEN_DEEP_KEEP", "401")]),
        map(&[("STRATA_LLM_RERANK_SCREEN_DEEP_CHARS", "39")]),
        map(&[("STRATA_LLM_RERANK_SCREEN_DEEP_CHARS", "1001")]),
        map(&[("STRATA_LLM_RERANK_CE_MAX_CHUNKS", "5")]),
        map(&[("STRATA_LLM_RERANK_CE_MAX_CHUNKS", "-1")]),
        map(&[("STRATA_LLM_RERANK_DOC_PREFIX", "maybe")]),
        map(&[("STRATA_GRAPH_MAX_BRIDGE_DOCS", "0")]),
        map(&[("STRATA_GRAPH_MAX_BRIDGE_DOCS", "33")]),
        map(&[("STRATA_IVFFLAT_PROBES", "32769")]),
        map(&[("STRATA_IVFFLAT_PROBES", "-1")]),
        map(&[("STRATA_IVFFLAT_PROBES", "many")]),
    ] {
        assert!(Config::from_map(&bad).is_err(), "{bad:?}");
    }
}

#[test]
fn ivfflat_probes_defaults_off_and_validates_pgvector_bounds() {
    let c = Config::from_map(&HashMap::new()).unwrap();
    assert_eq!(c.ivfflat_probes, 0, "off by default");
    let c = Config::from_map(&map(&[("STRATA_IVFFLAT_PROBES", "128")])).unwrap();
    assert_eq!(c.ivfflat_probes, 128);
    let c = Config::from_map(&map(&[("STRATA_IVFFLAT_PROBES", "32768")])).unwrap();
    assert_eq!(c.ivfflat_probes, crate::db::search::MAX_IVFFLAT_PROBES);
    for bad in ["32769", "-1", "many"] {
        assert!(
            Config::from_map(&map(&[("STRATA_IVFFLAT_PROBES", bad)])).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn ce_max_chunks_and_graph_bridge_cap_defaults_and_validation() {
    let c = Config::from_map(&HashMap::new()).unwrap();
    assert_eq!(c.llm_rerank_ce_max_chunks, 0);
    assert!(!c.llm_rerank_doc_prefix);
    assert_eq!(c.graph_max_bridge_docs, 8);
    assert_eq!(
        Config::from_map(&map(&[("STRATA_LLM_RERANK_CE_MAX_CHUNKS", "4")]))
            .unwrap()
            .llm_rerank_ce_max_chunks,
        crate::search::CE_MAX_CHUNKS_MAX
    );
    assert_eq!(
        Config::from_map(&map(&[("STRATA_GRAPH_MAX_BRIDGE_DOCS", "32")]))
            .unwrap()
            .graph_max_bridge_docs,
        crate::search::GRAPH_MAX_BRIDGE_DOCS
    );
    for bad in [
        map(&[("STRATA_LLM_RERANK_CE_MAX_CHUNKS", "5")]),
        map(&[("STRATA_GRAPH_MAX_BRIDGE_DOCS", "0")]),
        map(&[("STRATA_GRAPH_MAX_BRIDGE_DOCS", "33")]),
    ] {
        assert!(Config::from_map(&bad).is_err(), "{bad:?}");
    }
}

#[test]
fn document_grading_defaults_off_and_is_bounded() {
    let c = Config::from_map(&HashMap::new()).unwrap();
    assert_eq!(c.llm_rerank_grade_docs, 0);
    assert_eq!(c.llm_rerank_grade_concurrency, 4);
    let c = Config::from_map(&map(&[
        ("STRATA_LLM_RERANK_GRADE_DOCS", "200"),
        ("STRATA_LLM_RERANK_GRADE_CONCURRENCY", "16"),
    ]))
    .unwrap();
    assert_eq!(c.llm_rerank_grade_docs, 200);
    assert_eq!(c.llm_rerank_grade_concurrency, 16);
    for bad in [
        map(&[("STRATA_LLM_RERANK_GRADE_DOCS", "201")]),
        map(&[("STRATA_LLM_RERANK_GRADE_CONCURRENCY", "0")]),
        map(&[("STRATA_LLM_RERANK_GRADE_CONCURRENCY", "17")]),
    ] {
        assert!(Config::from_map(&bad).is_err(), "{bad:?}");
    }
}

#[test]
fn specificity_weight_and_rare_chunk_defaults_and_validation() {
    let c = Config::from_map(&HashMap::new()).unwrap();
    assert_eq!(c.llm_rerank_specificity_weight, 0.0);
    assert!(!c.llm_rerank_rare_chunk);
    let c = Config::from_map(&map(&[
        ("STRATA_LLM_RERANK_SPECIFICITY_WEIGHT", "0.35"),
        ("STRATA_LLM_RERANK_RARE_CHUNK", "true"),
    ]))
    .unwrap();
    assert!((c.llm_rerank_specificity_weight - 0.35).abs() < 1e-6);
    assert!(c.llm_rerank_rare_chunk);
    assert_eq!(
        Config::from_map(&map(&[("STRATA_LLM_RERANK_SPECIFICITY_WEIGHT", "1.0")]))
            .unwrap()
            .llm_rerank_specificity_weight,
        1.0
    );
    assert!(
        !Config::from_map(&map(&[("STRATA_LLM_RERANK_RARE_CHUNK", "false")]))
            .unwrap()
            .llm_rerank_rare_chunk
    );
    for bad in [
        map(&[("STRATA_LLM_RERANK_SPECIFICITY_WEIGHT", "-0.01")]),
        map(&[("STRATA_LLM_RERANK_SPECIFICITY_WEIGHT", "1.01")]),
        map(&[("STRATA_LLM_RERANK_SPECIFICITY_WEIGHT", "NaN")]),
        map(&[("STRATA_LLM_RERANK_SPECIFICITY_WEIGHT", "many")]),
        map(&[("STRATA_LLM_RERANK_RARE_CHUNK", "maybe")]),
    ] {
        assert!(Config::from_map(&bad).is_err(), "{bad:?}");
    }
}

#[test]
fn the_funnel_is_off_by_default_and_its_cuts_must_narrow() {
    let cfg = Config::from_map(&HashMap::new()).unwrap();
    assert!(!cfg.funnel);
    assert_eq!(cfg.funnel_budget_ms, 90_000);
    assert_eq!(cfg.funnel_lexical_weight, 3.0);
    assert_eq!(cfg.funnel_rewrites_weight, 0.25);
    assert_eq!(cfg.funnel_limits, crate::funnel::Limits::default());

    let cfg = Config::from_map(&map(&[
        ("STRATA_FUNNEL", "true"),
        ("STRATA_FUNNEL_RETRIEVE_DOCS", "500"),
        ("STRATA_FUNNEL_SCORE_DOCS", "50"),
        ("STRATA_FUNNEL_JUDGE_DOCS", "5"),
        ("STRATA_FUNNEL_PASSAGES", "3"),
        ("STRATA_FUNNEL_EXCERPT_CHARS", "2400"),
        ("STRATA_FUNNEL_CONTEXT_CHARS", "9000"),
        ("STRATA_FUNNEL_LEXICAL_WEIGHT", "2.5"),
        ("STRATA_FUNNEL_REWRITES_WEIGHT", "0.5"),
    ]))
    .unwrap();
    assert!(cfg.funnel);
    assert_eq!(cfg.funnel_lexical_weight, 2.5);
    assert_eq!(cfg.funnel_rewrites_weight, 0.5);
    let limits = cfg.funnel_limits;
    assert_eq!((limits.retrieve, limits.score), (500, 50));
    assert_eq!((limits.judge, limits.context_chars), (5, 9000));
    assert_eq!((limits.passages, limits.excerpt_chars), (3, 2_400));

    for bad in [
        ("STRATA_FUNNEL", "maybe"),
        ("STRATA_FUNNEL_RETRIEVE_DOCS", "599"),
        ("STRATA_FUNNEL_RETRIEVE_DOCS", "20001"),
        ("STRATA_FUNNEL_SCORE_DOCS", "39"),
        ("STRATA_FUNNEL_EXCERPT_CHARS", "399"),
        ("STRATA_FUNNEL_EXCERPT_CHARS", "6001"),
        ("STRATA_FUNNEL_PASSAGES", "0"),
        ("STRATA_FUNNEL_PASSAGES", "4"),
        ("STRATA_FUNNEL_JUDGE_DOCS", "0"),
        ("STRATA_FUNNEL_JUDGE_DOCS", "101"),
        ("STRATA_FUNNEL_CONTEXT_CHARS", "999"),
        ("STRATA_FUNNEL_LEXICAL_WEIGHT", "-0.5"),
        ("STRATA_FUNNEL_LEXICAL_WEIGHT", "4.1"),
        ("STRATA_FUNNEL_LEXICAL_WEIGHT", "NaN"),
        ("STRATA_FUNNEL_REWRITES_WEIGHT", "-0.1"),
        ("STRATA_FUNNEL_REWRITES_WEIGHT", "1.01"),
        ("STRATA_FUNNEL_REWRITES_WEIGHT", "NaN"),
        ("STRATA_FUNNEL_BUDGET_MS", "999"),
    ] {
        assert!(Config::from_map(&map(&[bad])).is_err(), "{bad:?}");
    }
}
