use clap::{CommandFactory, Parser};
use uuid::Uuid;

use crate::db::stores::StoreKind;
use crate::engine::StoreView;
use crate::error::StrataError;
use crate::query::{QueryResponse, QueryResult, RoutingInfo, Timings};
use crate::routing::RouteMode;
use crate::search::Scores;
use crate::tenant::Tenant;

use super::*;

const TENANT: &str = "0192f0c8-0000-7000-8000-0000000000aa";

/// Parses `args`, with `--tenant TENANT` appended to every command but `serve`.
fn parse(args: &[&str]) -> Cli {
    let mut args = args.to_vec();
    if args.get(1) != Some(&"serve") {
        args.extend(["--tenant", TENANT]);
    }
    Cli::try_parse_from(&args).unwrap_or_else(|e| panic!("{args:?}: {e}"))
}

fn tenant() -> Tenant {
    Tenant::parse(TENANT).unwrap()
}

fn view(
    id: u128,
    parent: Option<u128>,
    kind: StoreKind,
    name: &str,
    tokens: i64,
    chunks: i64,
) -> StoreView {
    StoreView {
        id: Uuid::from_u128(id),
        parent_id: parent.map(Uuid::from_u128),
        kind,
        name: name.to_string(),
        description: format!("{name} description"),
        token_count: tokens,
        chunk_count: chunks,
        children: Vec::new(),
        managed: false,
        superseded_by: None,
    }
}

fn sample_tree() -> Vec<StoreView> {
    vec![
        view(3, Some(2), StoreKind::Leaf, "physics", 200, 6),
        view(1, None, StoreKind::Router, "library", 300, 9),
        view(4, Some(1), StoreKind::Leaf, "art", 100, 3),
        view(2, Some(1), StoreKind::Router, "science", 200, 6),
    ]
}

/// Every command that reaches the engine needs a tenant; `serve` takes it per request instead.
/// (`STRATA_TENANT` is the env twin of `--tenant`; clap reads the process env, so these
/// parses assume it is unset, as it is in CI.)
#[test]
fn engine_commands_require_a_valid_tenant() {
    if std::env::var_os("STRATA_TENANT").is_some() {
        eprintln!("STRATA_TENANT is set; skipping the missing-tenant half");
    } else {
        for args in [
            &["strata", "store", "ls"][..],
            &["strata", "store", "rm", "x"],
            &[
                "strata",
                "store",
                "add",
                "--kind",
                "leaf",
                "--name",
                "x",
                "--description",
                "y",
            ],
            &["strata", "ingest", "l", "-"],
            &["strata", "source", "prune", "s", "--all"],
            &["strata", "query", "q"],
            &["strata", "ask", "q"],
            &["strata", "bench"],
            &["strata", "backfill-titles"],
            &["strata", "backfill-origins"],
            &["strata", "reembed", "--store", "root"],
            &["strata", "eval", "--load", "t.json"],
        ] {
            let err = Cli::try_parse_from(args).expect_err(&format!("{args:?}"));
            assert!(err.to_string().contains("--tenant"), "{args:?}: {err}");
        }
    }
    for bad in ["nope", "00000000-0000-0000-0000-000000000000"] {
        assert!(
            Cli::try_parse_from(["strata", "store", "ls", "--tenant", bad]).is_err(),
            "{bad}"
        );
    }
    match parse(&["strata", "store", "ls"]).command {
        Command::Store(StoreCommand::Ls {
            tenant: TenantArg { tenant: t },
        }) => assert_eq!(t, tenant()),
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn query_filter_flags_parse() {
    match parse(&[
        "strata",
        "query",
        "q",
        "--source-id",
        "a",
        "--source-id",
        "b",
        "--metadata",
        r#"{"lang":"en"}"#,
    ])
    .command
    {
        Command::Query {
            source_ids,
            metadata,
            ..
        } => {
            assert_eq!(source_ids, ["a", "b"]);
            assert_eq!(metadata, Some(serde_json::json!({"lang": "en"})));
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn clap_definition_is_valid() {
    Cli::command().debug_assert();
}

#[test]
fn parses_serve() {
    assert!(matches!(
        parse(&["strata", "serve"]).command,
        Command::Serve
    ));
}

#[test]
fn parses_store_add_with_parent_path() {
    let cli = parse(&[
        "strata",
        "store",
        "add",
        "--kind",
        "leaf",
        "--name",
        "physics",
        "--description",
        "relativity and light",
        "--parent",
        "library/science",
    ]);
    match cli.command {
        Command::Store(StoreCommand::Add {
            tenant: TenantArg { tenant: t },
            kind,
            name,
            description,
            parent,
        }) => {
            assert_eq!(t, tenant());
            assert_eq!(kind, KindArg::Leaf);
            assert_eq!(name, "physics");
            assert_eq!(description, "relativity and light");
            assert_eq!(parent.as_deref(), Some("library/science"));
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn store_add_requires_kind() {
    assert!(
        Cli::try_parse_from([
            "strata",
            "store",
            "add",
            "--name",
            "x",
            "--description",
            "y",
            "--tenant",
            TENANT
        ])
        .is_err()
    );
}

#[test]
fn parses_store_ls_and_rm() {
    assert!(matches!(
        parse(&["strata", "store", "ls"]).command,
        Command::Store(StoreCommand::Ls { .. })
    ));
    match parse(&["strata", "store", "rm", "library", "--recursive"]).command {
        Command::Store(StoreCommand::Rm {
            tenant: TenantArg { tenant: t },
            id,
            recursive,
        }) => {
            assert_eq!(t, tenant());
            assert_eq!(id, "library");
            assert!(recursive);
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn parses_ingest_stdin_with_source_and_title() {
    match parse(&[
        "strata",
        "ingest",
        "library/sea",
        "-",
        "--source",
        "notes",
        "--title",
        "Notes",
    ])
    .command
    {
        Command::Ingest {
            tenant: TenantArg { tenant: t },
            leaf,
            path,
            source,
            title,
            source_id,
            source_run,
            item_key,
            metadata,
        } => {
            assert_eq!(t, tenant());
            assert_eq!(leaf, "library/sea");
            assert_eq!(path, "-");
            assert_eq!(source.as_deref(), Some("notes"));
            assert_eq!(title.as_deref(), Some("Notes"));
            assert_eq!((source_id, source_run, metadata), (None, None, None));
            assert_eq!(item_key, None);
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn parses_ingest_source_fields() {
    match parse(&[
        "strata",
        "ingest",
        "library/sea",
        "doc.md",
        "--source-id",
        "web-1",
        "--source-run",
        "run-7",
        "--item-key",
        "/a",
        "--metadata",
        r#"{"url":"https://x.test/a","lang":"en"}"#,
    ])
    .command
    {
        Command::Ingest {
            source_id,
            source_run,
            item_key,
            metadata,
            ..
        } => {
            assert_eq!(item_key.as_deref(), Some("/a"));
            assert_eq!(source_id.as_deref(), Some("web-1"));
            assert_eq!(source_run.as_deref(), Some("run-7"));
            assert_eq!(
                metadata,
                Some(serde_json::json!({"url":"https://x.test/a","lang":"en"}))
            );
        }
        other => panic!("unexpected {other:?}"),
    }
    // a run without a source, and metadata that is not JSON, are usage errors
    let t = ["--tenant", TENANT];
    assert!(
        Cli::try_parse_from([
            "strata",
            "ingest",
            "l",
            "-",
            "--source-run",
            "r",
            t[0],
            t[1]
        ])
        .is_err()
    );
    assert!(
        Cli::try_parse_from(["strata", "ingest", "l", "-", "--metadata", "{x", t[0], t[1]])
            .is_err()
    );
}

#[test]
fn parses_source_prune() {
    match parse(&["strata", "source", "prune", "web-1", "--all"]).command {
        Command::Source(SourceCommand::Prune {
            tenant: TenantArg { tenant: t },
            source_id,
            except_run,
            all,
            store,
            allow_empty,
        }) => {
            assert_eq!(t, tenant());
            assert_eq!(source_id, "web-1");
            assert!(all);
            assert_eq!((except_run, store, allow_empty), (None, None, false));
        }
        other => panic!("unexpected {other:?}"),
    }
    // a whole-source wipe must be explicit, and cannot also keep a run
    assert!(
        Cli::try_parse_from(["strata", "source", "prune", "web-1", "--tenant", TENANT]).is_err()
    );
    assert!(
        Cli::try_parse_from([
            "strata",
            "source",
            "prune",
            "web-1",
            "--all",
            "--except-run",
            "r",
            "--tenant",
            TENANT
        ])
        .is_err()
    );
    match parse(&[
        "strata",
        "source",
        "prune",
        "web-1",
        "--except-run",
        "run-7",
        "--store",
        "library/sea",
        "--allow-empty",
    ])
    .command
    {
        Command::Source(SourceCommand::Prune {
            tenant: TenantArg { tenant: t },
            source_id,
            except_run,
            all,
            store,
            allow_empty,
        }) => {
            assert_eq!(t, tenant());
            assert_eq!(source_id, "web-1");
            assert!(!all);
            assert_eq!(except_run.as_deref(), Some("run-7"));
            assert_eq!(store.as_deref(), Some("library/sea"));
            assert!(allow_empty);
        }
        other => panic!("unexpected {other:?}"),
    }
    assert!(Cli::try_parse_from(["strata", "source", "prune", "--tenant", TENANT]).is_err());
}

#[test]
fn query_defaults_match_contract() {
    match parse(&["strata", "query", "what is light"]).command {
        Command::Query {
            tenant: TenantArg { tenant: t },
            query,
            top_k,
            mode,
            beam,
            min_score,
            expand,
            source_ids,
            metadata,
            json,
        } => {
            assert_eq!(t, tenant());
            assert!(!expand, "expansion is opt-in");
            assert!(
                source_ids.is_empty() && metadata.is_none(),
                "no filters by default"
            );
            assert_eq!(query, "what is light");
            assert_eq!(top_k, 8);
            assert_eq!(mode, ModeArg::Hybrid);
            assert_eq!(beam, 3);
            assert!((min_score - 0.35).abs() < f32::EPSILON);
            assert!(!json);
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn query_flags_parse() {
    match parse(&[
        "strata",
        "query",
        "q",
        "--top-k",
        "5",
        "--mode",
        "embed",
        "--beam",
        "2",
        "--min-score",
        "0.5",
        "--json",
    ])
    .command
    {
        Command::Query {
            top_k,
            mode,
            beam,
            min_score,
            json,
            ..
        } => {
            assert_eq!((top_k, mode, beam, json), (5, ModeArg::Embed, 2, true));
            assert!((min_score - 0.5).abs() < f32::EPSILON);
        }
        other => panic!("unexpected {other:?}"),
    }
    assert!(
        Cli::try_parse_from([
            "strata",
            "query",
            "q",
            "--mode",
            "telepathy",
            "--tenant",
            TENANT
        ])
        .is_err()
    );
}

#[test]
fn parses_ask_max_tokens() {
    match parse(&["strata", "ask", "why?", "--max-tokens", "300"]).command {
        Command::Ask {
            tenant: TenantArg { tenant: t },
            query,
            max_tokens,
        } => {
            assert_eq!(t, tenant());
            assert_eq!(query, "why?");
            assert_eq!(max_tokens, 300);
        }
        other => panic!("unexpected {other:?}"),
    }
    match parse(&["strata", "ask", "why?"]).command {
        Command::Ask { max_tokens, .. } => assert_eq!(max_tokens, 800),
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn parses_reembed() {
    match parse(&["strata", "reembed", "--store", "library", "--batch", "64"]).command {
        Command::Reembed {
            tenant: TenantArg { tenant: t },
            store,
            batch,
            fresh,
        } => {
            assert_eq!(t, tenant());
            assert_eq!(store, "library");
            assert_eq!(batch, 64);
            assert!(!fresh);
        }
        other => panic!("unexpected {other:?}"),
    }
    match parse(&["strata", "reembed", "--store", "library", "--fresh"]).command {
        Command::Reembed { fresh, .. } => assert!(fresh),
        other => panic!("unexpected {other:?}"),
    }
    match parse(&["strata", "reembed", "--store", "library"]).command {
        Command::Reembed { batch, .. } => {
            assert_eq!(batch, crate::reembed::DEFAULT_REEMBED_BATCH)
        }
        other => panic!("unexpected {other:?}"),
    }
    assert!(Cli::try_parse_from(["strata", "reembed", "--tenant", TENANT]).is_err());
}

#[test]
fn parses_backfill_chunk_vectors() {
    // it works on the whole database, so it has no --tenant for `parse` to add
    let batch = |args: &[&str]| match Cli::try_parse_from(args).expect("parses").command {
        Command::BackfillChunkVectors { batch_size } => batch_size,
        other => panic!("unexpected {other:?}"),
    };
    assert_eq!(
        batch(&["strata", "backfill-chunk-vectors"]),
        crate::db::vectors::DEFAULT_CHUNK_VECTOR_BATCH
    );
    assert_eq!(
        batch(&["strata", "backfill-chunk-vectors", "--batch-size", "64"]),
        64
    );
}

#[test]
fn parses_backfill_titles() {
    match parse(&[
        "strata",
        "backfill-titles",
        "--store",
        "library/science",
        "--batch-size",
        "64",
    ])
    .command
    {
        Command::BackfillTitles {
            tenant: TenantArg { tenant: t },
            store,
            batch_size,
        } => {
            assert_eq!(t, tenant());
            assert_eq!(store.as_deref(), Some("library/science"));
            assert_eq!(batch_size, 64);
        }
        other => panic!("unexpected {other:?}"),
    }
    match parse(&["strata", "backfill-titles"]).command {
        Command::BackfillTitles {
            tenant: TenantArg { tenant: t },
            store,
            batch_size,
        } => {
            assert_eq!(t, tenant());
            assert_eq!(store, None);
            assert_eq!(batch_size, crate::backfill::DEFAULT_BACKFILL_BATCH);
        }
        other => panic!("unexpected {other:?}"),
    }
    assert!(
        Cli::try_parse_from([
            "strata",
            "backfill-titles",
            "--batch-size",
            "many",
            "--tenant",
            TENANT
        ])
        .is_err()
    );
}

#[test]
fn parses_backfill_origins() {
    match parse(&["strata", "backfill-origins", "--store", "a/b", "--dry-run"]).command {
        Command::BackfillOrigins {
            tenant: TenantArg { tenant: t },
            store,
            batch_size,
            dry_run,
        } => {
            assert_eq!(t, tenant());
            assert_eq!(store.as_deref(), Some("a/b"));
            assert_eq!(batch_size, crate::backfill::DEFAULT_BACKFILL_BATCH);
            assert!(dry_run);
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn mode_and_kind_args_convert() {
    assert_eq!(RouteMode::from(ModeArg::Embed), RouteMode::Embed);
    assert_eq!(RouteMode::from(ModeArg::Laya), RouteMode::Laya);
    assert_eq!(RouteMode::from(ModeArg::Hybrid), RouteMode::Hybrid);
    assert_eq!(StoreKind::from(KindArg::Router), StoreKind::Router);
    assert_eq!(StoreKind::from(KindArg::Leaf), StoreKind::Leaf);
}

#[test]
fn render_tree_indents_children_sorted_by_name() {
    let expected = "\
library [router] tokens=300 chunks=9 id=00000000-0000-0000-0000-000000000001
  art [leaf] tokens=100 chunks=3 id=00000000-0000-0000-0000-000000000004
  science [router] tokens=200 chunks=6 id=00000000-0000-0000-0000-000000000002
    physics [leaf] tokens=200 chunks=6 id=00000000-0000-0000-0000-000000000003
";
    assert_eq!(render_tree(&sample_tree()), expected);
}

#[test]
fn render_tree_empty() {
    assert_eq!(render_tree(&[]), "(no stores)\n");
}

#[test]
fn resolve_store_ref_by_uuid_and_path() {
    let views = sample_tree();
    assert_eq!(
        resolve_store_ref(&views, "library/science/physics").unwrap(),
        Uuid::from_u128(3)
    );
    assert_eq!(
        resolve_store_ref(&views, "/library/art/").unwrap(),
        Uuid::from_u128(4)
    );
    assert_eq!(
        resolve_store_ref(&views, "00000000-0000-0000-0000-000000000002").unwrap(),
        Uuid::from_u128(2)
    );
    assert!(matches!(
        resolve_store_ref(&views, "library/nope"),
        Err(StrataError::NotFound(_))
    ));
    assert!(matches!(
        resolve_store_ref(&views, "00000000-0000-0000-0000-000000000099"),
        Err(StrataError::NotFound(_))
    ));
    assert!(matches!(
        resolve_store_ref(&views, "/"),
        Err(StrataError::InvalidInput(_))
    ));
}

#[test]
fn collect_text_files_walks_recursively_and_filters() {
    let dir = std::env::temp_dir().join(format!("strata-cli-test-{}", Uuid::now_v7()));
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    for f in ["a.txt", "b.MD", "c.pdf", "sub/d.txt", "sub/e.bin"] {
        std::fs::write(dir.join(f), "x").unwrap();
    }
    let got = collect_text_files(&dir).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let rel: Vec<String> = got
        .iter()
        .map(|p| p.strip_prefix(&dir).unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(rel, ["a.txt", "b.MD", "sub/d.txt"]);
}

#[test]
fn check_port_free_reports_the_busy_port() {
    let held = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = held.local_addr().unwrap();
    let err = check_port_free(addr).unwrap_err().to_string();
    assert!(err.contains(&addr.port().to_string()), "{err}");
    drop(held);
    check_port_free(addr).unwrap();
}

#[test]
fn snippet_flattens_and_truncates() {
    assert_eq!(snippet("a\n\nb   c", 10), "a b c");
    assert_eq!(snippet("abcdefghij", 4), "abcd…");
}

fn result(rerank: Option<f32>) -> QueryResult {
    QueryResult {
        chunk_id: Uuid::from_u128(10),
        document_id: Uuid::from_u128(11),
        store_path: vec!["library".to_string(), "art".to_string()],
        layer: crate::precedence::Layer::Tenant,
        pack: None,
        ord: 0,
        text: "line one\nline two".to_string(),
        page_start: None,
        page_end: None,
        source: "src".to_string(),
        title: None,
        scores: Scores {
            dense: Some(0.5),
            lexical: None,
            rerank,
        },
        source_id: None,
        source_run: None,
        metadata: serde_json::Map::new(),
    }
}

#[test]
fn render_query_prints_rerank_or_dash() {
    let resp = QueryResponse {
        results: vec![result(Some(0.98765)), result(None)],
        routing: RoutingInfo {
            mode_used: Some(RouteMode::Hybrid),
            leaves: vec![Uuid::from_u128(4)],
            laya_consulted: true,
            laya_fallback: Some("timeout".to_string()),
            summary_hits: Vec::new(),
            bridge: Vec::new(),
        },
        timings_ms: Timings {
            embed: 1,
            route: 2,
            search: 3,
            rerank: 4,
            total: 10,
        },
        providers: crate::query::StageProviders::default(),
        timings_by_model: Vec::new(),
        expansion: None,
        degraded: Vec::new(),
        trace: None,
    };
    let doc = Uuid::from_u128(11);
    let expected = format!(
        "routing: mode=Hybrid leaves=1 laya_consulted=true laya_fallback=timeout\n\
         timings ms: embed=1 route=2 search=3 rerank=4 total=10\n\
         [1] rerank=0.988 library/art doc={doc}\n    line one line two\n\
         [2] rerank=- library/art doc={doc}\n    line one line two\n"
    );
    assert_eq!(render_query(&resp), expected);
}

#[test]
fn parses_eval_load_only_and_questions() {
    match parse(&["strata", "eval", "--load", "eval/tree.json"]).command {
        Command::Eval {
            tenant: TenantArg { tenant: t },
            questions,
            load,
            tree,
            json,
            allow_foreign_stores,
        } => {
            assert_eq!(t, tenant());
            assert!(questions.is_none());
            assert!(tree.is_none());
            assert!(!allow_foreign_stores, "refusing is the default");
            assert_eq!(
                load.as_deref(),
                Some(std::path::Path::new("eval/tree.json"))
            );
            assert!(!json);
        }
        other => panic!("unexpected {other:?}"),
    }
    match parse(&[
        "strata",
        "eval",
        "eval/questions.jsonl",
        "--json",
        "--allow-foreign-stores",
    ])
    .command
    {
        Command::Eval {
            questions,
            json,
            allow_foreign_stores,
            ..
        } => {
            assert!(allow_foreign_stores);
            assert_eq!(
                questions.as_deref(),
                Some(std::path::Path::new("eval/questions.jsonl"))
            );
            assert!(json);
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn bench_defaults() {
    match parse(&["strata", "bench"]).command {
        Command::Bench {
            tenant: TenantArg { tenant: t },
            queries,
            n,
            mode,
            ingest_dir,
            ingest_files,
            skip_ingest,
        } => {
            assert_eq!(t, tenant());
            assert_eq!(queries, std::path::PathBuf::from("eval/questions.jsonl"));
            assert_eq!(n, 100);
            assert_eq!(mode, ModeArg::Embed);
            assert_eq!(ingest_dir, std::path::PathBuf::from("eval/corpus"));
            assert_eq!(ingest_files, 2);
            assert!(!skip_ingest);
        }
        other => panic!("unexpected {other:?}"),
    }
}
