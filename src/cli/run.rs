use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::io::Read as _;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use uuid::Uuid;

use crate::ask::AskRequest;
use crate::config::Config;
use crate::db::stores::NewStore;
use crate::engine::{Engine, StoreView};
use crate::error::{Result, StrataError};
use crate::ingest::{IngestOutcome, IngestRequest, PruneRequest, SourceTag};
use crate::query::{QueryRequest, QueryResponse};
use crate::tenant::Tenant;

use super::args::{Cli, Command, SourceCommand, StoreCommand, TenantArg};

/// Logs go to stderr (stdout stays clean for `--json`). Filter from RUST_LOG, default `strata_rag=info`.
pub fn init_tracing() {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("strata_rag=info"));
    // `init_tracing` is public and an embedder may have installed a subscriber already; say so
    // instead of leaving the process silently without logs.
    if let Err(e) = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .try_init()
    {
        eprintln!("strata: a tracing subscriber is already installed: {e}");
    }
}

pub async fn run(cli: Cli) -> Result<ExitCode> {
    // Install the metrics recorder before anything can record. `handle()` is otherwise installed
    // lazily by the router, i.e. AFTER the engine — and a gauge set against the default no-op
    // recorder is dropped forever. Measured 2026-12-10: the metering writer's own
    // `strata_metering_writer_alive` never appeared on a healthy writer, so its alert read
    // `absent(...)` and fired forever.
    crate::metrics::handle();
    let cfg = Config::from_env()?;
    if matches!(cli.command, Command::Serve) {
        // Fail before connecting to the database or loading the tokenizer.
        cfg.check_serve_auth()?;
        check_port_free(cfg.bind)?;
    }
    let engine = Arc::new(Engine::from_config(cfg).await?);
    run_command(engine, cli.command).await
}

/// Runs one command on an already-built engine, then flushes its queued cost events to the
/// outbox. `run` is this plus config and engine construction; tests drive this so the exit flush
/// is exercised on the real path (`tests/metering_redis.rs`), not by calling `flush_metering`
/// themselves. `strata serve` takes the same path once the server has shut down gracefully.
pub async fn run_command(engine: Arc<Engine>, command: Command) -> Result<ExitCode> {
    let out = dispatch(Arc::clone(&engine), command).await;
    // success or not, the command's provider calls were metered: record them before the process
    // exits (the drainer of a serving replica delivers them)
    flush_metering(&engine).await;
    out
}

/// `strata serve`'s outbox drainer: running when metering is on (`METERING_REDIS_URL`). Only a
/// serving process takes recorded cost events to Redis; a CLI command's rows wait for one.
pub fn start_drainer(engine: &Engine) -> Result<Option<crate::metering::DrainerHandle>> {
    let (Some(_), Some(url)) = (&engine.metering, &engine.cfg.metering_redis_url) else {
        return Ok(None);
    };
    let drainer = crate::metering::Drainer::new(
        engine.pool.clone(),
        url.expose(),
        &engine.cfg.metering_stream,
        crate::metering::DrainerConfig::default(),
    )?;
    Ok(Some(drainer.spawn()))
}

/// `strata serve`'s metering shutdown, after the server stopped taking requests: FIRST flush the
/// writer's queue to the outbox (at most `METERING_FLUSH_TIMEOUT`), THEN stop the drainer, whose
/// last pass sends what the flush wrote (at most `metering::DRAINER_STOP_TIMEOUT`). Both bounds
/// together (20 s) fit the pod's 30 s `terminationGracePeriodSeconds`; whatever the last pass
/// does not send stays in the outbox for the next replica.
pub async fn stop_metering(engine: &Engine, drainer: Option<crate::metering::DrainerHandle>) {
    flush_metering(engine).await;
    if let Some(d) = drainer {
        d.stop().await;
    }
}

/// Longest a process waits on exit for its queued cost events to reach `metering_outbox`.
pub const METERING_FLUSH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// Writes the engine's queued cost events to the outbox (bounded by `METERING_FLUSH_TIMEOUT`);
/// returns how many were still not written when it gave up (logged). 0 when metering is off.
pub async fn flush_metering(engine: &Engine) -> usize {
    let Some(m) = &engine.metering else {
        return 0;
    };
    let left = m.flush(METERING_FLUSH_TIMEOUT).await;
    if left > 0 {
        tracing::warn!(
            left,
            "metering: cost events not yet in the outbox at exit were lost"
        );
    }
    left
}

async fn dispatch(engine: Arc<Engine>, command: Command) -> Result<ExitCode> {
    match command {
        Command::Serve => {
            engine.spawn_laya_warmup();
            let drainer = start_drainer(&engine)?;
            let served = crate::api::serve(Arc::clone(&engine)).await;
            stop_metering(&engine, drainer).await;
            served?;
            Ok(ExitCode::SUCCESS)
        }
        Command::Store(StoreCommand::Add {
            tenant: TenantArg { tenant },
            kind,
            name,
            description,
            parent,
        }) => {
            let parent_id = match parent {
                Some(r) => Some(resolve_store_ref(&engine.store_tree(tenant).await?, &r)?),
                None => None,
            };
            let view = engine
                .create_store(
                    tenant,
                    NewStore {
                        parent_id,
                        kind: kind.into(),
                        name,
                        description,
                    },
                )
                .await?;
            println!("created {} {} {}", view.kind.as_str(), view.name, view.id);
            Ok(ExitCode::SUCCESS)
        }
        Command::Store(StoreCommand::Ls {
            tenant: TenantArg { tenant },
        }) => {
            print!("{}", render_tree(&engine.store_tree(tenant).await?));
            Ok(ExitCode::SUCCESS)
        }
        Command::Store(StoreCommand::Split {
            tenant: TenantArg { tenant },
            store,
        }) => {
            let id = resolve_store_ref(&engine.store_tree(tenant).await?, &store)?;
            let report = engine.split_leaf(tenant, id).await?;
            let leaves: Vec<String> = report.leaves.iter().map(Uuid::to_string).collect();
            println!(
                "split {id} into {}; {} documents moved",
                leaves.join(" "),
                report.moved
            );
            Ok(ExitCode::SUCCESS)
        }
        Command::Store(StoreCommand::Merge {
            tenant: TenantArg { tenant },
            store,
        }) => {
            let id = resolve_store_ref(&engine.store_tree(tenant).await?, &store)?;
            let merged = engine.merge_leaves(tenant, id).await?;
            for m in &merged {
                println!("{} -> {} ({} documents)", m.from, m.into, m.documents);
            }
            println!("{} leaves merged", merged.len());
            Ok(ExitCode::SUCCESS)
        }
        Command::Store(StoreCommand::Rm {
            tenant: TenantArg { tenant },
            id,
            recursive,
        }) => {
            let id = resolve_store_ref(&engine.store_tree(tenant).await?, &id)?;
            engine.delete_store(tenant, id, recursive).await?;
            println!("deleted {id}");
            Ok(ExitCode::SUCCESS)
        }
        Command::Ingest {
            tenant: TenantArg { tenant },
            leaf,
            path,
            source,
            title,
            source_id,
            source_run,
            item_key,
            metadata,
        } => {
            let tag = SourceTag {
                source_id,
                source_run,
                item_key,
                metadata,
                origin: None,
            };
            cmd_ingest(&engine, tenant, &leaf, &path, source, title, tag).await
        }
        Command::Source(SourceCommand::Prune {
            tenant: TenantArg { tenant },
            source_id,
            except_run,
            all,
            store,
            allow_empty,
        }) => {
            let store_id = match store {
                Some(r) => Some(resolve_store_ref(&engine.store_tree(tenant).await?, &r)?),
                None => None,
            };
            let report = engine
                .prune_source(
                    tenant,
                    PruneRequest {
                        source_id,
                        except_run,
                        all,
                        item_key: None,
                        store_id,
                        allow_empty,
                    },
                )
                .await?;
            let stores: Vec<String> = report.stores.iter().map(Uuid::to_string).collect();
            println!(
                "deleted {} kept {} stores=[{}]",
                report.deleted,
                report.kept,
                stores.join(",")
            );
            Ok(ExitCode::SUCCESS)
        }
        Command::Query {
            tenant: TenantArg { tenant },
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
            let req = QueryRequest {
                query,
                top_k,
                route_mode: mode.into(),
                beam,
                max_leaves: None,
                min_score,
                min_rerank_score: None,
                root_id: None,
                root_ids: None,
                leaf_ids: None,
                expand,
                llm_rerank: false,
                research: false,
                source_ids: (!source_ids.is_empty()).then_some(source_ids),
                sources: None,
                metadata,
                supersedes: None,
                platform_penalty: None,
                platform_min_score: None,
                graph: false,
                max_chunks_per_document: crate::query::d_max_chunks_per_document(),
                rerank_candidates: None,
                candidate_pool: None,
                ef_search: None,
                exact_scan_max_chunks: None,
                trace: false,
            };
            let resp = engine.query(tenant, &req).await?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&resp).expect("QueryResponse serialises")
                );
            } else {
                print!("{}", render_query(&resp));
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Graph {
            tenant: TenantArg { tenant },
            store,
            wait,
            json,
        } => {
            let store_id = resolve_store_ref(&engine.store_tree(tenant).await?, &store)?;
            let mut job = engine.start_graph(tenant, store_id).await?;
            if wait {
                while !matches!(job.state.as_str(), "done" | "failed" | "interrupted") {
                    tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                    job = engine.graph_job(tenant, store_id, job.id).await?;
                }
            }
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&job).expect("GraphJob serialises")
                );
            } else {
                println!(
                    "graph job {} state={} phase={} docs={}/{} entities={} edges={} communities={}",
                    job.id,
                    job.state,
                    job.phase,
                    job.documents_done,
                    job.documents_total,
                    job.entities_total,
                    job.edges_total,
                    job.communities_total
                );
            }
            Ok(if job.state == "failed" {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            })
        }
        Command::Reembed {
            tenant: TenantArg { tenant },
            store,
            batch,
            fresh,
        } => {
            let root = resolve_store_ref(&engine.store_tree(tenant).await?, &store)?;
            let report = engine.reembed_tree_with(tenant, root, batch, fresh).await?;
            println!(
                "re-embedded root={} stores={} chunks={} embed_model={}",
                report.root, report.stores, report.chunks, report.embed_model
            );
            Ok(ExitCode::SUCCESS)
        }
        Command::BackfillTitles {
            tenant: TenantArg { tenant },
            store,
            batch_size,
        } => {
            let store_id = match store {
                Some(r) => Some(resolve_store_ref(&engine.store_tree(tenant).await?, &r)?),
                None => None,
            };
            let report = engine.backfill_titles(tenant, store_id, batch_size).await?;
            println!(
                "backfilled {} document title(s) in {} store(s) ({} skipped)",
                report.documents, report.stores, report.skipped
            );
            Ok(ExitCode::SUCCESS)
        }
        Command::BackfillProfiles {
            tenant: TenantArg { tenant },
            store,
            batch_size,
            refresh,
        } => {
            let store_id = match store {
                Some(r) => Some(resolve_store_ref(&engine.store_tree(tenant).await?, &r)?),
                None => None,
            };
            let report = engine
                .backfill_profiles(tenant, store_id, batch_size, refresh)
                .await?;
            println!(
                "backfilled {} document profile(s) in {} store(s) ({} skipped)",
                report.documents, report.stores, report.skipped
            );
            Ok(ExitCode::SUCCESS)
        }
        Command::BackfillOrigins {
            tenant: TenantArg { tenant },
            store,
            batch_size,
            dry_run,
        } => {
            let store_id = match store {
                Some(r) => Some(resolve_store_ref(&engine.store_tree(tenant).await?, &r)?),
                None => None,
            };
            let report = engine
                .backfill_origins(tenant, store_id, batch_size, dry_run)
                .await?;
            for (source, c) in &report.sources {
                println!(
                    "{source} documents={} given={} kind={} origin_at={} author={} container={} \
                     thread={} parent={} sequence={}",
                    c.documents,
                    c.given,
                    c.kind,
                    c.origin_at,
                    c.author,
                    c.container_key,
                    c.thread_key,
                    c.parent_item_key,
                    c.sequence
                );
            }
            println!("wrote {} document origin(s)", report.written);
            Ok(ExitCode::SUCCESS)
        }
        Command::BackfillChunkVectors { batch_size } => {
            let pool = maintenance_pool(&engine).await?;
            let report = crate::db::vectors::backfill_chunk_vectors(&pool, batch_size).await?;
            println!(
                "copied {} chunk vector(s); all {} chunks have one",
                report.copied, report.chunks
            );
            Ok(ExitCode::SUCCESS)
        }
        Command::EnsureIndexes { drop_ivfflat } => {
            let pool = maintenance_pool(&engine).await?;
            let report = crate::db::search::ensure_vector_indexes(&pool, drop_ivfflat).await?;
            println!(
                "chunks_hnsw_created={} titles_hnsw_created={} invalid_dropped={} ivfflat_dropped={}",
                report.chunks_hnsw_created,
                report.titles_hnsw_created,
                report.invalid_dropped.join(","),
                report.ivfflat_dropped.join(",")
            );
            Ok(ExitCode::SUCCESS)
        }
        Command::Bench {
            tenant: TenantArg { tenant },
            queries,
            n,
            mode,
            ingest_dir,
            ingest_files,
            skip_ingest,
        } => {
            let opts = crate::bench::BenchOptions {
                queries,
                n,
                mode: mode.into(),
                ingest_dir,
                ingest_files,
                skip_ingest,
            };
            crate::bench::run(&engine, tenant, &opts).await
        }
        Command::Eval {
            tenant: TenantArg { tenant },
            questions,
            load,
            tree,
            json,
            allow_foreign_stores,
        } => {
            crate::eval::run(
                &engine,
                tenant,
                questions.as_deref(),
                load.as_deref(),
                tree.as_deref(),
                json,
                allow_foreign_stores,
            )
            .await
        }
        Command::Ask {
            tenant: TenantArg { tenant },
            query,
            max_tokens,
        } => {
            let req = AskRequest {
                query: QueryRequest::new(query),
                max_tokens,
                instructions: None,
                strategy: None,

                answer_mode: None,
            };
            let resp = engine.ask(tenant, &req).await?;
            println!("{}\n", resp.answer.trim());
            println!("sources:");
            for d in &resp.documents {
                let cited = if resp.citations.iter().any(|c| d.chunk_ids.contains(c)) {
                    "*"
                } else {
                    " "
                };
                println!(
                    "{cited}[{}] {} document={} chunks={}",
                    d.number,
                    d.store_path.join("/"),
                    d.document_id,
                    d.chunk_ids.len()
                );
            }
            println!(
                "generate_ms={} total_ms={}",
                resp.timings_ms.generate, resp.timings_ms.query.total
            );
            Ok(ExitCode::SUCCESS)
        }
    }
}

/// One connection without a statement timeout, for commands that read or build whole tables.
async fn maintenance_pool(engine: &Engine) -> Result<sqlx::PgPool> {
    crate::db::connect_with(
        &engine.cfg.database_url,
        crate::db::PoolSettings {
            max_connections: 1,
            statement_timeout: std::time::Duration::ZERO,
            ..crate::db::PoolSettings::default()
        },
    )
    .await
}

async fn read_utf8(path: &Path) -> Result<String> {
    let bytes = tokio::fs::read(path).await?;
    String::from_utf8(bytes)
        .map_err(|_| StrataError::InvalidInput(format!("{} is not valid UTF-8", path.display())))
}

fn describe_outcome(out: &IngestOutcome, label: &str) -> String {
    match out {
        IngestOutcome::Created(d) => format!(
            "created  {} chunks={} tokens={} {label}",
            d.id, d.chunk_count, d.token_count
        ),
        IngestOutcome::Existing(d) => format!("existing {} {label}", d.id),
        IngestOutcome::Replaced(d) => format!("replaced {} {label}", d.id),
    }
}

async fn cmd_ingest(
    engine: &Engine,
    tenant: Tenant,
    leaf: &str,
    path: &str,
    source: Option<String>,
    title: Option<String>,
    tag: SourceTag,
) -> Result<ExitCode> {
    // fail before reading anything (a directory would otherwise report it once per file)
    tag.clone().validate()?;
    let leaf_id = resolve_store_ref(&engine.store_tree(tenant).await?, leaf)?;
    let one = |source: String, title: Option<String>, text: String, tag: SourceTag| async move {
        engine
            .ingest_document(
                tenant,
                IngestRequest {
                    store_id: leaf_id,
                    source,
                    title,
                    text: &text,
                    tag,
                },
            )
            .await
    };
    if path == "-" {
        let mut buf = Vec::new();
        std::io::stdin().read_to_end(&mut buf)?;
        let text = String::from_utf8(buf)
            .map_err(|_| StrataError::InvalidInput("stdin is not valid UTF-8".into()))?;
        let out = one(source.unwrap_or_else(|| "stdin".into()), title, text, tag).await?;
        println!("{}", describe_outcome(&out, "stdin"));
        return Ok(ExitCode::SUCCESS);
    }
    let p = Path::new(path);
    if !p.is_dir() {
        let text = read_utf8(p).await?;
        let out = one(source.unwrap_or_else(|| path.to_string()), title, text, tag).await?;
        println!("{}", describe_outcome(&out, path));
        return Ok(ExitCode::SUCCESS);
    }
    if tag.item_key.is_some() {
        // one key names one document: each file would replace the one before it
        return Err(StrataError::InvalidInput(
            "--item-key names one document; it cannot be used with a directory".into(),
        ));
    }
    let files = collect_text_files(p)?;
    if files.is_empty() {
        return Err(StrataError::InvalidInput(format!(
            "no .txt/.md files under {path}"
        )));
    }
    let (mut ok, mut failed) = (0_usize, 0_usize);
    for f in &files {
        let label = f.display().to_string();
        let res = match read_utf8(f).await {
            Ok(text) => one(label.clone(), None, text, tag.clone()).await,
            Err(e) => Err(e),
        };
        match res {
            Ok(out) => {
                ok += 1;
                println!("{}", describe_outcome(&out, &label));
            }
            Err(e) => {
                failed += 1;
                eprintln!("FAILED {label}: {e}");
            }
        }
    }
    println!("{} files: {ok} ok, {failed} failed", files.len());
    Ok(if failed > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    })
}

/// Indented tree, children sorted by name; stores whose parent is absent print at top level.
pub fn render_tree(views: &[StoreView]) -> String {
    if views.is_empty() {
        return "(no stores)\n".to_string();
    }
    let ids: HashSet<Uuid> = views.iter().map(|v| v.id).collect();
    let mut by_parent: HashMap<Option<Uuid>, Vec<&StoreView>> = HashMap::new();
    for v in views {
        let key = v.parent_id.filter(|p| ids.contains(p));
        by_parent.entry(key).or_default().push(v);
    }
    for list in by_parent.values_mut() {
        list.sort_by(|a, b| a.name.cmp(&b.name));
    }
    let mut out = String::new();
    render_level(&mut out, &by_parent, None, 0);
    out
}

fn render_level(
    out: &mut String,
    by_parent: &HashMap<Option<Uuid>, Vec<&StoreView>>,
    parent: Option<Uuid>,
    depth: usize,
) {
    let Some(children) = by_parent.get(&parent) else {
        return;
    };
    for v in children {
        let _ = writeln!(
            out,
            "{}{} [{}] tokens={} chunks={} id={}",
            "  ".repeat(depth),
            v.name,
            v.kind.as_str(),
            v.token_count,
            v.chunk_count,
            v.id
        );
        render_level(out, by_parent, Some(v.id), depth + 1);
    }
}

/// A uuid, or a `/`-separated name path starting at the root (`library/science/physics`).
pub fn resolve_store_ref(views: &[StoreView], reference: &str) -> Result<Uuid> {
    if let Ok(id) = Uuid::parse_str(reference) {
        return if views.iter().any(|v| v.id == id) {
            Ok(id)
        } else {
            Err(StrataError::NotFound(format!("store {id}")))
        };
    }
    let mut parent: Option<Uuid> = None;
    let mut found: Option<Uuid> = None;
    for seg in reference.split('/').filter(|s| !s.is_empty()) {
        let v = views
            .iter()
            .find(|v| v.parent_id == parent && v.name == seg)
            .ok_or_else(|| {
                StrataError::NotFound(format!("store path `{reference}`: no `{seg}`"))
            })?;
        parent = Some(v.id);
        found = Some(v.id);
    }
    found.ok_or_else(|| StrataError::InvalidInput(format!("empty store reference `{reference}`")))
}

/// Every `.txt` / `.md` (case-insensitive) file under `dir`, recursively, sorted. Symlinks skipped.
pub fn collect_text_files(dir: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d)? {
            let entry = entry?;
            let path = entry.path();
            let ft = entry.file_type()?;
            if ft.is_dir() {
                stack.push(path);
            } else if ft.is_file() {
                let ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(str::to_ascii_lowercase);
                if matches!(ext.as_deref(), Some("txt" | "md")) {
                    out.push(path);
                }
            }
        }
    }
    out.sort();
    Ok(out)
}

/// Bind-and-release probe so `strata serve` names the busy port before building the engine.
pub fn check_port_free(addr: SocketAddr) -> Result<()> {
    match std::net::TcpListener::bind(addr) {
        Ok(listener) => {
            drop(listener);
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => Err(StrataError::Config(format!(
            "port {} on {} is already in use; set STRATA_BIND to a free port (never 8000)",
            addr.port(),
            addr.ip()
        ))),
        Err(e) => Err(e.into()),
    }
}

pub fn snippet(text: &str, max_chars: usize) -> String {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= max_chars {
        flat
    } else {
        let cut: String = flat.chars().take(max_chars).collect();
        format!("{cut}…")
    }
}

pub fn render_query(resp: &QueryResponse) -> String {
    let mut out = String::new();
    let fallback = resp
        .routing
        .laya_fallback
        .as_deref()
        .map(|r| format!(" laya_fallback={r}"))
        .unwrap_or_default();
    let _ = writeln!(
        out,
        "routing: mode={} leaves={} laya_consulted={}{fallback}",
        resp.routing
            .mode_used
            .map_or_else(|| "none".to_string(), |m| format!("{m:?}")),
        resp.routing.leaves.len(),
        resp.routing.laya_consulted
    );
    let t = resp.timings_ms;
    let _ = writeln!(
        out,
        "timings ms: embed={} route={} search={} rerank={} total={}",
        t.embed, t.route, t.search, t.rerank, t.total
    );
    if resp.results.is_empty() {
        out.push_str("no results\n");
    }
    for (i, r) in resp.results.iter().enumerate() {
        // `None` = outside the rerank budget (not reranked), printed as `-`.
        let rerank = r
            .scores
            .rerank
            .map_or_else(|| "-".to_string(), |s| format!("{s:.3}"));
        let _ = writeln!(
            out,
            "[{}] rerank={rerank} {} doc={}",
            i + 1,
            r.store_path.join("/"),
            r.document_id
        );
        let _ = writeln!(out, "    {}", snippet(&r.text, 240));
    }
    out
}
