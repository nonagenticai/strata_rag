use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};

use crate::db::stores::StoreKind;
use crate::routing::RouteMode;
use crate::tenant::Tenant;

#[derive(Debug, Parser)]
#[command(
    name = "strata",
    version,
    about = "Small, fast, multi-layer RAG over a tree of stores"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

/// The tenant every engine command acts for (spec §8.6): it sees and changes only that tenant's
/// stores, documents and chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::Args)]
pub struct TenantArg {
    /// Tenant uuid the command acts for.
    #[arg(long, env = "STRATA_TENANT", value_parser = parse_tenant)]
    pub tenant: Tenant,
}

fn parse_tenant(s: &str) -> std::result::Result<Tenant, String> {
    Tenant::parse(s).map_err(|_| "expected a tenant uuid (not the nil uuid)".to_string())
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Run the HTTP API on STRATA_BIND (default 127.0.0.1:8092).
    Serve,
    /// Create, list and delete stores.
    #[command(subcommand)]
    Store(StoreCommand),
    /// Ingest a file, a directory (.txt/.md, recursive) or stdin (`-`) into a leaf.
    Ingest {
        #[command(flatten)]
        tenant: TenantArg,
        /// Leaf id (uuid) or name path from the root, e.g. `library/fiction/sea-adventure`.
        leaf: String,
        /// File, directory, or `-` for stdin.
        path: String,
        /// Document source label (single file / stdin only; directories use each file path).
        #[arg(long)]
        source: Option<String>,
        /// Document title (single file / stdin only).
        #[arg(long)]
        title: Option<String>,
        /// Caller-side source the document(s) belong to (every file of a directory).
        #[arg(long)]
        source_id: Option<String>,
        /// Sync run that delivered the document(s); needs --source-id.
        #[arg(long, requires = "source_id")]
        source_run: Option<String>,
        /// The item's stable name at the source (single file / stdin only); needs --source-id.
        /// A known key replaces that document in place.
        #[arg(long, requires = "source_id")]
        item_key: Option<String>,
        /// Mapped source fields, a JSON object (every file of a directory).
        #[arg(long, value_parser = parse_json)]
        metadata: Option<serde_json::Value>,
    },
    /// Manage a caller-side source's documents.
    #[command(subcommand)]
    Source(SourceCommand),
    /// Route a query down the tree and print reranked chunks.
    Query {
        #[command(flatten)]
        tenant: TenantArg,
        query: String,
        #[arg(long, default_value_t = 8)]
        top_k: usize,
        #[arg(long, value_enum, default_value_t = ModeArg::Hybrid)]
        mode: ModeArg,
        #[arg(long, default_value_t = 3)]
        beam: usize,
        #[arg(long, default_value_t = 0.35)]
        min_score: f32,
        /// Expand the query (HyDE passage + rewrites via the chat provider) for the dense search.
        #[arg(long)]
        expand: bool,
        /// Only chunks of documents from these sources (repeatable).
        #[arg(long = "source-id")]
        source_ids: Vec<String>,
        /// Only chunks of documents whose metadata contains this JSON object.
        #[arg(long, value_parser = parse_json)]
        metadata: Option<serde_json::Value>,
        /// Print the full QueryResponse as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Retrieve, then generate an answer with the chat provider (a registration or `[default.chat]`).
    Ask {
        #[command(flatten)]
        tenant: TenantArg,
        query: String,
        #[arg(long, default_value_t = 800)]
        max_tokens: u32,
    },
    /// Build the deterministic entity graph (entities, document links, co-occurrence communities)
    /// for a store's subtree.
    Graph {
        #[command(flatten)]
        tenant: TenantArg,
        /// The store whose subtree is indexed: uuid or name.
        #[arg(long)]
        store: String,
        /// Wait for the job to finish instead of returning as soon as it starts.
        #[arg(long)]
        wait: bool,
        /// Print the job as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Re-embed the tenant's whole tree with its current embed provider (after a provider
    /// switch, which leaves the tree refused with 409 embed_model_mismatch), in one transaction.
    Reembed {
        #[command(flatten)]
        tenant: TenantArg,
        /// The tenant's root store: uuid or name.
        #[arg(long)]
        store: String,
        /// Chunk texts per embed call and rows per UPDATE.
        #[arg(long, default_value_t = crate::reembed::DEFAULT_REEMBED_BATCH)]
        batch: usize,
        /// Embed everything again, also what an unfinished re-embed with the same provider left.
        #[arg(long)]
        fresh: bool,
    },
    /// Backfill `documents.title_embedding` for existing documents that have none (resumable;
    /// only NULL rows are read and updated).
    BackfillTitles {
        #[command(flatten)]
        tenant: TenantArg,
        /// Only this store's subtree: uuid or name path.
        #[arg(long)]
        store: Option<String>,
        /// Documents embedded per provider call and per page.
        #[arg(long, default_value_t = crate::backfill::DEFAULT_BACKFILL_BATCH)]
        batch_size: usize,
    },
    /// Backfill `documents.profile_embedding` (title + source + leading content) where it is
    /// missing or was made for an earlier title or source label; resumable and idempotent. With
    /// `--refresh`, recompute every profile vector.
    BackfillProfiles {
        #[command(flatten)]
        tenant: TenantArg,
        /// Only this store's subtree: uuid or name path.
        #[arg(long)]
        store: Option<String>,
        /// Documents embedded per provider call and per page.
        #[arg(long, default_value_t = crate::backfill::DEFAULT_BACKFILL_BATCH)]
        batch_size: usize,
        /// Recompute profile vectors for documents that already have one.
        #[arg(long)]
        refresh: bool,
    },
    /// Read the origin (kind, date, author, container, thread) of existing documents from their
    /// stored title, source, metadata and first lines. No embedding; resumable and idempotent. An
    /// origin a caller gave is never changed.
    BackfillOrigins {
        #[command(flatten)]
        tenant: TenantArg,
        /// Only this store's subtree: uuid or name path.
        #[arg(long)]
        store: Option<String>,
        /// Documents read and written per batch.
        #[arg(long, default_value_t = crate::backfill::DEFAULT_BACKFILL_BATCH)]
        batch_size: usize,
        /// Write nothing; report what would be found per source type.
        #[arg(long)]
        dry_run: bool,
    },
    /// Copy the vectors of existing chunks to `chunk_vectors`, the compact table exact searches
    /// read (resumable, safe while others write). Until it completes, searches read `chunks`,
    /// which is slower.
    BackfillChunkVectors {
        /// Chunks copied per transaction.
        #[arg(long, default_value_t = crate::db::vectors::DEFAULT_CHUNK_VECTOR_BATCH)]
        batch_size: usize,
    },
    /// Ensure valid dense HNSW vector indexes exist (created concurrently when missing or invalid)
    /// and optionally drop legacy IVFFlat chunk-embedding indexes so the planner uses HNSW. Run on a
    /// database restored from a dump whose vector indexes do not match the migrations.
    EnsureIndexes {
        /// Drop legacy IVFFlat chunk-embedding indexes once a valid chunks HNSW index exists.
        #[arg(long)]
        drop_ivfflat: bool,
    },
    /// Query latency p50/p95 per stage and ingest throughput (chunks/s).
    Bench {
        #[command(flatten)]
        tenant: TenantArg,
        /// JSONL file whose `query` fields are cycled through.
        #[arg(long, default_value = "eval/questions.jsonl")]
        queries: PathBuf,
        #[arg(long, default_value_t = 100)]
        n: usize,
        #[arg(long, value_enum, default_value_t = ModeArg::Embed)]
        mode: ModeArg,
        #[arg(long, default_value = "eval/corpus")]
        ingest_dir: PathBuf,
        /// How many corpus files to ingest into the temporary bench leaf.
        #[arg(long, default_value_t = 2)]
        ingest_files: usize,
        #[arg(long)]
        skip_ingest: bool,
    },
    /// Recall@1/5/10 + leaf routing accuracy for embed, hybrid and flat; `--load` builds the tree first.
    Eval {
        #[command(flatten)]
        tenant: TenantArg,
        questions: Option<PathBuf>,
        #[arg(long, value_name = "TREE_JSON")]
        load: Option<PathBuf>,
        /// Tree the questions are scored against (flat mode searches only its leaves).
        /// Default: --load, else tree.json next to the questions file.
        #[arg(long, value_name = "TREE_JSON")]
        tree: Option<PathBuf>,
        #[arg(long)]
        json: bool,
        /// Report even when the database holds stores outside the evaluated tree (they change
        /// embed/hybrid routing); the report is then marked CONTAMINATED. Default: refuse.
        #[arg(long)]
        allow_foreign_stores: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum StoreCommand {
    /// Create a store. The tenant's first store (no --parent) is its root.
    Add {
        #[command(flatten)]
        tenant: TenantArg,
        #[arg(long, value_enum)]
        kind: KindArg,
        #[arg(long)]
        name: String,
        #[arg(long)]
        description: String,
        /// Parent store: uuid or name path from the root.
        #[arg(long)]
        parent: Option<String>,
    },
    /// Print the tenant's store tree with token and chunk counts.
    Ls {
        #[command(flatten)]
        tenant: TenantArg,
    },
    /// Divide a leaf in two by subject. A leaf you created becomes a router for good, whatever
    /// STRATA_SPLIT_FULL_LEAVES says: a client that delivers to it and accepts only leaves, as older
    /// versions of strata_ingest do, can no longer sync.
    Split {
        #[command(flatten)]
        tenant: TenantArg,
        /// uuid or name path
        store: String,
    },
    /// Join small neighbouring leaves below a store, of those strata made itself.
    Merge {
        #[command(flatten)]
        tenant: TenantArg,
        /// uuid or name path
        store: String,
    },
    /// Delete a store (uuid or name path).
    Rm {
        #[command(flatten)]
        tenant: TenantArg,
        id: String,
        /// Also delete all descendants.
        #[arg(long)]
        recursive: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum SourceCommand {
    /// Delete a source's documents, except those of `--except-run` (the re-sync step after
    /// ingesting every document with that run), or all of them with `--all`. A leaf (or the store
    /// given) where no document carries the run is left untouched and the command fails.
    #[command(group(clap::ArgGroup::new("keep").required(true).args(["except_run", "all"])))]
    Prune {
        #[command(flatten)]
        tenant: TenantArg,
        source_id: String,
        /// Keep the documents of this run.
        #[arg(long)]
        except_run: Option<String>,
        /// Delete every document of the source.
        #[arg(long)]
        all: bool,
        /// Only this store and everything below it (uuid or name path).
        #[arg(long)]
        store: Option<String>,
        /// Prune even when no document carries --except-run.
        #[arg(long)]
        allow_empty: bool,
    },
}

/// `--metadata`: any JSON (the object check is the engine's, so the CLI and API agree).
fn parse_json(s: &str) -> std::result::Result<serde_json::Value, String> {
    serde_json::from_str(s).map_err(|e| format!("not valid JSON: {e}"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ModeArg {
    Embed,
    Laya,
    Hybrid,
}

impl From<ModeArg> for RouteMode {
    fn from(m: ModeArg) -> Self {
        match m {
            ModeArg::Embed => RouteMode::Embed,
            ModeArg::Laya => RouteMode::Laya,
            ModeArg::Hybrid => RouteMode::Hybrid,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum KindArg {
    Router,
    Leaf,
}

impl From<KindArg> for StoreKind {
    fn from(k: KindArg) -> Self {
        match k {
            KindArg::Router => StoreKind::Router,
            KindArg::Leaf => StoreKind::Leaf,
        }
    }
}
