#![forbid(unsafe_code)]
//! strata-rag: a tree of router/leaf stores in Postgres + pgvector, queried by routing
//! down the tree and reranking the reached leaves' chunks.

pub mod api;
pub mod ask;
pub mod ask_checklist;
pub mod backfill;
pub mod bench;
pub mod cli;
pub mod clients;
pub mod config;
pub mod db;
pub mod engine;
pub mod error;
pub mod eval;
pub mod expand;
pub mod funnel;
pub mod grade;
pub mod graph;
pub mod hierarchy;
pub mod inference;
pub mod ingest;
pub mod ingest_jobs;
pub mod layout;
pub mod lexical_index;
pub mod metering;
pub mod metrics;
pub mod platform;
pub mod precedence;
pub mod providers;
pub mod query;
pub mod query_cache;
pub mod reembed;
pub mod reembed_copy;
pub mod relations;
pub mod research;
pub mod routing;
pub mod scaffold;
pub mod search;
pub mod store_providers;
pub mod summaries;
pub mod tenant;
pub mod tenant_eval;
pub mod text;
pub mod vecmath;

pub use error::{Result, StrataError};
pub use tenant::Tenant;
