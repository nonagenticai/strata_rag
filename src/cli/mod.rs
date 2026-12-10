//! `strata` command line. Mirrors the HTTP API against the same library code (no HTTP hop).

mod args;
mod run;

pub use args::{Cli, Command, KindArg, ModeArg, SourceCommand, StoreCommand, TenantArg};
pub use run::{
    METERING_FLUSH_TIMEOUT, check_port_free, collect_text_files, flush_metering, init_tracing,
    render_query, render_tree, resolve_store_ref, run, run_command, snippet, start_drainer,
    stop_metering,
};

#[cfg(test)]
mod tests;
