//! Routing over the store tree (spec §6 step 2).
//!
//! Each tenant's tree (ids, kinds, names, descriptions, `profile_vec`s) is cached in memory, keyed by
//! tenant, and rebuilt lazily after any write to that tenant's stores (`RoutingCache::invalidate`). `route()` walks it breadth-first from a start node and returns
//! the reached leaves; laya (a `ChoiceOracle`) is consulted per router depending on the mode.

use std::collections::HashMap;

use crate::error::Result;

pub const LAYA_PICK_THRESHOLD: f32 = 0.15;
pub const AMBIGUITY_MARGIN: f32 = 0.05;
/// laya (Jev) choice questions accept 2..=255 options.
const LAYA_MIN_OPTIONS: usize = 2;
const LAYA_MAX_OPTIONS: usize = 255;
/// Default wall-clock budget for all laya calls of one query (`STRATA_LAYA_QUERY_BUDGET_MS`).
pub const DEFAULT_LAYA_QUERY_BUDGET_MS: u64 = 1200;
/// `laya_fallback` once the query's laya budget is spent: the remaining routers are routed by embed.
pub const LAYA_BUDGET_EXHAUSTED: &str = "query_budget_exhausted";

pub type BoxFut<'a, T> = std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send + 'a>>;

pub trait ChoiceOracle: Send + Sync {
    /// options: (name, description). Returns name → probability.
    fn choose<'a>(
        &'a self,
        query: &'a str,
        options: &'a [(String, String)],
    ) -> BoxFut<'a, Result<HashMap<String, f32>>>;
}

mod algorithm;
mod cache;
mod select;
mod tree;

pub use algorithm::{route, route_with_budget};
pub use cache::{RoutingCache, store_generation};
pub use select::{RouteMode, RouteOutcome, RouteParams, embed_select, is_ambiguous};
pub use tree::{Tree, TreeNode};

#[cfg(test)]
mod tests;
