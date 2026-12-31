use std::collections::HashMap;
use std::sync::Arc;

use crate::db::begin_within;
use crate::db::stores::{RoutingRow, list_routing_rows};
use crate::error::Result;
use crate::funnel::budget::Budget;
use crate::tenant::Tenant;

use super::tree::Tree;

/// Lazily rebuilt snapshots of each tenant's store tree, keyed by tenant: a tree is built from
/// that tenant's rows only, so a query can never route into another tenant's stores. Every write
/// path calls `invalidate(tenant)` (this process sees its own writes at once).
///
/// Writes by OTHER processes (another replica, `strata reembed` from the CLI) are seen through the
/// database: every store write bumps the tenant's `store_generations` row at commit (migration
/// 0010), `get` reads that one indexed row first, and a snapshot is served only while its database
/// generation is still current. There is no TTL to wait out.
///
/// The database load runs with NO lock held (one tenant's slow load never stalls another tenant's
/// cached reads). A per-tenant generation, bumped by `invalidate`, makes that safe: a load keeps
/// its result only if no invalidation of its tenant happened since it read the generation, so a
/// load that started before a write's invalidation can never park the pre-write tree in the cache.
/// An empty tree is never kept (a caller allowed to name any tenant could otherwise grow the map
/// with one entry per made-up tenant).
///
/// Loads are single-flight per tenant: concurrent misses (every query during an ingest, which
/// bumps the generation per batch) queue on that tenant's load lock, and those behind the first
/// are answered from the tree it cached instead of each reloading the whole tree.
#[derive(Clone, Default)]
pub struct RoutingCache {
    pub(super) inner: Arc<tokio::sync::RwLock<CacheState>>,
}

#[derive(Default)]
pub(super) struct CacheState {
    /// The snapshot and the database generation (`store_generations`) it was loaded under.
    trees: HashMap<Tenant, (u64, Arc<Tree>)>,
    /// Invalidations per tenant (absent = 0).
    generations: HashMap<Tenant, u64>,
    /// Per-tenant load locks, present only while a load is running or awaited (removed by the
    /// last holder, so made-up tenants leave nothing behind).
    pub(super) loading: HashMap<Tenant, Arc<tokio::sync::Mutex<()>>>,
}

impl RoutingCache {
    pub async fn get(&self, pool: &sqlx::PgPool, tenant: Tenant) -> Result<Arc<Tree>> {
        // read BEFORE the rows: a tree loaded after this read is at least this new, so it is never
        // cached under a generation newer than its contents
        let db_generation = store_generation(pool, tenant).await?;
        self.get_or_load(tenant, db_generation, list_routing_rows(pool, tenant))
            .await
    }

    /// [`Self::get`], whose reads the database stops when `budget` is used up. Each read has its own
    /// transaction, so a caller that waits for another's load holds no connection.
    pub async fn get_within(
        &self,
        pool: &sqlx::PgPool,
        tenant: Tenant,
        budget: Budget,
    ) -> Result<Arc<Tree>> {
        let mut tx = begin_within(pool, budget.left()).await?;
        let db_generation = store_generation(&mut *tx, tenant).await?;
        tx.commit().await?;
        self.get_or_load(tenant, db_generation, async {
            let mut tx = begin_within(pool, budget.left()).await?;
            let rows = list_routing_rows(&mut *tx, tenant).await?;
            tx.commit().await?;
            Ok(rows)
        })
        .await
    }

    /// `get` with the database generation and the row load supplied by the caller (`get` passes
    /// `store_generations` and the tenant's `list_routing_rows`). A cached tree is served only when
    /// it was loaded under `db_generation`. On a miss the caller takes the tenant's load lock; if a
    /// load that held it before cached a tree at least as new as `db_generation`, that tree is
    /// served and `load` is never polled. The load holds only that tenant's lock (never the cache
    /// lock); its tree is cached only when non-empty and no `invalidate(tenant)` ran since it began.
    pub async fn get_or_load<F>(
        &self,
        tenant: Tenant,
        db_generation: u64,
        load: F,
    ) -> Result<Arc<Tree>>
    where
        F: std::future::Future<Output = Result<Vec<RoutingRow>>>,
    {
        {
            let state = self.inner.read().await;
            if let Some((at, tree)) = state.trees.get(&tenant)
                && *at == db_generation
            {
                return Ok(Arc::clone(tree));
            }
        }
        let lock = Arc::clone(self.inner.write().await.loading.entry(tenant).or_default());
        let result = {
            let _held = lock.lock().await;
            self.load_locked(tenant, db_generation, load).await
        };
        // the last holder removes the lock: clones are only taken and dropped under the write
        // lock, so once ours is gone a count of 1 (the map's) means no other holder remains
        let mut state = self.inner.write().await;
        drop(lock);
        if state
            .loading
            .get(&tenant)
            .is_some_and(|l| Arc::strong_count(l) == 1)
        {
            state.loading.remove(&tenant);
        }
        result
    }

    /// The miss path of `get_or_load`, run under `tenant`'s load lock.
    async fn load_locked<F>(&self, tenant: Tenant, db_generation: u64, load: F) -> Result<Arc<Tree>>
    where
        F: std::future::Future<Output = Result<Vec<RoutingRow>>>,
    {
        let generation = {
            let state = self.inner.read().await;
            // the load we queued behind cached a tree at least this new: it is current
            if let Some((at, tree)) = state.trees.get(&tenant)
                && *at >= db_generation
            {
                return Ok(Arc::clone(tree));
            }
            state.generations.get(&tenant).copied().unwrap_or(0)
        };
        let tree = Arc::new(Tree::from_rows(load.await?));
        if tree.nodes.is_empty() {
            return Ok(tree);
        }
        let mut state = self.inner.write().await;
        if state.generations.get(&tenant).copied().unwrap_or(0) == generation {
            match state.trees.get(&tenant) {
                // a concurrent load of the same (or a newer) database generation won; it is current
                Some((at, cached)) if *at >= db_generation => return Ok(Arc::clone(cached)),
                _ => {
                    state
                        .trees
                        .insert(tenant, (db_generation, Arc::clone(&tree)));
                    return Ok(tree);
                }
            }
        }
        // invalidated while loading: answer from what was read, but do not cache it
        Ok(tree)
    }

    pub async fn invalidate(&self, tenant: Tenant) {
        let mut state = self.inner.write().await;
        state.trees.remove(&tenant);
        *state.generations.entry(tenant).or_default() += 1;
    }

    /// Tenants with a cached tree (tests and diagnostics).
    pub async fn cached_tenants(&self) -> Vec<Tenant> {
        let mut t: Vec<Tenant> = self.inner.read().await.trees.keys().copied().collect();
        t.sort();
        t
    }
}

/// `tenant`'s store-tree generation (`store_generations`, bumped at commit of every store write;
/// 0 before the first).
pub async fn store_generation<'e, E: sqlx::PgExecutor<'e>>(db: E, tenant: Tenant) -> Result<u64> {
    let g: Option<i64> =
        sqlx::query_scalar("SELECT generation FROM store_generations WHERE tenant = $1")
            .bind(tenant.id())
            .fetch_optional(db)
            .await?;
    Ok(g.map_or(0, |g| u64::try_from(g).unwrap_or(0)))
}
