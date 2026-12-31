use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use uuid::Uuid;

use crate::db::documents::shadow_keys;
use crate::db::platform::{PlatformPack, readable_packs};
use crate::db::search::{
    ChunkFilter, ChunkText, Owners, fetch_chunks, fetch_document_chunks_within,
};
use crate::db::stores::{self, StoreKind};
use crate::db::{begin_within, stopped};
use crate::engine::Engine;
use crate::error::{Result, StrataError};
use crate::expand::{EXPAND_TIMEOUT, ExpansionInfo, expand};
use crate::funnel::Degraded;
use crate::funnel::budget::Budget;
use crate::funnel::retrieve::{Group, Reader, documents_about, own_connections};
use crate::funnel::run::{self, Found, Options};
use crate::funnel::trace::Tracer;
use crate::inference::InferenceHandle;
use crate::ingest::{source_field, valid_topic_key};
use crate::lexical_index::MovedFrom;
use crate::precedence::{DEFAULT_DEDUP_JACCARD, Layer, PrecedenceOpts};
use crate::routing::{RouteMode, RouteParams, Tree, TreeNode, route_with_budget};
use crate::search::{
    DenseGroup, Precedence, Scores, SearchTimings, elapsed_ms, search_groups_ef_with_pool,
};
use crate::tenant::Tenant;

use super::types::{
    ModelTimings, QueryRequest, QueryResponse, QueryResult, RoutingInfo, StageProvider,
    StageProviders, Timings,
};
use super::{
    MAX_BEAM, MAX_FILTER_SOURCE_IDS, MAX_FILTER_SOURCES, MAX_QUERY_CHARS, MAX_QUERY_STORES,
    MAX_QUERY_SUPERSEDES, MAX_TOP_K, RESOLVE_CONCURRENCY,
};

/// Maximum summary passages exposed in a response (matched + bridge separately).
const HIERARCHICAL_CONTEXT_LIMIT: usize = 16;

/// Every node at or below `root` in `tree`, root first; cycle-safe.
pub(super) fn subtree_node_ids(tree: &Tree, root: Uuid) -> Vec<Uuid> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) || !tree.nodes.contains_key(&id) {
            continue;
        }
        out.push(id);
        if let Some(kids) = tree.children.get(&id) {
            stack.extend(kids.iter().copied());
        }
    }
    out
}

/// The leaves at or below `node` (the node itself when it is a leaf), child order preserved.
pub(super) fn descendant_leaf_ids(tree: &Tree, node: Uuid) -> Vec<Uuid> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut stack = vec![node];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(n) = tree.nodes.get(&id) else {
            continue;
        };
        if n.kind == StoreKind::Leaf {
            out.push(id);
        } else if let Some(kids) = tree.children.get(&id) {
            // push in reverse so the sorted child order is visited first
            stack.extend(kids.iter().rev().copied());
        }
    }
    out
}

/// The check for moved documents reads a few rows by their keys; it may not hold up an answer that is
/// ready.
const MOVES_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(1);

/// Where a BM25 index that is behind may still have documents of `leaves`.
pub(super) fn moved_from(tree: &Tree, leaves: &[Uuid]) -> Vec<MovedFrom> {
    leaves
        .iter()
        .filter_map(|leaf| tree.nodes.get(leaf))
        .flat_map(|n| {
            n.filled_from.iter().map(|store| MovedFrom {
                store: *store,
                xid: n.moved_xid,
            })
        })
        .collect()
}

/// The leaves strata made below `node`, which hold what `node` held before it was split.
fn split_leaves(tree: &Tree, node: Uuid) -> Vec<Uuid> {
    let mut out = Vec::new();
    let mut stack = vec![node];
    while let Some(id) = stack.pop() {
        for kid in tree.children.get(&id).into_iter().flatten() {
            match tree.nodes.get(kid) {
                Some(n) if n.managed && n.kind == StoreKind::Leaf => out.push(*kid),
                Some(n) if n.managed => stack.push(*kid),
                _ => {}
            }
        }
    }
    out
}

/// Ancestors of `node` (parent, grandparent, ..., root), cycle-safe.
pub(super) fn ancestor_node_ids(tree: &Tree, node: Uuid) -> Vec<Uuid> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut cur = tree.nodes.get(&node).and_then(|n| n.parent_id);
    while let Some(id) = cur {
        if !seen.insert(id) || !tree.nodes.contains_key(&id) {
            break;
        }
        out.push(id);
        cur = tree.nodes.get(&id).and_then(|n| n.parent_id);
    }
    out
}

pub(super) fn validate(req: &QueryRequest) -> Result<()> {
    if req.query.trim().is_empty() {
        return Err(StrataError::InvalidInput(
            "query must not be empty".to_string(),
        ));
    }
    let chars = req.query.chars().count();
    if chars > MAX_QUERY_CHARS {
        return Err(StrataError::InvalidInput(format!(
            "query must be at most {MAX_QUERY_CHARS} characters, got {chars}"
        )));
    }
    if !(1..=MAX_TOP_K).contains(&req.top_k) {
        return Err(StrataError::InvalidInput(format!(
            "top_k must be between 1 and {MAX_TOP_K}, got {}",
            req.top_k
        )));
    }
    if !(1..=MAX_BEAM).contains(&req.beam) {
        return Err(StrataError::InvalidInput(format!(
            "beam must be between 1 and {MAX_BEAM}, got {}",
            req.beam
        )));
    }
    if let Some(n) = req.max_leaves
        && !(1..=MAX_QUERY_STORES).contains(&n)
    {
        return Err(StrataError::InvalidInput(format!(
            "max_leaves must be between 1 and {MAX_QUERY_STORES}, got {n}"
        )));
    }
    if !req.min_score.is_finite() {
        return Err(StrataError::InvalidInput(
            "min_score must be a finite number".to_string(),
        ));
    }
    if let Some(n) = req.rerank_candidates
        && n == 0
    {
        return Err(StrataError::InvalidInput(
            "rerank_candidates must be at least 1".to_string(),
        ));
    }
    if let Some(n) = req.candidate_pool
        && n == 0
    {
        return Err(StrataError::InvalidInput(
            "candidate_pool must be at least 1".to_string(),
        ));
    }
    if let Some(ef) = req.ef_search
        && !(crate::db::search::MIN_EF_SEARCH..=crate::db::search::MAX_EF_SEARCH).contains(&ef)
    {
        return Err(StrataError::InvalidInput(format!(
            "ef_search must be within [{}, {}], got {ef}",
            crate::db::search::MIN_EF_SEARCH,
            crate::db::search::MAX_EF_SEARCH
        )));
    }
    if let Some(n) = req.exact_scan_max_chunks
        && n > crate::config::MAX_EXACT_SCAN_MAX_CHUNKS
    {
        return Err(StrataError::InvalidInput(format!(
            "exact_scan_max_chunks must be at most {}, got {n}",
            crate::config::MAX_EXACT_SCAN_MAX_CHUNKS
        )));
    }
    if let Some(p) = req.platform_penalty
        && !(0.0..=1.0).contains(&p)
    {
        return Err(StrataError::InvalidInput(format!(
            "platform_penalty must be between 0 and 1, got {p}"
        )));
    }
    if let Some(m) = req.min_rerank_score
        && (!m.is_finite() || !(0.0..=1.0).contains(&m))
    {
        return Err(StrataError::InvalidInput(format!(
            "min_rerank_score must be within [0, 1], got {m}"
        )));
    }
    if let Some(m) = req.platform_min_score
        && !m.is_finite()
    {
        return Err(StrataError::InvalidInput(
            "platform_min_score must be a finite number".to_string(),
        ));
    }
    if let Some(keys) = &req.supersedes {
        if keys.len() > MAX_QUERY_SUPERSEDES {
            return Err(StrataError::InvalidInput(format!(
                "supersedes may name at most {MAX_QUERY_SUPERSEDES} topic keys, got {}",
                keys.len()
            )));
        }
        if let Some(bad) = keys.iter().find(|k| !valid_topic_key(k)) {
            return Err(StrataError::InvalidInput(format!(
                "supersedes: `{bad}` is not a topic key (1-{} chars of [a-z0-9_./-])",
                crate::ingest::MAX_TOPIC_KEY_CHARS
            )));
        }
    }
    let named = [
        req.root_id.is_some(),
        req.root_ids.is_some(),
        req.leaf_ids.is_some(),
    ]
    .into_iter()
    .filter(|n| *n)
    .count();
    if named > 1 {
        return Err(StrataError::InvalidInput(
            "name at most one of root_id, root_ids and leaf_ids".to_string(),
        ));
    }
    for (field, ids) in [("root_ids", &req.root_ids), ("leaf_ids", &req.leaf_ids)] {
        match ids {
            Some(ids) if ids.is_empty() => {
                return Err(StrataError::InvalidInput(format!(
                    "{field} must name at least one store"
                )));
            }
            Some(ids) if ids.len() > MAX_QUERY_STORES => {
                return Err(StrataError::InvalidInput(format!(
                    "{field} may name at most {MAX_QUERY_STORES} stores, got {}",
                    ids.len()
                )));
            }
            _ => {}
        }
    }
    Ok(())
}

/// `ids` without repeats, first occurrence kept.
fn dedup(ids: &[Uuid]) -> Vec<Uuid> {
    let mut seen = HashSet::new();
    ids.iter().copied().filter(|id| seen.insert(*id)).collect()
}

/// Resolves the deployment's rerank budget for one query. Multi-leaf hierarchical routing widens
/// it to `max(rerank_candidates, hierarchical_rerank_candidates)` (capped at
/// `search::MAX_CANDIDATES`); single-leaf, `leaf_ids` and non-hierarchical searches keep
/// `rerank_candidates`. A request's `rerank_candidates` can only lower the resolved budget.
pub(super) fn effective_rerank_candidates(
    configured: usize,
    hierarchical_configured: usize,
    requested: Option<usize>,
    multi_leaf_hierarchical: bool,
) -> usize {
    let deployment = if multi_leaf_hierarchical {
        configured.max(hierarchical_configured)
    } else {
        configured
    }
    .min(crate::search::MAX_CANDIDATES);
    requested.map_or(deployment, |n| n.min(deployment))
}

/// The request's document filters, validated: `source_ids` a non-empty list (at most
/// `MAX_FILTER_SOURCE_IDS`) of valid source ids, `sources` a non-empty list (trimmed, deduplicated,
/// at most `MAX_FILTER_SOURCES` distinct case-sensitive labels), `metadata` a JSON object.
pub(super) fn chunk_filter(req: &QueryRequest) -> Result<ChunkFilter> {
    let source_ids = match &req.source_ids {
        None => None,
        Some(ids) if ids.is_empty() => {
            return Err(StrataError::InvalidInput(
                "source_ids must name at least one source (omit it to search every source)"
                    .to_string(),
            ));
        }
        Some(ids) if ids.len() > MAX_FILTER_SOURCE_IDS => {
            return Err(StrataError::InvalidInput(format!(
                "source_ids may name at most {MAX_FILTER_SOURCE_IDS} sources, got {}",
                ids.len()
            )));
        }
        Some(ids) => Some(
            ids.iter()
                .map(|id| {
                    source_field("source_ids[]", Some(id.clone()))?.ok_or_else(|| {
                        StrataError::InvalidInput("source_ids[] must not be empty".to_string())
                    })
                })
                .collect::<Result<Vec<String>>>()?,
        ),
    };
    let sources = match &req.sources {
        None => None,
        Some(labels) if labels.is_empty() => {
            return Err(StrataError::InvalidInput(
                "sources must name at least one source (omit it to search every source)"
                    .to_string(),
            ));
        }
        Some(labels) => {
            let mut distinct: Vec<String> = Vec::new();
            for label in labels {
                let label = source_field("sources[]", Some(label.clone()))?.ok_or_else(|| {
                    StrataError::InvalidInput("sources[] must not be empty".to_string())
                })?;
                if !distinct.contains(&label) {
                    distinct.push(label);
                }
            }
            if distinct.len() > MAX_FILTER_SOURCES {
                return Err(StrataError::InvalidInput(format!(
                    "sources may name at most {MAX_FILTER_SOURCES} distinct sources, got {}",
                    distinct.len()
                )));
            }
            Some(distinct)
        }
    };
    let metadata = match &req.metadata {
        None => None,
        Some(v @ serde_json::Value::Object(_)) => Some(v.clone()),
        Some(_) => {
            return Err(StrataError::InvalidInput(
                "metadata must be a JSON object".to_string(),
            ));
        }
    };
    Ok(ChunkFilter {
        source_ids,
        sources,
        metadata,
        // The fill loop fills this per extra pass; a request never excludes chunks itself.
        exclude_chunks: Vec::new(),
    })
}

/// The store a query starts from, in `tree`: `root_id` (404 when it is not in the tree), else the
/// tenant's only root. More than one root and no `root_id` is 409 `ambiguous_root` (D90): each
/// root is a tree of its own (D83), so which one to search is the caller's choice. `None`: the
/// tenant has no store at all.
pub(crate) fn start_store(
    tree: &crate::routing::Tree,
    root_id: Option<Uuid>,
) -> Result<Option<Uuid>> {
    match (root_id, tree.root) {
        (Some(id), _) if tree.nodes.contains_key(&id) => Ok(Some(id)),
        (Some(id), _) => Err(StrataError::NotFound(format!("store {id}"))),
        (None, Some(_)) if tree.root_count > 1 => Err(ambiguous_root(tree.root_count)),
        (None, root) => Ok(root),
    }
}

/// 409 `ambiguous_root` for a tenant holding `roots` root stores.
pub(crate) fn ambiguous_root(roots: usize) -> StrataError {
    StrataError::AmbiguousRoot(format!(
        "this tenant has {roots} root stores; name what to search with root_id, root_ids or leaf_ids"
    ))
}

/// The stores one query may read (spec platform-knowledge §5): THE predicate for "which stores
/// may this caller search". Always the caller's own tree; with platform knowledge on and a request
/// naming a store outside that tree, also the subtrees of the packs `db::platform::readable_packs`
/// grants the caller (published, not excluded; retired packs stay readable for their pins). This
/// is the only place cross-owner reads are granted: search SQL then filters on `Owners` AND this
/// authorised set. Own and platform stores never overlap (a store has one tenant). The platform
/// owner reads its packs as its own tree (`tenant` layer): it curates them, nothing outranks them.
pub(crate) struct Readable {
    pub(super) own: Arc<Tree>,
    pub(super) platform: Option<PlatformStores>,
}

/// The platform stores granted to one query.
pub(super) struct PlatformStores {
    owner: Tenant,
    /// The platform owner's whole tree (routing within a pack never leaves the pack's subtree).
    tree: Arc<Tree>,
    packs: Vec<PlatformPack>,
    /// Every store in a granted pack's subtree → its pack, as an index into `packs`.
    pack_of: HashMap<Uuid, usize>,
}

impl PlatformStores {
    pub(super) fn new(owner: Tenant, tree: Arc<Tree>, packs: Vec<PlatformPack>) -> Self {
        let mut pack_of = HashMap::new();
        for (i, pack) in packs.iter().enumerate() {
            let mut stack = vec![pack.root_id];
            while let Some(id) = stack.pop() {
                // a root missing from the tree (deleted meanwhile) grants nothing; the insert
                // doubles as the cycle guard
                if !tree.nodes.contains_key(&id) || pack_of.insert(id, i).is_some() {
                    continue;
                }
                if let Some(kids) = tree.children.get(&id) {
                    stack.extend(kids.iter().copied());
                }
            }
        }
        PlatformStores {
            owner,
            tree,
            packs,
            pack_of,
        }
    }
}

impl Readable {
    /// The caller's own tree only (platform knowledge off, or nothing outside it named).
    #[cfg(test)]
    pub(super) fn own(tree: Arc<Tree>) -> Self {
        Readable {
            own: tree,
            platform: None,
        }
    }

    /// The layer of `id` when the caller may read it; `None` = not readable (404).
    pub(super) fn layer(&self, id: Uuid) -> Option<Layer> {
        if self.own.nodes.contains_key(&id) {
            return Some(Layer::Tenant);
        }
        self.platform
            .as_ref()
            .filter(|p| p.pack_of.contains_key(&id))
            .map(|_| Layer::Platform)
    }

    fn node(&self, id: Uuid) -> Option<&TreeNode> {
        match self.layer(id)? {
            Layer::Tenant => self.own.nodes.get(&id),
            Layer::Platform => self.platform.as_ref()?.tree.nodes.get(&id),
        }
    }

    /// The tree a store of `layer` routes in.
    fn tree(&self, layer: Layer) -> &Tree {
        match (layer, &self.platform) {
            (Layer::Platform, Some(p)) => &p.tree,
            _ => &self.own,
        }
    }

    /// The tree a readable store `id` sits in (the caller's for an unknown id).
    fn tree_of(&self, id: Uuid) -> &Tree {
        self.tree(self.layer(id).unwrap_or(Layer::Tenant))
    }

    /// The moves (`Tree::moves`) of every tree in it, by tenant.
    fn moves(&self, tenant: Tenant) -> Vec<(Uuid, i64)> {
        let platform = self.platform.as_ref();
        std::iter::once((tenant.id(), self.own.moves))
            .chain(platform.map(|p| (p.owner.id(), p.tree.moves)))
            .collect()
    }

    /// The platform owner when platform stores were granted to this query.
    fn platform_owner(&self) -> Option<Tenant> {
        self.platform.as_ref().map(|p| p.owner)
    }

    /// Whose providers embed for `id`: the platform owner for a platform store, else the caller.
    pub(super) fn provider_owner(&self, id: Uuid, caller: Tenant) -> Tenant {
        match (self.layer(id), &self.platform) {
            (Some(Layer::Platform), Some(p)) => p.owner,
            _ => caller,
        }
    }

    /// The pack a platform store belongs to.
    pub(super) fn pack(&self, id: Uuid) -> Option<&PlatformPack> {
        let p = self.platform.as_ref()?;
        p.pack_of.get(&id).map(|i| &p.packs[*i])
    }

    /// `QueryResult::store_path`: the caller's tree path for its own store; for a platform store,
    /// the pack key, then the path within the platform tree from the pack's root (the key names
    /// the pack in a citation, the root's own name is the curator's).
    pub(super) fn store_path(&self, id: Uuid) -> Vec<String> {
        match self.pack(id) {
            Some(pack) => {
                let mut path = vec![pack.key.clone()];
                path.extend(self.tree(Layer::Platform).path(id));
                path
            }
            None => self.own.path(id),
        }
    }
}

/// The leaves among `ids` the caller may read (`Readable`), deduplicated, in request order; any
/// other id fails the whole request (never silently dropped). Another tenant's store, a store of
/// a pack the caller is not granted (draft, excluded) or an unknown id is 404, as everywhere (it
/// does not exist for the caller). A leaf that was split since the caller learnt its id stands for
/// its present leaves; any other router is 400.
pub(crate) fn readable_leaves(r: &Readable, ids: &[Uuid]) -> Result<Vec<Uuid>> {
    let mut leaves = Vec::with_capacity(ids.len());
    for id in dedup(ids) {
        match r.node(id) {
            None => return Err(StrataError::NotFound(format!("store {id}"))),
            Some(node) if node.kind == StoreKind::Leaf => leaves.push(id),
            Some(_) => {
                let parts = split_leaves(r.tree_of(id), id);
                if parts.is_empty() {
                    return Err(StrataError::InvalidInput(format!(
                        "leaf_ids: store {id} is a router, not a leaf"
                    )));
                }
                leaves.extend(parts);
            }
        }
    }
    Ok(dedup(&leaves))
}

/// What one query searches, resolved against the caller's tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Targets {
    /// Route from each store (`root_id` / `root_ids` / the only root).
    Roots(Vec<Uuid>),
    /// Search exactly these leaves (`leaf_ids`).
    Leaves(Vec<Uuid>),
}

impl Targets {
    fn stores(&self) -> &[Uuid] {
        match self {
            Targets::Roots(ids) | Targets::Leaves(ids) => ids.as_slice(),
        }
    }
}

/// The request's targets among the readable stores (`req` validated). `None`: no store named and
/// the tenant has none (an empty tree answers 200 with no results). Without a named store only
/// the caller's own tree is searched.
pub(super) fn targets(r: &Readable, req: &QueryRequest) -> Result<Option<Targets>> {
    if let Some(ids) = &req.leaf_ids {
        return Ok(Some(Targets::Leaves(readable_leaves(r, ids)?)));
    }
    if let Some(ids) = &req.root_ids {
        let ids = dedup(ids);
        if let Some(id) = ids.iter().find(|id| r.layer(**id).is_none()) {
            return Err(StrataError::NotFound(format!("store {id}")));
        }
        // An explicit list naming only the caller's own tree still layers in every granted
        // platform pack when platform knowledge is on; a list naming a platform root stays
        // exact (the caller is targeting packs directly).
        if ids.iter().any(|id| r.layer(*id) == Some(Layer::Platform)) {
            return Ok(Some(Targets::Roots(ids)));
        }
        return Ok(Some(Targets::Roots(with_platform_roots(r, ids))));
    }
    if let Some(id) = req.root_id
        && r.layer(id) == Some(Layer::Platform)
    {
        return Ok(Some(Targets::Roots(vec![id])));
    }
    let Some(own) = start_store(&r.own, req.root_id)? else {
        let packs = pack_roots(r);
        return Ok((!packs.is_empty()).then_some(Targets::Roots(packs)));
    };
    Ok(Some(Targets::Roots(with_platform_roots(r, vec![own]))))
}

/// Every readable platform pack's root, in pack order (key, then version).
fn pack_roots(r: &Readable) -> Vec<Uuid> {
    r.platform
        .as_ref()
        .map(|p| p.packs.iter().map(|pack| pack.root_id).collect())
        .unwrap_or_default()
}

/// `roots` with every granted platform pack root appended (deduplicated). The caller's own roots
/// stay first so `query_start` picks the caller's providers for rerank/chat.
fn with_platform_roots(r: &Readable, mut roots: Vec<Uuid>) -> Vec<Uuid> {
    for root in pack_roots(r) {
        if !roots.contains(&root) {
            roots.push(root);
        }
    }
    roots
}

/// The target stores that share one provider owner and embedding model, and the providers that
/// embed for them (the platform owner's for platform stores, spec platform-knowledge §7).
struct ModelGroup {
    model: String,
    owner: Tenant,
    inf: InferenceHandle,
}

/// A response without results. `mode_used` as in [`RoutingInfo`].
fn no_results(mode_used: Option<RouteMode>) -> QueryResponse {
    QueryResponse {
        results: Vec::new(),
        routing: RoutingInfo {
            mode_used,
            leaves: Vec::new(),
            laya_consulted: false,
            laya_fallback: None,
            summary_hits: Vec::new(),
            bridge: Vec::new(),
        },
        timings_ms: Timings::default(),
        providers: StageProviders::default(),
        timings_by_model: Vec::new(),
        expansion: None,
        degraded: Vec::new(),
        trace: None,
    }
}

/// One result: `chunk`, labelled for the caller.
fn result_row(r: &Readable, layer: Layer, chunk: ChunkText, scores: Scores) -> QueryResult {
    QueryResult {
        chunk_id: chunk.chunk_id,
        document_id: chunk.document_id,
        store_path: r.store_path(chunk.store_id),
        layer,
        pack: (layer == Layer::Platform)
            .then(|| r.pack(chunk.store_id))
            .flatten()
            .map(|p| format!("{}@{}", p.key, p.version)),
        ord: chunk.ord,
        text: chunk.text,
        page_start: chunk.page_start,
        page_end: chunk.page_end,
        source: chunk.source,
        title: chunk.title,
        scores,
        source_id: chunk.source_id,
        source_run: chunk.source_run,
        metadata: chunk.metadata,
    }
}

/// The leaves a funnel request may search and how.
struct FunnelScope {
    groups: Vec<Group>,
    inf: InferenceHandle,
    filter: ChunkFilter,
    replaced: HashSet<Uuid>,
}

/// `read`, or after `limit` an error that names it.
pub(crate) async fn in_time<T>(
    limit: std::time::Duration,
    what: &str,
    read: impl Future<Output = Result<T>>,
) -> Result<T> {
    match tokio::time::timeout(limit, read).await {
        Ok(Err(err)) if !stopped(&err) => Err(err),
        Ok(Ok(found)) => Ok(found),
        _ => Err(StrataError::Upstream {
            service: "database",
            message: format!("{what} took too long"),
        }),
    }
}

/// The documents the funnel found for one request, and what a response needs to show them.
pub(crate) struct FunnelRun {
    readable: Readable,
    pub(crate) owners: Owners,
    pub(crate) found: Found,
    pub(crate) resp: QueryResponse,
}

impl FunnelRun {
    /// `chunk` as a result; `score` is the cross-encoder's for the text it holds.
    pub(crate) fn row(&self, chunk: ChunkText, score: Option<f32>) -> QueryResult {
        let layer = self.owners.layer_of(chunk.owner);
        let scores = Scores {
            dense: None,
            lexical: None,
            rerank: score,
        };
        result_row(&self.readable, layer, chunk, scores)
    }
}

impl Engine {
    /// The stores `tenant` may read for `req` (see [`Readable`]): its own tree, plus the granted
    /// platform packs whenever platform knowledge is on. The packs are resolved for every query
    /// (not only when the request names a foreign store) so a plan can include both layers by
    /// default; an explicit leaf set still searches exactly what it names. With a `budget` the
    /// database stops every read when it is used up.
    pub(crate) async fn readable(
        &self,
        tenant: Tenant,
        _req: &QueryRequest,
        budget: Option<Budget>,
    ) -> Result<Readable> {
        let own = self.tree(tenant, budget).await?;
        let platform = match self.cfg.platform_owner {
            Some(owner) if owner != tenant => {
                // the platform owner's tree is cached and invalidated like any tenant's
                let tree = self.tree(owner, budget).await?;
                let packs = match budget {
                    Some(budget) => {
                        let mut tx = begin_within(&self.pool, budget.left()).await?;
                        let packs = readable_packs(&mut *tx, owner, tenant).await?;
                        tx.commit().await?;
                        packs
                    }
                    None => readable_packs(&self.pool, owner, tenant).await?,
                };
                Some(PlatformStores::new(owner, tree, packs))
            }
            _ => None,
        };
        Ok(Readable { own, platform })
    }

    async fn tree(&self, tenant: Tenant, budget: Option<Budget>) -> Result<Arc<Tree>> {
        match budget {
            Some(budget) => self.cache.get_within(&self.pool, tenant, budget).await,
            None => self.cache.get(&self.pool, tenant).await,
        }
    }

    /// Whether a split or merge moved documents out of the leaves that a search has read, so that it
    /// may have missed them: it chose its leaves on `searched`, before the move, and read them after.
    /// Costs one read of one row by its key (two rows with platform knowledge). Only after a move the
    /// searched leaves are looked at too, because one elsewhere in the tenant does not matter. What
    /// cannot be read counts as moved.
    async fn moved_since(&self, tenant: Tenant, searched: &Readable, resp: &QueryResponse) -> bool {
        let counts = searched.moves(tenant);
        let tenants: Vec<Uuid> = counts.iter().map(|(tenant, _)| *tenant).collect();
        let before: i64 = counts.iter().map(|(_, moves)| moves).sum();
        let look = async {
            Ok::<_, StrataError>(
                stores::moves(&self.pool, &tenants).await? != before
                    && stores::moved_since(&self.pool, &resp.routing.leaves, &counts).await?,
            )
        };
        match tokio::time::timeout(MOVES_TIMEOUT, look).await {
            Ok(Ok(moved)) => moved,
            _ => true,
        }
    }

    /// The providers that embed the question for target `store`: the caller's (its nearest store
    /// binding, else its own), or for a platform store the platform owner's, metered to the caller
    /// and funded by the platform (`Engine::platform_inference_for`).
    async fn target_inference(
        &self,
        tenant: Tenant,
        r: &Readable,
        store: Uuid,
    ) -> Result<InferenceHandle> {
        match (r.layer(store), r.platform_owner()) {
            (Some(Layer::Platform), Some(owner)) => {
                self.platform_inference_for(tenant, owner, store).await
            }
            _ => self.inference_for(tenant, Some(store)).await,
        }
    }

    /// The store whose providers serve a query's single-provider stages (rerank; chat for `ask`
    /// and `expand`): the first of the caller's own stores it names, else the tenant's only root
    /// (see [`start_store`]); `None` (the tenant's providers) when it names platform stores only:
    /// rerank and chat are always the caller's. Fails as the query would on an unknown, forbidden
    /// or ambiguous target.
    pub async fn query_start(&self, tenant: Tenant, req: &QueryRequest) -> Result<Option<Uuid>> {
        validate(req)?;
        let r = self.readable(tenant, req, None).await?;
        Ok(targets(&r, req)?.and_then(|t| {
            t.stores()
                .iter()
                .copied()
                .find(|s| r.layer(*s) == Some(Layer::Tenant))
        }))
    }

    /// `stores` grouped by provider owner and embedding model, and per store the index of its group.
    async fn model_groups(
        &self,
        tenant: Tenant,
        r: &Readable,
        stores: &[Uuid],
    ) -> Result<(Vec<ModelGroup>, Vec<usize>)> {
        // Each target's providers (its nearest store binding, else the tenant's; a platform store's
        // through the platform owner's lineage) embed the query for it; a store embedded by
        // another model than its provider would be compared in the wrong vector space. Targets
        // sharing a provider owner and a model share one embedding of the question.
        // Resolution can hit the database, so at most RESOLVE_CONCURRENCY run at once (a 256-leaf
        // request must not drain the pool); chunks keep the targets' order. (Not a `buffered`
        // stream: its closure makes this future fail the higher-ranked `Send` check of callers
        // that spawn it.)
        let mut handles: Vec<InferenceHandle> = Vec::with_capacity(stores.len());
        for chunk in stores.chunks(RESOLVE_CONCURRENCY) {
            handles.extend(
                futures_util::future::try_join_all(
                    chunk.iter().map(|s| self.target_inference(tenant, r, *s)),
                )
                .await?,
            );
        }
        let mut groups: Vec<ModelGroup> = Vec::new();
        let mut group_of: Vec<usize> = Vec::with_capacity(stores.len());
        for (store, inf) in stores.iter().zip(handles) {
            let model = inf.embed_model_id()?.to_string();
            r.tree_of(*store).check_embed_model(*store, &model)?;
            let owner = r.provider_owner(*store, tenant);
            let g = match groups
                .iter()
                .position(|g| g.owner == owner && g.model == model)
            {
                Some(g) => g,
                None => {
                    groups.push(ModelGroup { model, owner, inf });
                    groups.len() - 1
                }
            };
            group_of.push(g);
        }
        Ok((groups, group_of))
    }

    /// The providers of a query's single-provider stages (rerank and chat).
    async fn serving_inference(
        &self,
        tenant: Tenant,
        r: &Readable,
        stores: &[Uuid],
        groups: &[ModelGroup],
    ) -> Result<InferenceHandle> {
        // the first target's providers rerank and expand (groups[0] holds target 0) when it is
        // the caller's own; rerank and chat are never the platform's, so with a platform store
        // first, the caller's first own target's (or its own) providers serve them
        if r.layer(stores[0]) == Some(Layer::Platform) {
            let first_own = stores
                .iter()
                .copied()
                .find(|s| r.layer(*s) == Some(Layer::Tenant));
            self.inference_for(tenant, first_own).await
        } else {
            Ok(groups[0].inf.clone())
        }
    }

    /// The topics on which the caller's knowledge replaces the platform's (spec platform-knowledge
    /// §6): the stored `supersedes` of its documents in the searched leaves plus the request's.
    /// `None` when no platform leaf is searched. With a `budget` the database stops the read when it
    /// is used up.
    async fn shadow_topics(
        &self,
        tenant: Tenant,
        r: &Readable,
        req: &QueryRequest,
        leaves: &[Uuid],
        budget: Option<Budget>,
    ) -> Result<Option<HashSet<String>>> {
        if !leaves.iter().any(|l| r.layer(*l) == Some(Layer::Platform)) {
            return Ok(None);
        }
        let own_leaves: Vec<Uuid> = leaves
            .iter()
            .copied()
            .filter(|l| r.layer(*l) == Some(Layer::Tenant))
            .collect();
        let keys = match budget {
            Some(budget) => {
                let mut tx = begin_within(&self.pool, budget.left()).await?;
                let keys = shadow_keys(&mut *tx, tenant, &own_leaves).await?;
                tx.commit().await?;
                keys
            }
            None => shadow_keys(&self.pool, tenant, &own_leaves).await?,
        };
        let mut shadow: HashSet<String> = keys.into_iter().collect();
        shadow.extend(req.supersedes.iter().flatten().cloned());
        Ok(Some(shadow))
    }

    /// [`Self::query`] through the document funnel (`STRATA_FUNNEL`): one row per document, with the
    /// chunk that holds its best passage and that passage's score.
    async fn funnel_query(&self, tenant: Tenant, req: &QueryRequest) -> Result<QueryResponse> {
        let started = Instant::now();
        let mut tracer = Tracer::new(req.trace);
        // the route answers 408 after this time, so the funnel must be done before
        let timeout = std::time::Duration::from_millis(self.cfg.request_timeout_ms);
        let budget = Budget::within_request(timeout);
        let run = self.funnel(tenant, req, budget, &mut tracer).await?;
        let rows = self.best_rows(&run, req.top_k, budget);
        let results = in_time(budget.result(), "reading the results", rows).await?;
        let mut resp = run.resp;
        resp.results = results;
        resp.trace = tracer.finish();
        resp.timings_ms.total = elapsed_ms(started);
        Ok(resp)
    }

    /// [`Self::funnel_once`], and once more when documents moved under it and the time that is left
    /// is enough for another round like the first. The budget runs on, so both rounds together
    /// never take longer than one may.
    pub(crate) async fn funnel(
        &self,
        tenant: Tenant,
        req: &QueryRequest,
        budget: Budget,
        tracer: &mut Tracer,
    ) -> Result<FunnelRun> {
        let started = Instant::now();
        let mut run = self.funnel_once(tenant, req, budget, tracer).await?;
        if !self.moved_since(tenant, &run.readable, &run.resp).await {
            return Ok(run);
        }
        if budget.left() > started.elapsed() {
            let mut second = Tracer::new(req.trace);
            // the first answer is worth more than the error of the second round
            if let Ok(again) = self.funnel_once(tenant, req, budget, &mut second).await {
                *tracer = second;
                run = again;
                if !self.moved_since(tenant, &run.readable, &run.resp).await {
                    return Ok(run);
                }
            }
        }
        run.resp.degraded.push(Degraded::moved());
        Ok(run)
    }

    /// Runs the funnel over every leaf below the request's targets. The response lacks its results,
    /// trace and total time, which depend on what the caller does with the documents.
    ///
    /// Of the request, the targets, the document filters, the platform rules, `top_k` and `trace`
    /// apply. What tunes the other path (`route_mode`, `beam`, `max_leaves`, `min_score`, `expand`,
    /// `llm_rerank`, `research`, `graph`, `max_chunks_per_document` and the candidate and index
    /// knobs) does not. Neither does `min_rerank_score`: it was set for scores of whole chunks, and
    /// a passage of 60 tokens scores differently.
    async fn funnel_once(
        &self,
        tenant: Tenant,
        req: &QueryRequest,
        budget: Budget,
        tracer: &mut Tracer,
    ) -> Result<FunnelRun> {
        let scope = self.funnel_scope(tenant, req, budget);
        let (mut run, scope) = in_time(budget.left(), "reading the stores", scope).await?;
        let Some(scope) = scope else {
            return Ok(run);
        };
        let reader = Reader {
            engine: self,
            caller: tenant,
            owners: run.owners,
            groups: scope.groups,
            filter: scope.filter,
            replaced: scope.replaced,
            budget,
            connections: own_connections(),
        };
        let options = Options {
            limits: self.cfg.funnel_limits,
            concurrency: self.cfg.rerank_batch_concurrency,
            platform_penalty: req.platform_penalty.unwrap_or(self.cfg.platform_penalty),
            platform_min_score: req.platform_min_score,
        };
        run.found = run::run(&reader, &scope.inf, req.query.trim(), &options, tracer).await?;
        run.resp.timings_ms = run.found.timings;
        run.resp.degraded = run.found.degraded.clone();
        Ok(run)
    }

    /// What the funnel searches for this request; `None` when there is no leaf to search.
    async fn funnel_scope(
        &self,
        tenant: Tenant,
        req: &QueryRequest,
        budget: Budget,
    ) -> Result<(FunnelRun, Option<FunnelScope>)> {
        validate(req)?;
        let filter = chunk_filter(req)?;
        let readable = self.readable(tenant, req, Some(budget)).await?;
        let owners = Owners {
            caller: tenant,
            platform: readable.platform_owner(),
        };
        let targets = targets(&readable, req)?;
        let mut run = FunnelRun {
            resp: no_results(match targets {
                Some(Targets::Leaves(_)) => None,
                _ => Some(RouteMode::Flat),
            }),
            readable,
            owners,
            found: Found::default(),
        };
        let Some(targets) = targets else {
            return Ok((run, None));
        };
        let r = &run.readable;
        let stores = targets.stores();
        let (groups, group_of) = self.model_groups(tenant, r, stores).await?;
        let inf = self.serving_inference(tenant, r, stores, &groups).await?;
        run.resp.providers = StageProviders {
            embed: groups[0].inf.embed_provider().map(StageProvider::from),
            chat: inf.chat_provider().map(StageProvider::from),
            ..StageProviders::of(&inf)
        };

        let mut groups: Vec<Group> = groups
            .into_iter()
            .map(|g| Group {
                model: g.model,
                owner: g.owner,
                inf: g.inf,
                leaves: Vec::new(),
                moved_from: Vec::new(),
            })
            .collect();
        let mut seen: HashSet<Uuid> = HashSet::new();
        for (store, group) in stores.iter().zip(group_of) {
            for leaf in descendant_leaf_ids(r.tree_of(*store), *store) {
                if seen.insert(leaf) {
                    groups[group].leaves.push(leaf);
                    let origins = moved_from(r.tree_of(*store), &[leaf]);
                    groups[group].moved_from.extend(origins);
                    run.resp.routing.leaves.push(leaf);
                }
            }
        }
        groups.retain(|g| !g.leaves.is_empty());
        if groups.is_empty() {
            return Ok((run, None));
        }

        let leaves = &run.resp.routing.leaves;
        let topics = self
            .shadow_topics(tenant, r, req, leaves, Some(budget))
            .await?;
        let replaced = match (owners.platform, topics) {
            (Some(owner), Some(topics)) => {
                let topics: Vec<String> = topics.into_iter().collect();
                documents_about(&self.pool, owner, leaves, &topics, budget.left()).await?
            }
            _ => HashSet::new(),
        };
        let scope = FunnelScope {
            groups,
            inf,
            filter,
            replaced,
        };
        Ok((run, Some(scope)))
    }

    /// The first `top_k` documents of `run`, each as its best chunk.
    async fn best_rows(
        &self,
        run: &FunnelRun,
        top_k: usize,
        budget: Budget,
    ) -> Result<Vec<QueryResult>> {
        let documents: Vec<Uuid> = run
            .found
            .ranked
            .iter()
            .take(top_k)
            .map(|d| d.document)
            .collect();
        let best: Vec<(Option<Uuid>, Option<f32>)> =
            documents.iter().map(|d| run.found.best_chunk(*d)).collect();
        let chunks: Vec<Uuid> = best.iter().filter_map(|(chunk, _)| *chunk).collect();
        let mut tx = begin_within(&self.pool, budget.result()).await?;
        let found = fetch_chunks(&mut *tx, run.owners, &chunks).await?;
        tx.commit().await?;
        let mut rows: HashMap<Uuid, ChunkText> = found
            .into_iter()
            .map(|chunk| (chunk.document_id, chunk))
            .collect();
        // found by its title and then neither read nor scored: its beginning speaks for it
        let without: Vec<Uuid> = documents
            .iter()
            .copied()
            .filter(|d| !rows.contains_key(d))
            .collect();
        let within = budget.result();
        for chunk in fetch_document_chunks_within(&self.pool, run.owners, &without, within).await? {
            rows.entry(chunk.document_id).or_insert(chunk);
        }
        Ok(documents
            .iter()
            .zip(best)
            .filter_map(|(document, (_, score))| Some(run.row(rows.remove(document)?, score)))
            .collect())
    }

    /// Searches what `tenant` may read (`Readable`): from `root_id` / `root_ids` / `leaf_ids`,
    /// which must be its stores or stores of platform packs granted to it (anything else is 404),
    /// or from its only root (several roots: 409 `ambiguous_root`).
    pub async fn query(&self, tenant: Tenant, req: &QueryRequest) -> Result<QueryResponse> {
        if self.cfg.funnel {
            return self.funnel_query(tenant, req).await;
        }
        let started = Instant::now();
        let (mut resp, searched) = self.query_once(tenant, req).await?;
        if !self.moved_since(tenant, &searched, &resp).await {
            return Ok(resp);
        }
        // Once more, when the request's time allows for another round like the first.
        let limit = std::time::Duration::from_millis(self.cfg.request_timeout_ms) * 9 / 10;
        let left = limit.saturating_sub(started.elapsed());
        if left > started.elapsed()
            && let Ok(Ok((again, searched))) =
                tokio::time::timeout(left, self.query_once(tenant, req)).await
        {
            resp = again;
            resp.timings_ms.total = elapsed_ms(started);
            if !self.moved_since(tenant, &searched, &resp).await {
                return Ok(resp);
            }
        }
        resp.degraded.push(Degraded::moved());
        Ok(resp)
    }

    /// One search without the funnel, and the stores it was planned on.
    async fn query_once(
        &self,
        tenant: Tenant,
        req: &QueryRequest,
    ) -> Result<(QueryResponse, Readable)> {
        let t_total = Instant::now();
        validate(req)?;
        let filter = chunk_filter(req)?;
        let text = req.query.trim();

        let r = self.readable(tenant, req, None).await?;
        let targets = match targets(&r, req)? {
            Some(targets) => targets,
            // empty tree: 200 with no results (Review Focus #3)
            None => {
                let mut empty = no_results(Some(req.route_mode));
                empty.timings_ms.total = elapsed_ms(t_total);
                return Ok((empty, r));
            }
        };
        let stores = targets.stores();

        let (groups, group_of) = self.model_groups(tenant, &r, stores).await?;
        let inf = self.serving_inference(tenant, &r, stores, &groups).await?;
        // expansion needs a chat provider: none configured (or an unusable registration) is the
        // caller's error, not a silent degrade (a configured provider that fails or is slow still
        // degrades, below)
        if req.expand || req.llm_rerank || req.research {
            inf.require_chat()?;
        }
        let mut providers = StageProviders::of(&inf);
        // the embed stage names the first target's provider (the platform's for a platform target)
        providers.embed = groups[0].inf.embed_provider().map(StageProvider::from);
        if req.expand {
            providers.chat = inf.chat_provider().map(StageProvider::from);
        }

        // The chat call overlaps the question's embeddings (one per model, concurrently); its
        // variants are embedded after, in every model.
        let t = Instant::now();
        let (embedded, expansion) = tokio::join!(
            futures_util::future::try_join_all(groups.iter().map(|g| async move {
                let t = Instant::now();
                let (v, cached) = self
                    .query_cache
                    .embed_one_for(tenant, g.owner, &g.inf, text)
                    .await?;
                Ok::<_, StrataError>((v, cached, elapsed_ms(t)))
            })),
            async {
                if !req.expand {
                    return None;
                }
                let t = Instant::now();
                // bounded: a slow chat provider degrades the query instead of holding it
                let outcome = match tokio::time::timeout(EXPAND_TIMEOUT, expand(&inf, text)).await {
                    Ok(outcome) => outcome,
                    Err(_) => Err(StrataError::GenerationUnavailable(format!(
                        "expansion timed out after {} s",
                        EXPAND_TIMEOUT.as_secs()
                    ))),
                };
                Some((outcome, elapsed_ms(t)))
            }
        );
        let embedded = embedded?;
        if let Some(p) = providers.embed.as_mut() {
            p.cached = embedded.iter().all(|(_, cached, _)| *cached);
        }
        let embed_ms: Vec<u64> = embedded.iter().map(|(_, _, ms)| *ms).collect();
        let mut q_vecs: Vec<Vec<Vec<f32>>> =
            embedded.into_iter().map(|(v, _, _)| vec![v]).collect();
        let mut lexical_queries: Vec<String> = Vec::new();
        let mut research_queries: Vec<String> = Vec::new();
        let expansion = match expansion {
            None => None,
            Some((Ok(e), ms)) => {
                lexical_queries = e.rewrites.clone();
                // Dense search embeds the HyDE excerpt and all keyword rewrites: a rewrite that
                // names the document's own vocabulary lands the gold chunk at dense rank 1 where
                // the paraphrased question alone ranks it thousands deep.
                let dense_texts = e.variants();
                let variants = futures_util::future::try_join_all(groups.iter().map(|g| {
                    self.query_cache
                        .embed_queries_for(tenant, g.owner, &g.inf, dense_texts.clone())
                }))
                .await?;
                for (vecs, more) in q_vecs.iter_mut().zip(variants) {
                    vecs.extend(more);
                }
                Some(ExpansionInfo {
                    hyde_passage: Some(e.hyde_passage.clone()),
                    hyde_passages: e.hyde_passages(),
                    rewrites: e.rewrites,
                    fallback: None,
                    ms,
                })
            }
            // degraded, not failed: the question alone still answers (same contract as laya_fallback)
            Some((Err(err), ms)) => {
                tracing::warn!(error = %err, "query expansion failed; searching with the question alone");
                Some(ExpansionInfo {
                    hyde_passage: None,
                    hyde_passages: Vec::new(),
                    rewrites: Vec::new(),
                    fallback: Some(err.to_string()),
                    ms,
                })
            }
        };
        let embed = elapsed_ms(t);

        // The leaves to search, per model group: routed under each root (concurrently, each with
        // its own model's vector), or exactly the named leaves. A leaf reached twice counts once.
        let t = Instant::now();
        let mut group_leaves: Vec<Vec<Uuid>> = vec![Vec::new(); groups.len()];
        let mut leaves: Vec<Uuid> = Vec::new();
        let mut seen: HashSet<Uuid> = HashSet::new();
        let owners = Owners {
            caller: tenant,
            platform: r.platform_owner(),
        };
        let mut routing = RoutingInfo {
            mode_used: None,
            leaves: Vec::new(),
            laya_consulted: false,
            laya_fallback: None,
            summary_hits: Vec::new(),
            bridge: Vec::new(),
        };
        match &targets {
            Targets::Leaves(ids) => {
                for (i, leaf) in ids.iter().enumerate() {
                    if seen.insert(*leaf) {
                        group_leaves[group_of[i]].push(*leaf);
                        leaves.push(*leaf);
                    }
                }
            }
            Targets::Roots(roots) => {
                let params = RouteParams {
                    mode: req.route_mode,
                    beam: req.beam,
                    min_score: req.min_score,
                };
                let budget = std::time::Duration::from_millis(self.cfg.laya_query_budget_ms);
                let r_ref: &Readable = &r;
                if req.route_mode == RouteMode::Hierarchical {
                    routing.mode_used = Some(RouteMode::Hierarchical);
                    for (i, root) in roots.iter().enumerate() {
                        let group = group_of[i];
                        let choice = self
                            .choose_leaves(super::leaves::Scope {
                                tenant,
                                owners,
                                tree: r_ref.tree_of(*root),
                                root: *root,
                                own: r_ref.layer(*root) == Some(Layer::Tenant),
                                model: groups[group].model.as_str(),
                                q_vecs: &q_vecs[group],
                                question: text,
                                rewrites: &lexical_queries,
                                filter: &filter,
                                ef_search: req.ef_search.map_or(self.cfg.hnsw_ef_search, |n| {
                                    n.min(self.cfg.hnsw_ef_search)
                                }),
                                max_leaves: req
                                    .max_leaves
                                    .unwrap_or(super::leaves::DEFAULT_MAX_LEAVES)
                                    .min(MAX_QUERY_STORES),
                                beam: req.beam,
                                min_score: req.min_score,
                            })
                            .await?;
                        routing.laya_consulted |= choice.laya_consulted;
                        if routing.laya_fallback.is_none() {
                            routing.laya_fallback = choice.laya_fallback;
                        }
                        for (shown, found) in [
                            (&mut routing.summary_hits, choice.summary_hits),
                            (&mut routing.bridge, choice.bridge),
                        ] {
                            let room = HIERARCHICAL_CONTEXT_LIMIT.saturating_sub(shown.len());
                            shown.extend(found.into_iter().take(room));
                        }
                        for leaf in choice.leaves {
                            if seen.insert(leaf) {
                                group_leaves[group].push(leaf);
                                leaves.push(leaf);
                            }
                        }
                    }
                } else {
                    let outcomes = futures_util::future::join_all(roots.iter().enumerate().map(
                        |(i, root)| {
                            // a platform root routes in the platform tree, below the root only: it
                            // never leaves its pack
                            route_with_budget(
                                r_ref.tree_of(*root),
                                *root,
                                &q_vecs[group_of[i]][0],
                                text,
                                &params,
                                self.laya.as_deref(),
                                budget,
                            )
                        },
                    ))
                    .await;
                    routing.mode_used = Some(req.route_mode);
                    for (i, outcome) in outcomes.into_iter().enumerate() {
                        routing.laya_consulted |= outcome.laya_consulted;
                        if routing.laya_fallback.is_none() {
                            routing.laya_fallback = outcome.laya_fallback;
                        }
                        for leaf in outcome.leaves {
                            if seen.insert(leaf) {
                                group_leaves[group_of[i]].push(leaf);
                                leaves.push(leaf);
                            }
                        }
                    }
                }
            }
        }
        let route_ms = elapsed_ms(t);

        let precedence = self
            .shadow_topics(tenant, &r, req, &leaves, None)
            .await?
            .map(|shadow| Precedence {
                shadow,
                opts: PrecedenceOpts {
                    platform_penalty: req.platform_penalty.unwrap_or(self.cfg.platform_penalty),
                    platform_min_score: req.platform_min_score,
                    dedup_jaccard: DEFAULT_DEDUP_JACCARD,
                },
            });

        // Corpus-vocabulary research: a cheap first pass (the original vector per model, no
        // expansion lists) supplies titles/excerpts; one chat call turns them into extra queries
        // in the corpus's own wording, embedded into every model group. The search's auxiliary
        // title/phrase/pair lists allocate their limited query slots round-robin between the
        // expansion rewrites and these research queries (`search::auxiliary_lexical_queries`).
        // Any failure degrades to the single-pass search.
        let mut research_ms: u64 = 0;
        if req.research && !leaves.is_empty() {
            let t_research = Instant::now();
            let phase0_q: Vec<Vec<Vec<f32>>> =
                q_vecs.iter().map(|vecs| vec![vecs[0].clone()]).collect();
            let phase0_groups: Vec<DenseGroup<'_>> = group_leaves
                .iter()
                .zip(&phase0_q)
                .map(|(leaves, vecs)| DenseGroup {
                    leaves: leaves.as_slice(),
                    q_vecs: vecs.as_slice(),
                })
                .collect();
            let ef = req
                .ef_search
                .map_or(self.cfg.hnsw_ef_search, |n| n.min(self.cfg.hnsw_ef_search));
            let exact = req
                .exact_scan_max_chunks
                .map_or(self.cfg.exact_scan_max_chunks, |n| {
                    n.min(self.cfg.exact_scan_max_chunks)
                });
            let phase0 = search_groups_ef_with_pool(
                &self.pool,
                owners,
                &inf,
                &phase0_groups,
                text,
                8,
                20,
                200,
                1,
                &filter,
                ef,
                exact,
                self.cfg.lexical_stem,
                precedence.as_ref(),
                &[],
                &[],
                false,
                crate::search::ScreenOpts::OFF,
                None,
                self.cfg.rerank_batch_concurrency,
                crate::search::DocRerankOpts {
                    enabled: false,
                    docs: 0,
                    chunks_per_doc: 1,
                },
                0.0,
                self.cfg.ivfflat_probes,
            )
            .await;
            match phase0 {
                Ok((phase_hits, _, _)) => {
                    let mut seen_docs: HashSet<Uuid> = HashSet::new();
                    let mut cands = Vec::new();
                    for hit in &phase_hits {
                        if !seen_docs.insert(hit.chunk.document_id) {
                            continue;
                        }
                        cands.push(crate::research::ResearchCandidate::from_raw(
                            hit.chunk.title.as_deref(),
                            &hit.chunk.text,
                        ));
                        if cands.len() >= crate::research::MAX_CANDIDATES {
                            break;
                        }
                    }
                    match crate::research::propose(&inf, text, &cands).await {
                        Ok(queries) if !queries.is_empty() => {
                            let variants =
                                futures_util::future::try_join_all(groups.iter().map(|g| {
                                    self.query_cache.embed_queries_for(
                                        tenant,
                                        g.owner,
                                        &g.inf,
                                        queries.clone(),
                                    )
                                }))
                                .await;
                            match variants {
                                Ok(vecs) => {
                                    for (group_vecs, more) in q_vecs.iter_mut().zip(vecs) {
                                        group_vecs.extend(more);
                                    }
                                    // Research queries are kept separate from the expansion
                                    // rewrites: the auxiliary title/phrase/pair lists allocate
                                    // their limited query slots round-robin between the two
                                    // sources (`search::auxiliary_lexical_queries`) instead of a
                                    // prepended research list starving the rewrites.
                                    research_queries = queries;
                                }
                                Err(err) => {
                                    tracing::warn!(error = %err, "research queries embed failed; skipping them")
                                }
                            }
                        }
                        Ok(_) => {}
                        Err(err) => {
                            tracing::warn!(error = %err, "research query proposal failed; continuing")
                        }
                    }
                }
                Err(err) => {
                    tracing::warn!(error = %err, "research first pass failed; continuing")
                }
            }
            research_ms = elapsed_ms(t_research);
        }
        let dense_groups: Vec<DenseGroup<'_>> = group_leaves
            .iter()
            .zip(&q_vecs)
            .map(|(leaves, q_vecs)| DenseGroup {
                leaves: leaves.as_slice(),
                q_vecs: q_vecs.as_slice(),
            })
            .collect();
        // A routed multi-leaf search (hierarchical or flat over a whole root) spans many leaves, so
        // the 20-row leaf budget cannot reach the dense recall@50-100 range; widen it to the
        // hierarchical budget. `leaf_ids`, a single selected leaf and every non-hierarchical route
        // keep the deployment's `rerank_candidates`.
        let multi_leaf_hierarchical = matches!(&targets, Targets::Roots(_))
            && matches!(req.route_mode, RouteMode::Hierarchical | RouteMode::Flat)
            && leaves.len() > 1;
        let rerank_candidates = effective_rerank_candidates(
            self.cfg.rerank_candidates,
            self.cfg.hierarchical_rerank_candidates,
            req.rerank_candidates,
            multi_leaf_hierarchical,
        );
        // Same clamp rule as the rerank budget: a request may lower the deployment's pool, never
        // raise it.
        let candidate_pool = req
            .candidate_pool
            .map_or(self.cfg.candidate_pool, |n| n.min(self.cfg.candidate_pool));
        let (hits, st, searches) = if leaves.is_empty() {
            // An empty tree or a childless router routes no leaves: a valid empty result. A caller
            // naming an empty scope is rejected earlier (`validate`), and `search_groups_ef` now
            // errors on a supplied group set with nothing searchable in it, so answer this
            // legitimate "nothing to search" case here instead of calling it.
            (Vec::new(), SearchTimings::default(), Vec::new())
        } else {
            search_groups_ef_with_pool(
                &self.pool,
                owners,
                &inf,
                &dense_groups,
                text,
                req.top_k,
                // per-request knobs only ever LOWER the deployment's value
                rerank_candidates,
                candidate_pool,
                req.max_chunks_per_document,
                &filter,
                req.ef_search
                    .map_or(self.cfg.hnsw_ef_search, |n| n.min(self.cfg.hnsw_ef_search)),
                req.exact_scan_max_chunks
                    .map_or(self.cfg.exact_scan_max_chunks, |n| {
                        n.min(self.cfg.exact_scan_max_chunks)
                    }),
                self.cfg.lexical_stem,
                precedence.as_ref(),
                &lexical_queries,
                &research_queries,
                req.llm_rerank,
                // The cross-encoder screen of the candidate documents runs only for requests that
                // asked for the listwise LLM selector (`llm_rerank`); `STRATA_LLM_RERANK_SCREEN_DOCS`
                // 0 keeps the pre-existing retrieval-order shortlist.
                crate::search::ScreenOpts {
                    docs: if req.llm_rerank {
                        self.cfg.llm_rerank_screen_docs
                    } else {
                        0
                    },
                    shortlist_docs: self.cfg.llm_rerank_shortlist_docs,
                    head_docs: self.cfg.llm_rerank_head_docs,
                    chars: self.cfg.llm_rerank_screen_chars,
                    full_chars: self.cfg.llm_rerank_full_chars,
                    llm_docs: if req.llm_rerank {
                        self.cfg.llm_rerank_llm_screen_docs
                    } else {
                        0
                    },
                    llm_batch_docs: self.cfg.llm_rerank_batch_docs,
                    llm_screen_pick: self.cfg.llm_rerank_screen_pick,
                    llm_final_docs: self.cfg.llm_rerank_final_docs,
                    llm_screen_max_tokens: self.cfg.llm_rerank_screen_max_tokens,
                    llm_max_tokens: self.cfg.llm_rerank_max_tokens,
                    llm_title_chars: self.cfg.llm_rerank_title_chars,
                    llm_final_inclusive: self.cfg.llm_rerank_final_inclusive,
                    llm_skip_final: self.cfg.llm_rerank_skip_final,
                    llm_final_head_docs: self.cfg.llm_rerank_final_head_docs,
                    min_rank_order: self.cfg.candidate_min_rank,
                    llm_screen_concurrency: self.cfg.llm_rerank_screen_concurrency,
                    llm_final_ce: self.cfg.llm_rerank_final_ce,
                    llm_orig_dense_docs: self.cfg.llm_rerank_orig_dense_docs,
                    ce_nearest_chunks: self.cfg.llm_rerank_ce_nearest_chunks,
                    screen_dense_chunk: self.cfg.llm_rerank_screen_dense_chunk,
                    ce_rich_floor: self.cfg.llm_rerank_ce_rich_floor,
                    ce_max_chunks: self.cfg.llm_rerank_ce_max_chunks,
                    doc_prefix: self.cfg.llm_rerank_doc_prefix,
                    screen_deep_docs: self.cfg.llm_rerank_screen_deep_docs,
                    screen_deep_keep: self.cfg.llm_rerank_screen_deep_keep,
                    screen_deep_chars: self.cfg.llm_rerank_screen_deep_chars,
                    screen_direct: self.cfg.llm_rerank_screen_direct,
                    min_rank_weighted: self.cfg.candidate_min_rank_weighted,
                    specificity_weight: self.cfg.llm_rerank_specificity_weight,
                    rare_chunk: self.cfg.llm_rerank_rare_chunk,
                    grade_docs: self.cfg.llm_rerank_grade_docs,
                    grade_concurrency: self.cfg.llm_rerank_grade_concurrency,
                },
                // The HyDE passage's terms anchor the evidence snippets alongside the question's
                // terms (the answer sentence often uses the hypothetical answer's vocabulary).
                expansion.as_ref().and_then(|e| e.hyde_passage.as_deref()),
                self.cfg.rerank_batch_concurrency,
                crate::search::DocRerankOpts {
                    enabled: self.cfg.doc_rerank,
                    docs: self.cfg.doc_rerank_docs,
                    chunks_per_doc: self.cfg.doc_rerank_chunks,
                },
                req.min_rerank_score.unwrap_or(self.cfg.min_rerank_score),
                self.cfg.ivfflat_probes,
            )
            .await?
        };
        // Whole-document BM25 refines the ranking of a tenant's own leaves. A search that also
        // reads platform leaves keeps the order platform precedence gave it.
        let hits = match &self.lexical {
            Some(lexical) if owners.platform.is_none() && !leaves.is_empty() => {
                let moved_from = moved_from(&r.own, &leaves);
                let fusion = crate::lexical_index::Fusion {
                    moved_from: &moved_from,
                    tenant,
                    question: text,
                    groups: &dense_groups,
                    filter: &filter,
                    top_k: req.top_k,
                    min_rerank_score: req.min_rerank_score.unwrap_or(self.cfg.min_rerank_score),
                    doc_prefix: self.cfg.llm_rerank_doc_prefix,
                    rerank_concurrency: self.cfg.rerank_batch_concurrency,
                };
                match crate::lexical_index::fuse(lexical, &self.pool, &inf, hits.clone(), fusion)
                    .await
                {
                    Ok(fused) => fused,
                    Err(err) => {
                        tracing::warn!(error = %err, "BM25 fusion failed; keeping the base ranking");
                        hits
                    }
                }
            }
            _ => hits,
        };
        // search_groups_ef skips groups with no leaves: its timings follow the non-empty ones
        let mut searches = searches.into_iter();
        let timings_by_model = groups
            .iter()
            .enumerate()
            .map(|(g, group)| {
                let searched = if group_leaves[g].is_empty() {
                    None
                } else {
                    searches.next()
                };
                ModelTimings {
                    embed_model: group.model.clone(),
                    layer: if r.platform_owner() == Some(group.owner) {
                        Layer::Platform
                    } else {
                        Layer::Tenant
                    },
                    leaves: group_leaves[g].len(),
                    embed: embed_ms[g],
                    search: searched.map_or(0, |s| s.ms),
                    path: searched.map(|s| s.path),
                }
            })
            .collect();
        let mut results: Vec<QueryResult> = hits
            .into_iter()
            .map(|h| result_row(&r, h.layer, h.chunk, h.scores))
            .collect();
        // Graph augmentation ranks bridge documents by the cross-encoder alone; mixed-layer
        // queries already applied platform precedence to the base results, so skip it there
        // (tenant-only queries are unaffected).
        let tenant_only_leaves = leaves
            .iter()
            .all(|leaf| r.layer(*leaf) != Some(Layer::Platform));
        if (req.graph || self.cfg.graph_augment) && tenant_only_leaves && !results.is_empty() {
            match super::graph::augment(
                self,
                tenant,
                &r,
                owners,
                &leaves,
                text,
                &inf,
                &filter,
                results.clone(),
                req.top_k,
                self.cfg.graph_max_bridge_docs,
                self.cfg.llm_rerank_doc_prefix,
            )
            .await
            {
                Ok(augmented) => results = augmented,
                Err(err) => {
                    tracing::warn!(error = %err, "graph augmentation failed; keeping base results")
                }
            }
        }
        routing.leaves = leaves;

        let resp = QueryResponse {
            results,
            routing,
            timings_ms: Timings {
                embed,
                route: route_ms,
                search: st.search + research_ms,
                rerank: st.rerank,
                total: elapsed_ms(t_total),
            },
            providers,
            timings_by_model,
            expansion,
            degraded: Vec::new(),
            trace: None,
        };
        Ok((resp, r))
    }
}
