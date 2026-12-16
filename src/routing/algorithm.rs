use std::collections::HashSet;

use uuid::Uuid;

use crate::db::stores::StoreKind;
use crate::error::StrataError;
use crate::vecmath::cosine;

use super::select::{RouteMode, RouteOutcome, RouteParams, embed_select, is_ambiguous};
use super::tree::Tree;
use super::{
    ChoiceOracle, DEFAULT_LAYA_QUERY_BUDGET_MS, LAYA_BUDGET_EXHAUSTED, LAYA_MAX_OPTIONS,
    LAYA_MIN_OPTIONS, LAYA_PICK_THRESHOLD,
};

/// Per-query laya bookkeeping.
struct LayaState<'o> {
    oracle: Option<&'o dyn ChoiceOracle>,
    consulted: bool,
    fallback: Option<String>,
    /// Set after a level with an oracle error: no further calls in this query, so a slow or broken
    /// laya costs at most one (concurrent) round of timeouts per query (Review Focus #5).
    tripped: bool,
    /// End of this query's laya budget. `tripped` bounds a FAILING laya; this bounds a slow but
    /// SUCCESSFUL one, which BFS would otherwise call once per level at up to the per-call timeout
    /// each. Every call is cut at the deadline (the client's own per-call timeout still applies, so a
    /// call gets min(remaining budget, per-call timeout)); once it passes, no further calls.
    deadline: tokio::time::Instant,
}

/// Whether one router's laya call goes ahead (decided before a level's calls start).
enum Gate {
    /// No call, nothing to record (laya not wanted here, or already tripped).
    Skip,
    /// No call: record this fallback reason; `trip` stops the remaining calls of the query.
    Fail {
        reason: &'static str,
        trip: bool,
    },
    Call,
}

impl LayaState<'_> {
    fn fail(&mut self, reason: impl Into<String>) {
        if self.fallback.is_none() {
            self.fallback = Some(reason.into());
        }
    }

    /// Whether a router with `scored` children may be put to laya. Pure: the caller records the
    /// outcome in frontier order (`settle`), so the first fallback reason is deterministic.
    fn gate(&self, scored: &[(Uuid, f32)]) -> Gate {
        if self.oracle.is_none() {
            return Gate::Fail {
                reason: "unconfigured",
                trip: false,
            };
        }
        if self.tripped {
            return Gate::Skip;
        }
        if !(LAYA_MIN_OPTIONS..=LAYA_MAX_OPTIONS).contains(&scored.len()) {
            return Gate::Fail {
                reason: "option_count",
                trip: false,
            };
        }
        if tokio::time::Instant::now() >= self.deadline {
            return Gate::Fail {
                reason: LAYA_BUDGET_EXHAUSTED,
                trip: true,
            };
        }
        Gate::Call
    }

    /// One laya call, cut at the query's deadline. Shared borrow: a level's calls run concurrently.
    async fn call(
        &self,
        tree: &Tree,
        scored: &[(Uuid, f32)],
        query_text: &str,
        beam: usize,
    ) -> std::result::Result<Vec<Uuid>, String> {
        let Some(oracle) = self.oracle else {
            return Err("unconfigured".to_string());
        };
        let call = laya_pick(oracle, tree, scored, query_text, beam);
        match tokio::time::timeout_at(self.deadline, call).await {
            Ok(result) => result,
            Err(_elapsed) => Err(LAYA_BUDGET_EXHAUSTED.to_string()),
        }
    }

    /// Records one router's gate and (for `Gate::Call`) its answer. `Some(picks)` when laya
    /// answered; `None` (with the reason recorded) when the caller must use embed.
    fn settle(
        &mut self,
        gate: Gate,
        answer: Option<std::result::Result<Vec<Uuid>, String>>,
    ) -> Option<Vec<Uuid>> {
        match gate {
            Gate::Skip => None,
            Gate::Fail { reason, trip } => {
                self.tripped |= trip;
                self.fail(reason);
                None
            }
            Gate::Call => {
                self.consulted = true;
                match answer? {
                    Ok(picks) => Some(picks),
                    Err(reason) => {
                        self.tripped = true;
                        self.fail(reason);
                        None
                    }
                }
            }
        }
    }
}

fn fallback_reason(e: &StrataError) -> String {
    match e {
        StrataError::Upstream { message, .. } => message.clone(),
        other => other.to_string(),
    }
}

/// Children with probability ≥ `LAYA_PICK_THRESHOLD` (highest first, capped `2·beam`), else the argmax.
async fn laya_pick(
    oracle: &dyn ChoiceOracle,
    tree: &Tree,
    scored: &[(Uuid, f32)],
    query_text: &str,
    beam: usize,
) -> std::result::Result<Vec<Uuid>, String> {
    let options: Vec<(String, String)> = scored
        .iter()
        .filter_map(|(id, _)| {
            tree.nodes
                .get(id)
                .map(|n| (n.name.clone(), n.description.clone()))
        })
        .collect();
    let probs = oracle
        .choose(query_text, &options)
        .await
        .map_err(|e| fallback_reason(&e))?;
    let mut ranked: Vec<(Uuid, f32)> = scored
        .iter()
        .zip(options.iter())
        .filter_map(|((id, _), (name, _))| probs.get(name).map(|p| (*id, *p)))
        .collect();
    if ranked.is_empty() {
        return Err("no_probabilities".to_string());
    }
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1)); // stable: equal probabilities keep embed order (score desc, name asc)
    let picked: Vec<Uuid> = ranked
        .iter()
        .filter(|(_, p)| *p >= LAYA_PICK_THRESHOLD)
        .take(beam.saturating_mul(2))
        .map(|(id, _)| *id)
        .collect();
    if picked.is_empty() {
        Ok(vec![ranked[0].0])
    } else {
        Ok(picked)
    }
}

fn score_children(tree: &Tree, kids: &[Uuid], q: &[f32]) -> Vec<(Uuid, f32)> {
    let mut scored: Vec<(Uuid, f32)> = kids
        .iter()
        .filter_map(|id| tree.nodes.get(id).map(|n| (*id, cosine(q, &n.profile_vec))))
        .collect();
    // score desc, then name asc: a deterministic tie-break (stitching note 8)
    scored.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| tree.nodes[&a.0].name.cmp(&tree.nodes[&b.0].name))
    });
    scored
}

/// Whether `mode` puts this router to laya at all.
fn wants_laya(scored: &[(Uuid, f32)], p: &RouteParams) -> bool {
    match p.mode {
        RouteMode::Embed | RouteMode::Flat => false,
        RouteMode::Laya => true,
        RouteMode::Hybrid => is_ambiguous(scored, p.beam, p.min_score),
        RouteMode::Hierarchical => is_ambiguous(scored, p.beam, p.min_score),
    }
}

/// One router's picks, and whether laya chose any of them. The embed router's selection is a
/// FLOOR in every mode: an LLM router may add leaves, but it can never remove a leaf the cheap
/// router would have searched. Without the floor a wrong Laya answer (or one that abstains to a
/// single option) deletes the only correct leaf and the query is answered from the wrong store;
/// with it, Laya can only influence the query when the embed shortlist leaves room under the
/// `2·beam` cap. `laya`: the router's laya picks, `None` when laya was not consulted or failed.
fn pick(scored: &[(Uuid, f32)], p: &RouteParams, laya: Option<Vec<Uuid>>) -> (Vec<Uuid>, bool) {
    let Some(picks) = laya else {
        return (embed_select(scored, p.beam, p.min_score), false);
    };
    let mut out = embed_select(scored, p.beam, p.min_score);
    for id in picks {
        if !out.contains(&id) {
            out.push(id);
        }
    }
    (out, true)
}

/// The next level's frontier: every child a router picked, re-ranked across routers by score (desc, then
/// name asc) and cut with the rule `embed_select` applies to one router — top `beam` plus any admitted
/// extra, capped at `2·beam` — where a child is admitted when it scores ≥ `min_score` or laya chose it.
/// Applied per LEVEL, not per router: with a cap per router only, a tree whose fan-out is ≤ `beam` (the
/// seed library: 3 routers of 2–3 leaves at beam 3) keeps every child of every router, so routing
/// degrades to a flat search of all leaves.
fn level_select(
    tree: &Tree,
    mut picked: Vec<(Uuid, f32, bool)>,
    beam: usize,
    min_score: f32,
) -> Vec<Uuid> {
    picked.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| tree.nodes[&a.0].name.cmp(&tree.nodes[&b.0].name))
    });
    picked
        .iter()
        .enumerate()
        .filter(|(i, (_, s, by_laya))| *i < beam || *by_laya || *s >= min_score)
        .take(beam.saturating_mul(2))
        .map(|(_, (id, _, _))| *id)
        .collect()
}

/// `now + budget`; an overflowing budget (absurdly large config) means "no practical limit", not a panic.
fn budget_deadline(budget: std::time::Duration) -> tokio::time::Instant {
    let now = tokio::time::Instant::now();
    now.checked_add(budget)
        .unwrap_or_else(|| now + std::time::Duration::from_secs(86_400 * 365))
}

/// `route_with_budget` at the default laya budget (`DEFAULT_LAYA_QUERY_BUDGET_MS`).
pub async fn route(
    tree: &Tree,
    start: Uuid,
    q: &[f32],
    query_text: &str,
    p: &RouteParams,
    oracle: Option<&dyn ChoiceOracle>,
) -> RouteOutcome {
    let budget = std::time::Duration::from_millis(DEFAULT_LAYA_QUERY_BUDGET_MS);
    route_with_budget(tree, start, q, query_text, p, oracle, budget).await
}

/// Routes `q` from `start` down to leaves, one tree level at a time. Never fails: laya problems become
/// `laya_fallback`. The laya calls of one level run concurrently; their results are applied in
/// frontier order, so the outcome does not depend on which answer arrives first. Leaves come out in selection order (best first within each level). All laya calls
/// of this query share `laya_budget`; once it is spent the remaining routers are routed by embed and
/// `laya_fallback` is `LAYA_BUDGET_EXHAUSTED` (unless an earlier reason was already recorded).
pub async fn route_with_budget(
    tree: &Tree,
    start: Uuid,
    q: &[f32],
    query_text: &str,
    p: &RouteParams,
    oracle: Option<&dyn ChoiceOracle>,
    laya_budget: std::time::Duration,
) -> RouteOutcome {
    // Flat: every leaf under `start`, no routing and no laya. Rank globally, read locally; the
    // query engine's document-level stage is what keeps the result small.
    if p.mode == RouteMode::Flat {
        let mut leaves = Vec::new();
        let mut seen = HashSet::new();
        let mut stack = vec![start];
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            let Some(node) = tree.nodes.get(&id) else {
                continue;
            };
            if node.kind == StoreKind::Leaf {
                leaves.push(id);
                continue;
            }
            if let Some(kids) = tree.children.get(&id) {
                for kid in kids.iter().rev() {
                    stack.push(*kid);
                }
            }
        }
        return RouteOutcome {
            mode_used: RouteMode::Flat,
            leaves,
            laya_consulted: false,
            laya_fallback: None,
        };
    }
    let mut laya = LayaState {
        oracle,
        consulted: false,
        fallback: None,
        tripped: false,
        deadline: budget_deadline(laya_budget),
    };
    let mut leaves = Vec::new();
    let mut seen = HashSet::new();
    let mut frontier = Vec::new();
    if tree.nodes.contains_key(&start) {
        seen.insert(start);
        frontier.push(start);
    }
    while !frontier.is_empty() {
        // this level's routers with children, in frontier order, and whether each goes to laya
        let mut routers: Vec<(Vec<(Uuid, f32)>, Gate)> = Vec::new();
        for id in frontier {
            let Some(node) = tree.nodes.get(&id) else {
                continue;
            };
            match node.kind {
                StoreKind::Leaf => leaves.push(id),
                StoreKind::Router => {
                    let Some(kids) = tree.children.get(&id) else {
                        continue;
                    };
                    if kids.is_empty() {
                        continue;
                    }
                    let scored = score_children(tree, kids, q);
                    let gate = if wants_laya(&scored, p) {
                        laya.gate(&scored)
                    } else {
                        Gate::Skip
                    };
                    routers.push((scored, gate));
                }
            }
        }
        let answers = {
            let laya = &laya;
            futures_util::future::join_all(routers.iter().map(|(scored, gate)| async move {
                match gate {
                    Gate::Call => Some(laya.call(tree, scored, query_text, p.beam).await),
                    Gate::Skip | Gate::Fail { .. } => None,
                }
            }))
            .await
        };
        let mut picked: Vec<(Uuid, f32, bool)> = Vec::new();
        for ((scored, gate), answer) in routers.into_iter().zip(answers) {
            let laya_picks = laya.settle(gate, answer);
            let (children, by_laya) = pick(&scored, p, laya_picks);
            for child in children {
                if !seen.insert(child) {
                    continue;
                }
                if let Some((_, score)) = scored.iter().find(|(k, _)| *k == child) {
                    picked.push((child, *score, by_laya));
                }
            }
        }
        frontier = level_select(tree, picked, p.beam, p.min_score);
    }
    RouteOutcome {
        mode_used: p.mode,
        leaves,
        laya_consulted: laya.consulted,
        laya_fallback: laya.fallback,
    }
}
