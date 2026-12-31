//! Which leaves a `hierarchical` query reads.
//!
//! A branch summary says what a leaf is mostly about; the answer often sits in the one document the
//! summary does not mention. So a leaf is chosen on every signal that can name it, each a ranked
//! list of leaves:
//!
//! - the leaf and router summary passages nearest to the question and to each expansion query;
//! - the leaves of the documents whose title or profile vector is nearest to each of those;
//! - the leaves of the documents the whole-document BM25 index ranks for the question and rewrites.
//!
//! `choose` gives the best leaf of each signal a place (up to half the budget), so that one part of
//! a question cannot crowd out another, and fills the rest by reciprocal rank. The leaves are then
//! scanned exactly. A root with no more leaves than the budget is read whole.

use std::collections::{HashMap, HashSet};
use std::time::Duration;

use uuid::Uuid;

use crate::db::search::{ChunkFilter, Owners};
use crate::db::stores::StoreKind;
use crate::db::summaries::{self, SummaryHit};
use crate::engine::Engine;
use crate::error::Result;
use crate::routing::{RouteMode, RouteParams, Tree, route_with_budget};
use crate::search::{DenseGroup, title_dense_lists};
use crate::tenant::Tenant;

use super::engine::{ancestor_node_ids, descendant_leaf_ids, moved_from, subtree_node_ids};

/// Leaves read when the request sets no `max_leaves`: about 45,000 chunks of a large corpus, which
/// an exact scan reads in some 20 ms.
pub(super) const DEFAULT_MAX_LEAVES: usize = 32;
/// Summary passages read per root for the question. A leaf holds up to 32, so a wide window keeps
/// one leaf's passages from hiding the others.
const QUESTION_SUMMARIES: i64 = 512;
/// The same for one expansion query, which only has to name its best leaves.
const VARIANT_SUMMARIES: i64 = 128;
/// Documents one title/profile or BM25 list contributes.
const DOCUMENT_VOTES: usize = 50;
/// Document vectors read per vote, for a corpus that shares its index with other tenants.
const OVERFETCH: i64 = 10;
/// Ancestor summaries read for the chosen leaves.
const BRIDGE_SUMMARIES: i64 = 16;
/// Reciprocal-rank constant, the one every fusion here uses.
const RRF_K: f32 = 60.0;

/// One root to choose leaves under.
pub(super) struct Scope<'a> {
    pub tenant: Tenant,
    pub owners: Owners,
    pub tree: &'a Tree,
    pub root: Uuid,
    /// Whether the root is the caller's own (only those documents are in its BM25 index).
    pub own: bool,
    pub model: &'a str,
    /// The question's vector first, then the expansion queries'.
    pub q_vecs: &'a [Vec<f32>],
    pub question: &'a str,
    pub rewrites: &'a [String],
    pub filter: &'a ChunkFilter,
    pub ef_search: u32,
    pub max_leaves: usize,
    pub beam: usize,
    pub min_score: f32,
}

#[derive(Default)]
pub(super) struct Choice {
    /// Best first.
    pub leaves: Vec<Uuid>,
    pub summary_hits: Vec<SummaryHit>,
    pub bridge: Vec<SummaryHit>,
    pub laya_consulted: bool,
    pub laya_fallback: Option<String>,
}

impl Engine {
    pub(super) async fn choose_leaves(&self, scope: Scope<'_>) -> Result<Choice> {
        let Scope { tree, root, .. } = scope;
        let all = descendant_leaf_ids(tree, root);
        let nodes = subtree_node_ids(tree, root);
        let mut choice = Choice::default();

        let summaries = futures_util::future::try_join_all(scope.q_vecs.iter().enumerate().map(
            |(i, vector)| {
                let limit = if i == 0 {
                    QUESTION_SUMMARIES
                } else {
                    VARIANT_SUMMARIES
                };
                summaries::search(&self.pool, scope.owners, &nodes, vector, scope.model, limit)
            },
        ))
        .await?;
        let mut lists: Vec<Vec<Uuid>> = Vec::new();
        if summaries.iter().all(Vec::is_empty) {
            // no branch of this root is summarised: the vector/laya route names leaves instead
            let outcome = route_with_budget(
                tree,
                root,
                &scope.q_vecs[0],
                scope.question,
                &RouteParams {
                    mode: RouteMode::Hybrid,
                    beam: scope.beam,
                    min_score: scope.min_score,
                },
                self.laya.as_deref(),
                Duration::from_millis(self.cfg.laya_query_budget_ms),
            )
            .await;
            choice.laya_consulted = outcome.laya_consulted;
            choice.laya_fallback = outcome.laya_fallback;
            lists.push(outcome.leaves);
        } else {
            lists.extend(summaries.iter().map(|hits| summary_leaves(tree, hits)));
        }
        lists.extend(self.document_leaves(&scope, &all).await?);

        choice.leaves = choose(&lists, &all, scope.max_leaves);
        choice.summary_hits = summaries.into_iter().next().unwrap_or_default();

        let mut ancestors: Vec<Uuid> = choice
            .leaves
            .iter()
            .flat_map(|leaf| ancestor_node_ids(tree, *leaf))
            .collect();
        ancestors.sort_unstable();
        ancestors.dedup();
        choice.bridge = summaries::search(
            &self.pool,
            scope.owners,
            &ancestors,
            &scope.q_vecs[0],
            scope.model,
            BRIDGE_SUMMARIES,
        )
        .await?;
        Ok(choice)
    }

    /// The leaves of the documents each query ranks highest: one list per vector, one per BM25
    /// query. A slow or failing list is dropped, because the other signals still name leaves.
    async fn document_leaves(&self, scope: &Scope<'_>, all: &[Uuid]) -> Result<Vec<Vec<Uuid>>> {
        let groups = [DenseGroup {
            leaves: all,
            q_vecs: scope.q_vecs,
        }];
        let limit = i64::try_from(DOCUMENT_VOTES).unwrap_or(i64::MAX);
        let dense = async {
            title_dense_lists(
                &self.pool,
                scope.owners,
                &groups,
                limit,
                scope.filter,
                scope.ef_search,
                OVERFETCH,
                self.cfg.ivfflat_probes,
            )
            .await
            .unwrap_or_else(|e| {
                tracing::warn!(error = %e, "no document vectors for leaf selection");
                Vec::new()
            })
        };
        let moved_from = moved_from(scope.tree, all);
        let lexical = async {
            let Some(index) = self.lexical.as_ref().filter(|_| scope.own) else {
                return Vec::new();
            };
            let queries =
                std::iter::once(scope.question).chain(scope.rewrites.iter().map(String::as_str));
            let mut out = Vec::new();
            for query in queries {
                let search = index.search(scope.tenant, all, &moved_from, query, DOCUMENT_VOTES);
                match search.await {
                    Ok(Some(hits)) => out.push(hits),
                    Ok(None) => break,
                    Err(e) => {
                        tracing::warn!(error = %e, "no BM25 documents for leaf selection");
                        break;
                    }
                }
            }
            out
        };
        let (chunks, documents) = tokio::join!(dense, lexical);

        // the vector lists name each document by one of its chunks
        let ids: Vec<Uuid> = chunks
            .iter()
            .chain(&documents)
            .flat_map(|list| list.iter().map(|(id, _)| *id))
            .collect();
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let leaf_of: HashMap<Uuid, Uuid> = sqlx::query_as::<_, (Uuid, Uuid)>(
            "SELECT id, store_id FROM chunks WHERE id = ANY($1) \
             UNION ALL SELECT id, store_id FROM documents WHERE id = ANY($1)",
        )
        .bind(&ids)
        .fetch_all(&self.pool)
        .await?
        .into_iter()
        .collect();
        Ok(documents
            .iter()
            .chain(&chunks)
            .map(|list| distinct(list.iter().filter_map(|(id, _)| leaf_of.get(id).copied())))
            .collect())
    }
}

/// The leaves `hits` name, best first; a router's passage names the leaves below it, after every
/// leaf named by its own passage.
fn summary_leaves(tree: &Tree, hits: &[SummaryHit]) -> Vec<Uuid> {
    let is_leaf = |id: &Uuid| {
        tree.nodes
            .get(id)
            .is_some_and(|n| n.kind == StoreKind::Leaf)
    };
    let own = hits.iter().map(|h| h.store_id).filter(|id| is_leaf(id));
    let below = hits
        .iter()
        .map(|h| h.store_id)
        .filter(|id| !is_leaf(id))
        .flat_map(|id| descendant_leaf_ids(tree, id));
    distinct(own.chain(below))
}

fn distinct(ids: impl Iterator<Item = Uuid>) -> Vec<Uuid> {
    let mut seen = HashSet::new();
    ids.filter(|id| seen.insert(*id)).collect()
}

/// Up to `max` of `all`, best first (see the module text).
fn choose(lists: &[Vec<Uuid>], all: &[Uuid], max: usize) -> Vec<Uuid> {
    let allowed: HashSet<Uuid> = all.iter().copied().collect();
    let mut score: HashMap<Uuid, f32> = HashMap::new();
    for list in lists {
        for (rank, leaf) in list.iter().filter(|l| allowed.contains(l)).enumerate() {
            *score.entry(*leaf).or_default() += 1.0 / (RRF_K + rank as f32 + 1.0);
        }
    }
    if all.len() <= max {
        // room for every leaf, named or not
        for leaf in all {
            score.entry(*leaf).or_default();
        }
    }
    let mut ranked: Vec<(Uuid, f32)> = score.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if ranked.len() > max {
        let firsts = distinct(
            lists
                .iter()
                .filter_map(|l| l.iter().find(|leaf| allowed.contains(leaf)).copied()),
        );
        let kept: HashSet<Uuid> = firsts.into_iter().take(max / 2).collect();
        let mut free = max - kept.len();
        ranked.retain(|(leaf, _)| {
            kept.contains(leaf)
                || (free > 0 && {
                    free -= 1;
                    true
                })
        });
    }
    ranked.into_iter().map(|(leaf, _)| leaf).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(ns: &[u128]) -> Vec<Uuid> {
        ns.iter().map(|n| Uuid::from_u128(*n)).collect()
    }

    #[test]
    fn a_leaf_named_by_two_signals_beats_one_named_by_one() {
        let lists = [ids(&[1, 2]), ids(&[3, 2])];
        assert_eq!(choose(&lists, &ids(&[1, 2, 3, 4]), 1), ids(&[2]));
    }

    #[test]
    fn the_only_signal_for_a_leaf_keeps_its_place() {
        // four signals agree on 1..=4; the fifth alone names 9
        let agree = ids(&[1, 2, 3, 4]);
        let lists = [
            agree.clone(),
            agree.clone(),
            agree.clone(),
            agree,
            ids(&[9]),
        ];
        let chosen = choose(&lists, &ids(&[1, 2, 3, 4, 5, 9]), 4);
        assert_eq!(chosen, ids(&[1, 2, 3, 9]));
    }

    #[test]
    fn a_root_within_the_budget_is_read_whole() {
        let chosen = choose(&[ids(&[2])], &ids(&[1, 2, 3]), 3);
        assert_eq!(chosen, ids(&[2, 1, 3]));
    }

    #[test]
    fn a_leaf_outside_the_scope_is_never_chosen() {
        assert_eq!(choose(&[ids(&[7, 1])], &ids(&[1, 2, 3]), 2), ids(&[1]));
    }
}
