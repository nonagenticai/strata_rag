use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use uuid::Uuid;

use crate::db::stores::{RoutingRow, StoreKind};
use crate::error::{Result, StrataError};
use crate::tenant::Tenant;
use crate::vecmath::DIM;

use super::*;

// ---------- helpers ----------

fn axis(parts: &[(usize, f32)]) -> Vec<f32> {
    let mut v = vec![0.0; DIM];
    for (i, x) in parts {
        v[*i] = *x;
    }
    v
}

fn id(n: u128) -> Uuid {
    Uuid::from_u128(n)
}

fn add(
    tree: &mut Tree,
    parent: Option<Uuid>,
    kind: StoreKind,
    name: &str,
    profile: Vec<f32>,
) -> Uuid {
    let id = Uuid::now_v7();
    tree.nodes.insert(
        id,
        TreeNode {
            id,
            parent_id: parent,
            kind,
            name: name.to_string(),
            description: format!("{name} description"),
            profile_vec: profile,
            embed_model: "BAAI/bge-m3@1024".to_string(),
            managed: false,
            filled_from: Vec::new(),
            moved_xid: 0,
        },
    );
    match parent {
        Some(p) => tree.children.entry(p).or_default().push(id),
        None => {
            tree.root = Some(id);
            tree.root_count += 1;
        }
    }
    id
}

fn params(mode: RouteMode, beam: usize, min_score: f32) -> RouteParams {
    RouteParams {
        mode,
        beam,
        min_score,
    }
}

fn some(o: &dyn ChoiceOracle) -> Option<&dyn ChoiceOracle> {
    Some(o)
}

struct FixedOracle {
    probs: HashMap<String, f32>,
    calls: AtomicUsize,
}

impl FixedOracle {
    fn new(pairs: &[(&str, f32)]) -> Self {
        Self {
            probs: pairs.iter().map(|(n, p)| (n.to_string(), *p)).collect(),
            calls: AtomicUsize::new(0),
        }
    }
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl ChoiceOracle for FixedOracle {
    fn choose<'a>(
        &'a self,
        _query: &'a str,
        options: &'a [(String, String)],
    ) -> BoxFut<'a, Result<HashMap<String, f32>>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let out: HashMap<String, f32> = options
            .iter()
            .filter_map(|(n, _)| self.probs.get(n).map(|p| (n.clone(), *p)))
            .collect();
        Box::pin(async move { Ok(out) })
    }
}

struct ErrOracle {
    message: &'static str,
    calls: AtomicUsize,
}

impl ErrOracle {
    fn new(message: &'static str) -> Self {
        Self {
            message,
            calls: AtomicUsize::new(0),
        }
    }
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl ChoiceOracle for ErrOracle {
    fn choose<'a>(
        &'a self,
        _query: &'a str,
        _options: &'a [(String, String)],
    ) -> BoxFut<'a, Result<HashMap<String, f32>>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let message = self.message.to_string();
        Box::pin(async move {
            Err(StrataError::Upstream {
                service: "laya",
                message,
            })
        })
    }
}

/// library ─┬─ sci (e0)  ─┬─ phys (e0+e2)
///           │             └─ chem (e0+e3)
///           └─ arts (e1) ─┬─ music (e1+e4)
///                         └─ paint (e1+e5)
/// Physics query q = e0+e2: root scores sci 0.707 / arts 0.0; sci scores phys 1.0 / chem 0.5.
struct Library {
    tree: Tree,
    root: Uuid,
    sci: Uuid,
    arts: Uuid,
    phys: Uuid,
    chem: Uuid,
    music: Uuid,
}

fn library() -> Library {
    let mut t = Tree::default();
    let root = add(
        &mut t,
        None,
        StoreKind::Router,
        "library",
        axis(&[(9, 1.0)]),
    );
    let sci = add(
        &mut t,
        Some(root),
        StoreKind::Router,
        "sci",
        axis(&[(0, 1.0)]),
    );
    let arts = add(
        &mut t,
        Some(root),
        StoreKind::Router,
        "arts",
        axis(&[(1, 1.0)]),
    );
    let phys = add(
        &mut t,
        Some(sci),
        StoreKind::Leaf,
        "phys",
        axis(&[(0, 1.0), (2, 1.0)]),
    );
    let chem = add(
        &mut t,
        Some(sci),
        StoreKind::Leaf,
        "chem",
        axis(&[(0, 1.0), (3, 1.0)]),
    );
    let music = add(
        &mut t,
        Some(arts),
        StoreKind::Leaf,
        "music",
        axis(&[(1, 1.0), (4, 1.0)]),
    );
    add(
        &mut t,
        Some(arts),
        StoreKind::Leaf,
        "paint",
        axis(&[(1, 1.0), (5, 1.0)]),
    );
    Library {
        tree: t,
        root,
        sci,
        arts,
        phys,
        chem,
        music,
    }
}

fn physics_q() -> Vec<f32> {
    axis(&[(0, 1.0), (2, 1.0)])
}

/// root ─ x (e0), y (e0 + 0.01·e1), z (e0 + 0.02·e2). Query e0 scores 1.0 / 0.99995 / 0.9998:
/// top1 − top2 < AMBIGUITY_MARGIN, and all three ≥ 0.35 > beam 1. Ambiguous by both rules.
struct Close {
    tree: Tree,
    root: Uuid,
    x: Uuid,
    y: Uuid,
    z: Uuid,
}

fn close_siblings() -> Close {
    let mut t = Tree::default();
    let root = add(&mut t, None, StoreKind::Router, "root", axis(&[(9, 1.0)]));
    let x = add(&mut t, Some(root), StoreKind::Leaf, "x", axis(&[(0, 1.0)]));
    let y = add(
        &mut t,
        Some(root),
        StoreKind::Leaf,
        "y",
        axis(&[(0, 1.0), (1, 0.01)]),
    );
    let z = add(
        &mut t,
        Some(root),
        StoreKind::Leaf,
        "z",
        axis(&[(0, 1.0), (2, 0.02)]),
    );
    Close {
        tree: t,
        root,
        x,
        y,
        z,
    }
}

fn e0() -> Vec<f32> {
    axis(&[(0, 1.0)])
}

/// A load that began before `invalidate(tenant)` must not be cached: deterministic, the load
/// is held open on a channel while the invalidation runs.
#[tokio::test]
async fn a_load_racing_an_invalidation_is_not_cached() {
    let tenant = Tenant::new(Uuid::from_u128(7)).unwrap();
    let cache = RoutingCache::default();
    let stale = vec![row(id(1), None, StoreKind::Router, "stale")];
    let fresh = vec![row(id(1), None, StoreKind::Router, "fresh")];
    let (release, gate) = tokio::sync::oneshot::channel::<()>();
    let (started_tx, started) = tokio::sync::oneshot::channel::<()>();
    let racing = tokio::spawn({
        let cache = cache.clone();
        let stale = stale.clone();
        async move {
            cache
                .get_or_load(tenant, 0, async move {
                    let _ = started_tx.send(());
                    gate.await.unwrap();
                    Ok(stale)
                })
                .await
                .unwrap()
        }
    });
    started.await.unwrap(); // the load has read the generation and is in flight
    cache.invalidate(tenant).await; // a write committed meanwhile
    release.send(()).unwrap();
    let served = racing.await.unwrap();
    assert_eq!(
        served.nodes[&id(1)].name,
        "stale",
        "the racing caller gets what it read"
    );
    assert!(
        cache.cached_tenants().await.is_empty(),
        "but it is not cached"
    );
    let next = cache
        .get_or_load(tenant, 0, async { Ok(fresh) })
        .await
        .unwrap();
    assert_eq!(next.nodes[&id(1)].name, "fresh");
    assert_eq!(cache.cached_tenants().await, vec![tenant]);
    // a later load sees the cached fresh tree, not a reload
    let again = cache
        .get_or_load(tenant, 0, async { Ok(stale) })
        .await
        .unwrap();
    assert_eq!(again.nodes[&id(1)].name, "fresh");
}

/// A snapshot is served only under the database generation it was loaded at: another
/// process's write (a newer `store_generations` value) reloads, an older value never replaces
/// a newer snapshot.
#[tokio::test]
async fn a_newer_database_generation_reloads() {
    let tenant = Tenant::new(Uuid::from_u128(9)).unwrap();
    let cache = RoutingCache::default();
    let v1 = vec![row(id(1), None, StoreKind::Router, "v1")];
    let v2 = vec![row(id(1), None, StoreKind::Router, "v2")];
    let t = cache
        .get_or_load(tenant, 1, async { Ok(v1.clone()) })
        .await
        .unwrap();
    assert_eq!(t.nodes[&id(1)].name, "v1");
    let same = cache
        .get_or_load(tenant, 1, async {
            Err(StrataError::Model("must be served from the cache".into()))
        })
        .await
        .unwrap();
    assert!(Arc::ptr_eq(&t, &same));
    let t2 = cache
        .get_or_load(tenant, 2, async { Ok(v2.clone()) })
        .await
        .unwrap();
    assert_eq!(t2.nodes[&id(1)].name, "v2", "generation moved: reloaded");
    // a slow reader that saw generation 1 does not put its older tree back
    let old = cache
        .get_or_load(tenant, 1, async { Ok(v1.clone()) })
        .await
        .unwrap();
    assert_eq!(old.nodes[&id(1)].name, "v2");
    let cur = cache
        .get_or_load(tenant, 2, async {
            Err(StrataError::Model("must be served from the cache".into()))
        })
        .await
        .unwrap();
    assert_eq!(cur.nodes[&id(1)].name, "v2");
}

/// The load runs with no lock held: another tenant's cached read completes while it is open.
#[tokio::test]
async fn a_slow_load_does_not_block_other_tenants() {
    let (a, b) = (
        Tenant::new(Uuid::from_u128(1)).unwrap(),
        Tenant::new(Uuid::from_u128(2)).unwrap(),
    );
    let cache = RoutingCache::default();
    cache
        .get_or_load(b, 0, async {
            Ok(vec![row(id(2), None, StoreKind::Leaf, "b")])
        })
        .await
        .unwrap();
    let (release, gate) = tokio::sync::oneshot::channel::<()>();
    let (started_tx, started) = tokio::sync::oneshot::channel::<()>();
    let slow = tokio::spawn({
        let cache = cache.clone();
        async move {
            cache
                .get_or_load(a, 0, async move {
                    let _ = started_tx.send(());
                    gate.await.unwrap();
                    Ok(vec![row(id(1), None, StoreKind::Leaf, "a")])
                })
                .await
                .unwrap()
        }
    });
    started.await.unwrap();
    let b_tree = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        cache.get_or_load(b, 0, async {
            Err(StrataError::Model("b must be served from the cache".into()))
        }),
    )
    .await
    .expect("b's cached read is not blocked by a's load")
    .unwrap();
    assert!(b_tree.nodes.contains_key(&id(2)));
    tokio::time::timeout(std::time::Duration::from_secs(2), cache.invalidate(b))
        .await
        .expect("an invalidation is not blocked by a's load");
    release.send(()).unwrap();
    assert!(slow.await.unwrap().nodes.contains_key(&id(1)));
}

fn row(id: Uuid, parent: Option<Uuid>, kind: StoreKind, name: &str) -> RoutingRow {
    RoutingRow {
        id,
        parent_id: parent,
        kind,
        name: name.to_string(),
        description: format!("{name} store"),
        profile_vec: axis(&[(0, 1.0)]),
        embed_model: "BAAI/bge-m3@1024".to_string(),
        managed: false,
        filled_from: Vec::new(),
        moved_xid: 0,
        moves: 0,
    }
}

// ---------- embed_select / is_ambiguous ----------

#[test]
fn embed_select_takes_top_beam_plus_above_min_capped_at_twice_beam() {
    let s: Vec<(Uuid, f32)> = [0.9, 0.8, 0.7, 0.6, 0.5, 0.1]
        .iter()
        .enumerate()
        .map(|(i, v)| (id(i as u128), *v))
        .collect();
    // beam 2 → top 2, plus 0.7 and 0.6 (≥ 0.55) = 4 = cap
    assert_eq!(embed_select(&s, 2, 0.55), vec![id(0), id(1), id(2), id(3)]);
    // 0.5 also ≥ 0.4, but the cap is 2·beam = 4
    assert_eq!(embed_select(&s, 2, 0.4), vec![id(0), id(1), id(2), id(3)]);
    // nothing above min: exactly the top beam
    assert_eq!(embed_select(&s, 2, 0.95), vec![id(0), id(1)]);
}

#[test]
fn embed_select_keeps_top_beam_below_min_and_handles_empty() {
    let s = vec![(id(1), 0.2), (id(2), 0.1)];
    assert_eq!(embed_select(&s, 3, 0.35), vec![id(1), id(2)]);
    assert!(embed_select(&[], 3, 0.35).is_empty());
}

#[test]
fn is_ambiguous_on_close_top_two() {
    // values exactly representable in f32: margins 0.03125 and 0.0625
    assert!(is_ambiguous(&[(id(1), 0.5), (id(2), 0.46875)], 3, 0.9));
    assert!(!is_ambiguous(&[(id(1), 0.5), (id(2), 0.4375)], 3, 0.9));
    assert!(!is_ambiguous(&[(id(1), 0.9)], 3, 0.35));
    assert!(!is_ambiguous(&[], 3, 0.35));
}

#[test]
fn is_ambiguous_when_more_than_beam_clear_min_score() {
    let s = vec![(id(1), 0.9), (id(2), 0.7), (id(3), 0.6), (id(4), 0.5)];
    assert!(is_ambiguous(&s, 2, 0.4)); // 4 ≥ 0.4 > beam 2
    assert!(!is_ambiguous(&s, 2, 0.65)); // 2 ≥ 0.65, not > 2; margin 0.2
}

// ---------- Tree ----------

#[test]
fn tree_from_rows_builds_children_root_and_paths() {
    // rows deliberately out of order: children before parents
    let rows = vec![
        row(id(5), Some(id(2)), StoreKind::Leaf, "chemistry"),
        row(id(4), Some(id(2)), StoreKind::Leaf, "physics"),
        row(id(2), Some(id(1)), StoreKind::Router, "science"),
        row(id(1), None, StoreKind::Router, "library"),
        row(id(3), Some(id(1)), StoreKind::Router, "arts"),
    ];
    let t = Tree::from_rows(rows);
    assert_eq!(t.nodes.len(), 5);
    assert_eq!(t.root, Some(id(1)));
    assert_eq!(t.children[&id(1)], vec![id(2), id(3)]);
    assert_eq!(t.children[&id(2)], vec![id(4), id(5)]);
    assert!(!t.children.contains_key(&id(3)));
    assert_eq!(t.path(id(4)), vec!["library", "science", "physics"]);
    assert_eq!(t.path(id(1)), vec!["library"]);
    assert!(t.path(id(99)).is_empty());
}

// ---------- route: embed ----------

#[tokio::test]
async fn embed_strict_follows_a_single_branch() {
    let l = library();
    let out = route(
        &l.tree,
        l.root,
        &physics_q(),
        "q",
        &params(RouteMode::Embed, 1, 0.9),
        None,
    )
    .await;
    assert_eq!(out.leaves, vec![l.phys]);
    assert_eq!(out.mode_used, RouteMode::Embed);
    assert!(!out.laya_consulted);
    assert_eq!(out.laya_fallback, None);
}

#[tokio::test]
async fn flat_returns_every_leaf_under_the_root_without_laya() {
    let l = library();
    let oracle = FixedOracle::new(&[("library", 1.0)]);
    let out = route(
        &l.tree,
        l.root,
        &physics_q(),
        "q",
        &params(RouteMode::Flat, 1, 0.9),
        some(&oracle),
    )
    .await;
    assert_eq!(out.mode_used, RouteMode::Flat);
    assert_eq!(out.leaves.len(), 4, "every leaf, not a beam of them");
    for leaf in [l.phys, l.chem, l.music] {
        assert!(out.leaves.contains(&leaf));
    }
    assert_eq!(oracle.calls(), 0, "flat routing never consults laya");
    assert!(!out.laya_consulted);
    assert_eq!(out.laya_fallback, None);
}

#[tokio::test]
async fn embed_wide_caps_each_level_not_each_router() {
    let l = library();
    let out = route(
        &l.tree,
        l.root,
        &physics_q(),
        "q",
        &params(RouteMode::Embed, 3, 0.35),
        None,
    )
    .await;
    // per router, beam 3 would keep both children of sci AND of arts (fan-out 2 ≤ beam): all four
    // leaves, a flat search. Per level: phys 1.0, chem 0.5, then music/paint tie at 0.0 → top 3,
    // name asc breaks the tie.
    assert_eq!(out.leaves, vec![l.phys, l.chem, l.music]);
}

#[tokio::test]
async fn route_can_start_below_the_root() {
    let l = library();
    let wide = params(RouteMode::Embed, 3, 0.35);
    let out = route(&l.tree, l.sci, &physics_q(), "q", &wide, None).await;
    assert_eq!(out.leaves, vec![l.phys, l.chem]);
    // under arts both leaves score 0.0; beam 1 keeps the first child
    let strict = params(RouteMode::Embed, 1, 0.9);
    let out = route(&l.tree, l.arts, &physics_q(), "q", &strict, None).await;
    assert_eq!(out.leaves, vec![l.music]);
}

#[tokio::test]
async fn start_at_a_leaf_returns_it_without_consulting() {
    let l = library();
    let oracle = FixedOracle::new(&[("phys", 0.9)]);
    let out = route(
        &l.tree,
        l.phys,
        &physics_q(),
        "q",
        &params(RouteMode::Laya, 1, 0.9),
        some(&oracle),
    )
    .await;
    assert_eq!(out.leaves, vec![l.phys]);
    assert!(!out.laya_consulted);
    assert_eq!(oracle.calls(), 0);
}

#[tokio::test]
async fn router_without_children_contributes_nothing() {
    let mut t = Tree::default();
    let root = add(&mut t, None, StoreKind::Router, "root", e0());
    let out = route(
        &t,
        root,
        &e0(),
        "q",
        &params(RouteMode::Hybrid, 3, 0.35),
        None,
    )
    .await;
    assert!(out.leaves.is_empty());
    assert_eq!(out.laya_fallback, None);
}

#[tokio::test]
async fn unknown_start_returns_no_leaves() {
    let l = library();
    let out = route(
        &l.tree,
        id(42),
        &physics_q(),
        "q",
        &params(RouteMode::Embed, 3, 0.35),
        None,
    )
    .await;
    assert!(out.leaves.is_empty());
}

// ---------- route: laya ----------

#[tokio::test]
async fn laya_searches_the_embed_floor_plus_its_picks() {
    let l = library();
    let oracle = FixedOracle::new(&[
        ("sci", 0.1),
        ("arts", 0.9),
        ("phys", 0.5),
        ("chem", 0.5),
        ("music", 0.95),
        ("paint", 0.02),
    ]);
    let out = route(
        &l.tree,
        l.root,
        &physics_q(),
        "q",
        &params(RouteMode::Laya, 1, 0.9),
        some(&oracle),
    )
    .await;
    // The embed floor at the root is sci (0.707) even though Laya prefers arts (0.9): the query
    // reaches phys (the embed-correct leaf) and chem (Laya's pick) instead of only arts' music.
    assert_eq!(out.leaves, vec![l.phys, l.chem]);
    assert_eq!(out.mode_used, RouteMode::Laya);
    assert!(out.laya_consulted);
    assert_eq!(out.laya_fallback, None);
    // root + sci + arts: the floor made the sci branch searchable, so Laya is consulted there too
    assert_eq!(oracle.calls(), 3);
}

#[tokio::test]
async fn laya_caps_picks_at_twice_beam() {
    let mut t = Tree::default();
    let root = add(&mut t, None, StoreKind::Router, "root", axis(&[(9, 1.0)]));
    let l0 = add(&mut t, Some(root), StoreKind::Leaf, "l0", axis(&[(0, 1.0)]));
    let l1 = add(&mut t, Some(root), StoreKind::Leaf, "l1", axis(&[(1, 1.0)]));
    add(&mut t, Some(root), StoreKind::Leaf, "l2", axis(&[(2, 1.0)]));
    add(&mut t, Some(root), StoreKind::Leaf, "l3", axis(&[(3, 1.0)]));
    let oracle = FixedOracle::new(&[("l0", 0.5), ("l1", 0.5), ("l2", 0.5), ("l3", 0.5)]);
    let out = route(
        &t,
        root,
        &e0(),
        "q",
        &params(RouteMode::Laya, 1, 0.9),
        some(&oracle),
    )
    .await;
    // all four clear 0.15; cap 2·beam = 2; equal probabilities keep embed order
    assert_eq!(out.leaves, vec![l0, l1]);
}

#[tokio::test]
async fn laya_argmax_cannot_crowd_the_embed_floor_out() {
    let l = library();
    let oracle = FixedOracle::new(&[
        ("sci", 0.10),
        ("arts", 0.12),
        ("music", 0.05),
        ("paint", 0.11),
        ("phys", 0.05),
        ("chem", 0.05),
    ]);
    let out = route(
        &l.tree,
        l.root,
        &physics_q(),
        "q",
        &params(RouteMode::Laya, 1, 0.9),
        some(&oracle),
    )
    .await;
    // Nothing clears 0.15, so Laya falls back to an argmax at each router; the query still
    // reaches phys, which the wrong-only pick would have hidden, and the floor at arts is kept.
    assert!(out.leaves.contains(&l.phys), "{:?}", out.leaves);
    assert!(out.leaves.contains(&l.music), "{:?}", out.leaves);
    assert_eq!(out.leaves.len(), 2);
    assert_eq!(out.laya_fallback, None);
}

#[tokio::test]
async fn laya_cannot_crowd_the_embed_argmax_out() {
    let mut t = Tree::default();
    let root = add(&mut t, None, StoreKind::Router, "root", axis(&[(9, 1.0)]));
    let right = add(&mut t, Some(root), StoreKind::Leaf, "right", e0());
    let wrong1 = add(
        &mut t,
        Some(root),
        StoreKind::Leaf,
        "wrong1",
        axis(&[(1, 1.0)]),
    );
    let wrong2 = add(
        &mut t,
        Some(root),
        StoreKind::Leaf,
        "wrong2",
        axis(&[(2, 1.0)]),
    );
    // Both of Laya's picks are wrong; the embed argmax must still be searched.
    let oracle = FixedOracle::new(&[("right", 0.01), ("wrong1", 0.9), ("wrong2", 0.8)]);
    let out = route(
        &t,
        root,
        &e0(),
        "q",
        &params(RouteMode::Laya, 1, 0.35),
        some(&oracle),
    )
    .await;
    assert_eq!(out.leaves, vec![right, wrong1]);
    assert!(
        !out.leaves.contains(&wrong2),
        "cap 2·beam kept the floor, not both wrong picks"
    );
}

#[tokio::test]
async fn laya_error_falls_back_to_embed_and_stops_consulting() {
    let l = library();
    let oracle = ErrOracle::new("status 401");
    let out = route(
        &l.tree,
        l.root,
        &physics_q(),
        "q",
        &params(RouteMode::Laya, 1, 0.9),
        some(&oracle),
    )
    .await;
    assert_eq!(out.leaves, vec![l.phys]);
    assert!(out.laya_consulted);
    assert_eq!(out.laya_fallback.as_deref(), Some("status 401"));
    assert_eq!(
        oracle.calls(),
        1,
        "tripped after the first failure: one timeout per query at most"
    );
}

#[tokio::test]
async fn laya_without_oracle_is_unconfigured() {
    let l = library();
    let out = route(
        &l.tree,
        l.root,
        &physics_q(),
        "q",
        &params(RouteMode::Laya, 1, 0.9),
        None,
    )
    .await;
    assert_eq!(out.leaves, vec![l.phys]);
    assert!(!out.laya_consulted);
    assert_eq!(out.laya_fallback.as_deref(), Some("unconfigured"));
}

#[tokio::test]
async fn laya_with_one_child_is_option_count_and_not_called() {
    let mut t = Tree::default();
    let root = add(&mut t, None, StoreKind::Router, "root", e0());
    let only = add(&mut t, Some(root), StoreKind::Leaf, "only", e0());
    let oracle = FixedOracle::new(&[("only", 0.9)]);
    let out = route(
        &t,
        root,
        &e0(),
        "q",
        &params(RouteMode::Laya, 1, 0.9),
        some(&oracle),
    )
    .await;
    assert_eq!(out.leaves, vec![only]);
    assert_eq!(out.laya_fallback.as_deref(), Some("option_count"));
    assert!(!out.laya_consulted);
    assert_eq!(oracle.calls(), 0);
}

#[tokio::test]
async fn first_fallback_reason_is_kept() {
    // root has ONE child (option_count), mid has two (oracle error): the first reason wins
    let mut t = Tree::default();
    let root = add(&mut t, None, StoreKind::Router, "root", axis(&[(9, 1.0)]));
    let mid = add(&mut t, Some(root), StoreKind::Router, "mid", e0());
    let a = add(&mut t, Some(mid), StoreKind::Leaf, "a", e0());
    add(&mut t, Some(mid), StoreKind::Leaf, "b", axis(&[(1, 1.0)]));
    let oracle = ErrOracle::new("status 500");
    let out = route(
        &t,
        root,
        &e0(),
        "q",
        &params(RouteMode::Laya, 1, 0.9),
        some(&oracle),
    )
    .await;
    assert_eq!(out.leaves, vec![a]);
    assert_eq!(out.laya_fallback.as_deref(), Some("option_count"));
    assert!(out.laya_consulted);
    assert_eq!(oracle.calls(), 1);
}

#[tokio::test]
async fn laya_answer_naming_no_option_is_no_probabilities() {
    let l = library();
    let oracle = FixedOracle::new(&[]);
    let out = route(
        &l.tree,
        l.root,
        &physics_q(),
        "q",
        &params(RouteMode::Laya, 1, 0.9),
        some(&oracle),
    )
    .await;
    assert_eq!(out.leaves, vec![l.phys]);
    assert_eq!(out.laya_fallback.as_deref(), Some("no_probabilities"));
    assert_eq!(oracle.calls(), 1);
}

// ---------- route: hybrid ----------

#[tokio::test]
async fn hybrid_unambiguous_never_consults() {
    let l = library();
    let oracle = FixedOracle::new(&[("arts", 0.99), ("music", 0.99)]);
    let out = route(
        &l.tree,
        l.root,
        &physics_q(),
        "q",
        &params(RouteMode::Hybrid, 1, 0.9),
        some(&oracle),
    )
    .await;
    assert_eq!(out.leaves, vec![l.phys]);
    assert_eq!(out.mode_used, RouteMode::Hybrid);
    assert!(!out.laya_consulted);
    assert_eq!(out.laya_fallback, None);
    assert_eq!(oracle.calls(), 0);
}

#[tokio::test]
async fn hybrid_ambiguous_keeps_the_embed_shortlist() {
    let c = close_siblings();
    let oracle = FixedOracle::new(&[("x", 0.01), ("y", 0.01), ("z", 0.9)]);
    let p = params(RouteMode::Hybrid, 1, 0.35);
    let out = route(&c.tree, c.root, &e0(), "q", &p, some(&oracle)).await;
    // floor x,y + Laya's z = three candidates but the cap is 2*beam = 2: the embed shortlist
    // survives and z is crowded out, exactly as embed alone would answer.
    assert_eq!(out.leaves, vec![c.x, c.y]);
    assert!(out.laya_consulted);
    assert_eq!(out.laya_fallback, None);

    // with room under the cap, the same Laya pick joins the floor.
    let roomy = route(
        &c.tree,
        c.root,
        &e0(),
        "q",
        &params(RouteMode::Hybrid, 2, 0.35),
        some(&oracle),
    )
    .await;
    assert_eq!(roomy.leaves, vec![c.x, c.y, c.z]);
}

#[tokio::test]
async fn hybrid_ambiguous_embed_floor_is_the_embed_result() {
    let c = close_siblings();
    let embed = route(
        &c.tree,
        c.root,
        &e0(),
        "q",
        &params(RouteMode::Embed, 1, 0.35),
        None,
    )
    .await;
    assert_eq!(embed.leaves, vec![c.x, c.y]);
}

#[tokio::test]
async fn hybrid_ambiguous_oracle_error_falls_back_to_embed() {
    let c = close_siblings();
    let oracle = ErrOracle::new("timeout");
    let out = route(
        &c.tree,
        c.root,
        &e0(),
        "q",
        &params(RouteMode::Hybrid, 1, 0.35),
        some(&oracle),
    )
    .await;
    assert_eq!(out.leaves, vec![c.x, c.y]);
    assert!(out.laya_consulted);
    assert_eq!(out.laya_fallback.as_deref(), Some("timeout"));
}

#[tokio::test]
async fn hybrid_ambiguous_without_oracle_is_unconfigured() {
    let c = close_siblings();
    let out = route(
        &c.tree,
        c.root,
        &e0(),
        "q",
        &params(RouteMode::Hybrid, 1, 0.35),
        None,
    )
    .await;
    assert_eq!(out.leaves, vec![c.x, c.y]);
    assert!(!out.laya_consulted);
    assert_eq!(out.laya_fallback.as_deref(), Some("unconfigured"));
}

#[tokio::test]
async fn hybrid_union_does_not_duplicate_an_embed_pick() {
    let c = close_siblings();
    let oracle = FixedOracle::new(&[("x", 0.9), ("y", 0.01), ("z", 0.01)]);
    let out = route(
        &c.tree,
        c.root,
        &e0(),
        "q",
        &params(RouteMode::Hybrid, 1, 0.35),
        some(&oracle),
    )
    .await;
    // Laya picks x, which the embed floor already holds: the union keeps one x and the floor's y.
    assert_eq!(out.leaves, vec![c.x, c.y]);
}

#[tokio::test]
async fn tied_scores_break_by_name_ascending_not_creation_order() {
    // created zebra, mango, apple (all score 0.0 against e0); name asc must win over id order
    let mut t = Tree::default();
    let root = add(&mut t, None, StoreKind::Router, "root", axis(&[(9, 1.0)]));
    let _zebra = add(
        &mut t,
        Some(root),
        StoreKind::Leaf,
        "zebra",
        axis(&[(1, 1.0)]),
    );
    let mango = add(
        &mut t,
        Some(root),
        StoreKind::Leaf,
        "mango",
        axis(&[(2, 1.0)]),
    );
    let apple = add(
        &mut t,
        Some(root),
        StoreKind::Leaf,
        "apple",
        axis(&[(3, 1.0)]),
    );
    let out = route(
        &t,
        root,
        &e0(),
        "q",
        &params(RouteMode::Embed, 2, 0.9),
        None,
    )
    .await;
    assert_eq!(out.leaves, vec![apple, mango]);
}

// ---------- single-flight tree loads ----------

/// Misses that arrive while a load of the same tenant is in flight wait for it: N concurrent
/// misses run one load, and all get the tree it cached.
#[tokio::test]
async fn concurrent_misses_share_one_load() {
    let tenant = Tenant::new(Uuid::from_u128(11)).unwrap();
    let cache = RoutingCache::default();
    let loads = Arc::new(AtomicUsize::new(0));
    let (release, gate) = tokio::sync::oneshot::channel::<()>();
    let (started_tx, started) = tokio::sync::oneshot::channel::<()>();
    let first = tokio::spawn({
        let cache = cache.clone();
        let loads = Arc::clone(&loads);
        async move {
            cache
                .get_or_load(tenant, 0, async move {
                    loads.fetch_add(1, Ordering::SeqCst);
                    let _ = started_tx.send(());
                    gate.await.unwrap();
                    Ok(vec![row(id(1), None, StoreKind::Router, "first")])
                })
                .await
                .unwrap()
        }
    });
    started.await.unwrap(); // the first load is in flight
    let waiters: Vec<_> = (0..8)
        .map(|_| {
            let cache = cache.clone();
            let loads = Arc::clone(&loads);
            tokio::spawn(async move {
                cache
                    .get_or_load(tenant, 0, async move {
                        loads.fetch_add(1, Ordering::SeqCst);
                        Ok(vec![row(id(1), None, StoreKind::Router, "again")])
                    })
                    .await
                    .unwrap()
            })
        })
        .collect();
    // let every waiter reach the tenant's load lock; without single-flight each loads now
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    assert_eq!(loads.load(Ordering::SeqCst), 1, "waiters do not load");
    release.send(()).unwrap();
    let first = first.await.unwrap();
    assert_eq!(first.nodes[&id(1)].name, "first");
    for w in waiters {
        assert!(
            Arc::ptr_eq(&first, &w.await.unwrap()),
            "served the cached tree"
        );
    }
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    assert!(
        cache.inner.read().await.loading.is_empty(),
        "an idle tenant keeps no load lock"
    );
}

// ---------- concurrent laya calls per level ----------

/// Answers from `probs`; a call whose first option is not `sci` (the library's second level)
/// waits until `barrier` many such calls are in flight at once.
struct BarrierOracle {
    probs: HashMap<String, f32>,
    barrier: tokio::sync::Barrier,
    calls: AtomicUsize,
}

impl ChoiceOracle for BarrierOracle {
    fn choose<'a>(
        &'a self,
        _query: &'a str,
        options: &'a [(String, String)],
    ) -> BoxFut<'a, Result<HashMap<String, f32>>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let out: HashMap<String, f32> = options
            .iter()
            .filter_map(|(n, _)| self.probs.get(n).map(|p| (n.clone(), *p)))
            .collect();
        let wait = options[0].0 != "sci";
        Box::pin(async move {
            if wait {
                self.barrier.wait().await;
            }
            Ok(out)
        })
    }
}

#[tokio::test]
async fn routers_on_one_level_consult_laya_concurrently() {
    let l = library();
    let oracle = BarrierOracle {
        probs: [
            ("sci", 0.5),
            ("arts", 0.5),
            ("phys", 0.9),
            ("chem", 0.05),
            ("music", 0.9),
            ("paint", 0.05),
        ]
        .iter()
        .map(|(n, p)| (n.to_string(), *p))
        .collect(),
        // sci's and arts's calls (level 2) only finish once both are in flight
        barrier: tokio::sync::Barrier::new(2),
        calls: AtomicUsize::new(0),
    };
    let out = tokio::time::timeout(
        std::time::Duration::from_secs(3),
        route_with_budget(
            &l.tree,
            l.root,
            &physics_q(),
            "q",
            &params(RouteMode::Laya, 2, 0.9),
            some(&oracle),
            std::time::Duration::from_secs(30),
        ),
    )
    .await
    .expect("level 2's two laya calls run at the same time");
    assert_eq!(out.leaves.len(), 4);
    assert!(out.leaves.contains(&l.phys) && out.leaves.contains(&l.music));
    assert!(out.laya_consulted);
    assert_eq!(out.laya_fallback, None);
    assert_eq!(oracle.calls.load(Ordering::SeqCst), 3);
}

/// Fails the library's second-level calls: sci's slowly, arts's at once.
struct SlowFirstErrOracle {
    calls: AtomicUsize,
}

impl ChoiceOracle for SlowFirstErrOracle {
    fn choose<'a>(
        &'a self,
        _query: &'a str,
        options: &'a [(String, String)],
    ) -> BoxFut<'a, Result<HashMap<String, f32>>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let first = options[0].0.clone();
        Box::pin(async move {
            let laya_err = |message: &str| StrataError::Upstream {
                service: "laya",
                message: message.to_string(),
            };
            match first.as_str() {
                "sci" => Ok([("sci".to_string(), 0.5), ("arts".to_string(), 0.5)]
                    .into_iter()
                    .collect()),
                "phys" => {
                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                    Err(laya_err("sci down"))
                }
                _ => Err(laya_err("arts down")),
            }
        })
    }
}

/// Concurrent answers are applied in frontier order: the first router's failure is the
/// reported reason even when a later router's failure arrives first.
#[tokio::test]
async fn concurrent_laya_failures_report_in_frontier_order() {
    let l = library();
    let oracle = SlowFirstErrOracle {
        calls: AtomicUsize::new(0),
    };
    let out = route(
        &l.tree,
        l.root,
        &physics_q(),
        "q",
        &params(RouteMode::Laya, 2, 0.9),
        some(&oracle),
    )
    .await;
    assert_eq!(out.laya_fallback.as_deref(), Some("sci down"));
    assert!(out.laya_consulted);
    assert_eq!(
        out.leaves,
        vec![l.phys, l.chem],
        "both routers fell back to embed"
    );
    assert_eq!(oracle.calls.load(Ordering::SeqCst), 3);
}
