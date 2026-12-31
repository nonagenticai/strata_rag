use std::sync::Arc;

use uuid::Uuid;

use crate::db::platform::PlatformPack;
use crate::db::stores::StoreKind;
use crate::error::StrataError;
use crate::precedence::Layer;
use crate::routing::{RouteMode, Tree};
use crate::tenant::Tenant;

use super::engine::{
    PlatformStores, Readable, Targets, chunk_filter, effective_rerank_candidates, readable_leaves,
    targets, validate,
};
use super::*;

#[test]
fn request_knob_overrides_are_validated() {
    let ok = QueryRequest {
        rerank_candidates: Some(4),
        ef_search: Some(crate::db::search::MAX_EF_SEARCH),
        exact_scan_max_chunks: Some(0),
        ..QueryRequest::new("x")
    };
    assert!(validate(&ok).is_ok(), "{:?}", validate(&ok));
    for (bad, needle) in [
        (
            QueryRequest {
                rerank_candidates: Some(0),
                ..QueryRequest::new("x")
            },
            "rerank_candidates",
        ),
        (
            QueryRequest {
                ef_search: Some(0),
                ..QueryRequest::new("x")
            },
            "ef_search",
        ),
        (
            QueryRequest {
                ef_search: Some(crate::db::search::MAX_EF_SEARCH + 1),
                ..QueryRequest::new("x")
            },
            "ef_search",
        ),
        (
            QueryRequest {
                exact_scan_max_chunks: Some(crate::config::MAX_EXACT_SCAN_MAX_CHUNKS + 1),
                ..QueryRequest::new("x")
            },
            "exact_scan_max_chunks",
        ),
    ] {
        match validate(&bad) {
            Err(StrataError::InvalidInput(m)) => assert!(m.contains(needle), "{m}"),
            other => panic!("must be rejected, got {other:?}"),
        }
    }
}

#[test]
fn query_request_defaults() {
    let r: QueryRequest = serde_json::from_str(r#"{"query":"x"}"#).unwrap();
    assert_eq!(r.top_k, 8);
    assert_eq!(r.beam, 3);
    assert!((r.min_score - 0.35).abs() < 1e-6);
    assert_eq!(r.route_mode, RouteMode::Hybrid);
    assert_eq!(r.root_id, None);
    assert_eq!(r.sources, None);
    assert!(!r.expand);
    assert!(!QueryRequest::new("x").expand);
    let n = QueryRequest::new("x");
    assert_eq!((n.top_k, n.beam, n.route_mode), (8, 3, RouteMode::Hybrid));
    assert!((n.min_score - 0.35).abs() < 1e-6);
    assert_eq!(n.sources, None);
}

#[test]
fn multi_leaf_hierarchical_uses_the_wider_rerank_budget_only_when_routed() {
    // Leaf / leaf_ids / hybrid searches keep the deployment's rerank_candidates.
    assert_eq!(effective_rerank_candidates(20, 100, None, false), 20);
    // A routed multi-leaf hierarchical search widens to the hierarchical budget.
    assert_eq!(effective_rerank_candidates(20, 100, None, true), 100);
    // The deployment's global rerank_candidates is a floor when it is set wider.
    assert_eq!(effective_rerank_candidates(120, 100, None, true), 120);
    // A request can only lower the resolved deployment budget, never raise it.
    assert_eq!(effective_rerank_candidates(20, 100, Some(40), true), 40);
    assert_eq!(effective_rerank_candidates(20, 100, Some(150), true), 100);
    // The hard search ceiling still applies to both paths.
    let over = crate::search::MAX_CANDIDATES + 1000;
    assert_eq!(
        effective_rerank_candidates(over, 100, None, false),
        crate::search::MAX_CANDIDATES
    );
    assert_eq!(
        effective_rerank_candidates(over, over, None, true),
        crate::search::MAX_CANDIDATES
    );
    assert_eq!(effective_rerank_candidates(500, 500, None, true), 500);
}

#[test]
fn beam_is_bounded_like_every_other_knob() {
    let ok = QueryRequest {
        beam: MAX_BEAM,
        ..QueryRequest::new("x")
    };
    assert!(validate(&ok).is_ok(), "the cap itself is accepted");
    for beam in [0, MAX_BEAM + 1] {
        let bad = QueryRequest {
            beam,
            ..QueryRequest::new("x")
        };
        match validate(&bad) {
            Err(StrataError::InvalidInput(m)) => {
                assert!(
                    m.contains(&MAX_BEAM.to_string()),
                    "message names the cap: {m}"
                );
            }
            other => panic!("beam {beam} must be rejected, got {other:?}"),
        }
    }
}

#[test]
fn filters_parse_and_validate() {
    let r: QueryRequest = serde_json::from_str(
        r#"{"query":"x","source_ids":["a","b"],"sources":["slack"," gmail ","slack"],"metadata":{"lang":"en"}}"#,
    )
    .unwrap();
    let f = chunk_filter(&r).unwrap();
    assert_eq!(f.source_ids, Some(vec!["a".to_string(), "b".to_string()]));
    assert_eq!(
        f.sources,
        Some(vec!["slack".to_string(), "gmail".to_string()])
    );
    assert_eq!(f.metadata, Some(serde_json::json!({"lang": "en"})));
    assert!(chunk_filter(&QueryRequest::new("x")).unwrap().is_empty());
    for bad in [
        r#"{"query":"x","source_ids":[]}"#,
        r#"{"query":"x","source_ids":[" "]}"#,
        r#"{"query":"x","sources":[]}"#,
        r#"{"query":"x","sources":[" "]}"#,
        r#"{"query":"x","metadata":[1]}"#,
        r#"{"query":"x","metadata":"a"}"#,
    ] {
        let r: QueryRequest = serde_json::from_str(bad).unwrap();
        assert!(
            matches!(chunk_filter(&r), Err(StrataError::InvalidInput(_))),
            "{bad}"
        );
    }
}

#[test]
fn sources_filter_is_case_sensitive_and_capped_at_distinct_labels() {
    // Case-sensitive: "Gmail" and "gmail" are distinct labels.
    let r: QueryRequest =
        serde_json::from_str(r#"{"query":"x","sources":["Gmail","gmail","Gmail"]}"#).unwrap();
    let f = chunk_filter(&r).unwrap();
    assert_eq!(
        f.sources,
        Some(vec!["Gmail".to_string(), "gmail".to_string()])
    );
    assert!(!f.is_empty(), "a sources-only filter is still a filter");

    // Duplicates collapse before the distinct-label cap.
    let at_cap: Vec<String> = (0..MAX_FILTER_SOURCES).map(|i| format!("s{i}")).collect();
    let dup = QueryRequest {
        sources: Some(
            at_cap
                .iter()
                .cloned()
                .chain(at_cap.iter().cloned())
                .collect(),
        ),
        ..QueryRequest::new("x")
    };
    assert_eq!(
        chunk_filter(&dup).unwrap().sources.unwrap().len(),
        MAX_FILTER_SOURCES
    );

    let over: Vec<String> = (0..=MAX_FILTER_SOURCES).map(|i| format!("s{i}")).collect();
    let bad = QueryRequest {
        sources: Some(over),
        ..QueryRequest::new("x")
    };
    match chunk_filter(&bad) {
        Err(StrataError::InvalidInput(m)) => {
            assert!(
                m.contains("sources") && m.contains(&MAX_FILTER_SOURCES.to_string()),
                "{m}"
            )
        }
        other => panic!("over the cap must be rejected, got {other:?}"),
    }
}

#[test]
fn query_length_is_capped_in_chars() {
    let at_cap = QueryRequest::new("é".repeat(MAX_QUERY_CHARS));
    assert!(
        validate(&at_cap).is_ok(),
        "4096 chars (8192 bytes) is allowed"
    );
    let over = QueryRequest::new("é".repeat(MAX_QUERY_CHARS + 1));
    assert!(matches!(validate(&over), Err(StrataError::InvalidInput(_))));
}

#[test]
fn at_most_one_target_kind_and_no_empty_lists() {
    let id = Uuid::now_v7();
    let ok: QueryRequest =
        serde_json::from_value(serde_json::json!({"query": "x", "leaf_ids": [id, id]})).unwrap();
    assert!(validate(&ok).is_ok());
    for bad in [
        serde_json::json!({"query": "x", "root_id": id, "leaf_ids": [id]}),
        serde_json::json!({"query": "x", "root_id": id, "root_ids": [id]}),
        serde_json::json!({"query": "x", "root_ids": [id], "leaf_ids": [id]}),
        serde_json::json!({"query": "x", "leaf_ids": []}),
        serde_json::json!({"query": "x", "root_ids": []}),
        serde_json::json!({"query": "x", "leaf_ids": vec![id; MAX_QUERY_STORES + 1]}),
    ] {
        let r: QueryRequest = serde_json::from_value(bad.clone()).unwrap();
        assert!(
            matches!(validate(&r), Err(StrataError::InvalidInput(_))),
            "{bad}"
        );
    }
}

fn node(id: Uuid, parent_id: Option<Uuid>, kind: StoreKind) -> crate::routing::TreeNode {
    crate::routing::TreeNode {
        id,
        parent_id,
        kind,
        name: id.to_string(),
        description: String::new(),
        profile_vec: Vec::new(),
        embed_model: "m@4".to_string(),
        managed: false,
        filled_from: Vec::new(),
        moved_xid: 0,
    }
}

/// A router `root` with one leaf `leaf`.
fn small_tree(root: Uuid, leaf: Uuid) -> Tree {
    let mut tree = Tree::default();
    tree.nodes.insert(root, node(root, None, StoreKind::Router));
    tree.nodes
        .insert(leaf, node(leaf, Some(root), StoreKind::Leaf));
    tree.children.insert(root, vec![leaf]);
    tree.root = Some(root);
    tree.root_count = 1;
    tree
}

#[test]
fn readable_leaves_admits_own_leaves_only() {
    let (root, leaf, other) = (Uuid::from_u128(1), Uuid::from_u128(2), Uuid::from_u128(3));
    let r = Readable::own(Arc::new(small_tree(root, leaf)));
    assert_eq!(readable_leaves(&r, &[leaf, leaf]).unwrap(), vec![leaf]);
    assert!(matches!(
        readable_leaves(&r, &[leaf, other]),
        Err(StrataError::NotFound(_))
    ));
    assert!(matches!(
        readable_leaves(&r, &[root]),
        Err(StrataError::InvalidInput(_))
    ));
}

/// A leaf that a split turned into a router stands for the leaves strata made of it.
#[test]
fn a_split_leaf_is_still_named_by_its_id() {
    let id = Uuid::from_u128;
    let (root, split, own) = (id(1), id(2), id(6));
    let mut tree = small_tree(root, own);
    tree.children.insert(root, vec![split, own]);
    tree.nodes
        .insert(split, node(split, Some(root), StoreKind::Router));
    tree.children.insert(split, vec![id(3), id(4), id(5)]);
    for (leaf, managed) in [(id(3), true), (id(4), true), (id(5), false)] {
        let mut leaf = node(leaf, Some(split), StoreKind::Leaf);
        leaf.managed = managed;
        tree.nodes.insert(leaf.id, leaf);
    }
    let r = Readable::own(Arc::new(tree));
    let mut found = readable_leaves(&r, &[id(4), split, own]).unwrap();
    assert_eq!(found[0], id(4));
    found.sort();
    assert_eq!(
        found,
        vec![id(3), id(4), own],
        "each leaf once; the one a caller added below is not part of the old leaf"
    );
}

fn pack(key: &str, version: i32, root_id: Uuid) -> PlatformPack {
    PlatformPack {
        key: key.to_string(),
        version,
        root_id,
        published_at: None,
        retired_at: None,
    }
}

#[test]
fn readable_admits_granted_pack_subtrees_only() {
    let id = Uuid::from_u128;
    let (own_root, own_leaf) = (id(1), id(2));
    // the platform owner's tree: a granted pack (10 → 11) and a store outside every granted
    // pack (20 → 21: a draft or excluded pack's root, not in `packs`)
    let mut platform = small_tree(id(10), id(11));
    platform
        .nodes
        .insert(id(20), node(id(20), None, StoreKind::Router));
    platform
        .nodes
        .insert(id(21), node(id(21), Some(id(20)), StoreKind::Leaf));
    platform.children.insert(id(20), vec![id(21)]);
    let owner = Tenant::new(id(99)).unwrap();
    let r = Readable {
        own: Arc::new(small_tree(own_root, own_leaf)),
        platform: Some(PlatformStores::new(
            owner,
            Arc::new(platform),
            vec![pack("industry/retail", 2, id(10))],
        )),
    };
    assert_eq!(
        readable_leaves(&r, &[own_leaf, id(11)]).unwrap(),
        vec![own_leaf, id(11)]
    );
    assert!(matches!(
        readable_leaves(&r, &[id(21)]),
        Err(StrataError::NotFound(_))
    ));
    assert_eq!(r.layer(own_leaf), Some(Layer::Tenant));
    assert_eq!(r.layer(id(10)), Some(Layer::Platform));
    assert_eq!(r.layer(id(20)), None);
    assert_eq!(r.provider_owner(id(11), Tenant::new(id(5)).unwrap()), owner);
    assert_eq!(r.pack(id(11)).map(|p| p.version), Some(2));
    assert_eq!(r.pack(own_leaf), None);
    assert_eq!(
        r.store_path(id(11)),
        [
            "industry/retail".to_string(),
            id(10).to_string(),
            id(11).to_string()
        ]
    );
    assert_eq!(
        r.store_path(own_leaf),
        [own_root.to_string(), own_leaf.to_string()]
    );
    // a platform root names a target; an ungranted one is 404
    let req = |root_id: Uuid| QueryRequest {
        root_id: Some(root_id),
        ..QueryRequest::new("x")
    };
    assert_eq!(
        targets(&r, &req(id(10))).unwrap(),
        Some(Targets::Roots(vec![id(10)]))
    );
    assert!(matches!(
        targets(&r, &req(id(20))),
        Err(StrataError::NotFound(_))
    ));
    // no store named: the caller's own tree plus every granted platform pack root
    assert_eq!(
        targets(&r, &QueryRequest::new("x")).unwrap(),
        Some(Targets::Roots(vec![own_root, id(10)]))
    );
}

#[test]
fn platform_query_fields_validate() {
    let ok: QueryRequest = serde_json::from_value(serde_json::json!({
        "query": "x", "supersedes": ["hr/leave"], "platform_penalty": 0.0,
        "platform_min_score": -2.5
    }))
    .unwrap();
    assert!(validate(&ok).is_ok());
    for bad in [
        serde_json::json!({"query": "x", "platform_penalty": 1.5}),
        serde_json::json!({"query": "x", "platform_penalty": -0.1}),
        serde_json::json!({"query": "x", "supersedes": ["Not A Key"]}),
        serde_json::json!({"query": "x", "supersedes": vec!["k"; MAX_QUERY_SUPERSEDES + 1]}),
    ] {
        let r: QueryRequest = serde_json::from_value(bad.clone()).unwrap();
        assert!(
            matches!(validate(&r), Err(StrataError::InvalidInput(_))),
            "{bad}"
        );
    }
}

#[test]
fn routing_info_omits_absent_fallback() {
    let info = RoutingInfo {
        mode_used: Some(RouteMode::Embed),
        leaves: vec![],
        laya_consulted: false,
        laya_fallback: None,
        summary_hits: Vec::new(),
        bridge: Vec::new(),
    };
    let v = serde_json::to_value(&info).unwrap();
    assert_eq!(
        v,
        serde_json::json!({"mode_used": "embed", "leaves": [], "laya_consulted": false})
    );
}

#[test]
fn min_rerank_score_is_validated() {
    let ok: QueryRequest =
        serde_json::from_value(serde_json::json!({"query": "x", "min_rerank_score": 0.8})).unwrap();
    assert!(validate(&ok).is_ok());
    for bad in [
        serde_json::json!({"query": "x", "min_rerank_score": 1.5}),
        serde_json::json!({"query": "x", "min_rerank_score": -0.1}),
    ] {
        let r: QueryRequest = serde_json::from_value(bad.clone()).unwrap();
        assert!(
            matches!(validate(&r), Err(StrataError::InvalidInput(_))),
            "{bad}"
        );
    }
}
