use std::collections::{HashMap, HashSet};

use uuid::Uuid;

use crate::db::stores::{RoutingRow, StoreKind};
use crate::error::{Result, StrataError};

#[derive(Debug, Clone)]
pub struct TreeNode {
    pub id: Uuid,
    pub parent_id: Option<Uuid>,
    pub kind: StoreKind,
    pub name: String,
    pub description: String,
    pub profile_vec: Vec<f32>,
    /// `stores.embed_model` (`"{model}@{dims}"`).
    pub embed_model: String,
    /// As `RoutingRow`'s.
    pub managed: bool,
    pub filled_from: Vec<Uuid>,
    pub moved_xid: i64,
}

#[derive(Debug, Default)]
pub struct Tree {
    pub nodes: HashMap<Uuid, TreeNode>,
    pub children: HashMap<Uuid, Vec<Uuid>>,
    pub root: Option<Uuid>,
    /// How many stores have no parent (D90: more than one makes a query without `root_id`
    /// ambiguous).
    pub root_count: usize,
    /// `RoutingRow::moves`: a later value means that documents may be in other leaves by now.
    pub moves: i64,
}

impl Tree {
    /// Builds the tree from all store rows, in any order. Children are sorted by id (uuid v7 = creation
    /// order) so routing is deterministic. If several rows have no parent, the smallest id is the root.
    pub fn from_rows(rows: Vec<RoutingRow>) -> Tree {
        let mut tree = Tree::default();
        for row in rows {
            tree.moves = row.moves;
            match row.parent_id {
                Some(parent) => tree.children.entry(parent).or_default().push(row.id),
                None => {
                    tree.root_count += 1;
                    if tree.root.is_none_or(|r| row.id < r) {
                        tree.root = Some(row.id);
                    }
                }
            }
            tree.nodes.insert(
                row.id,
                TreeNode {
                    id: row.id,
                    parent_id: row.parent_id,
                    kind: row.kind,
                    name: row.name,
                    description: row.description,
                    profile_vec: row.profile_vec,
                    embed_model: row.embed_model,
                    managed: row.managed,
                    filled_from: row.filled_from,
                    moved_xid: row.moved_xid,
                },
            );
        }
        for kids in tree.children.values_mut() {
            kids.sort();
        }
        tree
    }

    /// The first store at or below `start`, or above it up to the root, whose `embed_model` is not
    /// `configured`, as an `EmbedModelMismatch`. Every store a query routes through must share the
    /// query's vector space; an ancestor is checked too because its `profile_vec` already averages
    /// the subtree's vectors, so a mismatch there means the tree is mixed (refuse rather than serve
    /// part of it).
    pub fn check_embed_model(&self, start: Uuid, configured: &str) -> Result<()> {
        let mismatch = |node: &TreeNode| StrataError::EmbedModelMismatch {
            store_id: node.id,
            store_model: node.embed_model.clone(),
            configured: configured.to_string(),
        };
        let mut up = self.nodes.get(&start).and_then(|n| n.parent_id);
        let mut hops = 0;
        while let Some(id) = up {
            let Some(node) = self.nodes.get(&id) else {
                break;
            };
            if node.embed_model != configured {
                return Err(mismatch(node));
            }
            hops += 1;
            if hops > self.nodes.len() {
                break; // cycle guard, as in `path`
            }
            up = node.parent_id;
        }
        let mut stack = vec![start];
        let mut seen = HashSet::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue; // cycle guard, as in `path`
            }
            let Some(node) = self.nodes.get(&id) else {
                continue;
            };
            if node.embed_model != configured {
                return Err(mismatch(node));
            }
            if let Some(kids) = self.children.get(&id) {
                stack.extend(kids.iter().copied());
            }
        }
        Ok(())
    }

    /// Names from the root down to `id` (inclusive). Unknown id → empty.
    pub fn path(&self, id: Uuid) -> Vec<String> {
        let mut names = Vec::new();
        let mut cur = Some(id);
        while let Some(c) = cur {
            let Some(node) = self.nodes.get(&c) else {
                break;
            };
            names.push(node.name.clone());
            if names.len() > self.nodes.len() {
                break; // cycle guard; the schema forbids cycles, this only bounds a corrupt tree
            }
            cur = node.parent_id;
        }
        names.reverse();
        names
    }
}
