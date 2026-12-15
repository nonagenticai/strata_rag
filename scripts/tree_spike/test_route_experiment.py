"""Unit tests for the A0 routing prototype's pure logic (run with uv --with numpy)."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("route_experiment", HERE / "route_experiment.py")
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
sys.modules["route_experiment"] = mod
spec.loader.exec_module(mod)


class RoutingExperimentTests(unittest.TestCase):
    def test_build_tree_covers_every_doc_once_in_a_leaf(self) -> None:
        docs = [mod.Doc(str(i), "confluence" if i % 2 else "jira", f"t{i}", "x") for i in range(20)]
        rng = np.random.default_rng(3)
        vecs = rng.normal(size=(20, 16)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        for shape in ("semantic", "source_type"):
            nodes, root = mod.build_tree(shape, docs, vecs, leaf_docs=4, fanout=2)
            leaves = [n for n in nodes.values() if n.kind == "leaf"]
            assigned = sorted(i for leaf in leaves for i in leaf.docs)
            self.assertEqual(assigned, list(range(20)))
            self.assertEqual(nodes[root].kind, "root")

    def test_greedy_uses_beam_and_returns_leaves(self) -> None:
        nodes = {
            "r": mod.Node("r", "root", "root", children=["a", "b"]),
            "a": mod.Node("a", "a", "leaf", parent="r", docs=[0]),
            "b": mod.Node("b", "b", "leaf", parent="r", docs=[1]),
        }
        vecs = {"a": np.array([1.0, 0.0], dtype=np.float32), "b": np.array([0.0, 1.0], dtype=np.float32)}
        q = np.array([0.9, 0.1], dtype=np.float32)
        self.assertEqual(mod.route_greedy(nodes, "r", q, vecs, beam=1, min_score=0.5), ["a"])
        self.assertEqual(set(mod.route_greedy(nodes, "r", q, vecs, beam=2, min_score=0.5)), {"a", "b"})

    def test_global_multilevel_ancestor_score_reaches_descendant_leaves(self) -> None:
        nodes = {
            "r": mod.Node("r", "root", "root", children=["g"]),
            "g": mod.Node("g", "g", "router", parent="r", children=["l1", "l2"], docs=[0, 1]),
            "l1": mod.Node("l1", "l1", "leaf", parent="g", docs=[0]),
            "l2": mod.Node("l2", "l2", "leaf", parent="g", docs=[1]),
        }
        reps = {
            "g": {"mean": np.array([1.0, 0.0], dtype=np.float32)},
            "l1": {"mean": np.array([0.0, 1.0], dtype=np.float32)},
            "l2": {"mean": np.array([0.0, 1.0], dtype=np.float32)},
        }
        q = np.array([1.0, 0.0], dtype=np.float32)
        chosen = mod.select_global(nodes, q, reps, "mean", k_leaves=1, multilevel=True, multi_k=1)
        self.assertIn(chosen[0], {"l1", "l2"})
        leaf_only = mod.select_global(nodes, q, reps, "mean", k_leaves=1, multilevel=False, multi_k=1)
        self.assertIn(leaf_only[0], {"l1", "l2"})

    def test_evaluate_doc_recall_and_all_gold(self) -> None:
        nodes = {
            "l1": mod.Node("l1", "l1", "leaf", docs=[0, 1]),
            "l2": mod.Node("l2", "l2", "leaf", docs=[2]),
        }
        doc_index = {"d0": 0, "d1": 1, "d2": 2}
        dr, all_gold, lr = mod.evaluate(nodes, ["l1"], ["d0", "d1", "d2"], doc_index)
        self.assertAlmostEqual(dr, 2 / 3)
        self.assertEqual(all_gold, 0.0)
        self.assertAlmostEqual(lr, 0.5)


if __name__ == "__main__":
    unittest.main()
