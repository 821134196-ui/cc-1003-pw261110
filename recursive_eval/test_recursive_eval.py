"""单元测试：规则求值、多路径、循环失源、交错批次与支撑计数不变量。

运行：python3 -I -m unittest recursive_eval.test_recursive_eval -v
"""

from __future__ import annotations

import unittest

from .demo import (
    edge,
    fuzz,
    reach,
    reachability_rules,
    scenario_cycle,
    scenario_diamond,
    scenario_interleaved,
)
from .dred import DRedEngine
from .naive import naive_eval
from .rules import Atom, Rule, Var
from .verify import equivalent, influence_cone, well_founded

X, Y, Z = Var("X"), Var("Y"), Var("Z")


class TestNaiveEval(unittest.TestCase):
    def test_transitive_closure_fixpoint(self) -> None:
        rules = reachability_rules()
        db = naive_eval(
            rules, {"edge": {("a", "b"), ("b", "c"), ("c", "d")}}
        )
        self.assertIn(reach("a", "d"), db["reach"])
        self.assertEqual(len(db["reach"]), 6)  # 3 条边 + 3 条间接路径

    def test_cycle_terminates(self) -> None:
        rules = reachability_rules()
        db = naive_eval(
            rules,
            {"edge": {("a", "b"), ("b", "c"), ("c", "a")}},
        )
        # 纯有限固定点：3 个节点两两可达（含自身），共 9 条
        self.assertEqual(len(db["reach"]), 9)

    def test_multiple_paths_dedup(self) -> None:
        rules = reachability_rules()
        db = naive_eval(
            rules,
            {"edge": {("a", "b"), ("b", "d"), ("a", "c"), ("c", "d")}},
        )
        # a->d 只有一条事实，不管有多少条路径
        self.assertEqual(
            sorted(f for f in db["reach"] if f == reach("a", "d")),
            [reach("a", "d")],
        )


class TestRuleValidation(unittest.TestCase):
    def test_unsafe_rule_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Rule.make(
                Atom.make("p", X, Y),
                [Atom.make("q", X)],  # Y 未在 body 出现
            )


class TestMultiPathDeletion(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = reachability_rules()
        self.engine = DRedEngine(
            self.rules,
            edb={"edge": {("a", "b"), ("b", "d"), ("a", "c"), ("c", "d")}},
        )

    def test_alternative_path_survives(self) -> None:
        result = self.engine.apply_batch(deletes=[edge("b", "d")])
        ok, _ = equivalent(self.engine, self.rules)
        self.assertTrue(ok)
        self.assertIn(reach("a", "d"), self.engine.db["reach"])
        self.assertEqual(result.net_idb_removed, {reach("b", "d")})
        self.assertEqual(result.net_idb_added, set())

    def test_both_paths_gone(self) -> None:
        self.engine.apply_batch(deletes=[edge("b", "d"), edge("c", "d")])
        ok, _ = equivalent(self.engine, self.rules)
        self.assertTrue(ok)
        self.assertNotIn(reach("a", "d"), self.engine.db["reach"])
        # 仍存活的边对应的基础事实不受影响
        self.assertIn(reach("a", "b"), self.engine.db["reach"])
        self.assertIn(reach("a", "c"), self.engine.db["reach"])


class TestCycleLosesSource(unittest.TestCase):
    def setUp(self) -> None:
        self.rules = reachability_rules()
        self.engine = DRedEngine(
            self.rules,
            edb={"edge": {("s", "p"), ("p", "q"), ("q", "r"), ("r", "p")}},
        )

    def test_cycle_cleared_when_source_removed(self) -> None:
        self.engine.apply_batch(deletes=[edge("s", "p")])
        ok, zombies = well_founded(self.engine, self.rules)
        self.assertTrue(ok, f"存在僵尸事实: {zombies}")
        # 来自 s 的事实全部消失；p/q/r 循环边仍在，循环本身合法存活
        remaining = self.engine.db["reach"]
        self.assertTrue(all(a != "s" for _, (a, _b) in remaining))
        self.assertIn(reach("p", "p"), remaining)

        # 再把循环边全部删掉：失去全部 EDB 来源，整圈必须清空
        self.engine.apply_batch(
            deletes=[edge("p", "q"), edge("q", "r"), edge("r", "p")]
        )
        ok, zombies = well_founded(self.engine, self.rules)
        self.assertTrue(ok, f"存在僵尸事实: {zombies}")
        self.assertEqual(self.engine.db.get("reach", set()), set())

    def test_cycle_reactivates(self) -> None:
        self.engine.apply_batch(deletes=[edge("s", "p")])
        self.engine.apply_batch(inserts=[edge("s", "p")])
        ok, _ = equivalent(self.engine, self.rules)
        self.assertTrue(ok)
        self.assertIn(reach("s", "r"), self.engine.db["reach"])
        self.assertIn(reach("s", "p"), self.engine.db["reach"])

    def test_self_loop_without_source_is_zombie_then_cleared(self) -> None:
        engine = DRedEngine(
            self.rules, edb={"edge": {("a", "b"), ("b", "b")}}
        )
        self.assertIn(reach("a", "b"), engine.db["reach"])
        engine.apply_batch(deletes=[edge("a", "b")])
        # b->b 自环仍在，但它自己是 EDB 事实，reach(b,b) 由它直接支撑
        self.assertIn(reach("b", "b"), engine.db["reach"])
        engine.apply_batch(deletes=[edge("b", "b")])
        self.assertEqual(engine.db.get("reach", set()), set())
        ok, zombies = well_founded(engine, self.rules)
        self.assertTrue(ok)


class TestInterleavedBatches(unittest.TestCase):
    def test_same_fact_insert_and_delete_cancel(self) -> None:
        rules = reachability_rules()
        engine = DRedEngine(rules, edb={"edge": {("1", "2")}})
        before = engine.snapshot()
        result = engine.apply_batch(
            inserts=[edge("5", "6")], deletes=[edge("5", "6")]
        )
        self.assertEqual(result.inserted_edb, set())
        self.assertEqual(result.deleted_edb, set())
        self.assertEqual(engine.snapshot(), before)

    def test_delete_nonexistent_is_noop(self) -> None:
        rules = reachability_rules()
        engine = DRedEngine(rules, edb={"edge": {("1", "2")}})
        result = engine.apply_batch(deletes=[edge("9", "0")])
        self.assertEqual(result.delete_phase.rounds, 0)
        self.assertEqual(result.net_idb_removed, set())

    def test_path_switch_between_alternatives(self) -> None:
        rules = reachability_rules()
        engine = DRedEngine(
            rules,
            edb={"edge": {("a", "b"), ("b", "d"), ("a", "d")}},
        )
        # 删直达边，两跳路径仍在：a->d 不应消失
        engine.apply_batch(deletes=[edge("a", "d")])
        self.assertIn(reach("a", "d"), engine.db["reach"])
        # 再删两跳路径的一段：a->d 才真正消失
        result = engine.apply_batch(deletes=[edge("b", "d")])
        self.assertIn(reach("a", "d"), result.net_idb_removed)
        ok, _ = equivalent(engine, rules)
        self.assertTrue(ok)

    def test_influence_cone_matches_net_deltas(self) -> None:
        rules = reachability_rules()
        engine = DRedEngine(rules, edb={"edge": {("1", "2"), ("2", "3")}})
        before = engine.snapshot()
        result = engine.apply_batch(
            inserts=[edge("3", "4")], deletes=[edge("1", "2")]
        )
        added, removed = influence_cone(
            before, engine.snapshot(), {"edge"}
        )
        self.assertEqual(added, result.net_idb_added)
        self.assertEqual(removed, result.net_idb_removed)


class TestSupportCountInvariant(unittest.TestCase):
    def test_counts_always_positive_for_alive_facts(self) -> None:
        rules = reachability_rules()
        engine = DRedEngine(
            rules,
            edb={"edge": {("a", "b"), ("b", "c"), ("a", "c")}},
        )
        # a->c 有两条支撑：直达边 + 经 b 的两跳
        self.assertGreaterEqual(engine.counts[reach("a", "c")], 2)
        engine.apply_batch(deletes=[edge("a", "c")])
        # 直达边没了，两跳推导仍在 -> 事实存活且计数恰好为 1
        self.assertIn(reach("a", "c"), engine.db["reach"])
        self.assertEqual(engine.counts[reach("a", "c")], 1)
        engine.apply_batch(deletes=[edge("b", "c")])
        self.assertNotIn(reach("a", "c"), engine.db["reach"])
        self.assertNotIn(reach("a", "c"), engine.counts)


class TestDemoScenarios(unittest.TestCase):
    def test_all_demo_scenarios(self) -> None:
        scenario_diamond()
        scenario_cycle()
        scenario_interleaved()

    def test_fuzz(self) -> None:
        fuzz(trials=60, seed=42)


if __name__ == "__main__":
    unittest.main()
