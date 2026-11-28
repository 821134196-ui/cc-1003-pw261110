"""演示与随机 fuzz：添加/删除交错批次下的增量维护与从头计算核对。

运行：python3 -I -m recursive_eval.demo
"""

from __future__ import annotations

import random
from typing import Any, Sequence

from .dred import DRedEngine
from .naive import naive_eval
from .rules import Atom, Fact, Rule, Var
from .verify import (
    assert_equivalent,
    influence_cone,
    well_founded,
)

X, Y, Z = Var("X"), Var("Y"), Var("Z")


def reachability_rules() -> list[Rule]:
    """reach(X,Y) :- edge(X,Y);  reach(X,Z) :- edge(X,Y), reach(Y,Z)。"""
    return [
        Rule.make(
            Atom.make("reach", X, Y),
            [Atom.make("edge", X, Y)],
        ),
        Rule.make(
            Atom.make("reach", X, Z),
            [Atom.make("edge", X, Y), Atom.make("reach", Y, Z)],
        ),
    ]


def edge(a: Any, b: Any) -> Fact:
    return ("edge", (a, b))


def reach(a: Any, b: Any) -> Fact:
    return ("reach", (a, b))


def _print_facts(title: str, facts: set[Fact]) -> None:
    rendered = ", ".join(f"{a}->{b}" for _, (a, b) in sorted(facts)) or "(空)"
    print(f"    {title}: {rendered}")


def _check(engine: DRedEngine, rules: Sequence[Rule], label: str) -> None:
    assert_equivalent(engine, rules)
    ok, zombies = well_founded(engine, rules)
    if not ok:
        raise AssertionError(f"[{label}] 发现僵尸事实: {zombies}")
    print(f"    [核对] 与从头计算一致；无循环僵尸事实 ✓")


def scenario_diamond() -> None:
    """场景一：多条路径——删掉一条边不能把仍有另一条路径的事实删掉。"""
    print("=" * 72)
    print("场景一：多路径（菱形图 a->b->d 与 a->c->d），删除其中一条路径")
    print("=" * 72)
    rules = reachability_rules()
    engine = DRedEngine(
        rules,
        edb={"edge": {("a", "b"), ("b", "d"), ("a", "c"), ("c", "d")}},
    )
    _check(engine, rules, "菱形-初始")
    _print_facts("初始 reach", engine.db["reach"])

    before = engine.snapshot()
    result = engine.apply_batch(deletes=[edge("b", "d")])
    print(f"  批次: 删 edge(b,d)  -> {result.summary()}")
    _print_facts("IDB 净减", result.net_idb_removed)
    _print_facts("删除影响锥", result.delete_cone)
    _check(engine, rules, "菱形-删边")
    added, removed = influence_cone(before, engine.snapshot(), {"edge"})
    assert reach("a", "d") in engine.db["reach"], "另一条路径 a->c->d 必须保住"
    assert removed == {reach("b", "d")}, f"只应净减 b->d，实际 {removed}"
    assert added == set()
    print("    [断言] reach(a,d) 由 a->c->d 救回，仅净减 reach(b,d) ✓")


def scenario_cycle() -> None:
    """场景二：循环失去来源——互相引用不能让事实永久存活。"""
    print("=" * 72)
    print("场景二：循环 p->q->r->p，先断外部入口 s->p，再清空循环边")
    print("=" * 72)
    rules = reachability_rules()
    engine = DRedEngine(
        rules,
        edb={"edge": {("s", "p"), ("p", "q"), ("q", "r"), ("r", "p")}},
    )
    _check(engine, rules, "循环-初始")
    _print_facts("初始 reach", engine.db["reach"])

    # 第一步：断开外部入口。来自 s 的事实消失，但循环边本身还在，
    # 循环由现存 EDB 边合法支撑，不是僵尸
    result = engine.apply_batch(deletes=[edge("s", "p")])
    print(f"  批次: 删 edge(s,p)  -> {result.summary()}")
    _print_facts("IDB 净减", result.net_idb_removed)
    _check(engine, rules, "循环-断入口")
    remaining = engine.db["reach"]
    assert all(a != "s" for _, (a, _b) in remaining), "来自 s 的事实必须全消失"
    assert reach("p", "p") in remaining, "循环边仍在，循环本身合法存活"
    print("    [断言] s 的事实全部消失；循环边尚在，循环合法存活 ✓")

    # 第二步：清空循环边。循环失去全部 EDB 来源，必须整圈消失，
    # 不能靠互相引用保住任何事实
    result = engine.apply_batch(
        deletes=[edge("p", "q"), edge("q", "r"), edge("r", "p")]
    )
    print(f"  批次: 清空全部循环边 -> {result.summary()}")
    _print_facts("IDB 净减", result.net_idb_removed)
    _check(engine, rules, "循环-失源")
    assert engine.db.get("reach", set()) == set(), "失源循环必须整圈清空"
    print("    [断言] 循环没有保住任何僵尸事实，reach 全部清空 ✓")

    # 来源接回：循环应重新被激活
    result = engine.apply_batch(
        inserts=[edge("s", "p"), edge("p", "q"), edge("q", "r"), edge("r", "p")]
    )
    print(f"  批次: 接回全部边     -> {result.summary()}")
    _check(engine, rules, "循环-接回")
    assert reach("s", "r") in engine.db["reach"]
    print("    [断言] 来源接回后循环重新激活，reach(s,r) 恢复 ✓")


def scenario_interleaved() -> None:
    """场景三：添加/删除交错的多个批次，逐批核对收敛与传播范围。"""
    print("=" * 72)
    print("场景三：交错批次（同批又增又删先抵消），逐批从头计算核对")
    print("=" * 72)
    rules = reachability_rules()
    engine = DRedEngine(rules, edb={"edge": {("1", "2"), ("2", "3")}})
    _check(engine, rules, "交错-初始")

    batches = [
        # 新增一条与旧路径平行的边，同时删一条不存在的边（应被忽略）
        ([edge("1", "3")], [edge("9", "0")]),
        # 删掉旧路径的一段：1->3 仍由直达边保住
        ([], [edge("2", "3")]),
        # 同批又增又删同一条边：净变化为零
        ([edge("5", "6")], [edge("5", "6")]),
        # 加回 2->3，同时删掉直达边：事实切换到两跳路径
        ([edge("2", "3")], [edge("1", "3")]),
        # 引入闭环 3->1，再删掉入口边 1->2
        ([edge("3", "1")], [edge("1", "2")]),
        # 清空剩余边
        ([], [edge("2", "3"), edge("3", "1")]),
    ]
    for i, (ins, dels) in enumerate(batches, 1):
        before = engine.snapshot()
        result = engine.apply_batch(inserts=ins, deletes=dels)
        print(f"  批次 {i}: {result.summary()}")
        _check(engine, rules, f"交错-批次{i}")
        added, removed = influence_cone(before, engine.snapshot(), {"edge"})
        assert added == result.net_idb_added
        assert removed == result.net_idb_removed
        if not ins and not dels:
            assert result.delete_phase.rounds == 0
            assert result.insert_phase.rounds == 0
    assert engine.db.get("reach", set()) == set()
    print("    [断言] 影响锥与净更新量一致，空批次零传播，最终全部清空 ✓")


def fuzz(
    trials: int = 300,
    seed: int = 20261128,
    nodes: int = 6,
) -> None:
    """场景四：随机 fuzz——随机规则集上随机交错批次，逐批三方核对。"""
    print("=" * 72)
    print(f"场景四：随机 fuzz（{trials} 轮，{nodes} 个节点，双递归规则集）")
    print("=" * 72)
    rng = random.Random(seed)
    total_batches = 0
    max_rounds = 0

    for trial in range(trials):
        rules, edb_pred = _random_rules(rng)
        present: set[Fact] = set()
        engine = DRedEngine(rules, edb=None, edb_predicates=edb_pred)
        assert_equivalent(engine, rules)

        n_batches = rng.randint(1, 12)
        for _ in range(n_batches):
            ins, dels = _random_batch(rng, present, nodes, edb_pred)
            # 与引擎一致的集合净变化语义：同事实又增又删先抵消，
            # 再按净插入/净删除更新参考 EDB
            ins_set, dels_set = set(ins), set(dels)
            present |= ins_set - dels_set
            present -= dels_set - ins_set

            before = engine.snapshot()
            result = engine.apply_batch(inserts=ins, deletes=dels)
            total_batches += 1
            max_rounds = max(
                max_rounds,
                result.delete_phase.rounds,
                result.rederive_phase.rounds,
                result.insert_phase.rounds,
            )

            # 1) 增量状态 == 从头计算
            assert_equivalent(engine, rules)
            # 1b) 每个存活 IDB 事实的支撑计数 == 独立全枚举的 grounding 数
            for fact in sorted(engine.counts):
                assert engine.counts[fact] == engine._count_derivations(fact), (
                    f"trial {trial}: {fact} 支撑计数 "
                    f"{engine.counts[fact]} != 全枚举 "
                    f"{engine._count_derivations(fact)}"
                )
            # 2) 无循环僵尸
            ok, zombies = well_founded(engine, rules)
            assert ok, f"trial {trial}: 僵尸事实 {zombies}"
            # 3) 传播范围 == 两版固定点的真实差异
            added, removed = influence_cone(
                before, engine.snapshot(), edb_pred
            )
            assert added == result.net_idb_added, (
                f"trial {trial}: 影响锥新增不一致"
            )
            assert removed == result.net_idb_removed, (
                f"trial {trial}: 影响锥删除不一致"
            )

            # 4) 参考 EDB 与引擎 EDB 必须逐事实相同
            ref_edb = _present_to_edb(present, edb_pred)
            assert engine.edb_snapshot() == ref_edb
    print(
        f"  {trials} 个随机规则集 / {total_batches} 个批次全部通过；"
        f"观测到最大阶段深度 {max_rounds} 轮 ✓"
    )


def _random_rules(rng: random.Random) -> tuple[list[Rule], set[str]]:
    """生成 reach 风格的单/双递归规则集，EDB 谓词为 edge/link。"""
    edb_pred = {"edge"}
    rules = [
        Rule.make(Atom.make("reach", X, Y), [Atom.make("edge", X, Y)]),
        Rule.make(
            Atom.make("reach", X, Z),
            [Atom.make("edge", X, Y), Atom.make("reach", Y, Z)],
        ),
    ]
    if rng.random() < 0.5:
        # 第二个递归关系 link/conn，与 reach 共享节点空间，制造跨关系循环
        edb_pred.add("link")
        rules += [
            Rule.make(Atom.make("conn", X, Y), [Atom.make("link", X, Y)]),
            Rule.make(
                Atom.make("conn", X, Z),
                [Atom.make("link", X, Y), Atom.make("conn", Y, Z)],
            ),
            # conn 也能推出 reach：两个递归谓词互相喂事实
            Rule.make(
                Atom.make("reach", X, Y), [Atom.make("conn", X, Y)]
            ),
        ]
    return rules, edb_pred


def _random_batch(
    rng: random.Random,
    present: set[Fact],
    nodes: int,
    edb_pred: set[str],
) -> tuple[list[Fact], list[Fact]]:
    ins: list[Fact] = []
    dels: list[Fact] = []
    for _ in range(rng.randint(1, 5)):
        pred = rng.choice(sorted(edb_pred))
        fact = (pred, (rng.randrange(nodes), rng.randrange(nodes)))
        if rng.random() < 0.6 and present:
            dels.append(rng.choice(sorted(present)))
        else:
            ins.append(fact)
    # 偶尔制造同批又增又删（含同一事实），测试净变化抵消
    if rng.random() < 0.3 and present:
        f = rng.choice(sorted(present))
        ins.append(f)
        dels.append(f)
    return ins, dels


def _present_to_edb(
    present: set[Fact], edb_pred: set[str]
) -> dict[str, set[tuple[Any, ...]]]:
    out: dict[str, set[tuple[Any, ...]]] = {p: set() for p in edb_pred}
    for pred, args in present:
        out[pred].add(args)
    return out


def main() -> None:
    scenario_diamond()
    print()
    scenario_cycle()
    print()
    scenario_interleaved()
    print()
    fuzz()
    print()
    print("全部场景通过：删除不误伤多路径事实，循环不保存失源僵尸事实。")


if __name__ == "__main__":
    main()
