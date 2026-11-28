"""核对工具：用从头计算的结果验证增量引擎的正确性。

- :func:`equivalent` / :func:`assert_equivalent`：增量状态 vs 半朴素从头计算
- :func:`well_founded`：循环可溯源性——在仅含 EDB 事实的子库上从头求值，
  推不出的 IDB 事实就是"僵尸事实"：只靠循环内部互相引用维持、
  已失去外部来源
- :func:`influence_cone`：两版事实库之间 IDB 的真实传播范围
"""

from __future__ import annotations

from typing import Any, Sequence

from .dred import DRedEngine
from .naive import naive_eval
from .rules import Fact, Rule


def equivalent(engine: DRedEngine, rules: Sequence[Rule]) -> tuple[bool, str]:
    """增量引擎当前状态是否与从头计算完全一致（含支撑计数自检）。"""
    oracle = naive_eval(rules, engine.edb_snapshot())
    got = engine.snapshot()

    # 缺键的关系视为空集（EDB 删空后预言机不会保留该谓词键）
    all_preds = set(oracle) | set(got)
    for pred in sorted(all_preds):
        left = oracle.get(pred, set())
        right = got.get(pred, set())
        if left != right:
            return False, (
                f"谓词 {pred} 事实不一致: "
                f"仅预言机有 {sorted(left - right)}, "
                f"仅增量引擎有 {sorted(right - left)}"
            )

    # 支撑计数自检：存活的 IDB 事实必有正计数，计数只挂在存活事实上
    for fact, count in engine.counts.items():
        if count <= 0:
            return False, f"事实 {fact} 存活但支撑计数={count}"
        if fact not in engine.db.get(fact[0], set()):
            return False, f"事实 {fact} 有计数但不在事实库中"
    for pred, facts in engine.db.items():
        if pred in engine.edb_predicates:
            continue
        for fact in facts:
            if fact not in engine.counts:
                return False, f"IDB 事实 {fact} 缺少支撑计数"

    return True, "ok"


def assert_equivalent(engine: DRedEngine, rules: Sequence[Rule]) -> None:
    ok, msg = equivalent(engine, rules)
    if not ok:
        raise AssertionError(f"增量结果与从头计算不一致: {msg}")


def well_founded(
    engine: DRedEngine,
    rules: Sequence[Rule],
) -> tuple[bool, set[Fact]]:
    """循环可溯源性检查，返回 ``(是否全部可溯源, 僵尸事实集合)``。

    做法：丢掉所有 IDB，只保留 EDB 事实，再从头求一次固定点。
    凡是这样推不出来、却残留在引擎里的 IDB 事实，必然只靠循环互相
    引用维持，没有任何外部来源——即僵尸事实。
    """
    edb_only = {
        pred: {fact[1] for fact in engine.db.get(pred, set())}
        for pred in engine.edb_predicates
    }
    grounded = naive_eval(rules, edb_only)
    grounded_all: set[Fact] = set().union(*grounded.values())

    all_idb: set[Fact] = set()
    for pred, facts in engine.db.items():
        if pred not in engine.edb_predicates:
            all_idb |= facts

    zombies = all_idb - grounded_all
    return not zombies, zombies


def influence_cone(
    before_db: dict[str, set[Fact]],
    after_db: dict[str, set[Fact]],
    edb_predicates: set[str],
) -> tuple[set[Fact], set[Fact]]:
    """两版事实库之间的传播范围：``(IDB 新增, IDB 消失)``。"""
    def idb_only(db: dict[str, set[Fact]]) -> set[Fact]:
        out: set[Fact] = set()
        for pred, facts in db.items():
            if pred not in edb_predicates:
                out |= facts
        return out

    added = idb_only(after_db) - idb_only(before_db)
    removed = idb_only(before_db) - idb_only(after_db)
    return added, removed
