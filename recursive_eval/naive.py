"""从头计算的半朴素求值器（ground truth / 对照预言机）。

第一轮对每条规则整体枚举得到初始 IDB，之后每轮只用上一轮的新事实做
pinned 传播，直到不再产生新事实即收敛。循环不会造成死循环：重复事实
被集合去重，有限固定点必然可达。
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .rules import (
    Fact,
    Rule,
    enum_groundings,
    enum_pinned_groundings,
)

Database = Mapping[str, set[tuple[Any, ...]]]


def _norm_edb_fact(predicate: str, value: Any) -> Fact:
    """EDB 输入既可以是参数元组 ``(a, b)``，也可以是完整事实
    ``("edge", (a, b))``，统一成内部的完整事实格式。"""
    if (
        isinstance(value, tuple)
        and len(value) == 2
        and value[0] == predicate
        and isinstance(value[1], tuple)
    ):
        return value  # type: ignore[return-value]
    return (predicate, tuple(value))


def _as_view(db: Mapping[str, set[Fact]]):
    def view(predicate: str) -> set[Fact]:
        return db.get(predicate, set())

    return view


def naive_eval(
    rules: Sequence[Rule],
    edb: Database,
) -> dict[str, set[Fact]]:
    """对 ``edb``（外延事实）施加 ``rules``，求 IDB 固定点。

    返回完整事实库（含 EDB 与 IDB 谓词）。
    """
    db: dict[str, set[Fact]] = {}
    for pred, args_set in edb.items():
        db[pred] = {_norm_edb_fact(pred, args) for args in args_set}
    if not rules:
        return db

    # 第一轮：把每条规则整体跑一遍，得到初始 IDB。
    delta: set[Fact] = set()
    for rule in rules:
        for fact, _key in enum_groundings(rule, _as_view(db)):
            if fact not in db.setdefault(fact[0], set()):
                db[fact[0]].add(fact)
                delta.add(fact)

    # 后续轮：半朴素传播，只枚举用到上一轮新事实的 grounding。
    while delta:
        new_delta: set[Fact] = set()
        for fact in delta:
            for rule in rules:
                for index, atom in enumerate(rule.body):
                    if atom.predicate != fact[0]:
                        continue
                    for derived, _key in enum_pinned_groundings(
                        rule, index, fact, _as_view(db)
                    ):
                        if derived not in db.setdefault(derived[0], set()):
                            db[derived[0]].add(derived)
                            new_delta.add(derived)
        delta = new_delta

    return db
