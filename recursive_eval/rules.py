"""最小正 Datalog 规则表示与 grounding 枚举。

事实 (fact) 表示为 ``(谓词, 常量元组)``，例如 ``("edge", ("a", "b"))``。
规则头的变量必须在规则体中出现（安全规则），不允许否定与聚合，
但允许递归与循环（规则体可以引用规则头谓词）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

Fact = tuple[str, tuple[Any, ...]]


class Var:
    """逻辑变量。"""

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:
        return f"Var({self.name!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Var) and other.name == self.name

    def __hash__(self) -> int:
        return hash(("Var", self.name))


@dataclass(frozen=True)
class Atom:
    """规则原子：谓词 + 参数列表，参数为 :class:`Var` 或常量。"""

    predicate: str
    args: tuple[Any, ...]

    @classmethod
    def make(cls, predicate: str, *args: Any) -> "Atom":
        return cls(predicate, tuple(args))

    @property
    def vars(self) -> tuple[Var, ...]:
        seen: dict[str, Var] = {}
        for a in self.args:
            if isinstance(a, Var) and a.name not in seen:
                seen[a.name] = a
        return tuple(seen.values())

    def substitute(self, binding: Mapping[Var, Any]) -> Fact:
        return (
            self.predicate,
            tuple(binding[a] if isinstance(a, Var) else a for a in self.args),
        )


@dataclass(frozen=True)
class Rule:
    """Horn 规则：``head :- body1, body2, ...``。"""

    head: Atom
    body: tuple[Atom, ...]

    @classmethod
    def make(cls, head: Atom, body: Sequence[Atom]) -> "Rule":
        rule = cls(head, tuple(body))
        rule._validate()
        return rule

    def _validate(self) -> None:
        body_vars: set[Var] = set()
        for atom in self.body:
            body_vars.update(atom.vars)
        missing = [v.name for v in self.head.vars if v not in body_vars]
        if missing:
            raise ValueError(
                f"规则不安全：头变量 {missing} 未在规则体出现: {self}"
            )

    def __repr__(self) -> str:
        body = ", ".join(
            f"{a.predicate}({', '.join(_arg_str(x) for x in a.args)})"
            for a in self.body
        )
        head = (
            f"{self.head.predicate}("
            f"{', '.join(_arg_str(x) for x in self.head.args)})"
        )
        return f"{head} :- {body}"


def _arg_str(arg: Any) -> str:
    return f"?{arg.name}" if isinstance(arg, Var) else repr(arg)


def _check_ground(
    atom: Atom,
    fact: Fact,
    external: Mapping[Var, Any] | None = None,
) -> tuple[Mapping[Var, Any], ...] | None:
    """检查事实与原子是否匹配，返回可能的绑定（常量参数决定至多一种）。

    ``external`` 为连接中此前已建立的绑定：原子里的变量若已在 external
    中绑定，事实必须取相同值，否则匹配失败。
    """
    predicate, values = fact
    if predicate != atom.predicate or len(values) != len(atom.args):
        return None
    binding: dict[Var, Any] = dict(external or {})
    for arg, value in zip(atom.args, values):
        if isinstance(arg, Var):
            old = binding.get(arg)
            if old is not None and old != value:
                return None  # 与原子内/外部已有绑定冲突
            binding[arg] = value
        elif arg != value:
            return None  # 常量参数不匹配
    return (binding,)


def _var_order(rule: Rule) -> list[Var]:
    """规则体中变量首次出现的顺序，用作 grounding key 的规范排列。"""
    order: list[Var] = []
    seen: set[str] = set()
    for atom in rule.body:
        for var in atom.vars:
            if var.name not in seen:
                seen.add(var.name)
                order.append(var)
    return order


def _head_fact(rule: Rule, binding: Mapping[Var, Any]) -> Fact:
    return rule.head.substitute(binding)


def _grounding_key(
    rule: Rule, order: Sequence[Var], binding: Mapping[Var, Any]
) -> tuple[Any, ...]:
    return tuple(binding[v] for v in order)


def enum_groundings(
    rule: Rule,
    view: Any,
) -> Iterable[tuple[Fact, tuple[Any, ...]]]:
    """枚举规则在给定关系视图下的全部 grounding。

    ``view`` 为可调用对象 ``view(predicate) -> set[Fact]``。
    产出 ``(头事实, grounding_key)``，grounding_key 按变量首次出现顺序排列，
    同一变量绑定（即同一规则体推导）只产出一次。
    """
    order = _var_order(rule)
    results: dict[Fact, set[tuple[Any, ...]]] = {}
    if not rule.body:
        binding: dict[Var, Any] = {}
        fact = _head_fact(rule, binding)
        results.setdefault(fact, set()).add(
            _grounding_key(rule, order, binding)
        )
    else:
        _join(rule, rule.body, 0, {}, view, results, order)
    for fact, keys in results.items():
        for key in keys:
            yield fact, key


def _join(
    rule: Rule,
    body: Sequence[Atom],
    index: int,
    binding: dict[Var, Any],
    view: Any,
    results: dict[Fact, set[tuple[Any, ...]]],
    order: Sequence[Var],
) -> None:
    if index == len(body):
        fact = _head_fact(rule, binding)
        results.setdefault(fact, set()).add(
            _grounding_key(rule, order, binding)
        )
        return
    atom = body[index]
    for fact in view(atom.predicate):
        matched = _check_ground(atom, fact, binding)
        if matched is None:
            continue
        (merged,) = matched
        _join(rule, body, index + 1, merged, view, results, order)


def enum_pinned_groundings(
    rule: Rule,
    pinned_index: int,
    pinned_fact: Fact,
    view: Any,
) -> Iterable[tuple[Fact, tuple[Any, ...]]]:
    """枚举规则体中 ``pinned_index`` 号原子被固定为 ``pinned_fact`` 的 grounding。

    用于增量传播：只考虑用到某个 delta 事实的推导。pinned 原子的绑定直接
    来自 ``pinned_fact``（不经 view 查找），其余 body 原子在 ``view`` 上连接，
    已建立的变量绑定会约束后续原子的匹配。
    """
    order = _var_order(rule)
    pinned_atom = rule.body[pinned_index]
    matched = _check_ground(pinned_atom, pinned_fact)
    if matched is None:
        return
    (seed,) = matched
    results: dict[Fact, set[tuple[Any, ...]]] = {}
    _pinned_join(
        rule,
        pinned_index,
        0,
        seed,
        view,
        results,
        order,
    )
    for fact, keys in results.items():
        for key in keys:
            yield fact, key


def _pinned_join(
    rule: Rule,
    pinned_index: int,
    index: int,
    binding: dict[Var, Any],
    view: Any,
    results: dict[Fact, set[tuple[Any, ...]]],
    order: Sequence[Var],
) -> None:
    if index == len(rule.body):
        fact = _head_fact(rule, binding)
        results.setdefault(fact, set()).add(
            _grounding_key(rule, order, binding)
        )
        return
    if index == pinned_index:
        # 固定原子的绑定已在 seed 中，直接跳过该原子
        _pinned_join(
            rule, pinned_index, index + 1, binding, view, results, order
        )
        return
    atom = rule.body[index]
    for fact in view(atom.predicate):
        matched = _check_ground(atom, fact, binding)
        if matched is None:
            continue
        (merged,) = matched
        _pinned_join(
            rule, pinned_index, index + 1, merged, view, results, order
        )
