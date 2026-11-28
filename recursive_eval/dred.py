"""DRed（Delete & Re-derive）增量维护引擎。

核心思想
========
1. 为每个 IDB 事实维护**支撑推导计数** ``counts[fact]``：有多少条规则体
   grounding（变量绑定）能推出它。事实存活当且仅当计数 > 0。
2. **删除阶段（over-delete）**：边/事实被删后，把所有"用到它"的推导先
   一律拆掉，计数归零的 IDB 事实标记为"过度删除"并继续向上游传播。
   —— 循环里互相引用、但已失去外部来源的事实会在这一阶段被整圈清空。
3. **重推导阶段（re-derive）**：对每个被过度删除的事实，检查当前仍然
   存活的事实库里是否还有别的推导；有就恢复，并继续把恢复传播出去。
   —— 多条路径时，失去一条路径的事实会在这一阶段被另一条路径救回。
4. **插入阶段**：新事实按半朴素方式向上传播，按 grounding 去重后累加
   支撑计数，直到固定点收敛。

每个阶段都按轮推进、每轮只处理上一轮的 delta，天然记录收敛轮数与
传播范围（影响锥）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from .naive import Database
from .rules import (
    Fact,
    Rule,
    enum_groundings,
    enum_pinned_groundings,
)


@dataclass
class PhaseStats:
    """一个传播阶段的统计。"""

    rounds: int = 0                 # 收敛所用轮数（0 表示无传播）
    derivations: int = 0            # 处理的（去重后）grounding 数
    touched: set[Fact] = field(default_factory=set)   # 传播触及的事实
    new_facts: set[Fact] = field(default_factory=set)  # 本阶段真正增/删的事实


@dataclass
class BatchResult:
    """一个交错批次的更新量与核对信息。"""

    inserted_edb: set[Fact]
    deleted_edb: set[Fact]
    delete_phase: PhaseStats
    rederive_phase: PhaseStats
    insert_phase: PhaseStats
    net_idb_added: set[Fact]
    net_idb_removed: set[Fact]
    # 影响锥：分别由本次删除 / 插入传播到的全部事实
    delete_cone: set[Fact]
    insert_cone: set[Fact]

    def summary(self) -> str:
        d, r, i = self.delete_phase, self.rederive_phase, self.insert_phase
        return (
            f"EDB +{len(self.inserted_edb)}/-{len(self.deleted_edb)} | "
            f"删除阶段 {d.rounds} 轮 拆推导 {d.derivations} 条, 过度删除 "
            f"{len(d.new_facts)} | 重推导 {r.rounds} 轮 救回 "
            f"{len(r.new_facts)} | 插入阶段 {i.rounds} 轮 新推导 "
            f"{i.derivations} 条, 新增 {len(i.new_facts)} | "
            f"IDB 净增 {len(self.net_idb_added)} 净减 "
            f"{len(self.net_idb_removed)}"
        )


def _norm_fact(fact: Fact | tuple[str, Sequence[Any]]) -> Fact:
    predicate, args = fact
    return predicate, tuple(args)


class DRedEngine:
    """带支撑计数的递归关系增量求值器。"""

    def __init__(
        self,
        rules: Sequence[Rule],
        edb: Database | None = None,
        edb_predicates: set[str] | None = None,
    ) -> None:
        self.rules = list(rules)
        self.edb_predicates = set(edb_predicates or ())
        # 完整事实库：谓词 -> 事实集合（EDB 与 IDB 都在里面）
        self.db: dict[str, set[Fact]] = {}
        # IDB 事实 -> 支撑 grounding 数（去重后的规则体绑定个数）
        self.counts: dict[Fact, int] = {}
        seed: set[Fact] = set()
        if edb:
            for predicate, facts in edb.items():
                self.edb_predicates.add(predicate)
                for args in facts:
                    fact = _norm_fact((predicate, args))
                    self.db.setdefault(predicate, set()).add(fact)
                    seed.add(fact)
        if seed:
            self._insert_propagate(seed)

    # ------------------------------------------------------------------ #
    # 公共 API
    # ------------------------------------------------------------------ #

    def snapshot(self) -> dict[str, set[Fact]]:
        """当前事实库的深拷贝（可直接交给 :func:`naive_eval` 对照）。"""
        return {pred: set(facts) for pred, facts in self.db.items()}

    def edb_snapshot(self) -> dict[str, set[tuple[Any, ...]]]:
        return {
            pred: {fact[1] for fact in self.db.get(pred, set())}
            for pred in self.edb_predicates
        }

    def apply_batch(
        self,
        inserts: Sequence[Fact] = (),
        deletes: Sequence[Fact] = (),
    ) -> BatchResult:
        """应用一个添加/删除交错的批次，返回更新量。

        同一事实在批次内又增又删会先抵消（净变化语义），顺序不影响结果。
        """
        ins = {_norm_fact(f) for f in inserts}
        dels = {_norm_fact(f) for f in deletes}
        real_ins, real_del = self._net_edb_changes(ins, dels)

        before = {
            pred: facts.copy()
            for pred, facts in self.db.items()
            if pred not in self.edb_predicates
        }

        delete_stats, over_deleted = self._delete_phase(real_del)
        rederive_stats = self._rederive_phase(over_deleted)
        insert_stats = self._insert_phase(real_ins)

        after = {
            pred: facts.copy()
            for pred, facts in self.db.items()
            if pred not in self.edb_predicates
        }
        before_all = set().union(*before.values()) if before else set()
        after_all = set().union(*after.values()) if after else set()

        return BatchResult(
            inserted_edb=real_ins,
            deleted_edb=real_del,
            delete_phase=delete_stats,
            rederive_phase=rederive_stats,
            insert_phase=insert_stats,
            net_idb_added=after_all - before_all,
            net_idb_removed=before_all - after_all,
            delete_cone=delete_stats.touched | rederive_stats.touched,
            insert_cone=insert_stats.touched,
        )

    # ------------------------------------------------------------------ #
    # 阶段一：删除（over-delete）
    # ------------------------------------------------------------------ #

    def _delete_phase(self, seed: set[Fact]) -> tuple[PhaseStats, set[Fact]]:
        stats = PhaseStats()
        over_deleted: set[Fact] = set()
        delta: set[Fact] = set()
        # 阶段级去重：(头事实, 规则id, grounding_key)
        processed: set[tuple[Fact, int, tuple[Any, ...]]] = set()

        for fact in seed:
            relation = self.db.get(fact[0])
            if relation is not None and fact in relation:
                relation.remove(fact)
                stats.touched.add(fact)
                stats.new_facts.add(fact)
                delta.add(fact)

        while delta:
            stats.rounds += 1
            # 轮次开始时的库快照：本轮所有失效 grounding 的枚举都基于它，
            # 枚举期间不修改库。delta 事实仍在快照中，故同轮多删除之间的
            # 依赖可见；前几轮已过度删除的事实不在快照中，跨轮依赖被逐层拆净。
            snapshot = {
                pred: set(facts) for pred, facts in self.db.items()
            }

            def round_view(predicate: str) -> set[Fact]:
                return snapshot.get(predicate, set())

            # 先收集本轮全部失效 grounding（基于轮次快照枚举，期间不改库）
            decrements: dict[Fact, int] = {}
            for removed in delta:
                for rule_id, rule in enumerate(self.rules):
                    for index, atom in enumerate(rule.body):
                        if atom.predicate != removed[0]:
                            continue
                        for head_fact, key in enum_pinned_groundings(
                            rule,
                            index,
                            removed,
                            round_view,
                        ):
                            # 阶段级全局去重：同一规则的同一 grounding 可能
                            # 经不同 body 原子/不同轮被多次枚举，只拆一次
                            dedup_id = (head_fact, rule_id, key)
                            if dedup_id in processed:
                                continue
                            processed.add(dedup_id)
                            stats.derivations += 1
                            stats.touched.add(head_fact)
                            decrements[head_fact] = decrements.get(head_fact, 0) + 1

            # 经典 DRed over-delete：只要某个仍存活的派生事实有 grounding
            # 失效，就先把它过度删除（即使它还有别的支撑，甚至自支撑），
            # 一律交给重推导阶段按当前库重新裁决。"计数归零才删"在循环下
            # 会漏掉自支撑 grounding，保住已失去外部来源的事实。
            next_delta: set[Fact] = set()
            for head_fact, dec in decrements.items():
                if head_fact in self.counts:
                    self.counts[head_fact] -= dec
                    assert self.counts[head_fact] >= 0, (
                        f"支撑计数变负: {head_fact}"
                    )
                if head_fact in self.db.get(head_fact[0], set()):
                    self.db[head_fact[0]].remove(head_fact)
                    self.counts.pop(head_fact, None)
                    over_deleted.add(head_fact)
                    stats.new_facts.add(head_fact)
                    next_delta.add(head_fact)
            delta = next_delta
        return stats, over_deleted

    # ------------------------------------------------------------------ #
    # 阶段二：重推导（re-derive）
    # ------------------------------------------------------------------ #

    def _rederive_phase(self, over_deleted: set[Fact]) -> PhaseStats:
        """标准 DRed 重推导：候选-淘汰固定点。

        1. 把所有过度删除事实作为*候选*放回事实库（暂不挂计数）；
        2. 在"存活事实 + 候选事实"的库上，从存活事实（非候选）出发做正向
           闭包：只有能被一条 body 全部由已溯源事实构成的 grounding 推出
           的候选才可救。自支撑/互相引用但无外部出口的候选 SCC 永远进不了
           闭包，被整组淘汰；
        3. 闭包里的候选全部恢复并重建计数。
        """
        stats = PhaseStats()
        if not over_deleted:
            return stats

        candidates = set(over_deleted)
        candidate_db: dict[str, set[Fact]] = {}
        for fact in candidates:
            self.db.setdefault(fact[0], set()).add(fact)
            candidate_db.setdefault(fact[0], set()).add(fact)

        # 可溯源闭包：种子是所有"非候选"的存活事实
        grounded: set[Fact] = set()
        for facts in self.db.values():
            for fact in facts:
                if fact not in candidates:
                    grounded.add(fact)

        def full_view(predicate: str) -> set[Fact]:
            return self.db.get(predicate, set())

        # 迭代：某候选若存在一条规则体全部落在 grounded 中的 grounding，
        # 它就被救回并加入 grounded，直到闭包不动点
        changed = True
        while changed:
            changed = False
            newly: set[Fact] = set()
            for rule in self.rules:
                for head_fact, _key in enum_groundings(rule, full_view):
                    if head_fact in grounded or head_fact not in candidates:
                        continue
                    if self._grounding_body_grounded(rule, head_fact, grounded):
                        newly.add(head_fact)
            if newly:
                grounded |= newly
                changed = True

        restored = candidates & grounded
        doomed = candidates - restored
        for fact in doomed:
            self.db[fact[0]].remove(fact)
        stats.touched |= doomed
        stats.touched |= restored

        # 恢复存活候选并一次性重建准确计数（去重 grounding 数）
        for fact in sorted(restored, key=lambda f: (f[0], f[1])):
            n_deriv = self._count_derivations(fact)
            assert n_deriv > 0
            self.counts[fact] = n_deriv
            stats.new_facts.add(fact)
            stats.derivations += n_deriv
        stats.rounds = 1 if restored else 0
        return stats

    def _grounding_body_grounded(
        self, rule: Rule, target: Fact, grounded: set[Fact]
    ) -> bool:
        """target 是否存在一条规则体事实全部属于 grounded 的 grounding。"""
        sub_db: dict[str, set[Fact]] = {}
        for atom in rule.body:
            sub_db[atom.predicate] = {
                f
                for f in self.db.get(atom.predicate, set())
                if f in grounded
            }

        def sub_view(predicate: str) -> set[Fact]:
            return sub_db.get(predicate, set())

        for head_fact, _key in enum_groundings(rule, sub_view):
            if head_fact == target:
                return True
        return False

    def _count_derivations(self, target: Fact) -> int:
        """统计目标事实在当前存活库下的全部去重 grounding 数。"""
        total = 0
        for rule in self.rules:
            if rule.head.predicate != target[0]:
                continue
            seen: set[tuple[Any, ...]] = set()
            for head_fact, key in enum_groundings(rule, self._view()):
                if head_fact == target:
                    seen.add(key)
            total += len(seen)
        return total

    # ------------------------------------------------------------------ #
    # 阶段三：插入（半朴素传播）
    # ------------------------------------------------------------------ #

    def _insert_phase(self, seed: set[Fact]) -> PhaseStats:
        stats = PhaseStats()
        delta: set[Fact] = set()
        for fact in seed:
            relation = self.db.setdefault(fact[0], set())
            if fact not in relation:
                relation.add(fact)
                stats.touched.add(fact)
                stats.new_facts.add(fact)
                delta.add(fact)
        if not delta:
            return stats
        return self._insert_propagate(delta, stats)

    def _insert_propagate(
        self,
        delta: set[Fact],
        stats: PhaseStats | None = None,
    ) -> PhaseStats:
        stats = stats or PhaseStats()
        # 阶段级全局去重：(头事实, 规则id, grounding_key)
        processed: set[tuple[Fact, int, tuple[Any, ...]]] = set()
        while delta:
            stats.rounds += 1
            # 枚举基于轮次开始快照：本轮新事实只能在下一轮参与传播，
            # 保证半朴素语义与收敛轮数可复现
            round_view = self._snapshot_view()
            next_delta: set[Fact] = set()
            for fact in delta:
                for rule_id, rule in enumerate(self.rules):
                    for index, atom in enumerate(rule.body):
                        if atom.predicate != fact[0]:
                            continue
                        for head_fact, key in enum_pinned_groundings(
                            rule, index, fact, round_view
                        ):
                            dedup_id = (head_fact, rule_id, key)
                            if dedup_id in processed:
                                continue
                            processed.add(dedup_id)
                            stats.derivations += 1
                            stats.touched.add(head_fact)
                            # "是否已存在"必须以轮次快照为准：若该事实是
                            # 本轮稍早生成的，实时库里有但快照里没有，它的
                            # 第一条支撑应置 1 而非 +1，否则计数虚高
                            if head_fact not in round_view(head_fact[0]):
                                relation = self.db.setdefault(
                                    head_fact[0], set()
                                )
                                if head_fact not in relation:
                                    relation.add(head_fact)
                                    self.counts[head_fact] = 1
                                    next_delta.add(head_fact)
                                    stats.new_facts.add(head_fact)
                                else:
                                    # 本轮已由另一条规则/grounding 首次建立
                                    self.counts[head_fact] = (
                                        self.counts.get(head_fact, 0) + 1
                                    )
                            else:
                                # 快照中已存在的旧事实，新增一条支撑
                                self.counts[head_fact] = (
                                    self.counts.get(head_fact, 0) + 1
                                )
            delta = next_delta
        return stats

    # ------------------------------------------------------------------ #
    # 辅助
    # ------------------------------------------------------------------ #

    def _net_edb_changes(
        self,
        inserts: set[Fact],
        deletes: set[Fact],
    ) -> tuple[set[Fact], set[Fact]]:
        """结合当前库计算批次的净 EDB 变化（集合语义）。

        同一事实在批次内又增又删相互抵消；只对净插入/净删除结合当前库
        判断是否真正生效。对一个*已存在*事实的"删+增"净效果是删除。
        """
        net_ins = inserts - deletes
        net_del = deletes - inserts

        real_ins = {
            fact
            for fact in net_ins
            if fact not in self.db.get(fact[0], set())
        }
        real_del = {
            fact
            for fact in net_del
            if fact in self.db.get(fact[0], set())
        }
        return real_ins, real_del

    def _view(self):
        db = self.db

        def view(predicate: str) -> set[Fact]:
            return db.get(predicate, set())

        return view

    def _snapshot_view(self):
        """轮次开始时的不可变快照，避免同轮增删污染枚举。"""
        snap = {pred: set(facts) for pred, facts in self.db.items()}

        def view(predicate: str) -> set[Fact]:
            return snap.get(predicate, set())

        return view
