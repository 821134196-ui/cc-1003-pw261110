"""递归关系求值器：DRed 增量维护 + 从头计算对照。"""

from .rules import Var, Atom, Rule
from .naive import naive_eval
from .dred import DRedEngine, BatchResult
from .verify import (
    assert_equivalent,
    well_founded,
    influence_cone,
)

__all__ = [
    "Var",
    "Atom",
    "Rule",
    "naive_eval",
    "DRedEngine",
    "BatchResult",
    "assert_equivalent",
    "well_founded",
    "influence_cone",
]
