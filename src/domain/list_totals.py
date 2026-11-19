"""How a list states its total (15b section 5): exact from a summary, capped, or unknown.

A list serves ``min(n, TOTAL_CAP)`` with ``capped`` when more rows match, and ``unknown`` when the
count did not finish inside its time budget; the interface then shows "10,000+" or "many".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


# The most a list's total reports; a count stops at this many matches plus one.
TOTAL_CAP = 10_000
# Statement timeout of a capped count, in milliseconds (measured round 3, M6).
COUNT_BUDGET_MS = 50
# Matches up to this many take the sort path of a list; more walk the sort's index (15b section 7).
T_SORT = 40_000


@dataclass(frozen=True)
class Total:
    """``n`` is exact unless ``capped`` (at least ``n``) or ``unknown`` (``n`` is 0 and means nothing)."""

    n: int
    capped: bool = False
    unknown: bool = False

    @classmethod
    def exact(cls, n: int) -> Total:
        return cls(n)

    @classmethod
    def of_count(cls, n: int, cap: int) -> Total:
        """The total a count that stopped at ``cap + 1`` rows gives."""
        return cls(min(n, cap), capped=n > cap)

    @classmethod
    def not_counted(cls) -> Total:
        return cls(0, unknown=True)

    def as_wire(self) -> dict[str, Any]:
        return {'total': self.n, 'total_capped': self.capped, 'total_unknown': self.unknown}
