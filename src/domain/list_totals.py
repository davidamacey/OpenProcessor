"""How a list states its total (15b section 5): exact from a summary, capped, or unknown.

A list serves ``min(n, TOTAL_CAP)`` with ``capped`` when more rows match, and ``unknown`` when the
count did not finish inside its time budget; the interface then shows "10,000+" or "many".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


# The most a list's total reports; a count stops at this many matches plus one.
TOTAL_CAP = 10_000
# Statement timeout of a capped count, in milliseconds (measured round 3, M6).
COUNT_BUDGET_MS = 50
# Matches up to this many take the sort path of a list; more walk the sort's index (15b section 7).
T_SORT = 40_000
# A capped count says only "more than TOTAL_CAP": the planner's row estimate of the filter then
# decides the path when it is far from T_SORT (15b section 7, step 3); in between the sort path's
# own guard decides.
ESTIMATE_WALK_ABOVE = 3 * T_SORT
ESTIMATE_SORT_BELOW = T_SORT // 3


def path_for_estimate(rows: int | None) -> Literal['walk', 'sort'] | None:
    """The path a planner estimate of ``rows`` matches settles, or ``None`` when it is too close to
    ``T_SORT`` (or missing) to settle one and the guarded sort path must read the page."""
    if rows is None:
        return None
    if rows > ESTIMATE_WALK_ABOVE:
        return 'walk'
    if rows < ESTIMATE_SORT_BELOW:
        return 'sort'
    return None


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
