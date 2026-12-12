"""The latency and structural budgets of plan 18 (sections 9.1 and 9.3), registered before any measurement.

Server time at the front, at the reference scales L500k and P1 with neighbours. A statement inherits the strictest
class of the routes that run it. After pass A starts, no value here is raised: a miss is a finding or an owner
decision recorded in the plan.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from collections.abc import Iterable


@dataclass(frozen=True)
class Budget:
    letter: str
    what: str
    p95_ms: float | None
    p99_ms: float | None
    statement_p95_ms: float | None
    growth: (
        float | None
    )  # p95 at the large scale over p95 at the small one; 1.0 is flat; None: not a ratio
    note: str = ''


BUDGETS: Final[dict[str, Budget]] = {
    b.letter: b
    for b in (
        Budget('A', 'lookup: one entity by public id', 80, 200, 5, 1.2),
        Budget('B', 'page: a cursor page of at most 200 rows', 200, 500, 30, 1.5),
        Budget(
            'C',
            'summary: counts, facets, totals, cluster cards, map cells, stats, buckets',
            300,
            800,
            150,
            2.0,
            'counts capped or from summaries',
        ),
        Budget(
            'D',
            'search: text or vector search, saved queries, smart album preview',
            300,
            800,
            100,
            2.0,
            'vector statement at recall@10 of at least 0.95',
        ),
        Budget(
            'E',
            'write: one label, exclude, region edit, class edit, album or keyword edit, setting',
            150,
            400,
            20,
            1.2,
            'lock wait p99 at most 50 ms',
        ),
        Budget('F', 'batch write: up to 200 items', 500, 1200, 100, 1.5),
        Budget('G', 'job control: start, cancel, pause, resume, retry', 150, 400, 20, 1.0),
        Budget(
            'H',
            'stream: the catch-up per stream per wake-up or tick',
            10,
            30,
            10,
            1.0,
            'per statement; flat with the size of events',
        ),
        Budget(
            'I',
            'job step: claim, one batch step transaction, a tick',
            20,
            50,
            None,
            1.2,
            'claim 20 ms / p99 50 ms; step transaction at most 2 s; tick at most 10 s',
        ),
        Budget(
            'J',
            'ingest write: the database part of one photo store',
            30,
            80,
            10,
            1.2,
            'with synchronous_commit on; the measured setting is reported',
        ),
    )
}

LIBRARY_P95_MS: Final[dict[str, float]] = {
    'timeline photos': 120,
    'person photos': 150,
    'folder list': 150,
    'buckets': 150,
    'facets': 250,
    'map cells': 300,
    'folder tree': 500,
    'library search': 300,
    'library bulk annotation': 500,
}
"""Library rows that carry their own p95 inside their class (plan 9.1 table)."""

PREAMBLE_P95_MS: Final = 5.0
"""Per authenticated project request, all classes; the route's own numbers exclude it."""
POOL_WAIT_P99_MS: Final = 10.0
IDLE_IN_TRANSACTION_S: Final = 1.0
NO_TEMP_BLOCKS_CLASSES: Final = frozenset('ABEH')

STRUCTURAL_CEILINGS: Final[dict[str, int]] = {
    'A': 6,
    'B': 10,
    'C': 12,
    'D': 10,
    'E': 15,
    'G': 10,
    'H': 1,
}
"""Statements per request (per wake-up for H); classes F and J are constant in the batch size. The registered
per-route counts come from W0 and are filled in then."""
PREAMBLE_CEILING: Final = {'transactions': 1, 'statements': 2}


def strictest(letters: Iterable[str]) -> str | None:
    """The class with the lowest statement p95 among ``letters`` (a statement inherits it), ``None`` when none."""
    known = [letter for letter in letters if letter in BUDGETS]
    if not known:
        return None
    return min(known, key=lambda letter: BUDGETS[letter].statement_p95_ms or float('inf'))


def exceeds(
    letter: str, *, p95_ms: float | None = None, statement_p95_ms: float | None = None
) -> list[str]:
    """Which registered bars of a class a measurement breaks (empty: within budget)."""
    budget = BUDGETS[letter]
    broken = []
    if p95_ms is not None and budget.p95_ms is not None and p95_ms > budget.p95_ms:
        broken.append(f'p95 {p95_ms:.0f} ms > {budget.p95_ms:.0f} ms')
    if (
        statement_p95_ms is not None
        and budget.statement_p95_ms is not None
        and statement_p95_ms > budget.statement_p95_ms
    ):
        broken.append(f'statement p95 {statement_p95_ms:.0f} ms > {budget.statement_p95_ms:.0f} ms')
    return broken
