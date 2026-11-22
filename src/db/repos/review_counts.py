"""Totals of the counted review tabs from the summary (15b P3, ``sum_review_now``): base rows plus
the deltas not yet compacted, read by the summary's primary key ``(project_id, tab, class_id,
holdout)``. Only the tabs of ``review_tabs.TALLIED_TABS`` have a key there."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import text

from src.db.repos.field_presence import PROBE_RESULTS_PROBE, SCORE_PROBE
from src.domain import review_tabs


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

TAB_TOTALS_SQL = text(
    'SELECT tab, coalesce(sum(n), 0)::bigint AS n FROM sum_review_now '
    'WHERE project_id = :project AND tab = ANY(:tabs) AND holdout = ANY(:holdout) GROUP BY tab'
)


async def tab_totals(
    session: AsyncSession, project_id: uuid.UUID, tabs: Sequence[str], *, include_test: bool
) -> dict[str, int]:
    """The exact item count of each tab in ``tabs`` (one statement); the frozen holdout is counted
    only with ``include_test``.

    Raises:
        ValueError: a tab is not counted from one state row (it has no summary key).
    """
    for tab in tabs:
        if tab not in review_tabs.TALLIED_TABS:
            msg = f'review tab {tab!r} has no summary key; read it with a capped count'
            raise ValueError(msg)
    result = await session.execute(
        TAB_TOTALS_SQL,
        {
            'project': project_id,
            'tabs': sorted(set(tabs)),
            'holdout': [False, True] if include_test else [False],
        },
    )
    found = {row.tab: int(row.n) for row in result}
    return {tab: found.get(tab, 0) for tab in tabs}


# The ordered read of ix_item_scores_score, as the probe-results one below.
HAS_SCORES_SQL = text(f'SELECT {SCORE_PROBE.format(kind_name="kind")}')  # nosec B608  constant fragment


async def has_item_scores(session: AsyncSession, project_id: uuid.UUID, kind: str) -> bool:
    """Whether any item of the project carries a score of ``kind`` (one statement, one index row)."""
    return bool(
        (await session.execute(HAS_SCORES_SQL, {'project': project_id, 'kind': kind})).scalar()
    )


# The ordered read of ix_probe_predictions_entropy: a plain EXISTS may scan other projects' rows first.
HAS_PROBE_SQL = text(f'SELECT {PROBE_RESULTS_PROBE}')  # nosec B608  constant fragment


async def has_probe_predictions(session: AsyncSession, project_id: uuid.UUID) -> bool:
    """Whether the probe has scored any item of the project (one statement, one index row)."""
    return bool((await session.execute(HAS_PROBE_SQL, {'project': project_id})).scalar())
