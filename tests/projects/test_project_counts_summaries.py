"""A project's counts come from the summaries, three grouped statements however many projects.

Offline: a fake session records each statement and answers rows in the shape of the summary views
(``sum_items_now``, ``sum_photos_now``, ``sum_region_now``).
"""

from __future__ import annotations

import dataclasses
import uuid

import pytest
from _summary_session import SummarySession

from src.config.projects import ProjectRecord
from src.db.repos import project_counts
from src.db.repos.project_counts import ProjectTotals
from src.schemas.curation.projects import ProjectCounts
from tests.projects.test_project_counts import _record as _base_record


@pytest.mark.asyncio
@pytest.mark.parametrize('n', [1, 200])
async def test_project_totals_is_three_statements_for_any_number_of_projects(n: int) -> None:
    ids = [uuid.uuid4() for _ in range(n)]
    session = SummarySession(
        items={ids[0]: (10, 4, 2)},
        photos={ids[0]: 7},
        region=[(ids[0], 'pending_detection', 3), (ids[0], 'pending_verification', 5)],
    )

    totals = await project_counts.project_totals(session.session, ids)

    assert len(session.statements) == 3
    assert set(totals) == set(ids)
    assert totals[ids[0]] == ProjectTotals(
        images=7, items=10, validated=4, holdout=2, pending_detection=3, pending_verification=5
    )


@pytest.mark.asyncio
async def test_a_project_with_no_summary_row_is_all_zeros() -> None:
    known, empty = uuid.uuid4(), uuid.uuid4()
    session = SummarySession(items={known: (1, 1, 0)}, photos={known: 1})

    totals = await project_counts.project_totals(session.session, [known, empty])

    assert totals[empty] == ProjectTotals(0, 0, 0, 0, 0, 0)


@pytest.mark.asyncio
async def test_no_projects_issue_no_statement() -> None:
    session = SummarySession()

    assert await project_counts.project_totals(session.session, []) == {}
    assert session.statements == []


def _record(slug: str, project_id: uuid.UUID | None) -> ProjectRecord:
    return dataclasses.replace(_base_record(slug), id=project_id)


@pytest.mark.asyncio
async def test_project_counts_maps_totals_to_the_wire_and_skips_a_record_without_an_id() -> None:
    from src.services.projects import stats

    a, b = uuid.uuid4(), uuid.uuid4()
    session = SummarySession(items={a: (10, 4, 2)}, photos={a: 7})

    counts = await stats.project_counts(
        session.session,
        [_record('alpha', a), _record('beta', b), _record('bare', None)],
    )

    assert counts['alpha'] == ProjectCounts(images=7, items=10, validated=4)
    assert counts['beta'] == ProjectCounts(images=0, items=0, validated=0)
    assert 'bare' not in counts
    assert len(session.statements) == 3
