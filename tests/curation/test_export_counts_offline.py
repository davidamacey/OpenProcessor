"""``count_exportable`` counts what the export writes: the cohort, not the validated summary.

The summary holds no review dismissal, so it can only settle "nothing validated"; any other answer
counts the cohort (the selection the manifest is written from) up to the guard's cap.
"""

from __future__ import annotations

import uuid
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.db.repos import export_counts
from src.domain.item_filter import ItemFilter
from src.domain.list_totals import TOTAL_CAP


def _session(summary: int) -> Any:
    session = MagicMock()
    result = MagicMock()
    result.scalar_one.return_value = summary
    session.execute = AsyncMock(return_value=result)
    return session


@pytest.fixture
def cohort(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    counted = AsyncMock(return_value=(3, False))
    monkeypatch.setattr(export_counts, 'export_cohort', AsyncMock(return_value='cohort'))
    monkeypatch.setattr(export_counts, 'count_export_cohort', counted)
    return counted


@pytest.mark.asyncio
async def test_validated_items_in_the_summary_are_counted_by_the_cohort(cohort: AsyncMock) -> None:
    total = await export_counts.count_exportable(
        _session(5), uuid.uuid4(), excluded_detector_ids=()
    )
    assert (total.n, total.capped) == (3, False)  # 5 validated, 2 of them dismissed
    cohort.assert_awaited_once()
    assert cohort.await_args is not None
    assert cohort.await_args.args[1:] == ('cohort', TOTAL_CAP)


@pytest.mark.asyncio
async def test_an_empty_summary_is_exactly_zero_without_reading_items(cohort: AsyncMock) -> None:
    total = await export_counts.count_exportable(
        _session(0), uuid.uuid4(), excluded_detector_ids=()
    )
    assert (total.n, total.capped, total.unknown) == (0, False, False)
    cohort.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_capped_cohort_is_its_lower_bound_never_zero(cohort: AsyncMock) -> None:
    cohort.return_value = (TOTAL_CAP, True)
    total = await export_counts.count_exportable(
        _session(50_000), uuid.uuid4(), excluded_detector_ids=()
    )
    assert (total.n, total.capped, total.unknown) == (TOTAL_CAP, True, False)


@pytest.mark.asyncio
async def test_a_narrowed_export_counts_its_cohort(cohort: AsyncMock) -> None:
    session = _session(0)
    total = await export_counts.count_exportable(
        session, uuid.uuid4(), ItemFilter(class_names=['car']), excluded_detector_ids=()
    )
    assert total.n == 3
    session.execute.assert_not_awaited()


def test_the_per_class_statement_applies_the_choice_to_both_laterals() -> None:
    sql = export_counts.per_class_sql()
    probe = 's.detector_analyser_id IS NULL OR s.detector_analyser_id <> ALL('
    assert sql.count(probe) == 2  # the class's rows and its held-out rows
    assert sql.count('CAST(:excluded_detectors AS integer[])') == 2


def test_the_unlabeled_statement_ignores_a_switched_off_object_and_needs_a_photo_item_that_is_on() -> (
    None
):
    sql = export_counts.unlabeled_on_exportable_sql()
    assert 'u.detector_analyser_id IS NULL OR u.detector_analyser_id <> ALL(' in sql
    assert 'v.detector_analyser_id IS NULL OR v.detector_analyser_id <> ALL(' in sql
