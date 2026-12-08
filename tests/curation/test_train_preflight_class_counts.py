"""Preflight's per-class exportable and test-holdout counts come from one statement over the export
cohort (``validated_counts_per_class``); a database failure is never read as a class with no items."""

from __future__ import annotations

import uuid
from typing import Any
from unittest.mock import AsyncMock

import pytest

from src.db.repos.export_counts import validated_counts_per_class
from src.domain.list_totals import TOTAL_CAP


PROJECT = uuid.UUID(int=7)


def _session(rows: list[tuple[int, int, int]]) -> AsyncMock:
    session = AsyncMock()
    session.execute = AsyncMock(return_value=rows)
    return session


@pytest.mark.asyncio
async def test_one_statement_gives_both_counts_per_class() -> None:
    session = _session([(1, 10, 3), (2, 3, 3)])

    validated, test = await validated_counts_per_class(
        session, PROJECT, [1, 2], excluded_detector_ids=()
    )

    session.execute.assert_awaited_once()
    assert validated == {1: 10, 2: 3}
    assert test == {1: 3, 2: 3}


@pytest.mark.asyncio
async def test_the_statement_is_bound_to_the_project_and_the_classes() -> None:
    session = _session([])

    await validated_counts_per_class(session, PROJECT, [7, 8], excluded_detector_ids=())

    params = session.execute.await_args.args[1]
    assert params == {
        'project': PROJECT,
        'class_ids': [7, 8],
        'excluded_detectors': [],
        'limit': TOTAL_CAP + 1,
    }


@pytest.mark.asyncio
async def test_missing_class_defaults_to_zero_in_both_dicts() -> None:
    validated, test = await validated_counts_per_class(
        _session([(1, 10, 0)]), PROJECT, [1, 2], excluded_detector_ids=()
    )

    assert validated == {1: 10, 2: 0}
    assert test == {1: 0, 2: 0}


@pytest.mark.asyncio
async def test_a_count_beyond_the_cap_is_served_as_the_cap() -> None:
    session = _session([(1, TOTAL_CAP + 1, TOTAL_CAP + 1)])

    validated, test = await validated_counts_per_class(
        session, PROJECT, [1], excluded_detector_ids=()
    )

    assert validated == test == {1: TOTAL_CAP}


@pytest.mark.asyncio
async def test_empty_class_ids_short_circuits_without_a_query() -> None:
    session = _session([])
    assert await validated_counts_per_class(session, PROJECT, [], excluded_detector_ids=()) == (
        {},
        {},
    )
    session.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_database_failure_propagates_and_is_not_a_zero_count() -> None:
    session = AsyncMock()
    session.execute = AsyncMock(side_effect=RuntimeError('down'))
    with pytest.raises(RuntimeError, match='down'):
        await validated_counts_per_class(session, PROJECT, [1, 2], excluded_detector_ids=())


@pytest.mark.asyncio
@pytest.mark.usefixtures('reference_region_profile')
async def test_default_target_classes_leave_out_the_region_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every project seeds the active profile's region class with no per-item
    samples; requiring them blocked the default preflight."""
    from types import SimpleNamespace

    from src.services.detection.profile_registry import get_active_region_profile
    from src.services.training import preflight_checks

    def entry(class_id: int, name: str) -> SimpleNamespace:
        return SimpleNamespace(
            class_id=class_id, class_name=name, deprecated=False, group='unknown'
        )

    profile = get_active_region_profile()
    assert profile is not None
    region_name = profile.region_class_name

    async def snapshot() -> Any:
        return SimpleNamespace(classes=[entry(0, region_name), entry(1, 'car')])

    registry = SimpleNamespace(snapshot=snapshot)
    monkeypatch.setattr(preflight_checks, 'get_class_registry', lambda: registry)
    spec: Any = SimpleNamespace(include_classes=None)
    assert await preflight_checks.resolve_target_classes(spec) == [1]


@pytest.mark.asyncio
async def test_the_switched_off_detectors_go_to_the_statement_as_one_bound_array() -> None:
    session = _session([])

    await validated_counts_per_class(session, PROJECT, [7], excluded_detector_ids=(4, 9))

    assert session.execute.await_args.args[1]['excluded_detectors'] == [4, 9]
    sql = str(session.execute.await_args.args[0])
    assert sql.count('<> ALL(CAST(:excluded_detectors AS integer[]))') == 2  # total and held out
