"""The counts and reports beside the photo lists honour the exclusion rules: a hidden photo is not
counted where the person reads a number (database tests, pending the wave run)."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest
from _metadata_world import Shot, capture_rows, world

from src.db.session import async_session_factory
from src.schemas.curation.library_curate import ExclusionRuleCreate
from src.services.library import exclusions
from src.services.library.metadata import report


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

JUNE = Shot(serial='SN-004821', lat=38.7, lon=-9.1)
JANUARY = Shot(local='2020-01-05T10:00:00', serial='SN-000007', model='Z6')


async def _hide_june_2019(project: uuid.UUID) -> Any:
    request = ExclusionRuleCreate.model_validate(
        {
            'subject_kind': 'date_range',
            'subject': {'from': '2019-06-01', 'to': '2019-06-30'},
            'level': 'hide',
        }
    )
    async with async_session_factory()() as session:
        return (await exclusions.create_rule(session, project, request)).rule


def _started(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    started: list[str] = []

    async def fake_start(_session: Any, kind: str, _project: Any, **_kw: Any) -> None:
        started.append(kind)

    monkeypatch.setattr(report, 'start_job', fake_start)
    return started


def _serve(monkeypatch: pytest.MonkeyPatch, stored: dict[str, Any]) -> None:
    async def newest(*_a: Any, **_k: Any) -> dict[str, Any]:
        return stored

    monkeypatch.setattr(report.repo, 'newest_result', newest)


async def _read(project: uuid.UUID) -> Any:
    async with async_session_factory()() as session:
        return await report.read_report(session, project)


def test_the_metadata_report_counts_only_the_photos_in_view(pg: Any) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'rpx', [JUNE, JANUARY])
        await _hide_june_2019(w.project)
        return await report.compute(w.project)

    result = asyncio.run(scenario())
    assert [(c.model, c.serial_suffix, c.photos) for c in result.cameras] == [('Z6', '0007', 1)]
    assert result.with_location == 0


def test_a_stored_report_is_not_served_once_the_hide_rules_change(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = _started(monkeypatch)

    async def scenario() -> tuple[Any, Any]:
        w = await world(pg, 'rpy', [JUNE, JANUARY])
        _serve(monkeypatch, (await report.compute(w.project)).model_dump(mode='json'))
        before = await _read(w.project)
        await _hide_june_2019(w.project)
        return before, await _read(w.project)

    before, after = asyncio.run(scenario())
    assert (before.refreshing, len(before.cameras)) == (False, 2)
    assert (after.refreshing, after.cameras, started) == (True, [], [report.JOB_KIND])


def test_the_report_the_job_stores_under_a_rule_is_served_until_the_rules_change(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = _started(monkeypatch)

    async def scenario() -> tuple[Any, Any]:
        w = await world(pg, 'rpz', [JUNE, JANUARY])
        rule = await _hide_june_2019(w.project)
        _serve(monkeypatch, await report.stored_result(w.project))
        served = await _read(w.project)
        async with async_session_factory()() as session:
            await exclusions.delete_rule(session, w.project, rule.rule_id)
        return served, await _read(w.project)

    served, after = asyncio.run(scenario())
    assert (served.refreshing, [c.model for c in served.cameras]) == (False, ['Z6'])
    assert (after.refreshing, after.cameras, started) == (True, [], [report.JOB_KIND])


def test_a_stored_report_is_stale_once_a_photo_moves_under_an_unchanged_rule(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Audit M5: a capture time edited into the hidden month changes what the rule hides while the
    rule itself does not change; the report stored before counts that photo, so it is not served."""
    started = _started(monkeypatch)

    async def scenario() -> tuple[Any, Any]:
        w = await world(pg, 'rpw', [JUNE, JANUARY])
        await _hide_june_2019(w.project)
        _serve(monkeypatch, await report.stored_result(w.project))
        served = await _read(w.project)
        moved = Shot(local='2019-06-20T10:00:00', serial='SN-000007', model='Z6')
        await capture_rows(w.project, w.keys[1:], [moved])
        return served, await _read(w.project)

    served, after = asyncio.run(scenario())
    assert (served.refreshing, [c.model for c in served.cameras]) == (False, ['Z6'])
    assert (after.refreshing, after.cameras, started) == (True, [], [report.JOB_KIND])
