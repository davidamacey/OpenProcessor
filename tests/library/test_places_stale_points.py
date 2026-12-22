"""A places batch that read the old points-of-interest set must not commit after a reinstall (lane L-PL,
stage-3 audit F8). The batch re-reads the loaded version in its own write transaction, before it writes, and
refuses (nothing written, ledger rows left open) when it is not the version the batch was started with; the job
then re-reads the versions and the analyser and runs the batch again. Offline: the reads and writes are replaced."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos import library_places as places_repo
from src.services.library import places
from tests._fake_args import fake_job_context


OLD, NEW = 'overture-2026-11-18.0', 'overture-2026-12-16.0'


class _Calls:
    def __init__(self) -> None:
        self.versions: list[str | None] = [NEW]
        self.written: list[Any] = []
        self.ledger: list[Any] = []
        self.pending: list[list[int]] = []


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> _Calls:
    state = _Calls()

    async def lock(_session: Any, keys: list[int]) -> list[int]:
        return keys

    async def positions(_session: Any, keys: list[int]) -> dict[int, tuple[float, float]]:
        return dict.fromkeys(keys, (48.86, 2.34))

    async def nobody(*_a: Any, **_k: Any) -> dict[int, Any]:
        return {}

    async def write(_session: Any, _project: Any, rows: Any) -> int:
        state.written.append(list(rows))
        return len(rows)

    async def ledger(_session: Any, _project: Any, entries: Any) -> int:
        state.ledger.append(list(entries))
        return len(entries)

    async def zero(*_a: Any, **_k: Any) -> int:
        return 0

    async def loaded_version(_session: Any) -> str | None:
        return state.versions[0] if len(state.versions) == 1 else state.versions.pop(0)

    monkeypatch.setattr(places, 'lock_photos', lock)
    monkeypatch.setattr(places, 'record_ledger', ledger)
    monkeypatch.setattr(places_repo, 'positions', positions)
    monkeypatch.setattr(places_repo, 'nearest_places', nobody)
    monkeypatch.setattr(places_repo, 'nearest_points', nobody)
    monkeypatch.setattr(places_repo, 'countries_at', nobody)
    monkeypatch.setattr(places_repo, 'write_places', write)
    monkeypatch.setattr(places_repo, 'clear_places', zero)
    monkeypatch.setattr(places.points_repo, 'loaded_version', loaded_version)
    return state


def _batch(policy: str = 'store', points_version: str | None = OLD) -> Any:
    return asyncio.run(
        places.place_batch(
            None, uuid.uuid4(), [1, 2], policy=policy, analyser_id=9, points_version=points_version
        )
    )


@pytest.mark.parametrize('policy', ['store', 'store_coarse', 'drop'])
def test_a_batch_that_started_on_the_old_set_writes_nothing_after_a_reinstall(
    calls: _Calls, policy: str
) -> None:
    with pytest.raises(places.PointsChangedError):
        _batch(policy)
    assert calls.written == []
    assert calls.ledger == []


def test_a_batch_that_started_with_no_set_refuses_when_one_was_loaded_meanwhile(
    calls: _Calls,
) -> None:
    with pytest.raises(places.PointsChangedError):
        _batch(points_version=None)
    assert calls.ledger == []


def test_a_batch_on_the_current_set_writes_and_closes_its_ledger_rows(calls: _Calls) -> None:
    calls.versions = [OLD]
    _batch()
    assert len(calls.written) == 1
    assert len(calls.ledger) == 1


def test_no_set_loaded_and_none_expected_is_the_current_state(calls: _Calls) -> None:
    calls.versions = [None]
    _batch(points_version=None)
    assert len(calls.ledger) == 1


# --- the job re-reads the versions and runs the batch again ------------------------------------------------


class _Ctx:
    def __init__(self) -> None:
        self.params: dict[str, Any] = {}
        self.progress_calls = 0

    @contextlib.asynccontextmanager
    async def session(self) -> Any:
        yield None

    def cancelled(self) -> bool:
        return False

    async def progress(self, *_a: Any) -> None:
        self.progress_calls += 1


@pytest.fixture
def job(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    seen = SimpleNamespace(
        analysers=[], points=[OLD, NEW, NEW, NEW, NEW, NEW], batches=[], todo=[[1, 2]]
    )

    @contextlib.asynccontextmanager
    async def bound(_ctx: Any) -> Any:
        yield uuid.uuid4()

    async def policy(_session: Any, _project: Any) -> str:
        return 'store'

    async def lock(_session: Any, keys: list[int]) -> list[int]:
        return keys

    async def dataset_version(_session: Any) -> str:
        return 'geonames-1'

    async def loaded_version(_session: Any) -> str:
        return seen.points.pop(0)

    async def geocoder(_session: Any, version: str) -> int:
        seen.analysers.append(version)
        return len(seen.analysers)

    async def pending(_session: Any, _project: Any, *, after: int, limit: int) -> list[int]:
        return seen.todo[0] if seen.todo and after == 0 else []

    monkeypatch.setattr(places, 'bound_job_project', bound)
    monkeypatch.setattr(places.settings_repo, 'location_policy_for_write', policy)
    monkeypatch.setattr(places, 'lock_photos', lock)
    monkeypatch.setattr(places_repo, 'dataset_version', dataset_version)
    monkeypatch.setattr(places.points_repo, 'loaded_version', loaded_version)
    monkeypatch.setattr(places, 'geocoder_analyser', geocoder)
    monkeypatch.setattr(places_repo, 'pending_photos', pending)
    return seen


def test_the_job_re_reads_the_versions_and_the_analyser_and_runs_the_batch_again(
    job: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def batch(_s: Any, _p: Any, keys: list[int], **kw: Any) -> dict[str, int]:
        job.batches.append((tuple(keys), kw['points_version'], kw['analyser_id']))
        if kw['points_version'] == OLD:
            raise places.PointsChangedError
        return {'placed': len(keys), 'cleared': 0}

    monkeypatch.setattr(places, 'place_batch', batch)
    totals = asyncio.run(places.run_places_job(fake_job_context(_Ctx())))
    assert job.batches == [((1, 2), OLD, 1), ((1, 2), NEW, 2)]
    assert job.analysers == [f'geonames-1+{OLD}', f'geonames-1+{NEW}']
    assert (totals['photos'], totals['placed']) == (2, 2)


def test_a_set_that_keeps_changing_ends_the_job_with_the_rows_left_open(
    job: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    job.points = [OLD] + [NEW] * 10

    async def batch(*_a: Any, **_k: Any) -> dict[str, int]:
        raise places.PointsChangedError

    monkeypatch.setattr(places, 'place_batch', batch)
    totals = asyncio.run(places.run_places_job(fake_job_context(_Ctx())))
    assert totals['reason'] == 'points_changing'
    assert totals['photos'] == 0
