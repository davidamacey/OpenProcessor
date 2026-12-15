"""The install of the places-of-interest data set (lane L-PL, stage-3 audit F5): a version that is already loaded
is answered at once and nothing is downloaded, reloaded or reopened; a second click while an install runs keeps
the 409 with its served sentence. Offline: the database reads and the job start are replaced."""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos import library_points as repo
from src.domain import points_of_interest as poi
from src.schemas.curation.library_points import PointsInstallRequest
from src.services import points_fetch
from src.services.library import points_job
from tests._fake_args import fake_job_context, fake_session


WORLD = poi.version_of(points_fetch.RELEASE, None)
FRANCE = poi.version_of(points_fetch.RELEASE, ('FR',))


class _Tx:
    async def __aenter__(self) -> str:
        return 'tx'

    async def __aexit__(self, *_a: object) -> bool:
        return False


class _World:
    def __init__(self) -> None:
        self.started: list[dict[str, Any]] = []
        self.busy = False


def _install(status: str) -> repo.InstallJob:
    return repo.InstallJob(uuid.uuid4(), status, {}, {}, None)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> _World:
    state = _World()

    async def start_job(
        _s: Any, kind: str, project: Any, *, params: Any, requested_by: str
    ) -> None:
        state.started.append({'kind': kind, 'project': project, 'params': params})
        if state.busy:
            raise RequestRejectedError(409, {'error': 'job_busy', 'active_job_id': 'x'})

    async def status(_session: Any) -> str:
        return 'the status'

    monkeypatch.setattr(points_job, 'deployment_tx', lambda _s, _reason: _Tx())
    monkeypatch.setattr(points_job, 'start_job', start_job)
    monkeypatch.setattr(points_job, 'status', status)
    return state


def _loaded(
    monkeypatch: pytest.MonkeyPatch, version: str | None, last: repo.InstallJob | None
) -> None:
    async def loaded_version(_session: Any) -> str | None:
        return version

    async def last_install(_session: Any) -> repo.InstallJob | None:
        return last

    monkeypatch.setattr(repo, 'loaded_version', loaded_version)
    monkeypatch.setattr(repo, 'last_install', last_install)


def _start(countries: list[str] | None) -> Any:
    return asyncio.run(points_job.start(fake_session(), PointsInstallRequest(countries=countries)))


@pytest.mark.parametrize(
    ('countries', 'loaded'), [(None, WORLD), ([], WORLD), (['fr'], FRANCE), (['FR', 'fr'], FRANCE)]
)
def test_an_install_of_the_version_already_loaded_answers_at_once_and_starts_no_job(
    world: _World, monkeypatch: pytest.MonkeyPatch, countries: list[str] | None, loaded: str
) -> None:
    _loaded(monkeypatch, loaded, _install('completed'))
    assert _start(countries) == 'the status'
    assert world.started == []


@pytest.mark.parametrize(
    ('countries', 'loaded'),
    [
        (None, FRANCE),  # the world was asked, a country subset is loaded
        (['FR'], WORLD),
        (['FR'], poi.version_of('2026-10-01.0', ('FR',))),  # another release
        (None, None),  # nothing loaded yet
    ],
)
def test_a_different_version_or_none_loaded_starts_the_install(
    world: _World, monkeypatch: pytest.MonkeyPatch, countries: list[str] | None, loaded: str | None
) -> None:
    _loaded(monkeypatch, loaded, None)
    assert _start(countries) == 'the status'
    assert [s['kind'] for s in world.started] == ['library_points']


@pytest.mark.parametrize('running', ['queued', 'running', 'paused', 'cancelling'])
def test_a_second_click_while_an_install_runs_keeps_the_409_even_when_the_version_is_loaded(
    world: _World, monkeypatch: pytest.MonkeyPatch, running: str
) -> None:
    _loaded(monkeypatch, WORLD, _install(running))
    world.busy = True
    with pytest.raises(RequestRejectedError) as raised:
        _start(None)
    assert raised.value.status_code == 409
    assert raised.value.detail['message'] == poi.INSTALL_BUSY
    assert len(world.started) == 1


def test_the_job_of_a_version_already_loaded_downloads_and_loads_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two clicks that both started before either finished: the second job finds the set loaded and ends."""

    async def loaded_version() -> str:
        return FRANCE

    def fetch(*_a: Any, **_k: Any) -> int:
        raise AssertionError('nothing is downloaded for a version that is loaded')

    async def load(*_a: Any) -> dict[str, Any]:
        raise AssertionError('nothing is loaded for a version that is loaded')

    monkeypatch.setattr(points_job.points_load, 'loaded_version', loaded_version)
    monkeypatch.setattr(points_job.points_fetch, 'main', fetch)
    monkeypatch.setattr(points_job.points_load, 'load', load)
    ctx = SimpleNamespace(params={'countries': ['FR']})
    done = asyncio.run(points_job.run_points_job(fake_job_context(ctx)))
    assert done == {'version': FRANCE, 'already_loaded': True}
