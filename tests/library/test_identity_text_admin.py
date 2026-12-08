"""The estimate before plate reading is turned on, and the removal of every stored reading (offline: the
estimate's statement is proved by ``tests/db/test_identity_text_library_search_plans.py``, pending the wave run)."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException

from src.config.library_identity_text import IDENTITY_TEXT_VEHICLE_MIN_PX, VEHICLE_CLASSES
from src.routers.curation import library_identity_text as routes
from src.services.library import identity_text_estimate as estimate, identity_text_remove as remove


PROJECT = uuid.UUID(int=5)


@asynccontextmanager
async def _tx(*_a: Any):
    yield


@pytest.mark.parametrize(
    ('photos', 'starts'),
    [(0, 'No photo holds'), (1, '1 photo holds'), (1204, '1,204 photos hold')],
)
def test_the_estimate_sentence_counts_in_plain_words(photos: int, starts: str) -> None:
    assert estimate.sentence(photos).startswith(starts)


@pytest.mark.asyncio
async def test_the_estimate_counts_the_photos_with_a_vehicle_the_pass_would_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: dict[str, Any] = {}

    async def count(_s: Any, project: uuid.UUID, classes: Any, floor: float) -> int:
        asked.update(project=project, classes=tuple(classes), floor=floor)
        return 41

    monkeypatch.setattr(estimate, 'project_tx', _tx)
    monkeypatch.setattr(estimate.repo, 'photos_with_vehicles', count)
    answer = await estimate.estimate(SimpleNamespace(), PROJECT)  # type: ignore[arg-type]
    assert (answer.photos, answer.sentence.startswith('41 photos hold')) == (41, True)
    assert asked == {
        'project': PROJECT,
        'classes': VEHICLE_CLASSES,
        'floor': IDENTITY_TEXT_VEHICLE_MIN_PX,
    }


def _remove_with(monkeypatch: pytest.MonkeyPatch, mode: str) -> list[tuple[str, uuid.UUID, str]]:
    started: list[tuple[str, uuid.UUID, str]] = []

    async def project_mode(*_a: Any) -> str:
        return mode

    async def start_job(_s: Any, kind: str, project: uuid.UUID, *, requested_by: str) -> Any:
        started.append((kind, project, requested_by))
        return SimpleNamespace(job=SimpleNamespace(id=uuid.UUID(int=9)))

    monkeypatch.setattr(remove, 'project_tx', _tx)
    monkeypatch.setattr(remove, 'project_mode', project_mode)
    monkeypatch.setattr(remove, 'start_job', start_job)
    return started


@pytest.mark.asyncio
async def test_removing_the_text_while_reading_is_on_is_refused_and_starts_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = _remove_with(monkeypatch, 'raw')
    with pytest.raises(remove.StillOnError):
        await remove.remove_all(SimpleNamespace(), PROJECT)  # type: ignore[arg-type]
    assert started == []


@pytest.mark.asyncio
async def test_removing_the_text_while_reading_is_off_starts_the_purge_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = _remove_with(monkeypatch, 'off')
    answer = await remove.remove_all(SimpleNamespace(), PROJECT)  # type: ignore[arg-type]
    assert answer.job_id == str(uuid.UUID(int=9))
    assert [(k, p) for k, p, _ in started] == [('identity_text_purge', PROJECT)]


@pytest.mark.asyncio
async def test_the_purge_route_answers_409_identity_text_still_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def still_on(*_a: Any) -> None:
        raise remove.StillOnError('Turn plate text off first.')

    monkeypatch.setattr(routes.identity_text_remove, 'remove_all', still_on)
    monkeypatch.setattr(routes, 'current_project_id', lambda: PROJECT)
    with pytest.raises(HTTPException) as caught:
        await routes.post_identity_text_purge(SimpleNamespace())  # type: ignore[arg-type]
    assert caught.value.status_code == 409
    assert caught.value.detail['error'] == 'identity_text_still_on'  # type: ignore[index]


_L = '/curation/projects/{project}/library/identity_text'


@pytest.mark.parametrize(
    ('method', 'path', 'scope'),
    [('GET', _L + '/estimate', 'library.read'), ('POST', _L + '/purge', 'library.write')],
)
def test_each_route_is_a_member_route_of_the_library_served_by_the_app(
    method: str, path: str, scope: str
) -> None:
    from _route_helpers import api_routes

    from src.main import app
    from src.routers._access import required_scope, route_class
    from src.routers.curation._library_routes import library_may_use

    klass = route_class(method, path)
    assert klass == 'member'
    assert required_scope(klass, method, path) == scope
    assert library_may_use(path.removeprefix('/curation/projects/{project}'))
    assert (method, path) in {(m, r.path) for r in api_routes(app) for m in r.methods}
