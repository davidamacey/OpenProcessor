"""``POST {L}/videos/analyse`` and its preview over the router (the service is replaced by a recorder: the
service is ``test_video_reanalyse.py``). What is proved here is the wire: the body takes exactly one of
``selection`` and ``missing_stage``, a backfill takes no ``choice`` and no ``confirm_losses``, the preview is a
read-only POST that writes nothing, the analyze answer is 202 with the served shape, and a service refusal is its own
status."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core.exceptions import RequestRejectedError
from src.schemas.curation.library_video import VideoAnalysePreview, VideoAnalyseStarted


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PROJECT = uuid.uuid4()
BASE = '/curation/projects/default/library/videos/analyse'
SELECTION = {'selection': {'image_ids': ['a' * 32]}}


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    from _curation_app import mount_curation_routers

    from src.core.db_session import get_db
    from src.routers.curation import (
        library_video_analysis as router_module,
        router as curation_router,
    )
    from src.services.library import scope

    seen: list[tuple[str, Any]] = []
    record = SimpleNamespace(kind='library', slug='default')
    monkeypatch.setattr(router_module, 'current_project_id', lambda: PROJECT)
    monkeypatch.setattr(scope, 'current_project', lambda: SimpleNamespace(record=record))

    async def start(project: Any, body: Any) -> VideoAnalyseStarted:
        seen.append(('start', body))
        return VideoAnalyseStarted(
            kind='library_video_analyse', kind_label='Video analysis', id='j1', label='Video analysis',
            videos=1, skipped=[],
        )  # fmt: skip

    async def preview(project: Any, body: Any) -> VideoAnalysePreview:
        seen.append(('preview', body))
        return VideoAnalysePreview(videos=2, losses=[], more_remain=False)

    monkeypatch.setattr(router_module.reanalyse, 'start', start)
    monkeypatch.setattr(router_module.reanalyse, 'preview', preview)

    async def no_database() -> AsyncIterator[None]:
        yield None

    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[get_db] = no_database
    return SimpleNamespace(client=TestClient(app), calls=seen)


def test_a_selection_is_analyzed_again_with_a_202_and_the_served_shape(
    api: SimpleNamespace,
) -> None:
    reply = api.client.post(BASE, json=SELECTION)
    assert reply.status_code == 202
    assert reply.json() == {
        'kind': 'library_video_analyse',
        'kind_label': 'Video analysis',
        'id': 'j1',
        'label': 'Video analysis',
        'started_at': None,
        'videos': 1,
        'skipped': [],
        'more_remain': False,
    }
    assert [name for name, _ in api.calls] == ['start']


@pytest.mark.parametrize(
    'body',
    [
        {},
        {'confirm_losses': True},
        {**SELECTION, 'missing_stage': 'ocr'},
        {'missing_stage': 'ocr', 'choice': {'library_default': True}},
        {'missing_stage': 'ocr', 'confirm_losses': True},
        {'missing_stage': 'pose_not_a_stage'},
        {**SELECTION, 'unknown': 1},
        ['a' * 32],
    ],
)
def test_a_body_that_does_not_name_exactly_one_target_is_a_422_and_calls_nothing(
    api: SimpleNamespace, body: Any
) -> None:
    assert api.client.post(BASE, json=body).status_code == 422
    assert api.client.post(f'{BASE}/preview', json=body).status_code == 422
    assert api.calls == []


def test_a_backfill_names_only_its_stage(
    api: SimpleNamespace,
) -> None:
    assert api.client.post(BASE, json={'missing_stage': 'ocr'}).status_code == 202


def test_the_preview_answers_what_it_would_do_and_is_marked_read_only(api: SimpleNamespace) -> None:
    reply = api.client.post(f'{BASE}/preview', json=SELECTION)
    assert reply.status_code == 200
    assert reply.json() == {'videos': 2, 'losses': [], 'more_remain': False}
    openapi = api.client.app.openapi()
    operation = openapi['paths']['/curation/projects/{project}/library/videos/analyse/preview'][
        'post'
    ]
    assert operation['x-op-read-only'] is True


def test_the_old_bare_selection_body_is_refused_not_accepted_as_a_shim(
    api: SimpleNamespace,
) -> None:
    assert api.client.post(BASE, json={'image_ids': ['a' * 32]}).status_code == 422


def test_a_backfill_that_opened_nothing_is_a_200_with_no_job(
    api: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.routers.curation import library_video_analysis as router_module
    from src.schemas.curation.library_video import VideoAnalyseSkipped

    async def nothing(*_a: Any) -> VideoAnalyseSkipped:
        return VideoAnalyseSkipped(videos=0, skipped=[], more_remain=True)

    monkeypatch.setattr(router_module.reanalyse, 'start', nothing)
    reply = api.client.post(BASE, json={'missing_stage': 'ocr'})
    assert reply.status_code == 200
    assert reply.json() == {'videos': 0, 'skipped': [], 'more_remain': True}


def test_a_service_refusal_keeps_its_status(
    api: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.routers.curation import library_video_analysis as router_module

    async def refuse(*_a: Any) -> Any:
        raise RequestRejectedError(409, {'error': 'reanalysis_drops_outputs', 'losses': []})

    monkeypatch.setattr(router_module.reanalyse, 'start', refuse)
    reply = api.client.post(BASE, json=SELECTION)
    assert reply.status_code == 409
    assert reply.json()['detail']['error'] == 'reanalysis_drops_outputs'
