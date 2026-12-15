"""The in-app redaction route of a video and the storyboard routes while a subject is covered."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from fastapi import HTTPException

from src.routers.curation import library_video_playback as playback, library_videos as videos
from src.schemas.curation.privacy_display import VideoRedaction, VideoRedactionQuery
from src.services.privacy import video_redaction as service
from tests._fake_args import error_code


if TYPE_CHECKING:
    from starlette.requests import Request


PROJECT = uuid.uuid4()
IMAGE_ID = uuid.uuid4().hex


class _Factory:
    def __call__(self) -> Any:
        @asynccontextmanager
        async def session() -> Any:
            yield SimpleNamespace()

        return session


@pytest.fixture
def covered(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {'styles': {}, 'video': {'photo_key': 5}, 'read': []}

    @asynccontextmanager
    async def tx(*_a: Any) -> Any:
        yield

    async def styles(*_a: Any) -> dict[str, str]:
        return state['styles']

    async def by_id(*_a: Any) -> Any:
        return state['video']

    async def read(_s: Any, _p: Any, key: int, got: Any, *, from_s: float) -> VideoRedaction:
        state['read'].append((key, dict(got), from_s))
        return VideoRedaction(interval_s=2.0, spans=[], pending=False, next_from_s=None)

    for module in (playback, videos):
        monkeypatch.setattr(module, 'project_tx', tx)
        monkeypatch.setattr(module, 'surface_styles', styles, raising=False)
        monkeypatch.setattr(module, 'async_session_factory', _Factory())
        monkeypatch.setattr(module, 'current_project_id', lambda: PROJECT)
    monkeypatch.setattr(service.library_video_reads, 'video_by_image_id', by_id)
    monkeypatch.setattr(service, 'surface_styles', styles)
    monkeypatch.setattr(service, 'read_video_redaction', read)
    return state


@pytest.mark.asyncio
async def test_the_redaction_route_reads_the_videos_spans_for_the_in_app_styles_from_the_asked_time(
    covered: dict[str, Any],
) -> None:
    covered['styles'] = {'face': 'blur'}
    got = await playback.get_video_redaction_route(IMAGE_ID, VideoRedactionQuery(from_s=12.5))
    assert got.pending is False
    assert covered['read'] == [(5, {'face': 'blur'}, 12.5)]


@pytest.mark.asyncio
async def test_a_video_the_library_does_not_hold_is_404(covered: dict[str, Any]) -> None:
    covered['video'] = None
    with pytest.raises(HTTPException) as caught:
        await playback.get_video_redaction_route(IMAGE_ID, VideoRedactionQuery())
    assert caught.value.status_code == 404
    assert covered['read'] == []


@pytest.mark.asyncio
@pytest.mark.parametrize('style', [{'face': 'blur'}, {'plate': 'cover'}])
async def test_the_storyboard_is_not_served_while_a_subject_is_covered(
    covered: dict[str, Any], style: dict[str, str]
) -> None:
    covered['styles'] = style
    with pytest.raises(HTTPException) as caught:
        await videos.get_video_storyboard_route(IMAGE_ID)
    assert caught.value.status_code == 404
    assert error_code(caught.value) == 'playable_not_ready'
    with pytest.raises(HTTPException) as sheet:
        await videos.get_video_storyboard_sheet_route(
            IMAGE_ID, '0.jpg', cast('Request', SimpleNamespace())
        )
    assert sheet.value.status_code == 404


@pytest.mark.asyncio
async def test_under_show_the_storyboard_goes_on_to_its_own_lookup(
    covered: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []

    async def none(*_a: Any) -> None:
        asked.append('read')

    monkeypatch.setattr(videos.storyboard_files, 'read', none)
    with pytest.raises(HTTPException) as caught:
        await videos.get_video_storyboard_route(IMAGE_ID)
    assert caught.value.status_code == 404
    assert asked == ['read']
