"""``GET {L}/videos/{image_id}/frame?t_s=``: the still a search hit shows for its moment, and the id forms the
video routes read (a video is addressed by its ``image_id``, the 32 hex digits every tile carries)."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from fastapi import HTTPException

from src.config.project_context import project_api_base
from src.domain.wire_ids import to_wire
from src.routers.curation import _library_ids, library_videos as route
from src.services.library.video import storyboard_files as sb


IMAGE = uuid.uuid4()


def test_a_video_is_read_by_its_hex_image_id_and_a_track_by_its_dashed_id() -> None:
    assert _library_ids.wire_uuid('video', to_wire(IMAGE)) == IMAGE
    assert _library_ids.wire_uuid('track', str(IMAGE)) == IMAGE
    for kind, bad in (('video', str(IMAGE)), ('track', to_wire(IMAGE)), ('video', 'nope')):
        with pytest.raises(HTTPException) as refused:
            _library_ids.wire_uuid(kind, bad)
        assert refused.value.status_code == 404


@pytest.fixture
def held(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    world: dict[str, Any] = {'found': sb.Storyboard(10.0), 'jpeg': None, 'asked': []}

    async def read(_factory: object, _project: object, image_id: uuid.UUID) -> Any:
        world['asked'].append(image_id)
        return world['found']

    async def frame(_found: object, t_s: float) -> bytes | None:
        world['t_s'] = t_s
        return world['jpeg']

    monkeypatch.setattr(route.storyboard_files, 'read', read)
    monkeypatch.setattr(route.storyboard_files, 'frame', frame)
    monkeypatch.setattr(route, 'current_project_id', uuid.uuid4)
    monkeypatch.setattr(route, 'async_session_factory', lambda: None)
    return world


@pytest.mark.asyncio
async def test_the_frame_is_the_tile_jpeg_cached_privately(held: dict[str, Any]) -> None:
    held['jpeg'] = b'\xff\xd8jpeg'
    answer = await route.get_video_frame_route(to_wire(IMAGE), 41.0)
    assert answer.body == b'\xff\xd8jpeg'
    assert answer.media_type == 'image/jpeg'
    assert 'private' in answer.headers['cache-control']
    assert held['asked'] == [IMAGE]
    assert held['t_s'] == 41.0


@pytest.mark.asyncio
async def test_a_video_without_previews_answers_its_poster_not_a_guess(
    held: dict[str, Any],
) -> None:
    answer = await route.get_video_frame_route(to_wire(IMAGE), 41.0)
    assert answer.status_code == 307
    assert answer.headers['location'] == f'{project_api_base()}/images/{to_wire(IMAGE)}/thumbnail'


@pytest.mark.asyncio
async def test_a_video_the_library_does_not_hold_is_a_404(held: dict[str, Any]) -> None:
    held['found'] = None
    with pytest.raises(HTTPException) as refused:
        await route.get_video_frame_route(to_wire(IMAGE), 1.0)
    assert refused.value.status_code == 404


def test_the_frame_route_is_registered_with_a_bounded_second() -> None:
    from _route_helpers import api_routes

    from src.main import app

    found = next(r for r in api_routes(app) if r.path.endswith('/library/videos/{image_id}/frame'))
    assert found.methods == {'GET'}
