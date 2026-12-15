"""``GET {L}/photos/{image_id}/preview``: render once, no session during the engine call, busy is 503."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from fastapi import HTTPException

from src.routers.curation import library_photos
from src.services.curation.derived_files import DerivedBusyError, DerivedPhoto
from tests._fake_args import error_code


if TYPE_CHECKING:
    from pathlib import Path

IMAGE = 'ab' * 16


class _Sessions:
    """A session factory that counts the sessions open right now."""

    def __init__(self) -> None:
        self.live = 0
        self.opened = 0

    def __call__(self) -> _Sessions:
        return self

    async def __aenter__(self) -> object:
        self.live += 1
        self.opened += 1
        return object()

    async def __aexit__(self, *_a: object) -> None:
        self.live -= 1


class _Engine:
    """Stands in for ``rendition_store_key``: writes a file on a miss, asserts no session is open."""

    def __init__(self, sessions: _Sessions, folder: Path) -> None:
        self.sessions = sessions
        self.folder = folder
        self.renders = 0
        self.sizes: list[int] = []
        self.busy = False
        self.gone = False

    async def __call__(self, photo: DerivedPhoto, size: int) -> str:
        assert self.sessions.live == 0, 'a database session was open during the engine call'
        self.sizes.append(size)
        if self.gone:
            raise FileNotFoundError(photo.image_path)
        if self.busy:
            raise DerivedBusyError('engine busy', retry_after=7)
        target = self.folder / 'preview_1600.jpg'
        if not target.exists():
            self.renders += 1
            target.write_bytes(b'\xff\xd8preview')
        return 'store/projects/1/derived/thumbs/x/preview_1600.jpg'


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[_Sessions, _Engine]:
    sessions = _Sessions()
    engine = _Engine(sessions, tmp_path)

    async def found(session: object, project: uuid.UUID, image_id: str) -> Any:
        return SimpleNamespace(image_id=image_id)

    monkeypatch.setattr(library_photos, 'async_session_factory', lambda: sessions)
    monkeypatch.setattr(library_photos, 'current_project_id', uuid.uuid4)
    monkeypatch.setattr(library_photos, 'find_photo', found)
    monkeypatch.setattr(
        library_photos, 'derived_photo', lambda source: DerivedPhoto(source.image_id, '/img/a.jpg')
    )
    monkeypatch.setattr(library_photos, 'rendition_store_key', engine)
    return sessions, engine


@pytest.mark.asyncio
async def test_a_miss_renders_once_and_the_second_request_is_a_hit(
    world: tuple[_Sessions, _Engine],
) -> None:
    sessions, engine = world
    first = await library_photos.get_photo_preview(IMAGE)
    second = await library_photos.get_photo_preview(IMAGE)
    assert engine.renders == 1
    assert engine.sizes == [1600, 1600]
    assert (first.body, first.headers['x-op-store-key']) == (
        b'',
        'projects/1/derived/thumbs/x/preview_1600.jpg',
    )
    assert (engine.folder / 'preview_1600.jpg').read_bytes() == b'\xff\xd8preview'
    assert second.headers['cache-control'] == 'private, max-age=31536000, immutable'
    assert second.media_type == 'image/jpeg'
    assert sessions.opened == 2
    assert sessions.live == 0


@pytest.mark.asyncio
async def test_a_busy_engine_is_503_with_retry_after(world: tuple[_Sessions, _Engine]) -> None:
    world[1].busy = True
    with pytest.raises(HTTPException) as caught:
        await library_photos.get_photo_preview(IMAGE)
    assert caught.value.status_code == 503
    assert (caught.value.headers or {})['Retry-After'] == '7'


@pytest.mark.asyncio
async def test_a_photo_whose_original_is_gone_is_the_typed_404(
    world: tuple[_Sessions, _Engine],
) -> None:
    world[1].gone = True
    with pytest.raises(HTTPException) as caught:
        await library_photos.get_photo_preview(IMAGE)
    assert caught.value.status_code == 404
    assert error_code(caught.value) == 'source_missing'
