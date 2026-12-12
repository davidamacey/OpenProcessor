"""A video row's thumbnails are cut from its poster: the video file never reaches the photo engine.

The store, the front and the engine are replaced by recorders; what is proved is which file the engine is
given as the source of a missing rendition.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest

from src.domain import frame_engine_outputs as engine_out
from src.domain.content_ref import ContentRef
from src.services.curation import derived_files
from src.services.curation.derived_files import DerivedPhoto


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

IMAGE = 'ab' * 16
VIDEO_KEY = 'source/media/clip.mp4'
CONTENT = ContentRef(size=10, imohash='0' * 32, sha256='1' * 64)
GRID, MID, LARGE = (f'store/projects/7/derived/thumbs/{IMAGE}/{n}.jpg' for n in (
    'grid_360', 'mid_720', 'preview_1600'
))  # fmt: skip


class _Front:
    def __init__(self) -> None:
        self.fingerprinted: list[list[str]] = []

    async def fingerprint(self, keys: list[str]) -> list[ContentRef]:
        self.fingerprinted.append(list(keys))
        return [CONTENT for _ in keys]


class _Engine:
    def __init__(self) -> None:
        self.sources: list[str] = []
        self.renditions: list[tuple[str, ...]] = []

    async def call(self, _pool: Any, source: Any, _plan: Any, *, derived: Any, **_kw: Any) -> Any:
        self.sources.append(source.key)
        self.renditions.append(derived.renditions)
        written = [
            derived_files.derived_keys.rendition_file_name(r).encode() for r in derived.renditions
        ]
        return type('Answer', (), {'outputs': {engine_out.DERIVED_NAMES: written}})()


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> tuple[_Front, _Engine, set[str]]:
    front, engine = _Front(), _Engine()
    store: set[str] = set()
    monkeypatch.setattr(derived_files, 'current_project_key', lambda: 7)
    monkeypatch.setattr(derived_files.photo_path, 'get_photo_path_client', lambda: front)

    async def missing(keys: list[str]) -> list[int]:
        return [i for i, k in enumerate(keys) if k not in store]

    @asynccontextmanager
    async def pool() -> AsyncIterator[None]:
        yield None

    monkeypatch.setattr(derived_files, '_missing', missing)
    monkeypatch.setattr(derived_files, '_engine_pool', pool)
    monkeypatch.setattr(derived_files, 'call_engine', engine.call)
    return front, engine, store


def _video() -> DerivedPhoto:
    return DerivedPhoto(
        IMAGE, VIDEO_KEY, storage_key=VIDEO_KEY, content=CONTENT, media_kind='video'
    )


@pytest.mark.asyncio
async def test_a_video_with_no_stored_picture_is_never_given_to_the_engine(
    world: tuple[_Front, _Engine, set[str]],
) -> None:
    front, engine, _store = world

    with pytest.raises(FileNotFoundError):
        await derived_files.rendition_store_key(_video(), 360)

    assert engine.sources == [], 'the engine was not called'
    assert front.fingerprinted == [], 'the video file was not even read'


@pytest.mark.asyncio
async def test_a_missing_small_rendition_is_cut_from_the_largest_stored_one(
    world: tuple[_Front, _Engine, set[str]],
) -> None:
    front, engine, store = world
    store.add(LARGE)

    key = await derived_files.rendition_store_key(_video(), 360)

    assert key == GRID
    assert engine.sources == [LARGE]
    assert engine.renditions == [('grid_360',)]
    assert front.fingerprinted == [[LARGE]]


@pytest.mark.asyncio
async def test_a_photo_is_still_cut_from_its_own_file(
    world: tuple[_Front, _Engine, set[str]],
) -> None:
    _front, engine, _store = world
    photo = DerivedPhoto(
        IMAGE, 'source/media/a.jpg', storage_key='source/media/a.jpg', content=CONTENT
    )

    await derived_files.rendition_store_key(photo, 360)

    assert engine.sources == ['source/media/a.jpg']
