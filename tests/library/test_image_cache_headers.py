"""``GET /images/{id}/thumbnail`` and ``/file``: a url that carries its content key (``c``) names bytes
that never change, so it is cached for a year and immutable (RFC 8246); a url without the key can name
an edited photo, so it keeps the one-hour cache."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.routers.curation import images
from src.services.curation.derived_files import DerivedPhoto


IMAGE = 'ab' * 16
KEYED = 'private, max-age=31536000, immutable'
UNKEYED = 'private, max-age=3600'
KEY = 'store/projects/1/derived/thumbs/x/grid_360.jpg'


@pytest.fixture(autouse=True)
def world(monkeypatch: pytest.MonkeyPatch) -> None:
    async def photo(session: object, image_id: str) -> tuple[DerivedPhoto, tuple[int, int]]:
        return DerivedPhoto(image_id, '/img/a.jpg'), (800, 600)

    async def rendition(_photo: DerivedPhoto, _size: int) -> str:
        return KEY

    async def whole_frame(_photo: DerivedPhoto, _max_dim: int) -> str:
        return KEY

    monkeypatch.setattr(images, '_photo', photo)
    monkeypatch.setattr(images, 'rendition_store_key', rendition)
    monkeypatch.setattr(images, 'whole_frame_store_key', whole_frame)
    monkeypatch.setattr(images, 'current_project_id', uuid.uuid4)


@pytest.mark.asyncio
async def test_a_thumbnail_url_with_its_content_key_is_immutable() -> None:
    got = await images.image_thumbnail(IMAGE, None, size=256, c='3f9a1c04d2b7')  # type: ignore[arg-type]
    assert got.headers['cache-control'] == KEYED


@pytest.mark.asyncio
async def test_a_thumbnail_url_without_a_key_keeps_the_short_cache() -> None:
    got = await images.image_thumbnail(IMAGE, None, size=256, c=None)  # type: ignore[arg-type]
    assert got.headers['cache-control'] == UNKEYED


@pytest.mark.asyncio
async def test_a_resized_file_url_with_its_content_key_is_immutable() -> None:
    kwargs: dict[str, Any] = {'max_dim': 800, 'c': '3f9a1c04d2b7'}
    got = await images.image_file(IMAGE, None, **kwargs)  # type: ignore[arg-type]
    assert got.headers['cache-control'] == KEYED
