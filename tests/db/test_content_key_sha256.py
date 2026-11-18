"""The content key keeps the SHA-256 the front computed, so a second ingest of the same bytes is
answered from the row and never makes the front hash a stored file under the ``imohash`` lock."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

import pytest
from _config_fixtures import make_project

from src.db.repos import image_contents as repo
from src.db.session import async_session_factory, project_tx
from src.domain.content_ref import ContentRef
from src.services.near_duplicates import content_key


if TYPE_CHECKING:
    from _content_fake import PhotoFront


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry')]

DATA = bytes(range(256)) * 1200


@pytest.fixture
def project(pg: object, monkeypatch: pytest.MonkeyPatch) -> uuid.UUID:
    project_id = make_project(pg, f'cks-{uuid.uuid4().hex[:12]}')

    async def bound() -> uuid.UUID:
        return project_id

    monkeypatch.setattr(content_key, 'bound_project_id', bound)
    return project_id


async def _rows(project: uuid.UUID, imohash: str) -> list[repo.ContentRow]:
    async with async_session_factory()() as session, project_tx(session, project):
        return await repo.rows_for_imohash(session, project, imohash)


@pytest.mark.asyncio
async def test_first_ingest_stores_the_sha256_and_the_second_makes_no_front_call(
    project: uuid.UUID, photo_front: PhotoFront
) -> None:
    content = ContentRef.of_bytes(DATA)
    first = content_key.content_image_id(content.imohash)
    assert await content_key.claim_bound(first, photo_front.put('a', DATA), content) is None

    (row,) = await _rows(project, content.imohash)
    assert row.content_sha256 == content.sha256
    again = await content_key.claim_bound(first, photo_front.put('b', DATA), content)
    assert again == first
    assert photo_front.calls == []


@pytest.mark.asyncio
async def test_a_combine_copy_with_its_sha256_is_a_duplicate_without_a_front_call(
    project: uuid.UUID, photo_front: PhotoFront
) -> None:
    content = ContentRef.of_bytes(DATA)
    copied = 'c' * 32
    path = photo_front.put('copied', DATA)
    await content_key.record_copy_bound(content.imohash, copied, path, content.size, content.sha256)

    (row,) = await _rows(project, content.imohash)
    assert row.content_sha256 == content.sha256
    holder = await content_key.claim_bound(
        content_key.content_image_id(content.imohash), photo_front.put('again', DATA), content
    )
    assert holder == copied
    assert photo_front.calls == []
