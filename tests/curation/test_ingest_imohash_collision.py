"""Two different files with one ``imohash`` are two images; a true copy is still a duplicate.

``imohash`` samples the file, so same-size files that differ outside its samples share it. The
offline tier forces the shared hash (real collisions need files over 128 KiB; the database tier
builds them): the second file must not be answered as a duplicate of the first, must not take its
image id, and a re-upload of either must find its own image.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import _content_fake
import pytest
from _content_fake import offline_file, offline_files

from curation.engine_fakes import engine_service, register
from curation.ingest_fakes import _jpeg_bytes, _make_service
from src.clients.photo_path_keys import file_key
from src.domain.content_ref import ContentRef, PhotoFile, sha256_hex
from src.services.near_duplicates.content_key import content_image_id


if TYPE_CHECKING:
    from pathlib import Path

    from _content_fake import PhotoFront
    from _record_fake import Record


pytestmark = pytest.mark.usefixtures('offline_photos')

SHARED = 'c' * 32


def _shared(data: bytes) -> ContentRef:
    return ContentRef(len(data), SHARED, sha256_hex(data))


@pytest.fixture(autouse=True)
def _every_file_has_one_imohash(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bytes a test gives are hashed to the one shared ``imohash``."""
    monkeypatch.setattr(_content_fake, 'content_of', _shared)


@pytest.mark.asyncio
async def test_a_colliding_file_is_its_own_image_and_a_copy_finds_it(record_rows: Record) -> None:
    first, second = _jpeg_bytes(seed=1), _jpeg_bytes(seed=2)
    svc, _os, _ = _make_service()

    a = await svc.ingest_one(offline_file(first), '/a.jpg')
    b = await svc.ingest_one(offline_file(second), '/b.jpg')

    assert (a.status, b.status) == ('success', 'success')
    assert a.image_id == content_image_id(SHARED)
    assert b.image_id == content_image_id(sha256_hex(second))
    assert len(record_rows.photos) == 2
    assert (await svc.ingest_one(offline_file(second), '/b-copy.jpg')).image_id == b.image_id
    again = await svc.ingest_one(offline_file(first), '/a-copy.jpg')
    assert (again.status, again.image_id) == ('duplicate', a.image_id)


@pytest.mark.asyncio
async def test_colliding_files_in_one_batch_are_stored_and_a_repeat_is_a_duplicate(
    record_rows: Record,
) -> None:
    first, second = _jpeg_bytes(seed=1), _jpeg_bytes(seed=2)
    svc, _os, _ = _make_service()

    batch = await svc.ingest_batch(
        offline_files([first, second, first]), ['/a.jpg', '/b.jpg', '/a-copy.jpg']
    )

    assert [r.status for r in batch.results] == ['success', 'success', 'duplicate']
    assert batch.results[2].image_id == batch.results[0].image_id
    assert len({r.image_id for r in batch.results}) == 2
    assert len(record_rows.photos) == 2


@pytest.mark.asyncio
async def test_colliding_files_go_to_the_engine_in_separate_waves_and_a_copy_is_a_duplicate(
    tmp_path: Path, photo_front: PhotoFront, record_rows: Record
) -> None:
    """The front's content of two files with one ``imohash``: the second file is decided once
    the first is stored, so it is its own image; the copy of the first never reaches the engine."""
    svc, _os, _triton, engine, sizes = engine_service(tmp_path)
    first = register(sizes, _jpeg_bytes((64, 48), seed=1), (64, 48))
    second = register(sizes, _jpeg_bytes((64, 48), seed=2), (64, 48))

    def photo(name: str, data: bytes) -> PhotoFile:
        return PhotoFile(file_key(photo_front.put(name, data)), _shared(data))

    files = [photo('a.jpg', first), photo('b.jpg', second), photo('a-copy.jpg', first)]
    waves: list[int] = []
    real = svc.ingest_photos

    async def ingest_photos(jobs: Any) -> Any:
        waves.append(len(jobs))
        return await real(jobs)

    svc.ingest_photos = ingest_photos
    batch = await svc.ingest_batch(files, ['/a.jpg', '/b.jpg', '/a-copy.jpg'])

    assert [r.status for r in batch.results] == ['success', 'success', 'duplicate']
    assert batch.results[1].image_id == content_image_id(sha256_hex(second))
    assert batch.results[2].image_id == batch.results[0].image_id
    assert waves == [1, 1]
    assert len(engine.calls) == 2
    assert len(record_rows.photos) == 2
