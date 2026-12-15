"""A kept original is checked in the store through the Rust front, for a ``file://`` and an
``s3://`` store alike.

Offline: ``store_new_photos`` runs with the repositories faked; only the check of the kept
original is real. The row transaction must not touch a path (an object store has none), so the
lookup goes to the front and an original it reports gone is ``lost``, never inserted.
"""

from __future__ import annotations

import os
import uuid
from typing import Any

import pytest

from src.clients.photo_path_errors import PhotoPathCallError, PhotoPathError
from src.db.repos.photos import NewPhoto
from src.services.curation import ingest_index
from tests._fake_args import fake_session


LOCK_KEY = 7
SHA = bytes.fromhex('ab' * 32)
KEY = f'store/projects/{LOCK_KEY}/originals/ab/{SHA.hex()}'


class Front:
    def __init__(self, answers: list[bool | PhotoPathError]) -> None:
        self.answers = answers
        self.calls: list[tuple[int, list[str]]] = []

    async def originals_present(
        self, project_key: int, keys: list[str]
    ) -> list[bool | PhotoPathError]:
        self.calls.append((project_key, list(keys)))
        return self.answers


def _photo(key: str = KEY) -> NewPhoto:
    return NewPhoto(uuid.uuid4().hex, os.urandom(16), SHA, key, 10, 4, 3, 1, 'gpu', 'upload')


@pytest.fixture
def repos(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """The repositories of ``store_new_photos`` faked; the list collects the image ids inserted."""
    inserted: list[list[str]] = []

    async def nothing(*_a: Any, **_k: Any) -> dict[str, Any]:
        return {}

    async def insert(_session: Any, _project: uuid.UUID, rows: list[NewPhoto]) -> dict[str, int]:
        inserted.append([r.image_id for r in rows])
        return {r.image_id: i for i, r in enumerate(rows, 1)}

    monkeypatch.setattr(ingest_index, 'lock_imohashes', nothing)
    monkeypatch.setattr(ingest_index, 'photos_by_sha256', nothing)
    monkeypatch.setattr(ingest_index, 'photo_keys_by_image_id', nothing)
    monkeypatch.setattr(ingest_index, 'lock_original_hashes', nothing)
    monkeypatch.setattr(ingest_index, 'insert_photos', insert)
    return inserted


def _with_front(monkeypatch: pytest.MonkeyPatch, front: Front) -> None:
    monkeypatch.setattr(ingest_index, 'get_photo_path_client', lambda: front)


@pytest.mark.asyncio
@pytest.mark.parametrize('store_url', ['s3://bucket', 'file:///srv/store'])
async def test_a_gone_original_is_lost_through_the_front_for_either_store(
    monkeypatch: pytest.MonkeyPatch, repos: list[list[str]], store_url: str
) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', store_url)
    front = Front([False])
    _with_front(monkeypatch, front)
    photo = _photo()

    answer = await ingest_index.store_new_photos(
        fake_session(object()), uuid.uuid4(), LOCK_KEY, [photo]
    )

    assert front.calls == [(LOCK_KEY, [KEY])]
    assert answer.lost == {photo.image_id}
    assert answer.stored == {}
    assert repos == [[]]


@pytest.mark.asyncio
async def test_a_present_original_is_stored_and_a_source_photo_is_not_looked_up(
    monkeypatch: pytest.MonkeyPatch, repos: list[list[str]]
) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', 's3://bucket')
    front = Front([True])
    _with_front(monkeypatch, front)
    kept, mounted = _photo(), _photo('source/source_root/a.jpg')

    answer = await ingest_index.store_new_photos(
        fake_session(object()),
        uuid.uuid4(),
        LOCK_KEY,
        [kept, mounted],
    )

    assert front.calls == [(LOCK_KEY, [KEY])]
    assert answer.lost == set()
    assert set(answer.stored) == {kept.image_id, mounted.image_id}


@pytest.mark.asyncio
async def test_a_lookup_the_store_cannot_answer_refuses_the_row(
    monkeypatch: pytest.MonkeyPatch, repos: list[list[str]]
) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', 's3://bucket')
    _with_front(monkeypatch, Front([PhotoPathError(KEY, 'failed', 'head of the key: timeout')]))

    with pytest.raises(PhotoPathCallError, match='cannot look up the kept original'):
        await ingest_index.store_new_photos(
            fake_session(object()), uuid.uuid4(), LOCK_KEY, [_photo()]
        )

    assert repos == []
