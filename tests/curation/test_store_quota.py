"""``store_new_photos`` and the quota: inside the transaction that inserts the photo rows, the stored originals of an
upload are admitted against the owner's quota and the rest are refused one by one. The repositories are faked; the
lock is proven on PostgreSQL by ``tests/db/test_quota_keep.py``."""

from __future__ import annotations

import os
import uuid
from typing import Any

import pytest

from src.db.repos.photos import NewPhoto
from src.services.accounts import quota
from src.services.curation import ingest_index
from tests._fake_args import fake_session


STORED = 'store/projects/12/originals/ab/' + 'a' * 64
FOLDER = 'source/family/a.jpg'


def _photo(key: str, size: int) -> NewPhoto:
    return NewPhoto(
        uuid.uuid4().hex, os.urandom(16), os.urandom(32), key, size, 4, 3, 1, 'gpu', 'upload'
    )


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        'inserted': [],
        'asked': [],
        'allow': lambda sizes: [True] * len(sizes),
    }

    async def nothing(*_a: Any, **_k: Any) -> dict[str, Any]:
        return {}

    async def insert(_session: Any, _project: uuid.UUID, rows: list[NewPhoto]) -> dict[str, int]:
        state['inserted'].append([r.image_id for r in rows])
        return {r.image_id: i for i, r in enumerate(rows, 1)}

    async def admit(_session: Any, _project: uuid.UUID, sizes: list[int]) -> list[bool]:
        state['asked'].append(list(sizes))
        return state['allow'](sizes)

    monkeypatch.setattr(ingest_index, 'lock_imohashes', nothing)
    monkeypatch.setattr(ingest_index, 'photos_by_sha256', nothing)
    monkeypatch.setattr(ingest_index, 'photo_keys_by_image_id', nothing)
    monkeypatch.setattr(ingest_index, 'lock_original_hashes', nothing)
    monkeypatch.setattr(ingest_index, 'insert_photos', insert)
    monkeypatch.setattr(ingest_index, 'original_sha', lambda *_a: None)
    monkeypatch.setattr(quota, 'admit', admit)
    return state


@pytest.mark.asyncio
async def test_a_stored_original_past_the_quota_is_refused_and_not_inserted(
    seen: dict[str, Any],
) -> None:
    seen['allow'] = lambda sizes: [i == 0 for i in range(len(sizes))]
    first, second = _photo(STORED + '1', 10), _photo(STORED + '2', 20)
    answer = await ingest_index.store_new_photos(
        fake_session(object()),
        uuid.uuid4(),
        12,
        [first, second],
        owner_quota=True,
    )
    assert answer.over_quota == {second.image_id}
    assert set(answer.stored) == {first.image_id}
    assert seen['inserted'] == [[first.image_id]]
    assert seen['asked'] == [[10, 20]]


@pytest.mark.asyncio
async def test_a_folder_photo_is_never_asked_of_the_quota(seen: dict[str, Any]) -> None:
    seen['allow'] = lambda sizes: [False] * len(sizes)
    folder = _photo(FOLDER, 10**12)
    answer = await ingest_index.store_new_photos(
        fake_session(object()),
        uuid.uuid4(),
        12,
        [folder],
        owner_quota=True,
    )
    assert answer.over_quota == set()
    assert set(answer.stored) == {folder.image_id}
    assert seen['asked'] == []


@pytest.mark.asyncio
async def test_a_caller_that_does_not_ask_for_the_quota_is_not_checked(
    seen: dict[str, Any],
) -> None:
    seen['allow'] = lambda sizes: [False] * len(sizes)
    kept = _photo(STORED, 10)
    answer = await ingest_index.store_new_photos(fake_session(object()), uuid.uuid4(), 12, [kept])
    assert answer.over_quota == set()
    assert set(answer.stored) == {kept.image_id}
    assert seen['asked'] == []
