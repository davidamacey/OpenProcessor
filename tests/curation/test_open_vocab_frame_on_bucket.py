"""``load_stored_frame`` with the store on a bucket: the photo is read by its key and the cut is
asked for under that key, never through a local path the bucket object does not have."""

from __future__ import annotations

from typing import Any

import pytest

from src.clients.photo_path_answers import Fingerprint
from src.db.repos.rerun_reads import StoredPhoto
from src.domain.content_ref import PhotoFile
from src.services.curation import open_vocab_run as ovr


KEPT = StoredPhoto(7, 'c' * 32, f'store/projects/3/originals/cd/{"cd" * 32}')


@pytest.mark.asyncio
async def test_a_photo_kept_in_a_bucket_is_cut_under_its_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', 's3://op-store-test')
    asked: list[Any] = []

    async def photo_file(key: str, *, dimensions: bool = False) -> PhotoFile:
        asked.append(key)
        return PhotoFile(key, Fingerprint(10, 'e' * 32, 'f' * 64, width=640, height=480))

    async def cuts(photo: Any, wanted: list[Any]) -> list[str]:
        asked.append(photo)
        return ['store/projects/3/derived/crops/x.jpg']

    monkeypatch.setattr(ovr, 'photo_file_for_key', photo_file)
    monkeypatch.setattr(ovr, 'crop_store_keys', cuts)
    monkeypatch.setattr(ovr, 'derived_bytes', lambda _key: b'jpeg')

    frame = await ovr.load_stored_frame(KEPT, 1024)

    assert (frame.width, frame.height, frame.jpeg) == (640, 480, b'jpeg')
    key, photo = asked
    assert key == KEPT.storage_key
    assert (photo.image_path, photo.storage_key) == (KEPT.storage_key, KEPT.storage_key)
