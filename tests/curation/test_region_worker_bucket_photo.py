"""The region worker with the store on a bucket: a pending item's photo is a bucket object with no
local path, so the task carries the photo's key and every read goes through the key."""

from __future__ import annotations

from typing import Any

import pytest

from scripts.curation.worker import cascade, stage_a
from src.db.repos.region_results import PendingRegionItem


KEY = f'store/projects/3/originals/ab/{"ab" * 32}'


def _pending() -> PendingRegionItem:
    return PendingRegionItem(
        item_key=1,
        crop_id='c' * 32,
        image_id='d' * 32,
        storage_key=KEY,
        bbox=(0.1, 0.1, 0.6, 0.6),
        status='pending_detection',
        class_name='car',
        proposal_name=None,
        class_source=None,
        class_confidence=None,
        class_validated=False,
        holdout=False,
        region_revision=1,
        box_seq=0,
        run_verify=None,
        boxes=(),
    )


@pytest.mark.asyncio
async def test_a_bucket_photo_is_fetched_and_detected_by_its_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', 's3://op-store-test')
    task = cascade._task(_pending(), 'vlm', None)

    assert task.storage_key == KEY
    photo = task.photo()
    assert (photo.storage_key, photo.image_id) == (KEY, 'd' * 32)

    asked: list[str] = []

    async def photo_file(key: str) -> None:
        asked.append(key)

    monkeypatch.setattr(stage_a, 'photo_file_for_key', photo_file)
    rt: Any = object()
    assert await stage_a._detector_candidates(rt, task) is None
    assert asked == [KEY]
