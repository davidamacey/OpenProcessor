"""A repoint takes the folder-key locks an ingest of an edited file takes, in the same place of the lock order.

The ingest of a file edited in place locks its folder key (rank 3) and then its photo (rank 5) and re-reads the key
the photo holds; a source scan that repoints the photo to the file it moved to must take the same key locks first, or
the two would not take turns (``docs/design/changed_file_same_photo_plan.md`` section 6).
"""

from __future__ import annotations

import uuid
from typing import Any, cast

import pytest

from src.services.library import source_scan
from src.services.library.source_scan import Move


@pytest.mark.asyncio
async def test_a_repoint_locks_both_folder_keys_sorted_before_it_locks_the_photos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, Any]] = []

    async def lock_keys(_session: Any, _project: Any, keys: list[str]) -> None:
        calls.append(('lock_storage_keys', keys))

    async def lock_photos(_session: Any, keys: Any) -> list[int]:
        calls.append(('lock_photos', sorted(keys)))
        return []

    async def load_photos(_session: Any, _project: Any, _keys: Any) -> list[Any]:
        return []

    async def repoint_photos(_session: Any, _project: Any, moves: list[Any]) -> set[int]:
        calls.append(('repoint_photos', moves))
        return set()

    async def store_states(_session: Any, _project: Any, keys: list[int]) -> None:
        calls.append(('store_photo_states', keys))

    async def none_held(_session: Any, _project: Any, keys: list[str]) -> set[str]:
        return set()

    monkeypatch.setattr(source_scan, 'lock_storage_keys', lock_keys)
    monkeypatch.setattr(source_scan, 'lock_photos', lock_photos)
    monkeypatch.setattr(source_scan, 'load_photos', load_photos)
    monkeypatch.setattr(source_scan, 'repoint_photos', repoint_photos)
    monkeypatch.setattr(source_scan, 'store_photo_states', store_states)
    monkeypatch.setattr(source_scan, 'keys_still_held', none_held)
    moves = [
        Move('source/lib/b.jpg', 'source/lib/c.jpg', (9,)),
        Move('source/lib/a.jpg', 'source/lib/b2.jpg', (7,)),
    ]

    await source_scan.apply_repoints(
        cast('Any', None), cast('Any', None), uuid.uuid4(), 1, moves, ['source/lib/']
    )

    names = [name for name, _ in calls]
    assert names.index('lock_storage_keys') < names.index('lock_photos')
    assert calls[0][1] == [
        'source/lib/a.jpg',
        'source/lib/b.jpg',
        'source/lib/b2.jpg',
        'source/lib/c.jpg',
    ], 'every old and new key, in the order an ingest takes them'
