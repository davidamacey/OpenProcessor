"""A permanent erase between a page's read and its copy: the write transaction holds the source photos
it copies, leaves out one that is gone, and removes the file it had placed for it.

Offline: the row lock is a fake; the waiting on a running erasure is PostgreSQL's row lock (``FOR KEY SHARE``
against the erasure's ``FOR UPDATE``), proven over real rows in ``tests/library/test_send_carries_corrections.py``
(marker ``db``).
"""

from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.services.projects.combine import source_hold
from src.services.projects.combine.page_plan import Matched, PagePlan
from src.services.projects.combine.storage import KeyPlan
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from pathlib import Path

    import pytest

SOURCE: Any = SimpleNamespace(id=uuid.UUID(int=1), slug='lib')


def _photo(key: int) -> Any:
    return SimpleNamespace(photo_key=key, storage_key=f'key-{key}')


def _held(monkeypatch: pytest.MonkeyPatch, present: set[int]) -> list[list[int]]:
    asked: list[list[int]] = []

    async def hold(_s: Any, source_id: uuid.UUID, keys: Any) -> set[int]:
        assert source_id == SOURCE.id
        asked.append(sorted(keys))
        return present & set(keys)

    monkeypatch.setattr(source_hold.runs, 'hold_source_photos', hold)
    return asked


def test_an_erased_source_photo_is_neither_stored_nor_merged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _held(monkeypatch, {1, 3})
    matched = Matched(photo=_photo(3), target_key=30, copied_here=False)
    gone_match = Matched(photo=_photo(4), target_key=40, copied_here=False)
    plan = PagePlan((_photo(1), _photo(2)), (matched, gone_match), (), ())
    kept, gone = asyncio.run(source_hold.hold_sources(fake_session(), SOURCE, plan))
    assert [p.photo_key for p in kept.new] == [1]
    assert [m.photo.photo_key for m in kept.duplicate] == [3]
    assert [p.photo_key for p in gone] == [2]
    assert asked == [[1, 2, 3, 4]]


def test_the_files_placed_for_an_erased_photo_are_removed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    copied = tmp_path / 'copied.jpg'
    copied.write_bytes(b'x')
    stays = tmp_path / 'stays.jpg'
    stays.write_bytes(b'y')
    forgotten: list[Any] = []

    async def forget(project_key: int, keys: Any) -> int:
        forgotten.append((project_key, list(keys)))
        return len(keys)

    monkeypatch.setattr(
        source_hold, 'get_photo_path_client', lambda: SimpleNamespace(forget_originals=forget)
    )
    plans = [
        KeyPlan('copied', 'key-1', 'target-1', None, copied),
        KeyPlan('kept', 'key-2', None),
        KeyPlan('copied', 'key-3', 'target-3', None, stays),
    ]
    placed = {'key-1': 'target-1', 'key-2': 'target-2', 'key-3': 'target-3'}
    target: Any = SimpleNamespace(lock_key=9)
    asyncio.run(source_hold.unplace(target, (_photo(1), _photo(2)), plans, placed))
    assert (copied.exists(), stays.exists()) == (False, True)
    assert forgotten == [(9, ['target-2'])]
