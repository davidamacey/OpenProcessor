"""``enqueue_pending`` and ``enqueue_keys`` mark no photo while the project's choice has ``near_duplicates`` off.

The gate is inside ``pending.py``, once: every writer (ingest, re-embed, import, combine, stacks) goes through
these two functions, so none of them needs its own check.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from src.services.near_duplicates import pending


@pytest.fixture
def marks(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list[int]]]:
    """What reaches the pending table; ``settings`` is what the settings row says."""
    written: list[tuple[str, list[int]]] = []

    async def enqueue(
        _session: Any, _project: Any, level: str, member_ids: Any, _reason: str
    ) -> int:
        keys = sorted(member_ids)
        written.append((level, keys))
        return len(keys)

    async def photo_keys(_session: Any, _project: Any, ids: Any) -> dict[str, int]:
        return {i: n for n, i in enumerate(sorted(ids), 1)}

    async def item_keys(_session: Any, _project: Any, ids: Any) -> dict[str, int]:
        return {i: 100 + n for n, i in enumerate(sorted(ids), 1)}

    monkeypatch.setattr(pending.pending_repo, 'enqueue_pending', enqueue)
    monkeypatch.setattr(pending.photos, 'photo_keys_by_image_id', photo_keys)
    monkeypatch.setattr(pending.items, 'item_keys_by_crop_id', item_keys)
    return written


def _row(monkeypatch: pytest.MonkeyPatch, processing: dict[str, Any] | None) -> None:
    row = None if processing is None else SimpleNamespace(processing=processing)

    async def get_settings(_session: Any, _project: Any) -> Any:
        return row

    monkeypatch.setattr(pending.settings_repo, 'get_settings', get_settings)


def _stages(**off: bool) -> dict[str, Any]:
    stages = dict.fromkeys(('detect', 'region', 'embed_crops', 'embed_frame', 'ocr', 'near_duplicates', 'signals', 'clustering'), True)  # fmt: skip
    return {'preset': 'custom', 'stages': {**stages, 'previews': False, **off}}


@pytest.mark.asyncio
async def test_a_project_that_never_stored_a_choice_marks_its_photos(
    marks: list[tuple[str, list[int]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    _row(monkeypatch, None)
    assert await pending.enqueue_pending(object(), 'p', 'image', ['a', 'b'], 'added') == 2  # type: ignore[arg-type]
    assert marks == [('image', [1, 2])]


@pytest.mark.asyncio
async def test_near_duplicates_off_marks_no_photo_by_image_id(
    marks: list[tuple[str, list[int]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    _row(monkeypatch, _stages(near_duplicates=False))
    assert await pending.enqueue_pending(object(), 'p', 'image', ['a', 'b'], 'added') == 0  # type: ignore[arg-type]
    assert marks == []


@pytest.mark.asyncio
async def test_near_duplicates_off_marks_no_photo_by_key(
    marks: list[tuple[str, list[int]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    _row(monkeypatch, _stages(near_duplicates=False))
    assert await pending.enqueue_keys(object(), 'p', 'image', [4, 5], 'vector_changed') == 0  # type: ignore[arg-type]
    assert marks == []


@pytest.mark.asyncio
async def test_the_item_level_does_not_follow_the_stage(
    marks: list[tuple[str, list[int]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stage is the duplicates of whole photos (frame vectors); duplicate objects are another level
    and need no frame vector, so an off stage leaves them marked."""
    _row(monkeypatch, _stages(near_duplicates=False))
    assert await pending.enqueue_keys(object(), 'p', 'item', [7], 'added') == 1  # type: ignore[arg-type]
    assert marks == [('item', [7])]


@pytest.mark.asyncio
async def test_a_stored_choice_that_breaks_the_rules_still_marks(
    marks: list[tuple[str, list[int]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mark costs one idempotent rescore and a missing one loses a change; the refused ingest tells the person."""
    _row(monkeypatch, {'preset': 'full'})  # no ``stages``: malformed
    assert await pending.enqueue_keys(object(), 'p', 'image', [4], 'added') == 1  # type: ignore[arg-type]
    assert marks == [('image', [4])]
