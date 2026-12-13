"""``enqueue_pending`` and ``enqueue_keys`` mark nothing a run could never close: no photo and no item while
``near_duplicates`` is off, no item while ``embed_crops`` is off.

The gate is inside ``pending.py``, once: every writer (ingest, re-embed, import, combine, stacks) goes through
these two functions, so none of them needs its own check.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from src.domain.processing_choice import FAMILIES, STAGES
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
    """A stored custom choice with every stored stage key, as the full preset runs them: ``pose``,
    ``open_vocab`` and ``previews`` are in no preset, so they are off. Built from ``STAGES`` so a stage
    added later cannot leave the document short of a key (a short document is malformed and still marks)."""
    stages = {
        s: s not in {'pose', 'open_vocab', 'previews'}
        for s in STAGES
        if s not in FAMILIES['library'].switched
    }
    return {'preset': 'custom', 'stages': {**stages, **off}}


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
async def test_near_duplicates_off_marks_no_item(
    marks: list[tuple[str, list[int]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The item level groups inside the image level's leak groups: with the stage off no image run is
    ever built, so an item mark could never be rescored and would stay open for good."""
    _row(monkeypatch, _stages(near_duplicates=False))
    assert await pending.enqueue_keys(object(), 'p', 'item', [7], 'added') == 0  # type: ignore[arg-type]
    assert await pending.enqueue_pending(object(), 'p', 'item', ['a'], 'added') == 0  # type: ignore[arg-type]
    assert marks == []


@pytest.mark.asyncio
async def test_crop_vectors_off_marks_no_new_item_but_still_marks_photos(
    marks: list[tuple[str, list[int]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The item level reads crop vectors: with ``embed_crops`` off none arrives, the mark would wait
    for it until it expires. The photos of the same project are still marked (frame vectors), and an
    item that was removed or decided on (it has a vector from before) still is."""
    _row(monkeypatch, _stages(embed_crops=False, clustering=False))
    assert await pending.enqueue_keys(object(), 'p', 'item', [7], 'added') == 0  # type: ignore[arg-type]
    assert await pending.enqueue_keys(object(), 'p', 'item', [8], 'deleted') == 1  # type: ignore[arg-type]
    assert await pending.enqueue_keys(object(), 'p', 'image', [4], 'added') == 1  # type: ignore[arg-type]
    assert marks == [('item', [8]), ('image', [4])]


@pytest.mark.asyncio
async def test_item_marks_stay_while_both_stages_run(
    marks: list[tuple[str, list[int]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    _row(monkeypatch, _stages())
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
