"""What the ``embed`` scope embeds, read from the record (slice S8d, step 3).

Offline, on seams: the three reads (the items of the photos with their boxes, the items that already
have a vector, the boxes whose vector is current) are replaced, so each test reads what the scope chose.
The statements are ``tests/db/test_rerun_restores_state.py`` and ``tests/db/test_rerun_plans.py``.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.db.repos.rerun_reads import ItemBoxes, StoredPhoto
from src.services.curation import reprocess_embed_spec as svc
from src.services.curation.reprocess_embed_spec import EmbedSpec, embed_targets, plan_embed_counts
from src.services.curation.reprocess_models import EmbedOptions


PROJECT = uuid.UUID('00000000-0000-4000-8000-000000000001')
BOX = (0.1, 0.1, 0.5, 0.5)
PHOTOS = [StoredPhoto(1, 'a' * 32, 'source/a.jpg'), StoredPhoto(2, 'b' * 32, 'source/b.jpg')]


def _item(key: int, photo: int, *, boxes: tuple[dict[str, Any], ...] = ()) -> ItemBoxes:
    return ItemBoxes(key, f'{key:032x}', photo, BOX, boxes)


def _box(box_id: str, state: str = 'accepted') -> dict[str, Any]:
    return {'box_id': box_id, 'bbox_norm': list(BOX), 'state': state}


class _Session:
    async def __aenter__(self) -> object:
        return object()

    async def __aexit__(self, *_exc: object) -> None:
        return None


class _Tx:
    def __init__(self, _session: Any, _project: Any) -> None: ...

    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_exc: object) -> None:
        return None


class Reads:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, items: list[ItemBoxes]) -> None:
        self.items, self.have = items, set[int]()
        self.current: dict[int, set[str]] = {}
        monkeypatch.setattr(svc, 'async_session_factory', lambda: _Session)
        monkeypatch.setattr(svc, 'project_tx', _Tx)
        monkeypatch.setattr(svc, 'current_project_id', lambda: PROJECT)
        monkeypatch.setattr(svc, '_table', self.table)
        monkeypatch.setattr(svc, 'items_with_boxes', self.items_with_boxes)
        monkeypatch.setattr(svc, 'keys_with_vector', self.keys_with_vector)
        monkeypatch.setattr(svc, 'box_ids_with_current_vector', self.current_boxes)

    async def table(self, _s: Any, target: Any) -> str:
        return f'vectors_{target.value}'

    async def items_with_boxes(self, _s: Any, photo_keys: Any) -> list[ItemBoxes]:
        return [i for i in self.items if i.photo_key in photo_keys]

    async def keys_with_vector(self, _s: Any, _table: str, keys: Any) -> set[int]:
        return {k for k in keys if k in self.have}

    async def current_boxes(self, _s: Any, _table: str, keys: Any) -> dict[int, set[str]]:
        return {k: v for k, v in self.current.items() if k in keys}


def _spec(**kw: Any) -> EmbedSpec:
    return EmbedSpec.build(EmbedOptions(**kw), None)


@pytest.mark.asyncio
async def test_every_item_of_the_photos_is_a_target_read_by_the_photos_key_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    Reads(monkeypatch, [_item(1, 1), _item(2, 1), _item(3, 2)])

    targets = await embed_targets(PHOTOS, _spec())

    assert [(t.image_id, [cid for cid, _ in t.items]) for t in targets] == [
        ('a' * 32, [f'{1:032x}', f'{2:032x}']),
        ('b' * 32, [f'{3:032x}']),
    ]
    # the key, never a local path: a photo kept in a bucket store has none
    assert targets[0].storage_key == 'source/a.jpg'
    assert targets[0].items[0][1]['bbox_norm'] == list(BOX)


@pytest.mark.asyncio
async def test_a_photo_kept_in_a_bucket_store_is_a_target_by_its_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bucket object has no local path: the target carries the key the engine reads it by."""
    monkeypatch.setenv('OP_STORAGE_URL', 's3://op-store-test')
    kept = StoredPhoto(1, 'a' * 32, f'store/projects/3/originals/ab/{"ab" * 32}')
    Reads(monkeypatch, [_item(1, 1)])

    [target] = await embed_targets([kept], _spec())

    assert target.storage_key == kept.storage_key


@pytest.mark.asyncio
async def test_named_items_limit_the_targets_to_those(monkeypatch: pytest.MonkeyPatch) -> None:
    Reads(monkeypatch, [_item(1, 1), _item(2, 1)])
    spec = EmbedSpec.build(EmbedOptions(), [f'{2:032x}'])

    [target, _other] = await embed_targets(PHOTOS, spec)

    assert [cid for cid, _ in target.items] == [f'{2:032x}']


@pytest.mark.asyncio
async def test_only_missing_skips_an_item_that_already_has_a_vector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = Reads(monkeypatch, [_item(1, 1), _item(2, 1)])
    reads.have = {1}

    [target, _other] = await embed_targets(PHOTOS, _spec(only_missing=True))

    assert target.skip_crop == frozenset({f'{1:032x}'})


@pytest.mark.asyncio
async def test_without_only_missing_nothing_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    reads = Reads(monkeypatch, [_item(1, 1)])
    reads.have = {1}

    [target, _other] = await embed_targets(PHOTOS, _spec())

    assert target.skip_crop == frozenset()


@pytest.mark.asyncio
async def test_the_dry_run_counts_what_the_applied_run_would_embed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = Reads(
        monkeypatch,
        [_item(1, 1, boxes=(_box('b1'), _box('b2'))), _item(2, 1), _item(3, 2)],
    )
    reads.have = {1}
    reads.current = {1: {'b1'}}

    counts = await plan_embed_counts(PHOTOS, _spec(only_missing=True))

    assert counts['items'] == 3
    assert counts['without_vector'] == 2
    assert counts['to_embed'] == 2  # items 2 and 3: item 1 keeps its vector
    assert counts['region_boxes_to_embed'] == 1  # b2: b1's vector is current
    assert counts['images_to_embed'] == 2


@pytest.mark.asyncio
async def test_a_rewrite_run_counts_every_item_and_every_box(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = Reads(monkeypatch, [_item(1, 1, boxes=(_box('b1'), _box('b2', 'rejected')))])
    reads.have = {1}

    counts = await plan_embed_counts(PHOTOS[:1], _spec())

    assert counts['to_embed'] == 1
    assert counts['region_boxes_to_embed'] == 1  # a rejected box carries no vector
    assert counts['without_vector'] == 0
