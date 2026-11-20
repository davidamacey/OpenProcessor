"""Attach with the repositories replaced by a recording fake: which items a photo gets (15a 3.4, 4.1).

The fake keeps a small world (photos with their frame, items by wire id, the claim log) and records
what attach asks of it, so each test reads the decision, not a database's answer. The statements
themselves and the two attaches of one photo serialising are ``tests/db/test_attach.py`` (owed).
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos.photos import PhotoRow
from src.db.repos.results import ResultWrite
from src.domain import claim_builders as cb
from src.domain.claim_builders import ItemView
from src.domain.embedding_spaces import Target
from src.services.record import attach as attach_module
from src.services.record.apply import ApplyOutcome
from src.services.record.attach import AttachInputError, FoundObject, attach
from tests.domain.fold_support import BOX, FRAME, PHOTO, Log


PROJECT = uuid.UUID('00000000-0000-0000-0000-0000000000a1')
LOCK_KEY = 42
FAR = (0.60, 0.60, 0.95, 0.95)


@dataclass
class World:
    frames: dict[int, int] = field(default_factory=lambda: {PHOTO: FRAME})
    items: dict[str, tuple[int, int]] = field(default_factory=dict)
    """Wire id to (item_key, photo_key)."""
    log: Log = field(default_factory=Log)
    vanish: tuple[int, ...] = ()
    spaces: tuple[tuple[str, Target], ...] = (('clip', Target.ITEM), ('boxclip', Target.BOX))
    calls: list[tuple[str, Any]] = field(default_factory=list)
    next_key: int = 100

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def lock_photos(_s: Any, keys: Any) -> list[int]:
            self.calls.append(('lock_photos', list(keys)))
            return sorted(k for k in keys if k in self.frames)

        async def load_photos(_s: Any, _p: Any, keys: Any) -> list[Any]:
            return [_photo(k, self.frames[k]) for k in keys]

        async def load_subject_claims_of_photos(_s: Any, keys: Any) -> dict[int, list[Any]]:
            return {k: [c for c in self.log.claims if c.subject.photo_key == k] for k in keys}

        async def item_keys_by_crop_id(_s: Any, _p: Any, ids: Any) -> dict[str, int]:
            return {i: self.items[i][0] for i in ids if i in self.items}

        async def insert_items(_s: Any, _p: Any, new: Any) -> dict[str, int]:
            self.calls.append(('insert_items', [(n.photo_key, n.crop_id) for n in new]))
            out = {}
            for n in new:
                self.next_key += 1
                self.items[n.crop_id] = (self.next_key, n.photo_key)
                out[n.crop_id] = self.next_key
            return out

        async def item_keys_of_photos(_s: Any, photos: Any) -> list[int]:
            return sorted(k for k, p in self.items.values() if p in set(photos))

        async def apply(_s: Any, project: Any, **kw: Any) -> ApplyOutcome:
            self.calls.append(('apply', kw))
            return ApplyOutcome((), tuple(kw['item_keys']), (), self.vanish, 0)

        async def list_spaces(_s: Any, _p: Any, **kw: Any) -> list[Any]:
            assert kw == {'live_only': True}
            return [_space(key, target) for key, target in self.spaces]

        async def delete_vectors(_s: Any, lock_key: int, spaces: Any, keys: Any) -> int:
            self.calls.append(
                ('delete_vectors', (lock_key, [s.space_key for s in spaces], list(keys)))
            )
            return 0

        async def delete_box_vectors_of_items(
            _s: Any, lock_key: int, spaces: Any, items: Any
        ) -> int:
            self.calls.append(
                (
                    'delete_box_vectors_of_items',
                    (lock_key, [s.space_key for s in spaces], list(items)),
                )
            )
            return 0

        async def delete_items(_s: Any, keys: Any) -> int:
            self.calls.append(('delete_items', list(keys)))
            return len(keys)

        async def enqueue_keys(_s: Any, project: Any, level: str, keys: Any, reason: str) -> int:
            self.calls.append(('enqueue_keys', (project, level, list(keys), reason)))
            return len(keys)

        fakes = (
            lock_photos, load_photos, load_subject_claims_of_photos, item_keys_by_crop_id,
            insert_items, item_keys_of_photos, apply, list_spaces, delete_vectors,
            delete_box_vectors_of_items, delete_items, enqueue_keys,
        )  # fmt: skip
        for fake in fakes:
            monkeypatch.setattr(attach_module, fake.__name__, fake)

    def call(self, name: str) -> Any:
        found = [args for n, args in self.calls if n == name]
        assert len(found) == 1, (name, self.calls)
        return found[0]

    def called(self, name: str) -> bool:
        return any(n == name for n, _ in self.calls)


def _photo(key: int, frame: int) -> PhotoRow:
    return PhotoRow(
        key, 'a' * 32, b'\0' * 16, None, 'k', 1, 10, 10, frame, 'present', 'gpu', 'upload'
    )


def _space(key: str, target: Target) -> Any:
    return SimpleNamespace(
        space_key=key, target=target
    )  # the two fields of a SpaceRow attach reads


def _found(crop: str, bbox: Any = BOX, **results: Any) -> FoundObject:
    return FoundObject(crop, bbox, {'analyser_id': 3, 'bbox': list(bbox)}, results)


def _run(world: World, found: dict[int, list[FoundObject]], photos=(PHOTO,), **kw: Any) -> Any:
    nothing: Any = None  # the fakes read neither the session nor the fold context
    return asyncio.run(
        attach(nothing, PROJECT, list(photos), found, nothing, lock_key=LOCK_KEY, **kw)
    )


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    w = World()
    w.install(monkeypatch)
    return w


def _labelled(world: World, crop: str, bbox: Any = BOX, frame: int = FRAME) -> None:
    view = ItemView(crop_id=crop, photo_key=PHOTO, frame=frame, bbox=bbox, machine_bbox=bbox)
    world.log.add(cb.label(view, class_name='car', class_id_hint=1, op_id='op'))


def test_a_new_photo_gets_one_item_per_object_and_one_photo_scoped_fold(world: World) -> None:
    opinion = {'source': 'detector', 'class_name': 'car'}
    out = _run(world, {PHOTO: [_found('a', class_opinions=[opinion]), _found('b', FAR)]})
    assert world.call('lock_photos') == [PHOTO]
    assert world.call('insert_items') == [(PHOTO, 'a'), (PHOTO, 'b')]
    assert out.item_keys == {'a': 101, 'b': 102}
    assert out.created == (101, 102)
    kw = world.call('apply')
    assert kw['photo_scope'] is True
    assert kw['item_keys'] == [101, 102]
    writes = {w.table: list(w.rows) for w in kw['results']}
    assert writes['detections'] == [
        {'analyser_id': 3, 'bbox': list(BOX), 'photo_key': PHOTO, 'item_key': 101},
        {'analyser_id': 3, 'bbox': list(FAR), 'photo_key': PHOTO, 'item_key': 102},
    ]
    assert writes['class_opinions'] == [{**opinion, 'item_key': 101}]
    assert out.deleted == ()
    assert not world.called('delete_items')


def test_an_object_that_overlaps_a_claim_group_becomes_the_item_with_the_group_id(
    world: World,
) -> None:
    world.items['old'] = (5, PHOTO)
    _labelled(world, 'old')
    moved = (0.12, 0.10, 0.52, 0.50)
    out = _run(world, {PHOTO: [_found('new', moved)]})
    assert out.item_keys == {'new': 5}
    assert world.call('insert_items') == []
    assert out.created == ()
    assert [r['item_key'] for r in world.call('apply')['results'][0].rows] == [5]


def test_a_claim_group_with_no_object_makes_its_item_from_the_claims(world: World) -> None:
    _labelled(world, 'kept')
    out = _run(world, {PHOTO: [_found('far', FAR)]})
    assert world.call('insert_items') == [(PHOTO, 'far'), (PHOTO, 'kept')]
    assert out.item_keys == {'far': 101}
    assert world.call('apply')['item_keys'] == [101, 102]


def test_a_claim_group_of_another_frame_is_reported_and_attaches_to_nothing(world: World) -> None:
    _labelled(world, 'old', frame=FRAME + 1)
    out = _run(world, {PHOTO: [_found('new')]})
    assert out.frame_mismatch == ((PHOTO, 'old'),)
    assert out.item_keys == {'new': 101}


def test_a_vanished_item_goes_with_its_vectors_in_the_item_spaces_only(world: World) -> None:
    world.items['gone'] = (9, PHOTO)
    world.vanish = (9,)
    out = _run(world, {})  # a re-run that found nothing on the photo still folds its items
    assert world.call('apply')['item_keys'] == [9]
    assert world.call('delete_vectors') == (LOCK_KEY, ['clip'], [9])
    assert world.call('delete_items') == [9]
    assert out.deleted == (9,)


def test_a_vanished_item_is_marked_deleted_for_the_item_level_rescore(world: World) -> None:
    world.items['gone'] = (9, PHOTO)
    world.vanish = (9,)
    _run(world, {})
    assert world.call('enqueue_keys') == (PROJECT, 'item', [9], 'deleted')
    names = [n for n, _ in world.calls]
    assert names.index('delete_items') < names.index('enqueue_keys')


def test_nothing_is_marked_when_no_item_vanished(world: World) -> None:
    _run(world, {PHOTO: [_found('new')]})
    assert not world.called('enqueue_keys')


def test_a_vanished_items_box_vectors_go_by_its_boxes_before_the_item_row(world: World) -> None:
    world.items['gone'] = (9, PHOTO)
    world.vanish = (9,)
    _run(world, {})
    assert world.call('delete_box_vectors_of_items') == (LOCK_KEY, ['boxclip'], [9])
    names = [n for n, _ in world.calls]
    # the boxes go with the item row by cascade, so their keys are read before it is deleted
    assert names.index('delete_box_vectors_of_items') < names.index('delete_items')


def test_a_photo_erased_meanwhile_is_reported_and_nothing_is_attached_to_it(world: World) -> None:
    out = _run(world, {8: [_found('x')]}, photos=(PHOTO, 8))
    assert out.missing_photos == (8,)
    assert world.call('insert_items') == []
    assert out.item_keys == {}


def test_results_the_caller_keys_itself_go_to_the_same_fold(world: World) -> None:
    derived = ResultWrite('photo_derivatives', [{'photo_key': PHOTO, 'aspect': 1.5}])
    capture = [{'photo_key': PHOTO}]
    _run(world, {PHOTO: [_found('a')]}, results=[derived], capture=capture)
    kw = world.call('apply')
    assert kw['results'][-1] is derived
    assert kw['capture'] == capture


@pytest.mark.parametrize(
    ('photos', 'found', 'message'),
    [
        ((PHOTO, PHOTO), {}, 'named twice'),
        ((PHOTO,), {8: []}, 'not attached'),
        ((PHOTO,), {PHOTO: [_found('a'), _found('a', FAR)]}, 'object id'),
    ],
)
def test_input_that_cannot_be_attached_is_refused_before_any_lock(
    world: World, photos: Any, found: Any, message: str
) -> None:
    with pytest.raises(AttachInputError, match=message):
        _run(world, found, photos=photos)
    assert world.calls == []
