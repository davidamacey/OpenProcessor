"""The human-act service: locks before reads, a draft per item, chunks, a replay appends nothing.

Every repository call is replaced by a recorder (as in ``tests/storage/test_apply_offline.py``), so the
test reads the order of the steps and what is handed to ``apply``, with no database. Two sessions
labelling one item and a killed chunk against real rows are in ``tests/db/test_label_writes.py``
(pending the wave run).
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime
from typing import Any

import pytest

from src.db.params import chunked
from src.db.repos.fold_load import LoadedItem
from src.domain import claim_builders
from src.domain.fold_state import FoldSettings
from src.domain.results import (
    DEFAULT_PRECEDENCE,
    DetectionResult,
    ItemInputs,
    ItemRow,
    RegistryClass,
    RegistrySnapshot,
)
from src.services.record import human
from src.services.record.apply import ApplyOutcome, FoldContext
from tests._fake_args import fake_session


PROJECT = uuid.UUID('00000000-0000-4000-8000-000000000001')
OP = str(uuid.UUID('00000000-0000-4000-8000-0000000000aa'))
T0 = datetime(2026, 1, 1, tzinfo=UTC)
BOX = (0.1, 0.1, 0.9, 0.9)
CONTEXT = FoldContext(FoldSettings('primary', DEFAULT_PRECEDENCE), lambda _readings: None)


def _crop(key: int) -> str:
    return f'{key:032x}'


def _loaded(key: int, photo: int = 7) -> LoadedItem:
    detection = DetectionResult(
        'detector', 'primary', '1', BOX, T0, class_name='car', analyser_id=1
    )
    inputs = ItemInputs(
        item=ItemRow(crop_id=_crop(key), photo_key=photo, created_at=T0),
        frame=1,
        detections=(detection,),
    )
    return LoadedItem(inputs, {})


class Recorder:
    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, *, existing: tuple[int, ...] = (1, 2, 3)
    ) -> None:
        self.calls: list[str] = []
        self.locked_with: list[list[int]] = []
        self.applied: list[dict[str, Any]] = []
        self.events: list[Any] = []
        self.existing = existing
        self.stored_ranks: dict[int, int] = dict.fromkeys(existing, 0)
        self.replay = False
        for name, fn in {
            'lock_items': self.lock_items,
            'photo_keys_of_items': self.photo_keys_of_items,
            'item_keys_of_photos': self.item_keys_of_photos,
            'load_ranks': self.load_ranks,
            'load_item_inputs': self.load_item_inputs,
            'load_registry': self.load_registry,
            'apply': self.apply,
            'insert_events_async': self.insert_events,
        }.items():
            monkeypatch.setattr(human, name, fn)

    async def lock_items(self, _s: Any, keys: Any) -> list[int]:
        self.calls.append('lock_items')
        self.locked_with.append(list(keys))
        return [k for k in keys if k in self.existing]

    async def photo_keys_of_items(self, _s: Any, _keys: Any) -> list[int]:
        self.calls.append('photos_of_items')
        return [7]

    async def item_keys_of_photos(self, _s: Any, _photos: Any) -> list[int]:
        self.calls.append('items_of_photos')
        return list(self.existing)

    async def load_ranks(self, _s: Any, keys: Any) -> dict[int, int]:
        return {k: self.stored_ranks[k] for k in keys if k in self.stored_ranks}

    async def load_item_inputs(
        self, _s: Any, keys: Any, *, text_consensus: Any
    ) -> dict[int, LoadedItem]:
        self.calls.append('load_item_inputs')
        return {k: _loaded(k) for k in keys}

    async def load_registry(self, _s: Any, _p: Any) -> RegistrySnapshot:
        return RegistrySnapshot((RegistryClass(1, 'car'),))

    async def apply(self, _s: Any, _p: Any, **kwargs: Any) -> ApplyOutcome:
        self.calls.append('apply')
        self.applied.append(kwargs)
        n = 0 if self.replay else len(kwargs['claims'])
        return ApplyOutcome(
            tuple(range(1, n + 1)), tuple(kwargs['item_keys']), (), (), len(kwargs['item_keys'])
        )

    async def insert_events(self, _s: Any, _p: Any, events: Any) -> list[Any]:
        self.calls.append('events')
        self.events.append(list(events))
        return []


def _label(only: set[int] | None = None) -> human.Builder:
    def build(seen: human.Seen) -> human.Act:
        if only is not None and seen.key not in only:
            return human.Act()
        claims = claim_builders.label(seen.view, class_name='car', class_id_hint=1, op_id=OP)
        return human.Act(
            claims, classified={'class_id': 1, 'class_name': 'car', 'class_source': 'human'}
        )

    return build


def run(keys: list[int], build: human.Builder, **kwargs: Any) -> human.ChunkOutcome:
    return asyncio.run(
        human.write_chunk(fake_session(object()), PROJECT, keys, build, context=CONTEXT, **kwargs)
    )


def test_chunks_are_ascending_deduplicated_and_at_most_the_plans_size() -> None:
    sizes = [len(c) for c in chunked(sorted({*range(2500, 0, -1), 5}), 1, cap=human.CHUNK)]
    assert sizes == [1000, 1000, 500]
    assert next(iter(chunked(sorted({3, 1, 2}), 1, cap=human.CHUNK))) == [1, 2, 3]
    assert human.CHUNK == 1000


def test_a_chunk_over_the_size_is_refused_before_anything_is_locked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch)
    with pytest.raises(ValueError, match='at most 1000'):
        run(list(range(1001)), _label())
    assert rec.calls == []


def test_the_locks_come_first_then_the_read_then_apply_then_the_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch)
    out = run([2, 1], _label())
    assert rec.calls == ['lock_items', 'load_item_inputs', 'apply', 'events']
    assert rec.locked_with == [[1, 2]]
    assert out.written == (1, 2)
    assert out.appended == 2
    assert [c.subject.crop_id for c in rec.applied[0]['claims']] == [_crop(1), _crop(2)]
    assert rec.applied[0]['item_keys'] == [1, 2]


def test_an_item_the_act_refuses_is_skipped_and_a_deleted_item_is_reported_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch, existing=(1, 2))
    out = run([1, 2, 9], _label(only={2}))
    assert (out.written, out.skipped, out.missing) == ((2,), (1,), (9,))
    assert rec.applied[0]['item_keys'] == [2]


def test_nothing_is_applied_when_no_item_has_anything_to_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch)
    out = run([1, 2], _label(only=set()))
    assert out.applied is None
    assert out.skipped == (1, 2)
    assert 'apply' not in rec.calls
    assert 'events' not in rec.calls


def test_a_replayed_chunk_hands_the_same_claim_keys_and_appends_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch)
    first = run([1, 2], _label())
    rec.replay = True
    again = run([1, 2], _label())
    keys = [
        [(c.op_id, c.kind, c.subject.photo_key, c.subject.crop_id) for c in call['claims']]
        for call in rec.applied
    ]
    assert keys[0] == keys[1]  # the unique key of the log (operation, kind, subject) is the same
    assert first.appended == 2
    assert again.appended == 0


def test_an_act_that_changes_no_class_publishes_no_event(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = Recorder(monkeypatch)

    def build(seen: human.Seen) -> human.Act:
        return human.Act(claim_builders.exclude(seen.view, reason='not_an_object', op_id=OP))

    run([1], build, ranked=True)
    assert rec.events == [[]]


def test_events_carry_the_wire_id_of_the_item(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = Recorder(monkeypatch)
    run([1], _label())
    ((kind, payload),) = rec.events[0]
    assert kind == 'crop.classified'
    assert payload['crop_id'] == _crop(1)
    assert payload['topic'] == 'crop'
    assert payload['class_name'] == 'car'


def test_a_ranked_act_locks_every_sibling_of_the_photo_in_one_ascending_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch)
    run([2], _label(), ranked=True)
    assert rec.calls[:3] == ['photos_of_items', 'items_of_photos', 'lock_items']
    assert rec.locked_with == [[1, 2, 3]]


def test_an_item_with_no_state_row_is_locked_with_its_photo_like_apply_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch)
    rec.stored_ranks = {}
    run([2], _label())
    assert rec.locked_with == [[1, 2, 3]]


def test_an_unranked_act_on_stored_items_locks_only_the_named_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = Recorder(monkeypatch)
    run([3, 1], _label())
    assert rec.locked_with == [[1, 3]]
