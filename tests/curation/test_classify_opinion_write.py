"""The one writer of the classifier's opinions (:mod:`src.services.curation.ingest_classify_write`): the earlier row
goes first and the new one is inserted, an item of the frozen test holdout is left as it is, and an answer made from
pixels the item no longer shows does not stay.

Offline: the store is a dict and the statements are faked, so what is proved is the writer's rules. The statements
and the fold on the real tables are ``tests/db/test_classify_opinion_write.py`` (pending the wave run).
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any, cast

import pytest

from curation.ingest_fakes import FakeClassRegistry, _FakeClassEntry
from src.services.curation import ingest_classify_write as writer
from src.services.curation.item_doc import Classification


PROJECT = uuid.UUID(int=1)
PHOTO = 7
NONE: Any = None
"""The session and the fold context, which the faked statements never read."""


class Store:
    """The classifier's rows by item, as the statements of the writer see them."""

    def __init__(self) -> None:
        self.rows: dict[int, dict[str, Any]] = {}
        self.photo_of: dict[int, int] = {}
        self.held: set[int] = set()
        self.boxes: dict[int, int] = {}
        self.calls: list[tuple[str, Any]] = []

    def stored(self, *item_keys: int, photo: int = PHOTO) -> None:
        for key in item_keys:
            self.photo_of[key] = photo
            self.rows[key] = {'raw_class': 'old'}


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> Store:
    s = Store()

    async def photo_keys_of_items(_session: Any, keys: Any) -> list[int]:
        return sorted({s.photo_of.get(k, PHOTO) for k in keys})

    async def item_keys_of_photos(_session: Any, photos: Any) -> list[int]:
        return sorted(k for k, p in s.photo_of.items() if p in set(photos))

    async def lock_items(_session: Any, keys: Any) -> list[int]:
        s.calls.append(('lock', sorted(keys)))
        return sorted(keys)

    async def held_out_among(_session: Any, keys: Any) -> set[int]:
        return s.held & set(keys)

    async def delete_classifier_opinions(_session: Any, keys: Any) -> dict[int, int]:
        s.calls.append(('delete', sorted(keys)))
        return {k: s.photo_of[k] for k in keys if s.rows.pop(k, None) is not None}

    async def apply(
        _session: Any, _project: Any, *, results: Any = (), item_keys: Any, context: Any
    ) -> None:
        s.calls.append(('apply', sorted(item_keys)))
        for write in results:
            assert write.table == 'class_opinions'
            for row in write.rows:
                assert row['item_key'] not in s.rows, 'the earlier row is deleted first'
                s.rows[row['item_key']] = dict(row)

    async def current_revisions(
        _session: Any, _project: Any, _target: Any, keys: Any
    ) -> dict[int, int]:
        return {k: s.boxes[k] for k in keys if k in s.boxes}

    for name, fake in {
        'photo_keys_of_items': photo_keys_of_items,
        'item_keys_of_photos': item_keys_of_photos,
        'lock_items': lock_items,
        'held_out_among': held_out_among,
        'delete_classifier_opinions': delete_classifier_opinions,
        'apply': apply,
        'current_revisions': current_revisions,
    }.items():
        monkeypatch.setattr(writer, name, fake)
    return s


async def _replace(stale: set[int], answers: dict[int, dict[str, Any]]) -> tuple[int, set[int]]:
    return await writer.replace_opinions(NONE, PROJECT, stale=stale, answers=answers, context=NONE)


@pytest.mark.asyncio
async def test_a_new_answer_is_written_after_the_earlier_row_is_deleted(store: Store) -> None:
    store.stored(11)
    written, lost = await _replace({11}, {11: {'raw_class': 'new'}})
    assert (written, lost) == (1, set())
    assert store.rows[11]['raw_class'] == 'new'
    assert [name for name, _ in store.calls] == ['lock', 'delete', 'apply']


@pytest.mark.asyncio
async def test_an_item_of_the_frozen_test_holdout_is_left_as_it_is(store: Store) -> None:
    store.stored(11, 12)
    store.held = {11}
    written, lost = await _replace({11, 12}, {11: {'raw_class': 'new'}, 12: {'raw_class': 'new'}})
    assert (written, lost) == (1, set())
    assert store.rows[11] == {'raw_class': 'old'}
    assert ('delete', [12]) in store.calls
    assert ('apply', [12]) in store.calls


@pytest.mark.asyncio
async def test_an_item_that_lost_its_answer_is_folded_again_and_its_photo_waits(
    store: Store,
) -> None:
    store.stored(11)
    written, lost = await _replace({11}, {})
    assert (written, lost) == (0, {PHOTO})
    assert 11 not in store.rows
    assert ('apply', [11]) in store.calls


@pytest.mark.asyncio
async def test_an_item_that_had_no_answer_and_gets_none_is_not_folded_again(store: Store) -> None:
    store.photo_of[11] = PHOTO
    assert await _replace({11}, {}) == (0, set())
    assert not [c for c in store.calls if c[0] == 'apply']


# ------------------------------------------------------------------ what a commit group makes stale


def _group(
    *items: Classification | None, refreshed: bool = False
) -> tuple[SimpleNamespace, SimpleNamespace]:
    """One stored photo (index 0) with the given detected items, and the attach that kept them as items 11, 12, ..."""
    cids = [f'c{n}' for n in range(len(items))]
    group = SimpleNamespace(
        prepared=[
            SimpleNamespace(cids=cids, items=[SimpleNamespace(classification=c) for c in items])
        ],
        photo_keys={0: PHOTO},
        refreshed={0: object()} if refreshed else {},
    )
    attached = SimpleNamespace(item_keys={c: 11 + n for n, c in enumerate(cids)}, created=())
    return group, attached


def _service() -> Any:
    return SimpleNamespace(
        registry=FakeClassRegistry([_FakeClassEntry(1, 'widget')]), ensured_classes={}
    )


async def _write_group(
    group: Any,
    attached: Any,
    before: dict[int, int] | None = None,
    classified: dict[int, int] | None = None,
) -> set[int]:
    return await writer.write_group_opinions(
        NONE, PROJECT, _service(), NONE, group, attached, before or {}, classified or {}
    )


@pytest.mark.asyncio
async def test_a_box_a_re_detect_moved_loses_the_answer_of_its_old_pixels(store: Store) -> None:
    """A person's claim holds the item, so it keeps its id while its box moves."""
    store.stored(11, 12)
    store.boxes = {11: 101, 12: 200}
    group, attached = _group()
    waiting = await _write_group(group, attached, before={11: 100, 12: 200})
    assert waiting == {0}
    assert set(store.rows) == {12}


@pytest.mark.asyncio
async def test_a_refreshed_photo_keeps_no_answer_of_its_old_pixels_with_classify_off(
    store: Store,
) -> None:
    store.stored(11, 12)
    group, attached = _group(refreshed=True)
    attached.created = (12,)
    assert await _write_group(group, attached) == {0}
    assert set(store.rows) == {12}


@pytest.mark.asyncio
async def test_a_box_the_engine_did_not_send_loses_its_earlier_answer(store: Store) -> None:
    store.stored(11, 12)
    group, attached = _group(None, Classification('Widget', 0.9))
    assert await _write_group(group, attached, classified={0: 5}) == {0}
    assert set(store.rows) == {12}
    assert (store.rows[12]['class_name'], store.rows[12]['analyser_id']) == ('widget', 5)


@pytest.mark.asyncio
async def test_a_photo_whose_every_answer_was_replaced_does_not_wait(store: Store) -> None:
    store.stored(11)
    group, attached = _group(Classification('Widget', 0.9))
    assert await _write_group(group, attached, classified={0: 5}) == set()


@pytest.mark.asyncio
async def test_a_photo_that_lost_an_answer_waits_even_though_the_classifier_ran_on_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.curation import ingest_group_rows

    async def unrun(_session: Any) -> int:
        return 9

    monkeypatch.setattr(ingest_group_rows, 'classify_unrun_analyser', unrun)
    group = SimpleNamespace(photo_keys={0: PHOTO, 1: 8}, inserted=set())
    ledger = await ingest_group_rows.classify_ledger(
        NONE, cast('Any', group), {0: 5, 1: 5}, grown=set(), lost={0}, classify_on=True
    )
    assert [(e.photo_key, e.state, e.analyser_id) for e in ledger] == [
        (PHOTO, 'pending', 9),
        (8, 'done', 5),
    ]


@pytest.mark.asyncio
async def test_a_class_the_same_ingest_created_is_known_to_the_writer(store: Store) -> None:
    """The first photo of an empty project: the service's registry was read before the detector's class was made."""
    group, attached = _group(Classification('Widget', 0.9))
    service = SimpleNamespace(
        registry=FakeClassRegistry([]), ensured_classes={'widget': (1, 'widget')}
    )
    await writer.write_group_opinions(
        NONE,
        PROJECT,
        cast('Any', service),
        NONE,
        cast('Any', group),
        cast('Any', attached),
        {},
        {0: 5},
    )
    assert (store.rows[11]['class_name'], store.rows[11]['class_id_hint']) == ('widget', 1)
