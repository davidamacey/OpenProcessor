"""Pinned people: the list serves them first, in the order they were pinned, under every sort.

Offline: the list's use of the pinned read (the filter and the hide rules reach it, the page never lists
a pinned person again, the total counts each person once), the pin limit and the claim a patch writes.
The ``db`` cases (pending the wave run) pin through the service on a real library: order under every
sort, a person the filter leaves out, unpin, a merge and Undo. The statement is planned in
``tests/db/test_library9_plans.py``.
"""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest
from db._library_people_seed import PeopleWorld, look, new_people_world, put_faces

from src.core.exceptions import RequestRejectedError
from src.db.repos import library_people_reads as reads
from src.domain import people_words as words
from src.domain.claims import ClaimDraft
from src.domain.list_totals import Total
from src.schemas.curation.library_people import PeopleQuery, PersonPatch
from src.services.library.exclusion_filters import ViewFilter
from src.services.library.people import edits, listing
from src.services.record.human import undo_gallery_operation
from tests._fake_args import fake_gallery_seen, fake_session


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PROJECT = uuid.UUID(int=21)


def _row(n: int, *, pinned: bool = False, photos: int = 1) -> dict[str, Any]:
    return {
        'entity_key': n,
        'entity_id': uuid.UUID(int=1000 + n),
        'name': None,
        'hidden': False,
        'member_count': photos,
        'revision': 1,
        'state': 'active',
        'merged_into': None,
        'cover_face_id': None,
        'pinned': pinned,
        'k0': photos,
        'k1': n,
    }


def _wire(n: int) -> str:
    return str(uuid.UUID(int=1000 + n))


class Asked:
    def __init__(self) -> None:
        self.total: dict[str, Any] = {}
        self.pinned: dict[str, Any] = {}
        self.page: dict[str, Any] = {}


def _install(
    monkeypatch: pytest.MonkeyPatch,
    *,
    pinned: list[dict[str, Any]],
    page: list[dict[str, Any]],
    view: ViewFilter | None = None,
) -> Asked:
    asked = Asked()

    @asynccontextmanager
    async def no_tx(_session: Any, _project: Any) -> AsyncIterator[None]:
        yield

    async def the_view(_s: Any, _p: Any) -> ViewFilter:
        return view or ViewFilter()

    async def total(_s: Any, _p: Any, **kw: Any) -> Total:
        asked.total = kw
        return Total(len(pinned) + len(page))

    async def pinned_read(_s: Any, _p: Any, **kw: Any) -> list[dict[str, Any]]:
        asked.pinned = kw
        return pinned

    async def page_read(_s: Any, _p: Any, _sort: Any, **kw: Any) -> list[dict[str, Any]]:
        asked.page = kw
        return page

    async def rows(_s: Any, _p: Any, _v: Any, given: list[Any]) -> list[Any]:
        return given

    monkeypatch.setattr(listing, 'project_tx', no_tx)
    monkeypatch.setattr(listing, 'people_filter', the_view)
    monkeypatch.setattr(listing, 'viewed_rows', rows)
    monkeypatch.setattr(reads, 'people_total', total)
    monkeypatch.setattr(reads, 'pinned_people', pinned_read)
    monkeypatch.setattr(reads, 'people_page', page_read)
    return asked


@pytest.mark.asyncio
@pytest.mark.parametrize('sort', ['photos', 'name', 'recent'])
async def test_pinned_people_come_first_in_pin_order_under_every_sort(
    monkeypatch: pytest.MonkeyPatch, sort: str
) -> None:
    _install(
        monkeypatch,
        pinned=[_row(7, pinned=True), _row(3, pinned=True)],
        page=[_row(1, photos=9), _row(2, photos=4)],
    )
    got = await listing.list_people(
        fake_session(object()), PROJECT, PeopleQuery(sort=sort, limit=10)
    )
    assert [c.person_id for c in got.people] == [_wire(7), _wire(3), _wire(1), _wire(2)]
    assert [c.pinned for c in got.people] == [True, True, False, False]


@pytest.mark.asyncio
async def test_the_page_never_lists_a_pinned_person_again_and_the_total_counts_each_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    view = ViewFilter(where=('s.favourite',), params={'a': 1}, hidden_persons=frozenset({4}))
    asked = _install(
        monkeypatch,
        pinned=[_row(7, pinned=True), _row(3, pinned=True)],
        page=[_row(1)],
        view=view,
    )
    await listing.list_people(fake_session(object()), PROJECT, PeopleQuery(limit=10, named=True))
    left_out = listing.people_view(view)
    assert sorted(asked.page['view'].exclude_keys) == [3, 4, 7]
    assert asked.page['view'].where == left_out.where
    assert asked.total['view'] == left_out, 'the total keeps the pinned people'
    for read in (asked.total, asked.pinned, asked.page):
        assert read['named'] is True, 'the filter reaches every read'
    assert asked.pinned['view'] == left_out, 'a hide rule reaches the pinned read'


@pytest.mark.asyncio
async def test_a_later_page_has_no_pinned_block_but_still_leaves_the_pinned_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _install(
        monkeypatch,
        pinned=[_row(7, pinned=True)],
        page=[_row(1), _row(2)],
    )
    first = await listing.list_people(fake_session(object()), PROJECT, PeopleQuery(limit=1))
    assert [c.person_id for c in first.people] == [_wire(7), _wire(1)]
    assert first.next_cursor is not None
    again = await listing.list_people(
        fake_session(object()),
        PROJECT,
        PeopleQuery(limit=1, cursor=first.next_cursor),
    )
    assert [c.person_id for c in again.people] == [_wire(1)]
    assert asked.page['view'].exclude_keys == [7]


# --- the claim and the limit ----------------------------------------------------------------------


def _person(*, pinned: bool) -> reads.PersonRow:
    return reads.PersonRow(5, uuid.UUID(int=5), 'Ana', False, 3, 1, 'active', None, None, pinned)


def _held(monkeypatch: pytest.MonkeyPatch, n: int) -> list[str]:
    """``n`` people are pinned; the list records the order of the lock and the count of the write."""
    calls: list[str] = []

    @asynccontextmanager
    async def no_tx(_session: Any, _project: Any) -> AsyncIterator[None]:
        yield

    class Session:
        async def __aenter__(self) -> Session:
            return self

        async def __aexit__(self, *_a: object) -> None:
            return None

    async def pinned(_s: Any, _p: Any, **_kw: Any) -> list[dict[str, Any]]:
        calls.append('count')
        return [{}] * n

    async def lock(_s: Any, _p: Any) -> None:
        calls.append('lock')

    monkeypatch.setattr(edits, 'project_tx', no_tx)
    monkeypatch.setattr(edits, 'async_session_factory', lambda: lambda: Session())
    monkeypatch.setattr(reads, 'pinned_people', pinned)
    monkeypatch.setattr(reads, 'lock_pins', lock)
    return calls


@pytest.mark.asyncio
async def test_a_pin_is_asked_only_when_it_changes_something(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _held(monkeypatch, 3)
    patch = PersonPatch(pinned=True, expected_revision=1)
    assert edits._pin_change(_person(pinned=False), patch) is True
    assert edits._pin_change(_person(pinned=True), patch) is None
    unpin = PersonPatch(pinned=False, expected_revision=1)
    assert edits._pin_change(_person(pinned=True), unpin) is False
    assert edits._pin_change(_person(pinned=False), unpin) is None
    other = PersonPatch(name='Ana', expected_revision=1)
    assert edits._pin_change(_person(pinned=False), other) is None


@pytest.mark.asyncio
async def test_the_limit_is_checked_in_the_write_not_before_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A check made before the write's own transaction can be passed by two pins at once: the pin
    only reports what was asked, the count is the write's."""
    calls = _held(monkeypatch, reads.PINNED_MAX)
    patch = PersonPatch(pinned=True, expected_revision=1)
    assert edits._pin_change(_person(pinned=False), patch) is True
    assert calls == []


@pytest.mark.asyncio
async def test_a_pin_past_the_limit_is_refused_with_its_sentence_and_an_unpin_never_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _held(monkeypatch, reads.PINNED_MAX)

    def drafts(_op: str) -> list[Any]:
        return []

    refusing = edits._pinning(PROJECT, drafts, pin=True)
    with pytest.raises(RequestRejectedError) as raised:
        await refusing(fake_session(object()), 'op-1')
    assert raised.value.status_code == 422
    assert raised.value.detail['message'] == words.pin_limit(reads.PINNED_MAX)
    assert calls == ['lock', 'count']  # the lock is taken before the count is read
    assert (
        await edits._pinning(PROJECT, drafts, pin=False)(fake_session(object()), 'op-1') is not None
    )

    calls_one_less = _held(monkeypatch, reads.PINNED_MAX - 1)
    builder = await edits._pinning(PROJECT, drafts, pin=True)(fake_session(object()), 'op-1')
    assert builder(fake_gallery_seen()) == []
    assert calls_one_less == ['lock', 'count']


@pytest.mark.asyncio
async def test_an_unpin_and_an_edit_without_a_pin_take_no_lock_and_never_hit_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _held(monkeypatch, reads.PINNED_MAX)
    for pin in (False, None):
        await edits._pinning(PROJECT, lambda _op: [], pin=pin)(fake_session(object()), 'op-1')
    assert calls == []


@pytest.mark.asyncio
async def test_the_patch_writes_one_pin_claim_on_the_person_in_the_person_edit_operation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _held(monkeypatch, 0)
    seen: dict[str, Any] = {}

    async def live(_project: Any, _ids: Any) -> list[reads.PersonRow]:
        return [_person(pinned=False)]

    async def one(_project: Any, **kw: Any) -> Any:
        seen.update(kw)

    sentinel = object()

    async def page(_project: Any, _person: Any) -> Any:
        return sentinel

    monkeypatch.setattr(edits, 'live_people', live)
    monkeypatch.setattr(edits, '_one', one)
    monkeypatch.setattr(edits, '_page', page)

    got = await edits.edit_person(PROJECT, 'x', PersonPatch(pinned=True, expected_revision=1))
    assert got is sentinel

    assert seen['kind'] == 'person_edit'
    assert seen['params']['pinned'] is True
    builder = await seen['build_for'](None, 'op-1')
    (claim,) = builder(None)
    assert isinstance(claim, ClaimDraft)
    assert claim.kind.value == 'person_pinned_set'
    assert claim.payload.model_dump()['pinned'] is True


# --- on a real library (pending the wave run) -------------------------------------------------------


@pytest.fixture
def world(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


def _call(w: PeopleWorld, call: Any) -> Any:
    with w.bound():
        return w.run(call) if callable(call) else asyncio.run(call)


def _wire_of(w: PeopleWorld, key: int) -> str:
    return str(w.sql('SELECT entity_id FROM entities WHERE entity_key = %s', key)[0][0])


def _pin(w: PeopleWorld, key: int, *, pinned: bool = True) -> Any:
    revision = w.sql('SELECT revision FROM entity_state WHERE entity_key = %s', key)[0][0]
    patch = PersonPatch(pinned=pinned, expected_revision=int(revision))
    with w.bound():
        return asyncio.run(edits.edit_person(w.project, _wire_of(w, key), patch))


def _edit(w: PeopleWorld, key: int, **change: Any) -> None:
    """Name or hide the person the way a person does, with a claim: a name or a hide written into
    ``entity_state`` alone is folded away by the next claim on the person, which refolds it."""
    revision = w.sql('SELECT revision FROM entity_state WHERE entity_key = %s', key)[0][0]
    patch = PersonPatch(expected_revision=int(revision), **change)
    with w.bound():
        asyncio.run(edits.edit_person(w.project, _wire_of(w, key), patch))


def _list(w: PeopleWorld, **query: Any) -> list[str]:
    q = PeopleQuery(limit=100, **query)
    with w.bound():
        page = w.run(lambda s: listing.list_people(s, w.project, q))
    return [c.person_id for c in page.people]


def _four(w: PeopleWorld) -> list[int]:
    """Four people with 4, 3, 2 and 1 photos, named Dee, Cy, Bo, Ada (so each sort orders them
    differently from the pin order)."""
    keys = [w.person() for _ in range(4)]
    for person, name, shots in zip(keys, ('Dee', 'Cy', 'Bo', 'Ada'), (4, 3, 2, 1), strict=True):
        for face in put_faces(w, [(look(person % 5), 100 * person + n) for n in range(shots)]):
            w.assign(face, person)
        _edit(w, person, name=name)
    return keys


@pytest.mark.db
@pytest.mark.parametrize('sort', ['photos', 'name', 'recent'])
def test_pinned_people_come_first_in_the_order_they_were_pinned_under_every_sort(
    world: PeopleWorld, sort: str
) -> None:
    w = world
    dee, cy, bo, ada = _four(w)
    for key in (ada, dee):
        assert _pin(w, key).pinned is True
    got = _list(w, sort=sort)
    assert got[:2] == [_wire_of(w, ada), _wire_of(w, dee)]
    assert sorted(got[2:]) == sorted([_wire_of(w, cy), _wire_of(w, bo)])
    assert len(got) == 4


@pytest.mark.db
def test_a_pinned_person_the_filter_leaves_out_is_not_listed(world: PeopleWorld) -> None:
    w = world
    dee, cy, _bo, ada = _four(w)
    unnamed = w.person()
    for face in put_faces(w, [(look(4), 900)]):
        w.assign(face, unnamed)
    _pin(w, ada)
    _pin(w, unnamed)
    _edit(w, dee, hidden=True)
    assert _list(w, named=True)[0] == _wire_of(w, ada)
    assert _wire_of(w, unnamed) not in _list(w, named=True)
    assert _wire_of(w, dee) not in _list(w), 'a hidden person stays hidden when pinned'
    assert _wire_of(w, dee) in _list(w, include_hidden=True)
    _pin(w, dee)
    assert _wire_of(w, dee) not in _list(w)
    assert _wire_of(w, cy) in _list(w)


@pytest.mark.db
def test_unpin_restores_the_order_and_undo_takes_a_pin_back(world: PeopleWorld) -> None:
    w = world
    dee, _cy, _bo, ada = _four(w)
    before = _list(w)
    assert before[0] == _wire_of(w, dee)
    _pin(w, ada)
    assert _list(w)[0] == _wire_of(w, ada)
    assert _pin(w, ada, pinned=False).pinned is False
    assert _list(w) == before
    _pin(w, ada)
    (op,) = w.sql(
        'SELECT id FROM label_operations WHERE project_id = %s AND kind = %s ORDER BY created_at DESC LIMIT 1',
        w.project,
        'person_edit',
    )
    _call(w, undo_gallery_operation(w.project, op[0]))
    assert _list(w) == before


@pytest.mark.db
def test_a_merged_person_keeps_the_survivors_pin(world: PeopleWorld) -> None:
    w = world
    dee, cy, _bo, ada = _four(w)
    _pin(w, dee)
    w.merge(ada, dee)
    got = _list(w)
    assert got[0] == _wire_of(w, dee)
    assert _wire_of(w, ada) not in got
    w.sql('UPDATE entity_state SET merged_into = NULL WHERE entity_key = %s', ada)
    w.merge(dee, cy)
    assert _wire_of(w, dee) not in _list(w), 'a person merged away is not listed, pinned or not'


@pytest.mark.db
def test_two_pins_at_once_never_pass_the_limit(world: PeopleWorld) -> None:
    """49 people are pinned and two more pin at the same time: one wins, the other is told the limit
    (the count and the claim are one transaction under the project's pin lock)."""
    keys = [world.person() for _ in range(reads.PINNED_MAX + 1)]
    for person in keys:
        for face in put_faces(world, [(look(person % 5), 100 * person)]):
            world.assign(face, person)
    for person in keys[: reads.PINNED_MAX - 1]:
        _pin(world, person)
    a, b = keys[reads.PINNED_MAX - 1], keys[reads.PINNED_MAX]

    async def pin_both() -> list[Any]:
        async def one(key: int) -> Any:
            revision = world.sql('SELECT revision FROM entity_state WHERE entity_key = %s', key)[0][
                0
            ]
            patch = PersonPatch(pinned=True, expected_revision=int(revision))
            return await edits.edit_person(world.project, _wire_of(world, key), patch)

        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(one(a)), group.create_task(one(b))]
        return [t.result() for t in tasks]

    outcomes: list[Any] = []

    async def run() -> None:
        try:
            outcomes.extend(await pin_both())
        except* RequestRejectedError as refused:
            outcomes.extend(refused.exceptions)

    with world.bound():
        asyncio.run(run())
    held = world.sql(
        'SELECT count(*) FROM person_details WHERE project_id = %s AND pinned_at IS NOT NULL',
        world.project,
    )[0][0]
    assert held == reads.PINNED_MAX
    assert sum(isinstance(o, RequestRejectedError) for o in outcomes) == 1


@pytest.mark.asyncio
async def test_typed_words_reach_every_read_of_the_list(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _install(monkeypatch, pinned=[_row(7, pinned=True)], page=[_row(1)])
    await listing.list_people(fake_session(object()), PROJECT, PeopleQuery(q=' An  sm '))
    for read in (asked.total, asked.pinned, asked.page):
        assert read['title_q'] == 'An:* & sm:*'
    await listing.list_people(fake_session(object()), PROJECT, PeopleQuery(q=' - '))
    assert asked.page['title_q'] is None, 'no word to search for is no filter'


def test_a_search_keeps_the_people_whose_name_has_a_word_beginning_with_each_typed_word() -> None:
    sort = reads.PEOPLE_SORTS['photos']
    for statement in (
        reads.people_total_statement(include_hidden=False, named=True, titled=True),
        reads.pinned_people_statement(include_hidden=False, named=True, titled=True),
        reads.people_page_statement(
            sort, include_hidden=False, named=True, keyset_sql='', titled=True
        ),
    ):
        assert "coalesce(e.name, '')) @@ to_tsquery('op_simple', :title_q)" in str(statement)
    unsearched = reads.people_total_statement(include_hidden=False, named=True)
    assert 'to_tsquery' not in str(unsearched)
