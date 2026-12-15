"""A library's near-duplicate routes leave out its trashed and hidden photos (offline).

The pure rules are in :mod:`src.services.near_duplicates.library_view`; the service reads the stored
groups and asks :mod:`src.db.repos.near_dup_visibility` which members the library hides. The reads
are replaced here, so the wiring (which routes filter, and only for a library) is checked without a
database. The statements themselves are proved against PostgreSQL in the wave run.
"""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest

from src.db.repos import duplicate_verdicts as verdicts, near_dup_visibility as visibility
from src.db.repos.near_dup import GroupSummaryRow
from src.services.library.exclusion_filters import ViewFilter
from src.services.near_duplicates import library_view, status as service


if TYPE_CHECKING:
    from src.schemas.curation import near_duplicates as wire

SESSION: Any = None  # every read that would use it is replaced
AT = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)


LINEAGE = uuid.uuid4()
OTHER = uuid.uuid4()
PROJECT = uuid.uuid4()
KEY = 'aaaaaaaaaaaa'


def _row(lineage: uuid.UUID, count: int, rep: int) -> GroupSummaryRow:
    return GroupSummaryRow(lineage, 'dedup', count, rep, 0.9, 0.9, False)


def _wire(key: int) -> str:
    return uuid.UUID(int=key).hex


def test_a_group_counts_only_its_shown_members() -> None:
    rows = [_row(LINEAGE, 4, 1), _row(OTHER, 3, 7)]
    seen = {LINEAGE: visibility.GroupVisibility(3, 2), OTHER: visibility.GroupVisibility(1, 8)}
    out = library_view.shown_groups(rows, seen, min_size=2)
    assert [(g.lineage_id, g.member_count, g.representative_id) for g in out] == [(LINEAGE, 3, 2)]


def test_a_group_with_no_shown_member_is_gone() -> None:
    assert library_view.shown_groups([_row(LINEAGE, 4, 1)], {}, min_size=2) == []


def test_the_min_size_applies_to_the_shown_members() -> None:
    seen = {LINEAGE: visibility.GroupVisibility(3, 1)}
    assert library_view.shown_groups([_row(LINEAGE, 5, 1)], seen, min_size=4) == []
    assert len(library_view.shown_groups([_row(LINEAGE, 5, 1)], seen, min_size=3)) == 1


def test_a_hidden_representative_gives_way_to_the_closest_shown_member() -> None:
    keyed = [(1, True, 1.0), (2, False, 0.97), (3, False, 0.95)]
    shown = library_view.shown_members(_row(LINEAGE, 3, 1), keyed, {1})
    assert shown is not None
    summary, members = shown
    assert summary.member_count == 2
    assert summary.representative_id == 2
    assert members == [(2, True, 0.97), (3, False, 0.95)]


def test_a_group_left_with_one_member_is_gone() -> None:
    keyed = [(1, True, 1.0), (2, False, 0.97)]
    assert library_view.shown_members(_row(LINEAGE, 2, 1), keyed, {2}) is None


def test_a_pin_on_a_hidden_photo_is_not_listed() -> None:
    row = verdicts.VerdictRow(1, uuid.uuid4(), 'image', _wire(1), _wire(2), 'same', 'me', AT)
    assert library_view.shown_decisions([row], {_wire(2)}) == []
    assert library_view.shown_decisions([row], {_wire(9)}) == [row]


# -- the service: only a library is filtered ---------------------------------------------------


@pytest.fixture
def stubbed(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The service with its reads replaced: one current run, one group of three images (keys 1 to
    3, the representative is 1), and a library that hides photo 1."""
    state: dict[str, Any] = {
        'library': True,
        'hidden_keys': {1},
        'view': ViewFilter(),
        'rule_hidden_keys': set(),
    }

    @asynccontextmanager
    async def scope(_session: Any, _project: Any):
        yield

    async def current_run(*_a: Any) -> Any:
        return type('Run', (), {'id': uuid.uuid4(), 'params': {'dedup_cosine': 0.95}})()

    async def page_groups(*_a: Any, **_k: Any) -> list[GroupSummaryRow]:
        return [_row(LINEAGE, 3, 1)]

    async def group_with_members(*_a: Any) -> Any:
        return _row(LINEAGE, 3, 1), [(1, True, 1.0), (2, False, 0.97), (3, False, 0.95)]

    async def wire_ids(_s: Any, _p: Any, _l: Any, keys: Any) -> dict[int, str]:
        return {k: _wire(k) for k in keys}

    async def member_facts(_s: Any, _p: Any, _l: Any, keys: Any) -> dict[int, Any]:
        return {}

    async def cache_keys(_s: Any, _p: Any, _l: Any, ids: Any) -> dict[str, str]:
        return dict.fromkeys(ids, KEY)

    async def live_verdicts(*_a: Any, **_k: Any) -> list[Any]:
        return []

    async def is_library(*_a: Any) -> bool:
        return state['library']

    async def group_visibility(_s: Any, _run: Any, _l: Any, _p: Any, lineages: Any) -> Any:
        shown = 3 - len(state['hidden_keys'])
        rep = 2 if 1 in state['hidden_keys'] else 1
        return {lin: visibility.GroupVisibility(shown, rep) for lin in lineages}

    async def hidden_member_keys(_s: Any, _p: Any, _l: Any, keys: Any) -> set[int]:
        return state['hidden_keys'] & set(keys)

    async def hidden_wire_ids(_s: Any, _p: Any, _l: Any, ids: Any) -> set[str]:
        return {_wire(k) for k in state['hidden_keys']} & set(ids)

    async def page_verdicts(*_a: Any, **_k: Any) -> list[Any]:
        return [
            verdicts.VerdictRow(1, uuid.uuid4(), 'image', _wire(1), _wire(2), 'same', 'me', AT),
            verdicts.VerdictRow(2, uuid.uuid4(), 'image', _wire(2), _wire(3), 'same', 'me', AT),
        ]

    async def no_rule_hides(_s: Any, _p: Any) -> ViewFilter:
        return state['view']

    async def visible(_s: Any, _p: Any, _l: Any, members: list[int]) -> set[int]:
        return set(members) - state['rule_hidden_keys']

    async def lineage_members(
        _s: Any, _run: Any, lineages: Any, _purpose: Any
    ) -> dict[uuid.UUID, list[int]]:
        return {lin: [1, 2, 3] for lin in lineages}

    monkeypatch.setattr(service, 'project_tx', scope)
    monkeypatch.setattr(service, 'view_filter', no_rule_hides)
    monkeypatch.setattr(service, 'visible_members', visible)
    monkeypatch.setattr(service.repo, 'lineage_members', lineage_members)
    monkeypatch.setattr(service.repo, 'current_run', current_run)
    monkeypatch.setattr(service.repo, 'page_groups', page_groups)
    monkeypatch.setattr(service.repo, 'group_with_members', group_with_members)
    monkeypatch.setattr(service.repo, 'member_wire_ids', wire_ids)
    monkeypatch.setattr(service.repo, 'member_facts', member_facts)
    monkeypatch.setattr(service.member_views, 'cache_keys', cache_keys)
    monkeypatch.setattr(service.verdicts, 'live_verdicts', live_verdicts)
    monkeypatch.setattr(service.verdicts, 'page_verdicts', page_verdicts)
    monkeypatch.setattr(service.photo_state, 'is_library', is_library)
    monkeypatch.setattr(service.near_dup_visibility, 'group_visibility', group_visibility)
    monkeypatch.setattr(service.library_hidden, 'hidden_member_keys', hidden_member_keys)
    monkeypatch.setattr(service.library_hidden, 'hidden_wire_ids', hidden_wire_ids)
    monkeypatch.setattr('src.services.near_duplicates.member_views.project_api_base', lambda: '/p')
    return state


async def _groups(*, limit: int = 10, cursor: str | None = None) -> wire.NearDupGroupPage:
    return await service.groups(
        SESSION,
        PROJECT,
        level='image',
        purpose='dedup',
        min_size=2,
        has_holdout=None,
        cursor=cursor,
        limit=limit,
    )


# -- paging: the filter never leaves a page short while the groups go on --------------------------


@pytest.fixture
def stored_groups(stubbed: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Thirty stored groups, largest first (sizes 40 down to 11, representative = its index); the
    library shows only those whose index is not in ``hidden`` (each with its stored size)."""
    rows = [_row(uuid.UUID(int=1000 + i), 40 - i, i) for i in range(30)]
    state: dict[str, Any] = {'hidden': set(), 'reads': 0}

    async def page_groups(
        _s: Any, _run: Any, *, after: Any, limit: int, **_k: Any
    ) -> list[GroupSummaryRow]:
        state['reads'] += 1
        start = (
            0
            if after is None
            else next(i + 1 for i, r in enumerate(rows) if (r.member_count, r.lineage_id) == after)
        )
        return rows[start : start + limit]

    async def group_visibility(_s: Any, _run: Any, _l: Any, _p: Any, lineages: Any) -> Any:
        by = {r.lineage_id: r for r in rows}
        return {
            lin: visibility.GroupVisibility(by[lin].member_count, by[lin].representative_id)
            for lin in lineages
            if by[lin].representative_id not in state['hidden']
        }

    monkeypatch.setattr(service.repo, 'page_groups', page_groups)
    monkeypatch.setattr(service.near_dup_visibility, 'group_visibility', group_visibility)
    state['rows'] = rows
    return state


def _reps(page: wire.NearDupGroupPage) -> list[str]:
    return [g.representative_id for g in page.items]


@pytest.mark.asyncio
async def test_a_page_is_filled_past_groups_the_library_hides(
    stored_groups: dict[str, Any],
) -> None:
    stored_groups['hidden'] = {0, 1, 2, 3}
    page = await _groups(limit=2)
    assert _reps(page) == [_wire(4), _wire(5)]
    assert page.next_cursor is not None
    assert stored_groups['reads'] == 3


@pytest.mark.asyncio
async def test_the_next_page_follows_the_last_group_shown(stored_groups: dict[str, Any]) -> None:
    stored_groups['hidden'] = {1, 2, 4}
    first = await _groups(limit=3)
    assert _reps(first) == [_wire(0), _wire(3), _wire(5)]
    second = await _groups(limit=3, cursor=first.next_cursor)
    assert _reps(second) == [_wire(6), _wire(7), _wire(8)]


@pytest.mark.asyncio
async def test_a_read_that_overshoots_leaves_the_rest_for_the_next_page(
    stored_groups: dict[str, Any],
) -> None:
    stored_groups['hidden'] = {0, 1}
    first = await _groups(limit=3)
    assert _reps(first) == [_wire(2), _wire(3), _wire(4)]
    second = await _groups(limit=3, cursor=first.next_cursor)
    assert _reps(second) == [_wire(5), _wire(6), _wire(7)]


@pytest.mark.asyncio
async def test_the_last_page_has_no_cursor(stored_groups: dict[str, Any]) -> None:
    stored_groups['hidden'] = set(range(5))
    page = await _groups(limit=30)
    assert _reps(page) == [_wire(i) for i in range(5, 30)]
    assert page.next_cursor is None


@pytest.mark.asyncio
async def test_the_extra_reads_are_bounded_and_the_cursor_goes_on(
    stored_groups: dict[str, Any],
) -> None:
    stored_groups['hidden'] = set(range(20))
    page = await _groups(limit=1)
    assert page.items == []
    assert page.next_cursor is not None
    assert stored_groups['reads'] == 1 + service.MAX_EXTRA_READS
    follow = await _groups(limit=1, cursor=page.next_cursor)
    assert follow.items == []
    assert follow.next_cursor is not None


@pytest.mark.asyncio
async def test_a_library_page_shows_the_shown_members_of_each_group(
    stubbed: dict[str, Any],
) -> None:
    page = await _groups()
    assert [(g.size, g.representative_id) for g in page.items] == [(2, _wire(2))]


@pytest.mark.asyncio
async def test_a_page_counts_neither_the_hidden_nor_the_rule_hidden_members(
    stubbed: dict[str, Any],
) -> None:
    """Photo 1 is trashed or hidden, photo 2 is kept out of view by an exclusion rule: one member is
    left, so the group is not shown."""
    stubbed['view'] = ViewFilter(where=('s.x',), params={})
    stubbed['rule_hidden_keys'] = {2}
    assert (await _groups()).items == []
    stubbed['rule_hidden_keys'] = {1}
    page = await _groups()
    assert [(g.size, g.representative_id) for g in page.items] == [(2, _wire(2))]


@pytest.mark.asyncio
async def test_a_group_lists_neither_the_hidden_nor_the_rule_hidden_members(
    stubbed: dict[str, Any],
) -> None:
    from src.core.exceptions import RequestRejectedError

    stubbed['rule_hidden_keys'] = {3}
    with pytest.raises(RequestRejectedError):
        await service.group(SESSION, PROJECT, 'image', LINEAGE)
    stubbed['hidden_keys'] = set()
    detail = await service.group(SESSION, PROJECT, 'image', LINEAGE)
    assert [m.member_id for m in detail.members] == [_wire(1), _wire(2)]


@pytest.mark.asyncio
async def test_a_workspace_page_is_as_stored(stubbed: dict[str, Any]) -> None:
    stubbed['library'] = False
    page = await _groups()
    assert [(g.size, g.representative_id) for g in page.items] == [(3, _wire(1))]


@pytest.mark.asyncio
async def test_a_library_group_lists_no_hidden_member(stubbed: dict[str, Any]) -> None:
    detail = await service.group(SESSION, PROJECT, 'image', LINEAGE)
    assert [m.member_id for m in detail.members] == [_wire(2), _wire(3)]
    assert detail.group.representative_id == _wire(2)
    assert [m.is_representative for m in detail.members] == [True, False]


@pytest.mark.asyncio
async def test_a_library_group_of_hidden_photos_is_not_found(stubbed: dict[str, Any]) -> None:
    from src.core.exceptions import RequestRejectedError

    stubbed['hidden_keys'] = {1, 2}
    with pytest.raises(RequestRejectedError) as caught:
        await service.group(SESSION, PROJECT, 'image', LINEAGE)
    assert caught.value.detail['error'] == 'group_not_found'


@pytest.mark.asyncio
async def test_a_workspace_group_lists_every_member(stubbed: dict[str, Any]) -> None:
    stubbed['library'] = False
    detail = await service.group(SESSION, PROJECT, 'image', LINEAGE)
    assert [m.member_id for m in detail.members] == [_wire(1), _wire(2), _wire(3)]


@pytest.mark.asyncio
async def test_a_library_lists_no_pin_on_a_hidden_photo(stubbed: dict[str, Any]) -> None:
    page = await service.decisions(
        SESSION,
        PROJECT,
        level=None,
        member_id=None,
        cursor=None,
        limit=10,
    )
    assert [(d.a_id, d.b_id) for d in page.items] == [(_wire(2), _wire(3))]


@pytest.mark.asyncio
async def test_a_workspace_lists_every_pin(stubbed: dict[str, Any]) -> None:
    stubbed['library'] = False
    page = await service.decisions(
        SESSION,
        PROJECT,
        level=None,
        member_id=None,
        cursor=None,
        limit=10,
    )
    assert len(page.items) == 2
