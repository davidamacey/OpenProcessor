"""``total`` of the memories list counts only the memories the list would serve: the ones with at least
one photo the eligibility passes now (INTERFACE section 7: a count never reveals hidden content). The
scenario against a database (every photo of the only memory archived) is in
``tests/library/test_memory_eligibility_db.py``."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import uuid
from collections import Counter
from types import SimpleNamespace
from typing import Any, get_args

import pytest
from _exclusion_worlds import create_person_rule
from _memories_world import bound, build, days, meanings_off, small_profile

from src.db.repos import library_memory_views as views
from src.db.repos.photo_reads import PictureRef
from src.db.session import async_session_factory
from src.schemas.curation.library_create import MemoriesQuery, MemoryKind, MemoryKindCount
from src.services.library.memories import detail
from src.services.library.memories.eligibility import Eligibility
from src.services.library.memories.shown_titles import ShownTitles
from tests._fake_args import fake_session


PROJECT = uuid.UUID(int=9)
RULES = Eligibility(
    ('s.first_rule', 's.second_rule'), {'xe_1': 11}, excluded_persons=frozenset({7})
)


class FakeSession:
    def __init__(self, value: int) -> None:
        self.value = value
        self.statements: list[tuple[str, dict[str, Any]]] = []

    async def execute(self, statement: Any, params: dict[str, Any]) -> Any:
        self.statements.append((str(statement), params))
        value = self.value
        return SimpleNamespace(scalar_one=lambda: value)


def test_the_count_probes_one_eligible_photo_per_memory_with_the_engines_conjuncts() -> None:
    session = FakeSession(3)
    counted = asyncio.run(
        views.total(
            fake_session(session),
            PROJECT,
            state='suggested',
            kind=None,
            stage='ready',
            where=RULES.where,
            params=RULES.params,
            excluded=RULES.excluded_persons,
        )
    )
    assert counted == (3, False)
    ((sql, params),) = session.statements
    assert 'JOIN LATERAL' in sql
    assert 'AND s.first_rule AND s.second_rule' in sql
    assert sql.index('LIMIT 1') < sql.index('LIMIT :cap')
    assert params['xe_1'] == 11
    assert params['cap'] == views.TOTAL_CAP + 1


def test_a_count_past_the_cap_is_a_lower_bound() -> None:
    session = FakeSession(views.TOTAL_CAP + 1)
    counted = asyncio.run(
        views.total(
            fake_session(session),
            PROJECT,
            state=None,
            kind=None,
            stage='ready',
            where=(),
            params={},
            excluded=(),
        )
    )
    assert counted == (views.TOTAL_CAP, True)


def _row(key: int) -> Any:
    return SimpleNamespace(
        entity_key=key,
        entity_id=uuid.UUID(int=key),
        kind='period',
        name=f'Memory {key}',
        subtitle=None,
        description=None,
        period_start=dt.date(2020, 1, key),
        period_end=dt.date(2020, 1, key + 1),
        mood=None,
        state='suggested',
        seen_at=None,
        stage='ready',
        n_new_photos=0,
    )


def test_the_list_counts_with_the_same_eligibility_it_filters_its_page_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    async def eligibility(_session: Any, _project: uuid.UUID) -> Eligibility:
        return RULES

    async def list_page(*_a: Any, excluded: Any, **_k: Any) -> list[Any]:
        seen['list_excluded'] = excluded
        return [_row(1), _row(2)]

    async def counts(_s: Any, _p: Any, keys: list[int], where: Any, params: Any) -> dict[int, int]:
        seen['counts'] = (tuple(where), dict(params))
        return {1: 4}  # memory 2 has no eligible photo

    async def covers(_s: Any, _p: Any, keys: list[int], where: Any, params: Any) -> dict[int, int]:
        return {1: 100}

    async def pin(_s: Any, keys: list[int]) -> dict[int, PictureRef]:
        return {100: PictureRef('a' * 32, 'a' * 12)}

    async def total(
        _s: Any,
        _p: Any,
        *,
        state: Any,
        kind: Any,
        stage: Any,
        where: Any,
        params: Any,
        excluded: Any,
        title_q: Any,
        typed_titles_only: bool,
    ) -> tuple[int, bool]:
        seen['total'] = (tuple(where), dict(params))
        seen['total_excluded'] = excluded
        seen['title_q'] = title_q
        return 1, False

    async def mark_seen(*_a: Any, **_k: Any) -> None:
        return None

    async def kind_counts(
        _s: Any, _p: Any, *, state: Any, stage: Any, where: Any, params: Any, excluded: Any
    ) -> dict[str, int]:
        seen['kinds'] = (state, stage, tuple(where), dict(params))
        seen['kinds_excluded'] = excluded
        return {'period': 1, 'trip': 0}

    async def no_picks(*_a: Any) -> list[Any]:
        return []

    async def values(*_a: Any) -> Any:
        return SimpleNamespace(language='en', time_zone='UTC')

    async def as_stored(*_a: Any) -> ShownTitles:
        return ShownTitles(None)

    monkeypatch.setattr(detail, 'shown_titles', as_stored)
    monkeypatch.setattr(detail, 'eligibility', eligibility)
    monkeypatch.setattr(detail, 'project_tx', lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(detail, 'project_api_base', lambda: '/api')
    monkeypatch.setattr(detail.views, 'list_page', list_page)
    monkeypatch.setattr(detail.views, 'eligible_covers', covers)
    monkeypatch.setattr(detail.views, 'total', total)
    monkeypatch.setattr(detail.eligible_reads, 'eligible_counts', counts)
    monkeypatch.setattr(detail.photo_reads, 'pin_pictures', pin)
    monkeypatch.setattr(detail.writes, 'mark_seen', mark_seen)
    monkeypatch.setattr(detail.views, 'kind_counts', kind_counts)
    monkeypatch.setattr(detail.library_settings, 'read_values', values)
    monkeypatch.setattr(detail.memory_surfaced, 'picks_of_days', no_picks)
    answer = asyncio.run(
        detail.list_memories(fake_session(), PROJECT, MemoriesQuery(limit=10, q=' Sum  trip '))
    )
    assert seen['title_q'] == 'Sum:* & trip:*'
    assert [m.title for m in answer.memories] == ['Memory 1']
    assert answer.total == 1
    # every read of a memory's members applies the one member clause, a person's photos by the second rule
    assert seen['total'] == seen['counts'] == (RULES.member_where, RULES.params)
    assert seen['kinds'] == (None, 'ready', RULES.member_where, RULES.params)
    assert [(k.kind, k.label, k.count) for k in answer.kinds] == [('period', 'Months and years', 1)]
    # the excluded persons the rules name reach the page, the count and the kinds alike
    assert seen['list_excluded'] == seen['total_excluded'] == seen['kinds_excluded'] == {7}


class RowsSession:
    def __init__(self, rows: list[tuple[str, int]]) -> None:
        self.rows = rows
        self.statements: list[tuple[str, dict[str, Any]]] = []

    async def execute(self, statement: Any, params: dict[str, Any]) -> Any:
        self.statements.append((str(statement), params))
        return [SimpleNamespace(kind=k, n=n) for k, n in self.rows]


def test_the_kinds_are_the_counted_statement_grouped_by_kind() -> None:
    session = RowsSession([('trip', 4), ('event', 2)])
    counted = asyncio.run(
        views.kind_counts(
            fake_session(session),
            PROJECT,
            state='saved',
            stage='ready',
            where=RULES.where,
            params=RULES.params,
            excluded=RULES.excluded_persons,
        )
    )
    assert counted == {'trip': 4, 'event': 2}
    ((sql, params),) = session.statements
    counting = FakeSession(0)
    asyncio.run(
        views.total(
            fake_session(counting),
            PROJECT,
            state='saved',
            kind=None,
            stage='ready',
            where=RULES.where,
            params=RULES.params,
            excluded=RULES.excluded_persons,
        )
    )
    ((total_sql, total_params),) = counting.statements
    inner = total_sql.removeprefix('SELECT count(*) FROM (').removesuffix(') c')
    assert sql == f'SELECT c.kind, count(*) AS n FROM ({inner}) c GROUP BY c.kind'
    assert params == total_params
    assert params['kind'] is None  # every kind, whatever the list is narrowed to


def test_every_kind_has_a_served_label() -> None:
    assert set(detail.KIND_LABELS['en']) == set(get_args(MemoryKind))
    assert detail.kinds_of({'trip': 3, 'event': 0, 'period': 1}, 'en') == [
        MemoryKindCount(kind='trip', label='Trips', count=3),
        MemoryKindCount(kind='period', label='Months and years', count=1),
    ]


# --- database tier (pending the wave run) ----------------------------------------------------------


@pytest.mark.db
@pytest.mark.asyncio
async def test_kinds_equal_the_lists_own_count_per_kind_with_a_hide_rule_on(
    world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    meanings_off(monkeypatch)
    small_profile(monkeypatch)
    async with bound(world):
        # June 1 holds only Ana's photo: with Ana hidden that memory has nothing to show
        await build(world, 'period', days((1, 1), (3, 8)))
        await build(world, 'on_this_day')
        await create_person_rule(world, 'hide')
        cards: list[Any] = []
        cursor = None
        while True:
            async with async_session_factory()() as session:
                page = await detail.list_memories(
                    session, world['project'], MemoriesQuery(limit=1, cursor=cursor)
                )
            cards.extend(page.memories)
            cursor = page.next_cursor
            if cursor is None:
                break
    served = Counter(c.kind for c in cards)
    assert served == {'period': 1, 'on_this_day': 1}
    assert {k.kind: k.count for k in page.kinds} == served
    assert page.total == sum(served.values())
