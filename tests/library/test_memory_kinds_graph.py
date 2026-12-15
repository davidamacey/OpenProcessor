"""The two memory kinds the knowledge graph adds, from stand-in reads (no database): ``group`` ("over the years" for
a social group) and ``last_seen`` ("the last time with ..."). The statements are planned in
``tests/db/test_graph_trigger_plans.py``."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.db.repos import graph_trigger_reads as graph, library_memory_person_reads as person_reads
from src.schemas.curation.memories_profile import MemoriesProfileBody
from src.services.library.memories import kinds_graph
from src.services.library.memories.candidate_types import BuildContext
from src.services.library.memories.eligibility import Eligibility
from tests._fake_args import fake_session


if TYPE_CHECKING:
    import pytest


TODAY = dt.date(2026, 6, 12)
ANA, BO, EXCLUDED = 11, 12, 99
GROUP = 70


def _ctx(profile: MemoriesProfileBody | None = None) -> BuildContext:
    return BuildContext(
        uuid.uuid4(),
        profile or MemoriesProfileBody(),
        TODAY,
        Eligibility(('s.x',), {}, excluded_persons=frozenset({EXCLUDED})),
    )


class _Reads:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.groups: list[graph.GroupSummary] = []
        self.pool: dict[int, list[int]] = {}
        self.persons = [person_reads.ImportantPerson(ANA, 'Ana', 300)]
        self.last: list[tuple[int, int, dt.datetime, dt.datetime]] = []
        self.event_pool: list[int] = list(range(10))
        self.asked: dict[str, Any] = {}

        async def group_candidates(
            _s: Any, _p: Any, excluded: Any, *, min_days: int, min_span_days: int
        ) -> list[graph.GroupSummary]:
            self.asked['groups'] = (excluded, min_days, min_span_days)
            return self.groups

        async def group_photos(
            _s: Any, _p: Any, group: int, members: Any, _w: Any, _pr: Any, _limit: int
        ) -> list[int]:
            self.asked['members'] = members
            return self.pool.get(group, [])

        async def important(*_a: Any) -> list[person_reads.ImportantPerson]:
            return self.persons

        async def last_seen(
            _s: Any, _p: Any, persons: Any, excluded: Any, today: dt.date, long_ago: int
        ) -> list[tuple[int, int, dt.datetime, dt.datetime]]:
            self.asked['last'] = (list(persons), excluded, today, long_ago)
            return self.last

        async def person_photos_at(
            _s: Any, _p: Any, person: int, event: int, _w: Any, _pr: Any, _limit: int
        ) -> list[int]:
            self.asked['at'] = (person, event)
            return self.event_pool

        monkeypatch.setattr(graph, 'group_candidates', group_candidates)
        monkeypatch.setattr(person_reads, 'group_photos', group_photos)
        monkeypatch.setattr(person_reads, 'important_people', important)
        monkeypatch.setattr(graph, 'last_seen_candidates', last_seen)
        monkeypatch.setattr(person_reads, 'person_photos_at', person_photos_at)

    def groups_of(self, ctx: BuildContext) -> list[Any]:
        return asyncio.run(kinds_graph.groups(fake_session(SimpleNamespace()), ctx))

    def last_seen_of(self, ctx: BuildContext) -> list[Any]:
        return asyncio.run(kinds_graph.last_seen(fake_session(SimpleNamespace()), ctx))


def _group(n_days: int = 6) -> graph.GroupSummary:
    return graph.GroupSummary(GROUP, n_days, dt.date(2022, 1, 5), dt.date(2024, 8, 1), (ANA, BO))


def test_a_group_asks_for_the_days_and_the_span_of_the_profile_and_skips_excluded_members(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = _Reads(monkeypatch)
    r.groups_of(_ctx())
    assert r.asked['groups'] == (frozenset({EXCLUDED}), 5, 180)
    custom = MemoriesProfileBody.model_validate(
        {'minimums': {'group_days': 9, 'group_span_days': 400}}
    )
    r.groups_of(_ctx(custom))
    assert r.asked['groups'][1:] == (9, 400)


def test_a_group_with_enough_photos_of_two_members_is_a_memory_of_its_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = _Reads(monkeypatch)
    r.groups = [_group()]
    r.pool = {GROUP: list(range(12))}
    (c,) = r.groups_of(_ctx())
    assert (c.kind, c.subject, c.group_key, c.members) == (
        'group',
        f'group:{GROUP}',
        GROUP,
        (ANA, BO),
    )
    assert (c.period_start, c.period_end, c.n_eligible) == (
        dt.date(2022, 1, 5),
        dt.date(2024, 8, 1),
        12,
    )
    assert c.photo_keys == tuple(range(12))
    assert r.asked['members'] == (ANA, BO)


def test_a_group_with_too_few_photos_is_no_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    r = _Reads(monkeypatch)
    r.groups = [_group()]
    r.pool = {GROUP: list(range(11))}
    assert r.groups_of(_ctx()) == []


def test_last_seen_asks_for_a_year_and_names_the_person_it_asks_about(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = _Reads(monkeypatch)
    r.persons = [
        person_reads.ImportantPerson(ANA, 'Ana', 300),
        person_reads.ImportantPerson(BO, None, 300),
    ]
    r.last_seen_of(_ctx())
    persons, excluded, today, long_ago = r.asked['last']
    assert persons == [ANA]  # an unnamed person has no title
    assert (excluded, today, long_ago) == (frozenset({EXCLUDED}), TODAY, 365)


def _seen(event: int, last: dt.date) -> tuple[int, int, dt.datetime, dt.datetime]:
    start = dt.datetime.combine(last, dt.time(10, 0))
    return ANA, event, start, start + dt.timedelta(hours=3)


def test_last_seen_makes_a_memory_of_the_last_event_within_a_week_of_its_anniversary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = _Reads(monkeypatch)
    r.last = [_seen(500, dt.date(2024, 6, 15))]  # three days after today's date, two years back
    r.event_pool = list(range(8))
    (c,) = r.last_seen_of(_ctx())
    assert (c.kind, c.subject) == ('last_seen', f'last_seen:{ANA}:500')
    assert (c.person_key, c.about_event, c.n_eligible) == (ANA, 500, 8)
    assert c.facts['person'] == 'Ana'
    assert (c.period_start, c.period_end) == (dt.date(2024, 6, 15), dt.date(2024, 6, 15))
    assert r.asked['at'] == (ANA, 500)


def test_last_seen_waits_for_the_anniversary(monkeypatch: pytest.MonkeyPatch) -> None:
    r = _Reads(monkeypatch)
    r.last = [_seen(500, dt.date(2024, 7, 1))]  # nineteen days off
    assert r.last_seen_of(_ctx()) == []


def test_last_seen_needs_the_photos_of_the_minimum(monkeypatch: pytest.MonkeyPatch) -> None:
    r = _Reads(monkeypatch)
    r.last = [_seen(500, dt.date(2024, 6, 12))]
    r.event_pool = list(range(3))
    assert r.last_seen_of(_ctx()) == []
