"""The graph's facts of the judged events, from stand-in reads (no database): a first visit, a reunion with the
median-gap rule, a group, an occasion, and what an exclusion rule removes. The pure rules are in
``tests/domain/test_graph_triggers.py``; the statements are planned in ``tests/db/test_graph_trigger_plans.py``."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.db.repos import graph_trigger_reads as reads, library_memory_person_reads as person_reads
from src.db.repos.library_memory_reads import EventRow
from src.domain.graph_model import HomeModel, Residence
from src.domain.graph_triggers import PlaceSight
from src.schemas.curation.memories_profile import MemoriesProfileBody
from src.services.library import event_graph_facts as facts
from tests._fake_args import fake_session


PROFILE = MemoriesProfileBody()
DAY = dt.datetime(2024, 5, 10, 10, 0, tzinfo=dt.UTC)
HOME = HomeModel((Residence((38.72, -9.14), None, None),), 'Europe/Lisbon', 'PT')
ANA, BO, GROUP = 11, 12, 70


def _event(key: int, *, kind: str = 'event', days: int = 0) -> EventRow:
    start = DAY + dt.timedelta(days=days)
    return EventRow(key, kind, start, start + dt.timedelta(hours=2), 20, None, False, None)


class _Reads:
    """Stand-ins for the statements: what each returns, and what it was asked."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.places: dict[int, list[reads.EventPlace]] = {}
        self.groups: list[reads.GroupAt] = []
        self.occasions: dict[int, list[tuple[str, float]]] = {}
        self.persons_back: list[tuple[int, int, dt.datetime]] = []
        self.groups_back: list[tuple[int, int, dt.datetime]] = []
        self.medians: dict[str, dict[int, float]] = {'present_at': {}, 'gathered_at': {}}
        self.important = [ANA]
        self.excluded_seen: list[Any] = []

        async def places(_s: Any, _p: Any, keys: Any) -> dict[int, list[reads.EventPlace]]:
            return {k: v for k, v in self.places.items() if k in keys}

        async def groups(_s: Any, _p: Any, keys: Any, excluded: Any) -> list[reads.GroupAt]:
            self.excluded_seen.append(excluded)
            return [g for g in self.groups if g.event_key in keys]

        async def occasions(
            _s: Any, _p: Any, keys: Any, _x: Any
        ) -> dict[int, list[tuple[str, float]]]:
            return {k: v for k, v in self.occasions.items() if k in keys}

        async def back(
            _s: Any, _p: Any, relation: str, keys: Any, _x: Any, _gap: int
        ) -> list[tuple[int, int, dt.datetime]]:
            found = self.persons_back if relation == 'present_at' else self.groups_back
            return [r for r in found if r[1] in keys]

        async def medians(_s: Any, _p: Any, relation: str, sources: Any) -> dict[int, float]:
            return {k: v for k, v in self.medians[relation].items() if k in sources}

        async def important(*_a: Any) -> list[person_reads.ImportantPerson]:
            return [person_reads.ImportantPerson(k, 'x', 300) for k in self.important]

        monkeypatch.setattr(reads, 'event_places', places)
        monkeypatch.setattr(reads, 'groups_at', groups)
        monkeypatch.setattr(reads, 'occasions_at', occasions)
        monkeypatch.setattr(reads, 'reunions', back)
        monkeypatch.setattr(reads, 'gap_medians', medians)
        monkeypatch.setattr(person_reads, 'important_people', important)

    def run(self, rows: list[EventRow], excluded: frozenset[int] = frozenset()) -> dict[int, Any]:
        return asyncio.run(
            facts.graph_facts(
                fake_session(SimpleNamespace()), uuid.uuid4(), rows, PROFILE, excluded, HOME
            )
        )


def _at_france(event: int, basis: str = 'located') -> list[reads.EventPlace]:
    town = PlaceSight('locality', 'locality:2988507', 'Paris', DAY.date(), (48.85, 2.35), basis)
    country = PlaceSight('country', 'country:FR', 'France', DAY.date(), None, basis)
    return [
        reads.EventPlace(event, 900, 0, 1.0, 900, town),
        reads.EventPlace(event, 900, 2, 1.0, 905, country),
    ]


def test_an_event_with_nothing_in_the_graph_has_no_facts(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _Reads(monkeypatch).run([_event(1)]) == {}


def test_a_first_visit_abroad_is_named_with_its_basis(monkeypatch: pytest.MonkeyPatch) -> None:
    r = _Reads(monkeypatch)
    r.places[1] = _at_france(1, 'estimated')
    found = r.run([_event(1)])[1]
    assert (found.first_place, found.first_name, found.first_basis) == (1.0, 'France', 'estimated')
    assert found.places == ((900, 1.0, 'estimated'),)


def test_a_trip_has_no_graph_facts(monkeypatch: pytest.MonkeyPatch) -> None:
    r = _Reads(monkeypatch)
    r.places[1] = _at_france(1)
    assert r.run([_event(1, kind='trip')]) == {}


def test_a_long_gap_is_a_reunion_of_an_important_person_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = _Reads(monkeypatch)
    long_ago = DAY - dt.timedelta(days=500)
    r.persons_back = [(ANA, 1, long_ago), (BO, 1, long_ago)]
    found = r.run([_event(1)])[1]
    assert found.reunion == 1.0
    assert found.reunion_persons == (ANA,)  # BO is not important


def test_a_person_seen_every_few_months_needs_three_usual_gaps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = _Reads(monkeypatch)
    r.persons_back = [(ANA, 1, DAY - dt.timedelta(days=400))]
    r.medians['present_at'] = {ANA: 150.0}  # three usual gaps are 450 days
    assert r.run([_event(1)]) == {}
    r.persons_back = [(ANA, 1, DAY - dt.timedelta(days=460))]
    assert r.run([_event(1)])[1].reunion == 1.0


def test_a_group_together_again_is_a_reunion_and_a_group_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = _Reads(monkeypatch)
    r.groups = [reads.GroupAt(1, GROUP, 0.5, 4, 8, dt.date(2020, 1, 1), dt.date(2024, 5, 10))]
    r.groups_back = [(GROUP, 1, DAY - dt.timedelta(days=700))]
    found = r.run([_event(1)])[1]
    assert found.reunion == 1.0
    assert found.group_present == pytest.approx(2 / 3)


def test_a_group_not_gathered_at_the_event_is_no_reunion(monkeypatch: pytest.MonkeyPatch) -> None:
    r = _Reads(monkeypatch)
    r.groups_back = [
        (GROUP, 1, DAY - dt.timedelta(days=700))
    ]  # the read dropped the group (an excluded member)
    assert r.run([_event(1)]) == {}


def test_an_occasion_is_its_strongest_relation(monkeypatch: pytest.MonkeyPatch) -> None:
    r = _Reads(monkeypatch)
    r.occasions[1] = [('celebrates', 0.5)]
    assert r.run([_event(1)])[1].occasion == 0.5
    r.occasions[1] = [('celebrates', 0.5), ('birthday_of', 1.0)]
    assert r.run([_event(1)])[1].occasion == 1.0


def test_the_excluded_persons_reach_the_statements_that_return_people_and_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = _Reads(monkeypatch)
    r.run([_event(1)], frozenset({BO}))
    assert r.excluded_seen == [frozenset({BO})]


def test_the_fired_terms_are_the_ones_above_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    r = _Reads(monkeypatch)
    r.occasions[1] = [('celebrates', 1.0)]
    assert r.run([_event(1)])[1].terms() == {'occasion': 1.0}


def test_a_run_of_events_has_the_strongest_term_of_each_and_every_person_and_place_once() -> None:
    a = facts.GraphFacts(
        first_place=0.6,
        first_name='Porto',
        first_basis='located',
        reunion_persons=(ANA,),
        places=((900, 0.5, 'located'),),
    )
    b = facts.GraphFacts(
        first_place=1.0,
        reunion=1.0,
        first_name='France',
        first_basis='estimated',
        reunion_persons=(BO, ANA),
        places=((900, 0.9, 'located'), (901, 1.0, 'estimated')),
    )
    run = facts.merged([a, b])
    assert (run.first_place, run.reunion, run.first_name, run.first_basis) == (
        1.0,
        1.0,
        'France',
        'estimated',
    )
    assert run.reunion_persons == (ANA, BO)
    assert run.places == ((900, 0.9, 'located'), (901, 1.0, 'estimated'))
    assert facts.merged([]) == facts.GraphFacts()
