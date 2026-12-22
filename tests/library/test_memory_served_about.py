"""What a memory is about and why it was made, as the memory's page serves it (``knowledge_graph_plan.md`` section 12).
The reads are replaced; their statements are ``tests/db/test_graph_fact_plans.py`` (pending the wave run)."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any, cast

import pytest

from src.db.repos import graph_fact_reads as facts
from src.db.repos.graph_trigger_reads import About
from src.domain.memory_titles import load_templates, why_lines
from src.domain.place_names import PlaceNames
from src.services.library.memories import detail, served_about


PROJECT = uuid.UUID(int=3)
TEMPLATES = load_templates('en')
IDS = {k: uuid.UUID(int=100 + k) for k in range(1, 9)}


def _entity(
    key: int, kind: str, name: str | None, place_key: str | None = None
) -> facts.EntityLabel:
    return facts.EntityLabel(key, IDS[key], kind, name, place_key)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> None:
    stored = [
        About(9, 1, 0.4),  # Ana, a person
        About(9, 2, 1.0),  # the group
        About(9, 3, 0.7),  # an event
        About(9, 4, 0.2),  # an unnamed person: nothing to say
        About(9, 5, 0.3),  # a place
        About(9, 6, 0.1),  # an entity kind that is not a subject
        About(9, 7, 0.05),  # a holiday
    ]

    async def about(*_a: Any) -> list[About]:
        return stored

    async def labels(_s: Any, _p: Any, keys: Any) -> list[facts.EntityLabel]:
        assert sorted(keys) == [1, 2, 3, 4, 5, 6, 7]
        return [
            _entity(1, 'person', 'Ana'),
            _entity(2, 'social_group', 'Group of 3'),
            _entity(3, 'event', None),
            _entity(4, 'person', None),
            _entity(5, 'place', 'Lisbon', 'locality:2267057'),
            _entity(6, 'keyword', 'beach'),
            _entity(7, 'holiday', 'Christmas'),
        ]

    async def members(_s: Any, _p: Any, keys: Any) -> list[facts.GroupMember]:
        assert list(keys) == [2]
        return [
            facts.GroupMember(2, IDS[1], 'Ana'),
            facts.GroupMember(2, IDS[8], 'Bea'),
            facts.GroupMember(2, IDS[4], None),
        ]

    async def events(_s: Any, _p: Any, keys: Any) -> dict[int, Any]:
        assert list(keys) == [3]
        return {
            3: SimpleNamespace(
                kind='event',
                start_local=dt.datetime.fromisoformat('2026-06-13T10:00:00'),
                end_local=dt.datetime.fromisoformat('2026-06-13T18:00:00'),
                place_label='Lisbon',
            )
        }

    monkeypatch.setattr(served_about.graph_trigger_reads, 'about_of_memories', about)
    monkeypatch.setattr(served_about.graph_fact_reads, 'entity_labels', labels)
    monkeypatch.setattr(served_about.graph_fact_reads, 'group_members', members)
    monkeypatch.setattr(served_about.match_reads, 'event_rows', events)

    async def names(*_a: Any) -> PlaceNames:
        return PlaceNames(places=True, towns=True, event_labels=True)

    monkeypatch.setattr(served_about.event_places, 'names_now', names)


def test_the_subjects_are_named_strongest_first_and_an_unnamable_one_is_left_out(
    world: None,
) -> None:
    got = asyncio.run(served_about.about_facts(cast('Any', None), PROJECT, 9, 'en', TEMPLATES))
    assert [(f.kind, f.id, f.label) for f in got] == [
        ('group', str(IDS[2]), 'Ana and Bea'),
        ('event', str(IDS[3]), 'Saturday in Lisbon'),
        ('person', str(IDS[1]), 'Ana'),
        ('place', str(IDS[5]), 'Lisbon'),
        ('holiday', str(IDS[7]), 'Christmas'),
    ]


def test_a_place_serves_the_key_the_places_routes_use_and_nothing_else_does(world: None) -> None:
    got = asyncio.run(served_about.about_facts(cast('Any', None), PROJECT, 9, 'en', TEMPLATES))
    assert {f.kind: f.place for f in got} == {
        'group': None,
        'event': None,
        'person': None,
        'place': 'locality:2267057',
        'holiday': None,
    }


def test_why_is_the_sentence_of_the_kind_then_one_for_each_term_that_fired() -> None:
    lines = why_lines('event', {'first': 0.5, 'occasion': 0.3}, TEMPLATES)
    assert lines[0] == TEMPLATES['why']['event']
    assert lines[1:] == [TEMPLATES['why_terms']['first'], TEMPLATES['why_terms']['occasion']]


def test_why_has_no_term_sentence_for_a_memory_with_no_graph_terms() -> None:
    assert why_lines('trip', {}, TEMPLATES) == [TEMPLATES['why']['trip']]


def test_why_ignores_a_term_the_table_has_no_words_for() -> None:
    assert why_lines('trip', {'unheard_of': 1.0}, TEMPLATES) == [TEMPLATES['why']['trip']]


def test_the_stored_terms_of_a_memory_are_read_from_its_reasons() -> None:
    assert detail._terms({'subject': 'x', 'items': [], 'terms': {'first': 0.5}}) == {'first': 0.5}
    assert detail._terms({'subject': 'x', 'items': []}) == {}
    assert detail._terms(None) == {}
