"""The ``event`` and ``trip`` filter fields: the clause (offline), the rule fields they serve, and
the narrowed list (``db`` tier, pending the wave run)."""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from typing import Any

import pytest
from db._library_people_seed import PeopleWorld, new_people_world

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import (
    FAMILIES,
    compile_rule,
    events,
    filter_conjuncts,
    rule_fields,
)
from src.db.queries.library_filter.objects import LibraryScope
from src.domain.library_filter import FILTER_FIELDS, LibraryFilterSpec
from src.schemas.curation.library_organise import LibraryFilter, TimelinePhotosQuery
from src.services.library import events as events_job, timeline


SCOPE = LibraryScope(project_id=uuid.uuid4(), location_policy='store')
FIRST, SECOND = str(uuid.uuid4()), str(uuid.uuid4())


def test_the_fields_are_on_the_domain_filter_the_wire_filter_and_one_family() -> None:
    assert {'event', 'trip'} <= FILTER_FIELDS
    assert {'event', 'trip'} <= set(LibraryFilter.model_fields)
    assert FAMILIES['events'].fields == frozenset({'event', 'trip'})


def test_an_event_filter_is_an_exists_on_membership_with_bound_ids() -> None:
    binder = Binder()
    [clause] = events.clauses(LibraryFilterSpec(event=(FIRST, SECOND)), SCOPE, binder)
    assert clause.startswith('EXISTS (SELECT 1 FROM membership_state m')
    assert "kind = 'event'" in clause
    assert 'm.entity_key = ANY(ARRAY(SELECT entity_key FROM entities' in clause
    assert FIRST not in clause  # the ids travel bound
    assert {str(v) for v in binder.params.values()} >= {FIRST, SECOND}


def test_a_trip_filter_asks_for_entities_of_kind_trip() -> None:
    [clause] = events.clauses(LibraryFilterSpec(trip=(FIRST,)), SCOPE, Binder())
    assert "kind = 'trip'" in clause


def test_a_list_with_neither_field_gets_no_events_clause() -> None:
    assert events.clauses(LibraryFilterSpec(), SCOPE, Binder()) == []
    where = filter_conjuncts(LibraryFilterSpec(event=(FIRST,)), SCOPE, Binder())
    assert any('membership_state' in w for w in where)


def test_a_malformed_id_is_refused_naming_the_field() -> None:
    with pytest.raises(ValueError, match='event:'):
        events.clauses(LibraryFilterSpec(event=('not-an-id',)), SCOPE, Binder())


def test_the_rule_fields_are_served_and_compile() -> None:
    served = rule_fields()
    assert served['event'].operators == ('in',)
    assert served['trip'].value_kind == 'string_list'
    rule = {'match': 'all', 'rules': [{'field': 'trip', 'op': 'in', 'value': [FIRST]}]}
    assert 'membership_state' in compile_rule(rule, SCOPE, Binder())


DAY = dt.datetime.combine(dt.date(2026, 6, 13), dt.time(10))


@pytest.fixture
def w(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


@pytest.mark.db
def test_event_narrows_a_timeline_list_and_an_unknown_id_matches_nothing(w: PeopleWorld) -> None:
    keys = [w.photo(n) for n in range(1, 25)]
    for n, key in enumerate(keys):
        day = DAY if n < 12 else DAY + dt.timedelta(days=2)
        at = day + dt.timedelta(minutes=n % 12)
        w.sql(
            'UPDATE photo_state SET taken_local = %s, taken_utc = %s WHERE photo_key = %s',
            at, at, key,
        )  # fmt: skip
    analyser = w.run(events_job.events_analyser)
    with w.bound():
        asyncio.run(
            events_job.build_window(
                w.project, analyser, events_job._full_window(), policy='store', home=None
            )
        )
    rows = w.sql(
        'SELECT e.entity_id, min(m.subject_key) FROM entities e JOIN membership_state m '
        "USING (entity_key) WHERE e.kind = 'event' AND e.project_id = %s GROUP BY 1 ORDER BY 2",
        w.project,
    )
    (first_id, first_photo), (second_id, _second_photo) = rows
    assert first_photo == keys[0]

    def listed(**filter_: Any) -> int:
        async def go(session: Any) -> Any:
            return await timeline.timeline_photos(
                session, w.project, TimelinePhotosQuery(bucket='2026-06', limit=100, **filter_)
            )

        with w.bound():
            return w.run(go).total

    assert listed(event=[str(first_id)]) == 12
    assert listed(event=[str(first_id), str(second_id)]) == 24
    assert listed(event=[str(uuid.uuid4())]) == 0
    assert listed(trip=[str(first_id)]) == 0  # an event id is not a trip id
