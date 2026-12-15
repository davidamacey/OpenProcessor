"""``GET {L}/people/review_counts``: each count is the total of the list it opens, capped as that list is.

Offline: the route's place, the service's mapping of the three counts to the wire and that it asks the
reads for exactly the lists' where-clause. The ``db`` cases (pending the wave run) compare each count with
the list's own total in a library of faces, including at the cap. The statements are planned in
``tests/db/test_library9_plans.py``.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest
from _route_helpers import api_routes
from db._library_people_seed import PeopleWorld, look, new_people_world, put_faces

from src.db.repos import library_people_reads as reads
from src.domain.list_totals import Total
from src.main import app
from src.schemas.curation.library_people import PeopleQuery, ReviewCounts
from src.services.library.exclusion_filters import ViewFilter
from src.services.library.people import grouping, listing, review_counts
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PROJECT = uuid.UUID(int=7)
PERSON = uuid.UUID(int=9)
BASE = '/curation/projects/{project}/library/people'


def test_the_route_is_declared_before_the_person_id_route() -> None:
    paths = [r.path for r in api_routes(app)]
    assert paths.index(f'{BASE}/review_counts') < paths.index(f'{BASE}/{{person_id}}')


def _stub(monkeypatch: pytest.MonkeyPatch, view: ViewFilter) -> dict[str, Any]:
    asked: dict[str, Any] = {}

    @asynccontextmanager
    async def no_tx(_session: Any, _project: Any) -> AsyncIterator[None]:
        yield

    async def the_view(_s: Any, _p: Any) -> ViewFilter:
        return view

    async def unnamed(_s: Any, _p: Any, **kwargs: Any) -> Total:
        asked['unnamed'] = kwargs
        return Total(18)

    async def review(_s: Any, _p: Any, given: reads.PeopleView) -> Total:
        asked['review'] = given
        return Total(10_000, capped=True)

    async def first(_s: Any, _p: Any, given: reads.PeopleView) -> uuid.UUID:
        asked['person'] = given
        return PERSON

    async def held(_s: Any, _p: Any) -> Total:
        return Total.not_counted()

    monkeypatch.setattr(review_counts, 'project_tx', no_tx)
    monkeypatch.setattr(review_counts, 'people_filter', the_view)
    monkeypatch.setattr(reads, 'people_total', unnamed)
    monkeypatch.setattr(reads, 'review_faces', review)
    monkeypatch.setattr(reads, 'review_person', first)
    monkeypatch.setattr(reads, 'unassigned_faces', held)
    return asked


def test_the_review_statements_name_the_state_the_review_index_holds() -> None:
    """A partial index serves a statement only when the planner can prove its predicate: the state is a
    literal in the statement, not an array bound at run time."""
    for statement in (reads.review_faces_statement(), reads.review_person_statement()):
        sql = str(statement)
        assert "fs.person_state = 'suggested'" in sql
        assert 'review_states' not in sql
        assert 'fs.project_id = :p' in sql


@pytest.mark.asyncio
async def test_each_count_asks_for_the_list_it_opens_and_keeps_its_cap_and_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    view = ViewFilter(where=('s.favourite',), params={'a': 1}, hidden_persons=frozenset({4}))
    asked = _stub(monkeypatch, view)

    got = await review_counts.review_counts(fake_session(object()), PROJECT)

    left_out = listing.people_view(view)
    assert asked['unnamed'] == {'include_hidden': False, 'named': False, 'view': left_out}
    assert asked['review'] == asked['person'] == left_out
    assert got == ReviewCounts(
        unnamed_people=18,
        unnamed_people_capped=False,
        unnamed_people_unknown=False,
        review_faces=10_000,
        review_faces_capped=True,
        review_faces_unknown=False,
        review_person_id=str(PERSON),
        unassigned_faces=0,
        unassigned_faces_capped=False,
        unassigned_faces_unknown=True,
    )


def test_the_review_statement_holds_the_where_clause_of_the_people_list() -> None:
    view = reads.PeopleView([4], ('s.favourite',), {})
    listed = reads._people_where(include_hidden=False, named=None, view=view)
    assert listed in str(reads.review_faces_statement(view))
    assert listed in str(reads.review_person_statement(view))


# --- the lists' own totals (pending the wave run) -------------------------------------------------


@pytest.fixture
def world(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


def _call(w: PeopleWorld, call: Any) -> Any:
    with w.bound():
        return w.run(call)


def _counts(w: PeopleWorld) -> ReviewCounts:
    return _call(w, lambda s: review_counts.review_counts(s, w.project))  # session without a tx


def _library(w: PeopleWorld) -> tuple[int, int, int]:
    """Ada (named, 2 faces, 1 more in the review band), two unnamed people (1 and 2 faces, one of them
    with 2 faces in the review band) and 3 faces with no person at all. A face in the review band is
    a question, not a person's (``OWNING``), so 6 faces are unassigned."""
    ada, bo, cy = w.person(), w.person(), w.person()
    w.name(ada, 'Ada')
    faces = put_faces(w, [(look(i % 5), i + 1) for i in range(11)])
    for face, person in zip(faces[:2], (ada, ada), strict=True):
        w.assign(face, person)
    w.assign(faces[2], ada, state='suggested')
    w.assign(faces[3], bo)
    w.assign(faces[4], cy)
    w.assign(faces[5], cy)
    w.assign(faces[6], bo, state='suggested')
    w.assign(faces[7], bo, state='suggested')
    return ada, bo, cy


@pytest.mark.db
def test_each_count_equals_the_total_of_its_list(world: PeopleWorld) -> None:
    w = world
    _library(w)
    got = _counts(w)

    unnamed = _call(
        w, lambda s: listing.list_people(s, w.project, PeopleQuery(named=False, limit=100))
    )
    assert got.unnamed_people == unnamed.total == 2
    review = sum(
        _call(w, lambda s, c=c: listing.person_page(s, w.project, c.person_id)).suggested_count
        for c in _call(
            w, lambda s: listing.list_people(s, w.project, PeopleQuery(limit=100))
        ).people
    )
    assert got.review_faces == review == 3
    first = _call(w, lambda s: listing.list_people(s, w.project, PeopleQuery(limit=100))).people
    with_review = [
        c.person_id
        for c in first
        if _call(w, lambda s, c=c: listing.person_page(s, w.project, c.person_id)).suggested_count
    ]
    assert got.review_person_id == with_review[0]
    status = _call(w, lambda s: grouping.status(s, w.project))
    assert got.unassigned_faces == status.faces_unassigned == 6
    assert not got.unnamed_people_capped
    assert not got.review_faces_capped
    assert not got.unassigned_faces_capped


@pytest.mark.db
def test_a_count_stops_at_the_cap_as_its_list_does(
    world: PeopleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = world
    _library(w)
    monkeypatch.setattr(reads, 'TOTAL_CAP', 1)
    got = _counts(w)
    unnamed = _call(
        w, lambda s: listing.list_people(s, w.project, PeopleQuery(named=False, limit=100))
    )
    assert (got.unnamed_people, got.unnamed_people_capped) == (unnamed.total, unnamed.total_capped)
    assert (got.unnamed_people, got.unnamed_people_capped) == (1, True)
    assert (got.review_faces, got.review_faces_capped) == (1, True)
    assert (got.unassigned_faces, got.unassigned_faces_capped) == (1, True)


@pytest.mark.db
def test_a_hidden_person_and_a_person_without_photos_add_nothing(world: PeopleWorld) -> None:
    w = world
    ada, bo, _ = _library(w)
    w.sql('UPDATE entity_state SET hidden = true WHERE entity_key = %s', bo)
    got = _counts(w)
    assert (got.unnamed_people, got.review_faces) == (1, 1)
    assert got.review_person_id == str(
        w.sql('SELECT entity_id FROM entities WHERE entity_key = %s', ada)[0][0]
    )
