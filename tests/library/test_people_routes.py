"""The people routes' service: the list, a person's page, its faces, the review band and the isolation
of another library (pending the wave run: the ``db`` marker). A person's photo count is its
``member_count`` (ruling K4); a person with no photo is not listed but stays readable by id; a merged
person answers as the live end of its chain; a forgotten (deleted) or foreign person is 404. Step 3 adds the ``person`` filter, the
people facet, the person suggestions, a person's photos and the grouping routes."""

from __future__ import annotations

import re
import uuid
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from _route_helpers import api_routes
from db._library_people_seed import PeopleWorld, look, new_people_world, put_faces

from src.core.exceptions import RequestRejectedError
from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import compile_rule, filter_conjuncts, people, rule_fields
from src.db.queries.library_filter.objects import LibraryScope
from src.domain.library_filter import LibraryFilterSpec
from src.domain.wire_ids import to_wire
from src.main import app
from src.schemas.curation.library_browse import FacetsQuery
from src.schemas.curation.library_people import (
    FacesQuery,
    GroupingRunRequest,
    PeopleQuery,
    PersonPhotosQuery,
)
from src.schemas.curation.library_search import SuggestQuery
from src.services.curation.list_cursor import CursorError
from src.services.library import facets, search
from src.services.library.people import faces, grouping, listing, photos


@pytest.fixture
def world(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


def _wire(w: PeopleWorld, person: int) -> str:
    return str(w.sql('SELECT entity_id FROM entities WHERE entity_key = %s', person)[0][0])


def _people(w: PeopleWorld, **query: Any) -> Any:
    with w.bound():
        return w.run(lambda s: listing.list_people(s, w.project, PeopleQuery(**query)))


def _named(w: PeopleWorld, person: int, name: str) -> None:
    w.sql(
        'UPDATE entity_state SET name = %s, name_key = lower(%s) WHERE entity_key = %s',
        name,
        name,
        person,
    )


def _three(w: PeopleWorld) -> tuple[int, int, int]:
    """Ada with 3 photos, Bea with 2, Cy with 1."""
    ada, bea, cy = w.person(), w.person(), w.person()
    for person, shots in ((ada, (1, 2, 3)), (bea, (4, 5)), (cy, (6,))):
        for face in put_faces(w, [(look(0), n) for n in shots]):
            w.assign(face, person)
    return ada, bea, cy


@pytest.mark.db
def test_the_list_pages_by_photo_count_and_skips_people_without_a_photo(world: PeopleWorld) -> None:
    w = world
    ada, bea, cy = _three(w)
    empty = w.person()  # a regroup emptied it: zero photos
    ids = [_wire(w, p) for p in (ada, bea, cy)]
    seen, cursor = [], None
    for _ in range(4):
        page = _people(w, limit=1, cursor=cursor)
        seen += [c.person_id for c in page.people]
        cursor = page.next_cursor
        if cursor is None:
            break
    assert seen == ids  # most photos first, one card per page, no repeat, the empty person absent
    first = _people(w, limit=2)
    assert (first.total, first.total_capped) == (3, False)
    assert [c.photo_count for c in first.people] == [3, 2]
    assert _wire(w, empty) not in [c.person_id for c in _people(w, include_hidden=True).people]


@pytest.mark.db
def test_hidden_named_and_the_other_sorts(world: PeopleWorld) -> None:
    w = world
    ada, bea, cy = _three(w)
    _named(w, cy, 'Cy')
    _named(w, ada, 'Ada')
    w.sql('UPDATE entity_state SET hidden = true WHERE entity_key = %s', bea)
    assert [c.person_id for c in _people(w).people] == [_wire(w, ada), _wire(w, cy)]
    assert len(_people(w, include_hidden=True).people) == 3
    assert [c.name for c in _people(w, named=True).people] == ['Ada', 'Cy']
    assert [c.person_id for c in _people(w, named=False, include_hidden=True).people] == [
        _wire(w, bea)
    ]
    by_name = [c.name for c in _people(w, sort='name').people]
    assert by_name == ['Ada', 'Cy']  # unnamed after named: Bea is hidden here
    w.sql("UPDATE entity_state SET updated_at = now() + interval '1 day' WHERE entity_key = %s", cy)
    assert _people(w, sort='recent').people[0].person_id == _wire(w, cy)
    with pytest.raises(CursorError):
        _people(w, sort='name', cursor=_people(w, limit=1).next_cursor)  # a cursor of another sort


@pytest.mark.db
def test_typed_words_keep_the_people_whose_name_has_them(world: PeopleWorld) -> None:
    w = world
    ada, bea, cy = _three(w)
    _named(w, ada, 'Ada Lovelace')
    _named(w, bea, 'Béatrice Ada')
    _named(w, cy, 'Cyrus')
    found = _people(w, q='ada', named=True)
    assert [c.name for c in found.people] == ['Ada Lovelace', 'Béatrice Ada']
    assert (found.total, found.total_capped) == (2, False)
    assert [c.name for c in _people(w, q='beat ad').people] == ['Béatrice Ada']
    assert _people(w, q='lace').people == []  # the beginnings of words, not their middles


@pytest.mark.db
def test_a_person_by_id_follows_merges_and_a_deleted_person_is_not_found(
    world: PeopleWorld,
) -> None:
    w = world
    ada, bea, cy = _three(w)
    w.merge(ada, bea)
    w.merge(bea, cy)  # a three-step chain: ada -> bea -> cy
    for stale in (ada, bea, cy):
        with w.bound():
            got = w.run(lambda s, k=stale: listing.person_detail(s, w.project, _wire(w, k)))
        assert got.person_id == _wire(w, cy)
    assert [c.person_id for c in _people(w).people] == [
        _wire(w, cy)
    ]  # merged people are not listed
    ids = [_wire(w, p) for p in (ada, cy)]
    w.delete_person(cy)  # forgotten: the row is deleted
    for gone in ids:  # the merged-away id too: its chain ends at a row that is gone
        with pytest.raises(RequestRejectedError) as raised, w.bound():
            w.run(lambda s, i=gone: listing.person_detail(s, w.project, i))
        assert raised.value.status_code == 404


@pytest.mark.db
def test_a_person_without_a_photo_is_readable_by_id_with_its_counts(world: PeopleWorld) -> None:
    w = world
    ada = w.person()
    (face,) = put_faces(w, [(look(0), 1)])
    w.assign(face, ada, state='suggested')
    with w.bound():
        got = w.run(lambda s: listing.person_detail(s, w.project, _wire(w, ada)))
    assert (got.photo_count, got.face_count, got.suggested_count, got.state) == (0, 0, 1, 'unnamed')
    assert got.revision == 0
    assert got.cover_url is None


@pytest.mark.db
def test_faces_the_review_band_and_the_cover(world: PeopleWorld) -> None:
    w = world
    ada = w.person()
    own = put_faces(w, [(look(0), n) for n in (1, 2, 3)])
    w.assign(own[0], ada)
    w.assign(own[1], ada, state='confirmed')
    asked = put_faces(w, [(look(0), n) for n in (4, 5)])
    w.edge(asked[0], ada, 'face_review', 0.4)
    w.edge(asked[1], ada, 'face_review', 0.7)
    person = _wire(w, ada)

    def read(fn: Any, **query: Any) -> Any:
        with w.bound():
            return w.run(lambda s: fn(s, w.project, person, FacesQuery(**query)))

    shown = read(faces.list_person_faces)
    assert [f.state for f in shown.faces] == ['assigned', 'confirmed']
    assert shown.total == 2
    assert [f.state for f in read(faces.list_person_faces, state='confirmed').faces] == [
        'confirmed'
    ]
    band = read(faces.list_suggestions)
    assert [f.score for f in band.faces] == pytest.approx([0.7, 0.4])  # closest first
    page = read(faces.list_suggestions, limit=1)
    rest = read(faces.list_suggestions, limit=1, cursor=page.next_cursor)
    assert page.faces[0].face_id != rest.faces[0].face_id
    with w.bound():
        card = w.run(lambda s: listing.list_people(s, w.project, PeopleQuery())).people[0]
    assert card.cover_url is not None
    assert re.search(
        rf'/library/faces/{shown.faces[0].face_id}/thumbnail\?c=[0-9a-f]{{12}}$', card.cover_url
    )


@pytest.mark.db
def test_another_librarys_person_and_face_are_not_found(world: PeopleWorld, pg) -> None:
    w = world
    ada, *_ = _three(w)
    other = new_people_world(pg)
    stranger = other.person()
    (their_face,) = put_faces(other, [(look(0), 1)])
    for call in (
        lambda s: listing.person_detail(s, w.project, _wire(other, stranger)),
        lambda s: faces.list_person_faces(s, w.project, _wire(other, stranger), FacesQuery()),
        lambda s: faces.face_crop(
            s,
            w.project,
            uuid.UUID(
                to_wire(
                    other.sql('SELECT face_id FROM faces WHERE face_key = %s', their_face)[0][0]
                )
            ),
        ),
    ):
        with pytest.raises(RequestRejectedError) as raised, w.bound():
            w.run(call)
        assert raised.value.status_code == 404
    assert _wire(w, ada) in [c.person_id for c in _people(w).people]


# --- step 3: the person filter, the facet, the suggestions, a person's photos, grouping ---------------

PROJECT = uuid.uuid4()
ONE, TWO = str(uuid.uuid4()), str(uuid.uuid4())


def _scope(**keys: int | None) -> LibraryScope:
    return LibraryScope(project_id=PROJECT, location_policy='store', person_keys=keys)


def _where(f: LibraryFilterSpec, scope: LibraryScope) -> tuple[str, dict[str, Any]]:
    b = Binder()
    return ' AND '.join(filter_conjuncts(f, scope, b)), b.params


def test_person_asks_every_person_and_person_any_asks_one_exists_per_person() -> None:
    scope = _scope(**{ONE: 7, TWO: 9})
    every, params = _where(LibraryFilterSpec(person=(ONE, TWO)), scope)
    assert every.count('EXISTS (SELECT 1 FROM faces pf') == 2
    assert ' AND EXISTS' in every
    assert sorted(v for v in params.values() if isinstance(v, int)) == [7, 9]
    any_of, _ = _where(LibraryFilterSpec(person_any=(ONE, TWO)), scope)
    assert ' OR EXISTS' in any_of
    assert "pfs.person_state IN ('assigned', 'confirmed')" in every  # a suggested face is no fact


def test_two_ids_of_one_merge_chain_count_once_and_an_unknown_person_matches_nothing() -> None:
    scope = _scope(**{ONE: 7, TWO: 7})  # TWO was merged into ONE: the same live person
    sql, params = _where(LibraryFilterSpec(person=(ONE, TWO)), scope)
    assert sql.count('EXISTS (SELECT 1 FROM faces pf') == 1
    assert list(params.values()).count(7) == 1
    gone = _scope(**{ONE: 7, TWO: None})
    assert _where(LibraryFilterSpec(person=(ONE, TWO)), gone)[0].endswith('AND FALSE') or (
        'FALSE' in _where(LibraryFilterSpec(person=(ONE, TWO)), gone)[0]
    )
    assert (
        'EXISTS' in _where(LibraryFilterSpec(person_any=(ONE, TWO)), gone)[0]
    )  # the live one still
    assert _where(LibraryFilterSpec(person_any=(TWO,)), gone)[0].endswith('FALSE')


def test_a_malformed_or_unresolved_person_id_is_refused_naming_the_field() -> None:
    with pytest.raises(ValueError, match=r'person:.*not a person id'):
        _where(LibraryFilterSpec(person=('nobody',)), _scope())
    with pytest.raises(ValueError, match=r'person:.*not resolved'):
        _where(LibraryFilterSpec(person=(ONE,)), _scope())


def test_the_person_rule_field_serves_any_all_and_none_and_a_forgotten_person_matches_nothing() -> (
    None
):
    row = rule_fields()['person']
    assert row.operators == ('contains_any', 'contains_all', 'contains_none')
    assert row.facet
    scope = _scope(**{ONE: 7})
    rule = {'match': 'all', 'rules': [{'field': 'person', 'op': 'contains_none', 'value': [ONE]}]}
    assert compile_rule(rule, scope, Binder()).startswith('(NOT (EXISTS')
    forgotten = {
        'match': 'all',
        'rules': [{'field': 'person', 'op': 'contains_any', 'value': ['forgotten']}],
    }
    assert compile_rule(forgotten, _scope(), Binder()) == '(FALSE)'
    assert people.condition('person', 'contains_all', [ONE], scope, Binder()).count('EXISTS') == 1


def test_the_grouping_routes_are_declared_before_the_person_id_route() -> None:
    base = '/curation/projects/{project}/library/people'
    paths = [r.path for r in api_routes(app)]
    person = paths.index(f'{base}/{{person_id}}')
    assert paths.index(f'{base}/grouping/status') < person
    assert paths.index(f'{base}/grouping/runs') < person


@pytest.fixture
def grouping_world(monkeypatch: pytest.MonkeyPatch) -> Any:
    """``grouping.start_run`` with the job queue and the people read stubbed: returns the job start
    mock, whose ``people`` attribute answers whether the library has a person (none by default)."""
    started = MagicMock()
    started.job.id = uuid.uuid4()
    start = AsyncMock(return_value=started)
    start.people = AsyncMock(return_value=False)

    @asynccontextmanager
    async def tx(*_args: Any) -> Any:
        yield

    monkeypatch.setattr(grouping, 'start_job', start)
    monkeypatch.setattr(grouping, 'project_tx', tx)
    monkeypatch.setattr(grouping.person_faces, 'has_persons', start.people)
    return start


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('mode', 'kind'),
    [('full', 'library_people_group'), ('incremental', 'library_people_assign')],
)
async def test_a_run_starts_the_job_of_its_mode(grouping_world: Any, mode: str, kind: str) -> None:
    grouping_world.people.return_value = True  # people exist: incremental keeps its own job
    ref = await grouping.start_run(MagicMock(), PROJECT, GroupingRunRequest(mode=mode))
    assert grouping_world.await_args.args[1] == kind
    assert ref.kind == kind


@pytest.mark.asyncio
async def test_an_incremental_run_of_a_library_with_no_people_runs_the_full_grouping(
    grouping_world: Any,
) -> None:
    """Placing new faces needs people to place them next to; with none, the full run is what makes them."""
    ref = await grouping.start_run(MagicMock(), PROJECT, GroupingRunRequest(mode='incremental'))
    assert grouping_world.await_args.args[1] == 'library_people_group'
    assert ref.kind == 'library_people_group'
    assert ref.kind_label == 'Group all faces into people'


def _photo_states(w: PeopleWorld) -> None:
    """Date the test photos (newest first by key: key 1 is the newest)."""
    w.sql(
        "UPDATE photo_state SET taken_local = now() - photo_key * interval '1 hour' "
        'WHERE project_id = %s',
        w.project,
    )


def _photos_of(w: PeopleWorld, whose: str, **query: Any) -> list[str]:
    _photo_states(w)
    with w.bound():
        got = w.run(
            lambda s: photos.list_person_photos(s, w.project, whose, PersonPhotosQuery(**query))
        )
    return [t.image_id for t in got.photos]


def _image_ids(w: PeopleWorld, ns: tuple[int, ...]) -> list[str]:
    keys = [w.photo(n) for n in ns]
    rows = w.sql(
        'SELECT image_id FROM photos WHERE photo_key = ANY(%s) ORDER BY array_position(%s, photo_key)',
        keys,
        keys,
    )
    return [to_wire(r[0]) for r in rows]


@pytest.mark.db
def test_a_persons_photos_follow_merges_at_once_and_a_deleted_person_is_not_found(
    world: PeopleWorld,
) -> None:
    w = world
    ada, bea, cy = _three(w)  # ada: photos 1-3, bea: 4-5, cy: 6
    _photo_states(w)
    assert _photos_of(w, _wire(w, bea)) == _image_ids(w, (4, 5))  # newest (lowest key) first
    w.merge(ada, bea)
    w.merge(bea, cy)  # ada -> bea -> cy, three steps
    # the faces still name their old person until a refold: the fold writes the chain end
    w.fold([f for (f,) in w.sql('SELECT face_key FROM faces WHERE project_id = %s', w.project)])
    everyone = _image_ids(w, (1, 2, 3, 4, 5, 6))
    for stale in (ada, bea, cy):
        assert sorted(_photos_of(w, _wire(w, stale))) == sorted(everyone)
    # another filter term still narrows, and a second person must be in the photo too
    assert _photos_of(w, _wire(w, cy), person=[_wire(w, ada)]) == _photos_of(w, _wire(w, cy))
    dead = _wire(w, cy)
    w.delete_person(cy)
    with pytest.raises(RequestRejectedError) as raised:
        _photos_of(w, dead)
    assert raised.value.status_code == 404


@pytest.mark.db
def test_the_person_filter_the_facet_and_the_suggestions_serve_visible_people_with_a_face(
    world: PeopleWorld,
) -> None:
    w = world
    ada, bea, cy = _three(w)
    empty = w.person()  # a regroup emptied it: no face
    w.name(ada, 'Ada')
    w.name(bea, 'Adrian')
    w.name(cy, 'Cy')
    w.name(empty, 'Adele')
    w.sql('UPDATE entity_state SET hidden = true WHERE entity_key = %s', cy)
    # one photo shows two people; one more face of Ada is only a suggestion
    (both,) = put_faces(w, [(look(0), 4)])
    w.assign(both, ada)
    (maybe,) = put_faces(w, [(look(0), 6)])
    w.edge(maybe, ada, 'face_review', 0.4)
    _photo_states(w)

    def facet() -> dict[str, tuple[str, int]]:
        with w.bound():
            got = w.run(lambda s: facets.facets(s, w.project, FacetsQuery(fields=['person'])))
        return {v.value: (v.label, v.count) for v in got.fields['person']}

    assert facet() == {
        _wire(w, ada): ('Ada', 4),  # photos 1-3 and 4; the suggestion on 6 is not a fact
        _wire(w, bea): ('Adrian', 2),
    }  # no hidden Cy, no face-less Adele
    with w.bound():
        narrowed = w.run(
            lambda s: facets.facets(
                s, w.project, FacetsQuery(fields=['person'], person=[_wire(w, bea)])
            )
        )
    assert {v.value: v.count for v in narrowed.fields['person']} == {
        _wire(w, bea): 2,
        _wire(w, ada): 1,
    }

    def suggest(prefix: str) -> list[tuple[str, str]]:
        with w.bound():
            got = w.run(lambda s: search.suggest(s, w.project, SuggestQuery(q=prefix)))
        return [(i.label, i.filter.person[0]) for i in got.items if i.kind == 'person']

    assert suggest('ad') == [('Ada', _wire(w, ada)), ('Adrian', _wire(w, bea))]  # no Adele, no Cy
    assert suggest('cy') == []


@pytest.mark.db
def test_the_grouping_status_counts_stop_at_the_list_cap(
    world: PeopleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.db.repos import library_people_reads as reads

    w = world
    ada = w.person()
    own = put_faces(w, [(look(0), n) for n in (1, 2, 3, 4)])
    w.assign(own[0], ada)
    monkeypatch.setattr(reads, 'TOTAL_CAP', 2)
    with w.bound():
        got = w.run(lambda s: grouping.status(s, w.project))
    assert (got.faces_total, got.faces_total_capped) == (2, True)
    assert (got.faces_unassigned, got.faces_unassigned_capped) == (2, True)


@pytest.mark.db
def test_a_status_count_that_runs_over_its_budget_is_unknown(
    world: PeopleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.db.repos import library_people_reads as reads

    w = world
    put_faces(w, [(look(0), 1)])

    async def over_budget(*_args: object) -> None:
        return None

    monkeypatch.setattr(reads, 'scalar_in_budget', over_budget)
    with w.bound():
        got = w.run(lambda s: grouping.status(s, w.project))
    assert got.faces_unassigned_unknown
    assert got.faces_total == 1


@pytest.mark.db
def test_the_grouping_status_counts_faces_and_names_the_model_and_the_last_finish(
    world: PeopleWorld,
) -> None:
    w = world
    ada = w.person()
    own = put_faces(w, [(look(0), n) for n in (1, 2, 3)])
    w.assign(own[0], ada)
    w.assign(own[1], ada, state='confirmed')
    w.edge(own[2], ada, 'face_review', 0.4)  # a question, still no person's

    def status() -> Any:
        with w.bound():
            return w.run(lambda s: grouping.status(s, w.project))

    got = status()
    assert (got.faces_total, got.faces_unassigned, got.last_run_at) == (3, 1, None)
    assert (got.faces_total_capped, got.faces_unassigned_capped, got.faces_unassigned_unknown) == (
        False,
        False,
        False,
    )
    assert got.thresholds == {'assign': 0.45, 'suggest': 0.30}
    assert got.model == w.space.space_key.rsplit('_v', 1)[0]
    w.sql(
        'INSERT INTO jobs (project_id, kind, queue, status, requested_by, max_queue_wait, '
        "finished_at) VALUES (%s, 'library_people_group', 'library', 'completed', 'test', "
        "interval '1 hour', '2026-11-20T09:00:00Z')",
        w.project,
    )
    assert status().last_run_at.startswith('2026-11-20T09:00:00')
