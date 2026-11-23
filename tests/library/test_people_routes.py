"""The people routes' service: the list, a person's page, its faces, the review band and the isolation
of another library (pending the wave run: the ``db`` marker). A person's photo count is its
``member_count`` (ruling K4); a person with no photo is not listed but stays readable by id; a merged
person answers as the live end of its chain; a forgotten (deleted) or foreign person is 404."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from db._library_people_seed import PeopleWorld, look, new_people_world, put_faces

from src.core.exceptions import RequestRejectedError
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_people import FacesQuery, PeopleQuery
from src.services.curation.list_cursor import CursorError
from src.services.library.people import faces, listing


@pytest.fixture
def world(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


def _wire(w: PeopleWorld, person: int) -> str:
    return to_wire(w.sql('SELECT entity_id FROM entities WHERE entity_key = %s', person)[0][0])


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
    for person, photos in ((ada, (1, 2, 3)), (bea, (4, 5)), (cy, (6,))):
        for face in put_faces(w, [(look(0), n) for n in photos]):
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
    assert card.cover_url.endswith(f'/library/faces/{shown.faces[0].face_id}/thumbnail')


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
