"""A person's ``member_count`` is its photo count (ruling K4): the number of distinct photos holding
a face ``face_state`` gives it as ``assigned`` or ``confirmed``, whatever moved the faces: a grouping
write, a merge, the undo of a merge, a recount of the project. Pending the wave run (``db`` marker)."""

from __future__ import annotations

import uuid

import pytest
from db._library_people_seed import PeopleWorld, look, new_people_world, put_faces
from sqlalchemy import text

from src.db.repos.entities import lock_entities
from src.db.repos.gallery_state import delete_photo_memberships, rebuild_person_counts
from src.domain.claim_builders import withdraw_claim
from src.domain.claim_builders_entity import entity_merged
from src.services.record.apply import GalleryScope, apply_gallery


_GROUP_BY = (
    'SELECT person_entity_key, count(DISTINCT f.photo_key) FROM face_state fs '
    'JOIN faces f ON f.face_key = fs.face_key '
    "WHERE fs.person_entity_key IS NOT NULL AND fs.person_state IN ('assigned', 'confirmed') "
    'GROUP BY 1'
)


@pytest.fixture
def world(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


def _counts(w: PeopleWorld) -> dict[int, int]:
    return dict(w.sql("SELECT entity_key, member_count FROM entity_state WHERE kind = 'person'"))


def _expected(w: PeopleWorld, persons: list[int]) -> dict[int, int]:
    grouped = dict(w.sql(_GROUP_BY))
    return {p: int(grouped.get(p, 0)) for p in persons}


def _is_group_by(w: PeopleWorld, persons: list[int]) -> None:
    assert {p: n for p, n in _counts(w).items() if p in persons} == _expected(w, persons)


def _merge(w: PeopleWorld, person: int, into: int) -> int:
    """A person's merge claim through the gallery's fold: the claim id, to withdraw."""
    (into_id,) = w.sql('SELECT entity_id FROM entities WHERE entity_key = %s', into)[0]

    async def go(session):
        await lock_entities(session, [person])
        done = await apply_gallery(
            session,
            w.project,
            claims=[entity_merged(person, into_entity_id=uuid.UUID(str(into_id)), op_id=None)],
            scope=GalleryScope(entities=(person,)),
        )
        return done.appended[0]

    return w.run(go)


def _unmerge(w: PeopleWorld, person: int, claim_id: int) -> None:
    async def go(session):
        await lock_entities(session, [person])
        await apply_gallery(
            session,
            w.project,
            claims=[withdraw_claim(claim_id, op_id=None)],
            scope=GalleryScope(entities=(person,)),
        )

    w.run(go)


@pytest.mark.db
def test_the_count_is_the_distinct_photos_of_the_owned_faces(world: PeopleWorld) -> None:
    w = world
    ada, bea = w.person(), w.person()
    faces = put_faces(w, [(look(0), 1), (look(0), 1), (look(0), 2), (look(1), 3), (look(1), 4)])
    for f in faces[:3]:
        w.assign(f, ada)  # two faces of photo 1: one photo
    w.assign(faces[3], bea, state='confirmed')
    w.assign(faces[4], bea, state='suggested')  # a question, not the person's
    assert _counts(w)[ada] == 2
    assert _counts(w)[bea] == 1
    _is_group_by(w, [ada, bea])


@pytest.mark.db
def test_a_regroup_moves_the_count_with_the_faces(world: PeopleWorld) -> None:
    w = world
    ada, bea = w.person(), w.person()
    faces = put_faces(w, [(look(0), n) for n in (1, 2, 3)])
    for f in faces:
        w.assign(f, ada)
    w.sql('DELETE FROM entity_edges WHERE subject_key = %s', faces[0])
    w.assign(faces[0], bea)
    w.fold(faces[1:])
    assert (_counts(w)[ada], _counts(w)[bea]) == (2, 1)
    w.reject(faces[1], ada)  # a person's no takes the face away
    assert _counts(w)[ada] == 1
    _is_group_by(w, [ada, bea])


@pytest.mark.db
def test_a_merge_its_undo_and_a_recount_all_agree_with_group_by(world: PeopleWorld) -> None:
    w = world
    ada, bea, cy = w.person(), w.person(), w.person()
    faces = put_faces(w, [(look(0), n) for n in (1, 2, 3, 4, 5)])
    for f in faces[:2]:
        w.assign(f, ada)
    for f in faces[2:4]:
        w.assign(f, bea)
    w.assign(faces[4], cy, state='confirmed')
    persons = [ada, bea, cy]

    claim = _merge(w, ada, bea)
    assert _counts(w)[bea] == 4
    assert _counts(w)[ada] == 0
    _is_group_by(w, persons)

    second = _merge(w, bea, cy)  # a chain: every face names its end
    assert _counts(w)[cy] == 5
    _is_group_by(w, persons)

    _unmerge(w, bea, second)
    assert _counts(w)[cy] == 1
    assert _counts(w)[bea] == 4
    _is_group_by(w, persons)

    _unmerge(w, ada, claim)
    assert (_counts(w)[ada], _counts(w)[bea]) == (2, 2)
    _is_group_by(w, persons)

    w.sql("UPDATE entity_state SET member_count = 7 WHERE kind = 'person'")
    assert w.run(lambda s: rebuild_person_counts(s, w.project)) == 3
    _is_group_by(w, persons)
    assert (
        w.run(lambda s: rebuild_person_counts(s, w.project)) == 0
    )  # a right count is not rewritten


@pytest.mark.db
def test_erasing_photos_takes_their_faces_out_of_the_count(world: PeopleWorld) -> None:
    w = world
    ada = w.person()
    faces = put_faces(w, [(look(0), n) for n in (1, 2, 3)])
    for f in faces:
        w.assign(f, ada)
    photos = [w.photo(1), w.photo(2)]

    async def erase(session):
        await delete_photo_memberships(session, w.project, photos)
        await session.execute(
            text('DELETE FROM photos WHERE photo_key = ANY(:k)'),
            {'k': photos},
        )

    w.run(erase)
    assert _counts(w)[ada] == 1
    _is_group_by(w, [ada])
