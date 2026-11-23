"""Assignment of new faces between batch groupings, against a real PostgreSQL (pending the wave run).

A new face goes to the person whose reference faces it is nearest (R1's best cosine): from 0.45 it is
assigned, from 0.30 a question, below nothing, with no margin band; every photo of the call gets its
``face_grouping`` row ``done``; a held people lock writes nothing; two faces of one photo never join
one person; a refused, merged-away, deleted or forgetting person is never a target.
"""

from __future__ import annotations

import numpy as np
import psycopg
import pytest
from db._library_people_seed import PeopleWorld, blend, look, new_people_world, put_faces

from src.config.advisory_locks import LIBRARY_PERSON_ASSIGN
from src.services.face_identity import assignment
from src.services.face_identity.assignment import AssignOutcome, assign_new_faces


pytestmark = pytest.mark.db


@pytest.fixture
def w(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


def _person(w: PeopleWorld, axis: int, first_photo: int) -> int:
    """A person of three faces of one look, each a reference face, as a grouping run leaves it."""
    person = w.person()
    for face in put_faces(w, [(look(axis), first_photo + i) for i in range(3)]):
        w.assign(face, person)
        w.prototype(face, person)
    return person


def _assign(w: PeopleWorld, photos: list[int]) -> AssignOutcome:
    return w.run(lambda session: assign_new_faces(session, w.project, photos))


def _edges(w: PeopleWorld, face: int) -> list[tuple[int, str]]:
    return [
        (r[0], r[1])
        for r in w.sql(
            'SELECT e.entity_key, a.name FROM entity_edges e JOIN analysers a USING (analyser_id) '
            "WHERE e.subject_kind = 'face' AND e.subject_key = %s ORDER BY 1, 2",
            face,
        )
    ]


def test_the_three_bands_assign_ask_and_leave_with_no_margin_band(w: PeopleWorld) -> None:
    p, q = _person(w, 0, 100), _person(w, 1, 200)
    near_both = (0.5 * look(0) + 0.48 * look(1) + np.sqrt(1 - 0.5**2 - 0.48**2) * look(9)).astype(
        np.float32
    )
    faces = put_faces(
        w,
        [
            (blend(look(0), look(5), 0.6), 1),
            (blend(look(0), look(6), 0.35), 2),
            (blend(look(0), look(7), 0.2), 3),
            (near_both, 4),
        ],
    )
    photos = [w.photo(n) for n in (1, 2, 3, 4)]
    w.pending(photos)
    outcome = _assign(w, photos)
    assert (outcome.skipped, outcome.faces, outcome.accepted, outcome.questioned) == (
        False, 4, 2, 1,
    )  # fmt: skip
    assert [w.state(f) for f in faces] == [
        (p, 'assigned'),
        (p, 'suggested'),
        (None, 'unassigned'),
        (p, 'assigned'),
    ]
    assert _edges(w, faces[1]) == [(p, 'face_review')]
    assert _edges(w, faces[2]) == []
    assert q not in {person for person, _ in _edges(w, faces[3])}
    assert [w.ledger(ph) for ph in photos] == ['done'] * 4


def test_a_photo_with_no_face_and_one_below_every_band_each_get_their_row(w: PeopleWorld) -> None:
    _person(w, 0, 100)
    (far,) = put_faces(w, [(look(3), 2)])
    empty, below = w.photo(1), w.photo(2)
    w.pending([empty, below])
    _assign(w, [empty, below])
    assert (w.ledger(empty), w.ledger(below)) == ('done', 'done')
    assert w.state(far) == (None, 'unassigned')


def test_a_held_people_lock_writes_nothing_and_leaves_the_rows_pending(w: PeopleWorld) -> None:
    p = _person(w, 0, 100)
    (face,) = put_faces(w, [(look(0), 1)])
    photo = w.photo(1)
    w.pending([photo])
    assert w.record.lock_key is not None
    with psycopg.connect(w.pg.conninfo('super'), autocommit=True) as holder:
        holder.execute(
            'SELECT pg_advisory_lock(%s, %s)', (LIBRARY_PERSON_ASSIGN, w.record.lock_key)
        )
        outcome = _assign(w, [photo])
    assert outcome == AssignOutcome(skipped=True)
    assert (w.ledger(photo), w.state(face), _edges(w, face)) == (
        'pending',
        (None, 'unassigned'),
        [],
    )
    _assign(w, [photo])  # the lock released: the tick's next call places it
    assert w.state(face) == (p, 'assigned')


def test_two_new_faces_of_one_photo_never_join_one_person(w: PeopleWorld) -> None:
    p = _person(w, 0, 100)
    best, second = put_faces(
        w, [(blend(look(0), look(5), 0.9), 1), (blend(look(0), look(6), 0.7), 1)]
    )
    _assign(w, [w.photo(1)])
    assert w.state(best) == (p, 'assigned')
    assert w.state(second) == (None, 'unassigned')
    assert _edges(w, second) == []


def test_a_new_face_never_joins_a_person_that_holds_a_face_of_its_photo(w: PeopleWorld) -> None:
    p = _person(w, 0, 100)  # its faces are in photos 100, 101, 102
    (new,) = put_faces(w, [(blend(look(0), look(5), 0.95), 100)])
    _assign(w, [w.photo(100)])
    assert w.state(new) == (None, 'unassigned')
    assert p not in {person for person, _ in _edges(w, new)}


def test_a_refused_person_is_never_assigned(w: PeopleWorld) -> None:
    p = _person(w, 0, 100)
    (face,) = put_faces(w, [(look(0), 1)])
    w.reject(face, p)
    _assign(w, [w.photo(1)])
    assert w.state(face) == (None, 'unassigned')
    assert _edges(w, face) == []


def test_a_new_face_goes_to_the_end_of_a_merge_chain(w: PeopleWorld) -> None:
    old, end = _person(w, 0, 100), w.person()
    w.merge(old, end)
    (face,) = put_faces(w, [(look(0), 1)])
    _assign(w, [w.photo(1)])
    assert _edges(w, face) == [(end, 'face_grouping')]
    assert w.state(face) == (end, 'assigned')


def test_a_deleted_person_and_a_person_under_an_open_forget_get_no_face(w: PeopleWorld) -> None:
    gone, forgetting = _person(w, 0, 100), _person(w, 1, 200)
    w.delete_person(gone)
    w.forget(forgetting)
    faces = put_faces(w, [(look(0), 1), (look(1), 2)])
    _assign(w, [w.photo(1), w.photo(2)])
    assert [w.state(f) for f in faces] == [(None, 'unassigned')] * 2
    assert [_edges(w, f) for f in faces] == [[], []]


def test_a_face_that_has_a_person_is_left_alone(w: PeopleWorld) -> None:
    p, q = _person(w, 0, 100), _person(w, 1, 200)
    (face,) = put_faces(w, [(look(0), 1)])
    w.assign(face, q, state='confirmed')
    _assign(w, [w.photo(1)])
    assert w.state(face) == (q, 'confirmed')
    assert p not in {person for person, _ in _edges(w, face)}


@pytest.mark.parametrize('decision', ['rejected', 'moved'])
def test_a_reference_face_the_person_took_away_steers_no_new_face(
    w: PeopleWorld, decision: str
) -> None:
    p = w.person()
    *kept, taken = put_faces(w, [(look(0), 100), (look(0), 101), (look(4), 102)])
    for face in (*kept, taken):
        w.assign(face, p)
        w.prototype(face, p)
    if decision == 'rejected':
        w.reject(taken, p)
    else:  # a split: the face moved to another person
        w.claim(taken, w.person(), 'face_confirmed')
    (new,) = put_faces(w, [(look(4), 1)])  # the very look of the face taken away
    _assign(w, [w.photo(1)])
    assert p not in {person for person, _ in _edges(w, new)}
    assert w.state(new) == (None, 'unassigned')


def test_a_new_face_never_joins_a_person_already_asked_about_a_face_of_its_photo(
    w: PeopleWorld,
) -> None:
    # confirming the question would put two faces of one photo in the person
    p = _person(w, 0, 100)
    (asked,) = put_faces(w, [(blend(look(0), look(5), 0.35), 1)])
    w.assign(asked, p, state='suggested')
    (new,) = put_faces(w, [(look(0), 1)])
    _assign(w, [w.photo(1)])
    assert w.state(asked) == (p, 'suggested')
    assert w.state(new) == (None, 'unassigned')
    assert p not in {person for person, _ in _edges(w, new)}


def test_a_face_confirmed_between_the_read_and_the_lock_gets_no_machine_edge(
    w: PeopleWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a person's confirm takes no people lock: it can land after assignment read the face
    p, z = _person(w, 0, 100), w.person()
    (face,) = put_faces(w, [(look(0), 1)])
    real_lock = assignment.lock_faces

    async def confirm_then_lock(session, keys):
        w.sql(
            "UPDATE face_state SET person_entity_key = %s, person_state = 'confirmed' "
            'WHERE face_key = %s',
            z, face,
        )  # fmt: skip
        return await real_lock(session, keys)

    monkeypatch.setattr(assignment, 'lock_faces', confirm_then_lock)
    _assign(w, [w.photo(1)])
    assert _edges(w, face) == []
    assert p not in {person for person, _ in _edges(w, face)}
