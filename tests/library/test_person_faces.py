"""A person's faces, the one count "forget this person" confirms (pending the wave run).

``n_faces`` counts the assigned and confirmed faces of the person and of every person merged into
it, never a suggested one; ``n_photos`` counts the distinct photos holding them.
"""

from __future__ import annotations

import pytest
from db._library_people_seed import PeopleWorld, look, new_people_world, put_faces

from src.services.face_identity.persons import PersonFaces, faces_of_person, person_chain


pytestmark = pytest.mark.db


@pytest.fixture
def w(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


def test_n_faces_counts_assigned_and_confirmed_faces_of_the_person_and_its_merged_persons(
    w: PeopleWorld,
) -> None:
    person, merged, deeper, other = (w.person() for _ in range(4))
    assigned, confirmed, suggested, of_merged, of_deeper, unassigned, others = put_faces(
        w,
        [(look(0), 1), (look(0), 2), (look(0), 3), (look(0), 4), (look(0), 1), (look(0), 5),
         (look(1), 6)],
    )  # fmt: skip
    w.assign(assigned, person)
    w.assign(confirmed, person, state='confirmed')
    w.assign(suggested, person, state='suggested')
    w.assign(of_merged, merged)
    w.assign(of_deeper, deeper, state='confirmed')
    w.assign(others, other)
    w.merge(deeper, merged)
    w.merge(merged, person)
    assert w.state(unassigned) == (None, 'unassigned')

    chain = w.run(lambda s: person_chain(s, w.project, person))
    found = w.run(lambda s: faces_of_person(s, w.project, person))
    assert chain == sorted([person, merged, deeper])
    assert found == PersonFaces(sorted([assigned, confirmed, of_merged, of_deeper]), 4, 3)


def test_a_merged_away_persons_count_is_its_own_chain(w: PeopleWorld) -> None:
    person, merged = w.person(), w.person()
    a, b = put_faces(w, [(look(0), 1), (look(0), 2)])
    w.assign(a, person)
    w.assign(b, merged)
    w.merge(merged, person)
    assert w.run(lambda s: faces_of_person(s, w.project, merged)) == PersonFaces([b], 1, 1)
    assert w.run(lambda s: person_chain(s, w.project, merged)) == [merged]
