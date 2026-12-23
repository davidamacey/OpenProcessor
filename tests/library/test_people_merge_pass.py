"""The centroid pass of the batch grouping: one person split by pose or light becomes one person again.

Offline, with the real merge and the real (exact) graph. Each face is ``a*s + b*g + c*n``: ``s`` the
identity's direction, ``g`` its group's (a pose), ``n`` the face's own. Two faces of one group are at
cosine ``a^2 + b^2``, of two groups ``a^2``, and the two groups' mean vectors at about
``a^2 / (a^2 + b^2 + c^2 / m)`` for groups of ``m`` faces. Equivalence fixtures for the rule, never a
quality claim (the floor's evidence is the note's centroid-pass section).
"""

from __future__ import annotations

import asyncio
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from itertools import count
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from db._library_people_seed import PeopleWorld, blend, look, new_people_world, put_faces

from src.db.repos import person_faces as repo
from src.db.repos.analysers import FACE_GROUPING_CONFIG
from src.db.session import async_session_factory, project_tx
from src.services.face_identity.grouping import (
    Plan,
    PlannedEdge,
    World,
    plan_people,
    run_grouping,
    successions,
)
from tests._fake_args import fake_job_context


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from sqlalchemy.ext.asyncio import AsyncSession


DIM = 128
GOOD = (0.9, 80)
PER_GROUP = 6


class Library:
    """Faces built group by group, each on its own photos unless a photo is given."""

    def __init__(self, dim: int = DIM) -> None:
        self.dim = dim
        self.rows: list[repo.FaceRow] = []
        self.vectors: list[np.ndarray] = []
        self._axis = count()
        self._photo = count(1000)

    def axis(self) -> np.ndarray:
        v = np.zeros(self.dim, np.float32)
        v[next(self._axis)] = 1.0
        return v

    def group(
        self, identity: np.ndarray, shared: float, pose: float, photos: list[int] | None = None
    ) -> list[int]:
        """``PER_GROUP`` faces: ``shared`` is ``a^2``, ``pose`` is ``b^2``, the rest is the face's own."""
        g = self.axis()
        keys = []
        for i in range(PER_GROUP):
            own = 1.0 - shared - pose
            v = np.sqrt(shared) * identity + np.sqrt(pose) * g + np.sqrt(own) * self.axis()
            key = 100 + len(self.rows)
            photo = photos[i] if photos else next(self._photo)
            self.rows.append(repo.FaceRow(key, uuid.uuid4().hex, photo, *GOOD))
            self.vectors.append((v / np.linalg.norm(v)).astype(np.float32))
            keys.append(key)
        return keys

    def world(
        self,
        *,
        anchors: dict[int, int] | None = None,
        previous: dict[int, int] | None = None,
    ) -> World:
        return World(self.rows, np.stack(self.vectors), anchors or {}, previous or {}, {}, set())


def persons(plan: Plan) -> list[set[int]]:
    """The accepted faces of each person of the plan."""
    out: defaultdict[int, set[int]] = defaultdict(set)
    for e in plan.edges:
        if e.analyser == 'face_grouping':
            key = plan.keys[e.slot]
            out[key if key is not None else -1 - e.slot].add(e.face_key)
    return sorted(out.values(), key=min)


# a^2 = 0.43, b^2 = 0.17: faces of one group at 0.60, of two groups at 0.43 (under the 0.45 floor of the
# first pass), the two groups' means at about 0.43 / (0.60 + 0.40 / 6) = 0.645.
SPLIT = (0.43, 0.17)
# a^2 = 0.31, b^2 = 0.29: the means at about 0.31 / 0.667 = 0.465, under the centroid floor.
APART = (0.31, 0.29)


def test_a_person_split_by_pose_is_one_person() -> None:
    lib = Library()
    who = lib.axis()
    front = lib.group(who, *SPLIT)
    profile = lib.group(who, *SPLIT)
    assert persons(plan_people(lib.world(), set())) == [set(front) | set(profile)]


def test_two_groups_whose_means_stay_under_the_floor_stay_two_persons() -> None:
    lib = Library()
    who = lib.axis()
    one = lib.group(who, *APART)
    two = lib.group(who, *APART)
    assert persons(plan_people(lib.world(), set())) == [set(one), set(two)]


def test_two_groups_that_share_a_photo_never_merge() -> None:
    lib = Library()
    who = lib.axis()
    front = lib.group(who, *SPLIT, photos=[1, 2, 3, 4, 5, 6])
    profile = lib.group(who, *SPLIT, photos=[6, 7, 8, 9, 10, 11])
    found = persons(plan_people(lib.world(), set()))
    assert len(found) == 2
    assert all(len(p & set(front)) == 0 or len(p & set(profile)) == 0 for p in found), found


def test_two_groups_anchored_to_two_persons_never_merge() -> None:
    lib = Library()
    who = lib.axis()
    front = lib.group(who, *SPLIT)
    profile = lib.group(who, *SPLIT)
    plan = plan_people(lib.world(anchors={front[0]: 501, profile[0]: 502}), set())
    found = persons(plan)
    assert len(found) == 2
    assert {plan.keys[e.slot] for e in plan.edges if e.face_key == front[1]} == {501}


def test_a_machine_group_joins_the_named_person_it_matches() -> None:
    lib = Library()
    who = lib.axis()
    front = lib.group(who, *SPLIT)
    profile = lib.group(who, *SPLIT)
    plan = plan_people(lib.world(anchors={front[0]: 501}), set())
    found = persons(plan)
    assert found == [set(front) | set(profile)]
    assert {plan.keys[e.slot] for e in plan.edges if e.face_key == profile[3]} == {501}


def test_the_merged_person_keeps_the_key_of_the_person_that_held_most_of_it() -> None:
    lib = Library()
    who = lib.axis()
    front = lib.group(who, *SPLIT)
    profile = lib.group(who, *SPLIT)
    previous = dict.fromkeys(front, 601) | dict.fromkeys(profile[:2], 602)
    plan = plan_people(lib.world(previous=previous), set())
    assert {plan.keys[e.slot] for e in plan.edges if e.analyser == 'face_grouping'} == {601}


# --- the job: one run writes the merged person and records the grouping digest (pending the wave run)


@pytest.fixture
def people_world(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


class _Ctx:
    def __init__(self, world: PeopleWorld) -> None:
        self.world = world

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        async with async_session_factory()() as s, project_tx(s, self.world.project):
            yield s

    async def progress(self, *_a: Any) -> None:
        return None


@pytest.mark.db
def test_a_full_run_writes_one_person_of_a_pose_split_and_records_its_digest(
    people_world: PeopleWorld,
) -> None:
    w = people_world
    lib = Library(dim=512)
    who = lib.axis()
    lib.group(who, *SPLIT)
    lib.group(who, *SPLIT)
    keys = put_faces(w, [(v, n) for n, v in enumerate(lib.vectors)])
    assert w.record.lock_key is not None

    async def go() -> dict[str, Any]:
        with w.bound():
            return await run_grouping(fake_job_context(_Ctx(w)), w.project, w.record.lock_key)

    result = asyncio.run(go())
    assert result['persons'] == 1
    assert result['grouping_config'] == FACE_GROUPING_CONFIG
    held = w.sql(
        'SELECT count(DISTINCT person_entity_key), count(*) FROM face_state '
        "WHERE face_key = ANY(%s) AND person_state = 'assigned'",
        keys,
    )
    assert held == [(1, len(keys))]


@pytest.mark.db
def test_a_person_a_growing_library_regroups_names_the_person_that_took_its_faces(
    people_world: PeopleWorld,
) -> None:
    """Three faces are a person; ten more of the same face make the group too different for the key to stay."""
    w = people_world

    def group() -> None:
        async def go() -> None:
            with w.bound():
                await run_grouping(fake_job_context(_Ctx(w)), w.project, w.record.lock_key)

        asyncio.run(go())

    def person_of(face: int) -> int:
        return w.sql('SELECT person_entity_key FROM face_state WHERE face_key = %s', face)[0][0]

    def successor(person: int) -> int | None:
        return w.sql('SELECT successor_key FROM entities WHERE entity_key = %s', person)[0][0]

    first = put_faces(w, [(blend(look(0), look(1), 0.97), n) for n in range(3)])
    group()
    before = person_of(first[0])
    assert successor(before) is None

    put_faces(w, [(blend(look(0), look(1), 0.97), n) for n in range(3, 13)])
    group()

    after = person_of(first[0])
    assert after != before
    assert (successor(before), successor(after)) == (after, None)


def test_faces_scattered_by_a_regroup_name_no_successor_and_a_person_with_faces_never_does() -> (
    None
):
    lib = Library()
    world = World(
        lib.rows, np.zeros((0, 1), np.float32), previous=dict.fromkeys(range(4), 7) | {8: 9, 10: 11}
    )
    edges = [
        PlannedEdge(f, slot, 'face_grouping', 1.0)
        for f, slot in ((0, 0), (1, 0), (2, 1), (3, 1), (8, 0), (10, 2))
    ]
    edges.append(PlannedEdge(8, 1, 'face_review', 0.4))
    plan = Plan({0: 20, 1: 21, 2: 11}, edges, [])

    assert successions(world, plan) == ({9: 20}, {20, 21, 11})
