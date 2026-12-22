"""Who is the same person: the batch grouping's plan (``plan_people``) and the decisions it reads.

The plan tests are offline: a world of faces, unit vectors and decisions goes in, the persons and
edges come out, with the real merge and the real (exact) graph. Each look is a basis direction plus
a little noise, so two faces of one look are at cosine about 0.99 and two looks at about 0; the
numbers are equivalence fixtures, never a quality claim. The tests that read the decisions from the
database are marked ``db`` (pending the wave run).
"""

from __future__ import annotations

import asyncio
import sqlite3
import uuid
from collections import defaultdict
from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from db._library_people_seed import PeopleWorld, look, new_people_world, put_faces
from fixtures.job_rows import insert_row
from psycopg.types.json import Jsonb

from src.db.repos import library_people_reads, person_faces as repo
from src.db.repos.analysers import FACE_GROUPING_CONFIG
from src.domain import person_identity as rules
from src.services.face_identity import graph, grouping
from src.services.face_identity.grouping import (
    Analysers,
    Plan,
    World,
    chunks,
    people_analysers,
    place_decisions,
    plan_people,
    read_decisions,
    read_world,
    write_chunk,
)
from tests._fake_args import fake_session


DIM = 32
GOOD = (0.9, 80)
"""det_score and longest side of a face that passes the gate."""
POOR = (0.5, 80)
"""A face below the gate's detector score: it may join a person but never forms or bridges one."""

_rng = np.random.default_rng(7)


def _look(axis: int) -> np.ndarray:
    v = np.zeros(DIM, np.float32)
    v[axis] = 1.0
    return v


def _near(v: np.ndarray) -> np.ndarray:
    x = v + 0.03 * _rng.normal(size=DIM).astype(np.float32)
    return (x / np.linalg.norm(x)).astype(np.float32)


def _unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v)).astype(np.float32)


class Faces:
    """Builds a world face by face: ``add`` gives the new face's key."""

    def __init__(self) -> None:
        self.rows: list[repo.FaceRow] = []
        self.vectors: list[np.ndarray] = []

    def add(self, vector: np.ndarray, photo: int, quality: tuple[float, int | None] = GOOD) -> int:
        key = 100 + len(self.rows)
        self.rows.append(repo.FaceRow(key, uuid.uuid4().hex, photo, quality[0], quality[1]))
        self.vectors.append(vector)
        return key

    def look(self, axis: int, photos: list[int], quality: tuple[float, int] = GOOD) -> list[int]:
        return [self.add(_near(_look(axis)), p, quality) for p in photos]

    def world(
        self,
        *,
        anchors: dict[int, int] | None = None,
        previous: dict[int, int] | None = None,
        refused: dict[int, set[int]] | None = None,
        confirmed: set[int] | None = None,
    ) -> World:
        return World(
            self.rows,
            np.stack(self.vectors),
            anchors or {},
            previous or {},
            refused or {},
            confirmed or set(),
        )


def _placed(plan: Plan) -> dict[int, tuple[int, str]]:
    """Each face's placing edge: ``(person, analyser)``, the person a key or a new slot's stand-in."""
    out: dict[int, tuple[int, str]] = {}
    for e in plan.edges:
        if e.analyser in repo.PLACING:
            assert e.face_key not in out, f'face {e.face_key} holds two placing edges'
            key = plan.keys[e.slot]
            out[e.face_key] = (key if key is not None else -1 - e.slot, e.analyser)
    return out


def _persons(plan: Plan) -> dict[int, set[int]]:
    """The accepted faces of each person of the plan."""
    out: defaultdict[int, set[int]] = defaultdict(set)
    for face, (person, analyser) in _placed(plan).items():
        if analyser == 'face_grouping':
            out[person].add(face)
    return dict(out)


def _person_of(plan: Plan, face: int) -> int | None:
    placed = _placed(plan).get(face)
    return placed[0] if placed else None


def _edges_of(plan: Plan, face: int) -> set[int | None]:
    return {plan.keys[e.slot] for e in plan.edges if e.face_key == face}


# --- the same-photo rule ---------------------------------------------------------------------------


def test_two_faces_of_one_photo_never_join_one_person_in_the_merge() -> None:
    faces = Faces()
    a = faces.look(0, [10, 11, 12, 13])
    twin = faces.add(_near(_look(0)), 10)  # the same look, in the photo of a[0]
    plan = plan_people(faces.world(), set())
    assert _person_of(plan, a[1]) is not None
    assert _person_of(plan, a[0]) != _person_of(plan, twin) or _person_of(plan, twin) is None
    by_photo = [(f.photo_key, _person_of(plan, f.face_key)) for f in plan.faces]
    held = [pair for pair in by_photo if pair[1] is not None]
    assert len(held) == len(set(held)), f'a photo holds two faces of one person: {held}'


def test_a_face_below_the_gate_never_takes_a_person_that_holds_its_photo() -> None:
    faces = Faces()
    a = faces.look(0, [10, 11, 12])
    twin = faces.add(_near(_look(0)), 10, POOR)  # scored, not merged: the choice must refuse it
    plan = plan_people(faces.world(), set())
    person = _person_of(plan, a[0])
    assert person is not None
    assert _person_of(plan, a[1]) == person
    assert _person_of(plan, twin) != person


def test_an_anchored_face_below_the_gate_keeps_its_photo_from_the_machine_members() -> None:
    faces = Faces()
    confirmed = faces.add(_near(_look(0)), 10, POOR)  # in no group: placed by its anchor
    m1, m2, m3 = faces.look(0, [10, 11, 12])
    world = faces.world(
        anchors={confirmed: 501}, previous={confirmed: 501, m1: 501, m2: 501, m3: 501}
    )
    plan = plan_people(world, set())
    assert _person_of(plan, m2) == 501
    assert _person_of(plan, m1) != 501
    assert 501 not in _edges_of(plan, m1)


def test_two_groups_of_one_person_never_hold_two_faces_of_one_photo() -> None:
    # two groups anchored to 501 that the merge kept apart because they share photo 10
    faces = Faces()
    a = faces.look(0, [10, 11, 12])
    b = faces.look(1, [10, 21, 22])
    plan = plan_people(faces.world(anchors={a[1]: 501, b[1]: 501}), set())
    assert _person_of(plan, a[1]) == _person_of(plan, b[1]) == 501
    by_photo = [(f.photo_key, _person_of(plan, f.face_key)) for f in plan.faces]
    held = [pair for pair in by_photo if pair[1] is not None]
    assert len(held) == len(set(held)), f'a photo holds two faces of one person: {held}'


# --- the gate --------------------------------------------------------------------------------------


def test_faces_below_the_gate_never_form_a_person() -> None:
    faces = Faces()
    faces.look(0, [10, 11, 12], POOR)
    faces.look(1, [20, 21])
    faces.add(_near(_look(1)), 22, POOR)  # with it, look 1 would have three faces
    faces.add(_near(_look(2)), 30, (0.95, None))  # no measured side: gated out
    plan = plan_people(faces.world(), set())
    assert plan.edges == []


def test_a_face_below_the_gate_never_bridges_two_groups_into_a_person() -> None:
    u = _look(0)
    v = _unit(0.4 * u + np.sqrt(1 - 0.4**2) * _look(1))  # cosine 0.40 to u: below the floor
    bridge = _unit(u + v)  # cosine 0.84 to both
    faces = Faces()
    faces.add(_near(u), 10)
    faces.add(_near(u), 11)
    faces.add(v, 12)
    middle = faces.add(bridge, 13, POOR)
    assert plan_people(faces.world(), set()).edges == []
    # the same faces with the bridge above the gate: one person of four (the fixture is live)
    gated_in = Faces()
    for row, vec in zip(faces.rows, faces.vectors, strict=True):
        gated_in.add(vec, row.photo_key)
    persons = _persons(plan_people(gated_in.world(), set()))
    assert [len(f) for f in persons.values()] == [4], persons
    assert middle in {f.face_key for f in faces.rows}


def test_a_face_below_the_gate_joins_the_person_it_looks_like() -> None:
    faces = Faces()
    a = faces.look(0, [10, 11, 12])
    poor = faces.add(_near(_look(0)), 13, POOR)
    plan = plan_people(faces.world(), set())
    assert _placed(plan)[poor] == (_person_of(plan, a[0]), 'face_grouping')


# --- the human decisions win -----------------------------------------------------------------------


def test_a_confirmed_face_keeps_its_person_over_the_machine_guess() -> None:
    faces = Faces()
    a = faces.look(0, [10, 11, 12, 13, 14, 15])
    b = faces.look(1, [20, 21, 22])
    previous = dict.fromkeys(a, 900) | dict.fromkeys(b, 700)
    plan = plan_people(faces.world(previous=previous, anchors={a[0]: 501}), set())
    assert set(_persons(plan)) == {501, 700}
    assert _persons(plan)[501] == set(a)
    assert 900 not in set(plan.keys.values())


def test_a_named_persons_faces_keep_its_key_when_a_machine_person_holds_more_of_them() -> None:
    faces = Faces()
    a = faces.look(0, [10, 11, 12, 13])
    named = {a[0]: 501, a[1]: 501}
    previous = {a[0]: 501, a[1]: 900, a[2]: 900, a[3]: 900}  # the machine moved a[1]
    plan = plan_people(faces.world(previous=previous, anchors=named), set())
    assert _persons(plan) == {501: set(a)}


def test_an_anchored_face_below_the_gate_keeps_its_person_when_no_group_holds_it() -> None:
    faces = Faces()
    lone = faces.add(_near(_look(3)), 10, POOR)
    plan = plan_people(faces.world(anchors={lone: 501}, previous={lone: 501}), set())
    assert _placed(plan) == {lone: (501, 'face_grouping')}


def test_a_confirmed_face_gets_no_placing_edge_so_an_undo_of_the_confirm_holds() -> None:
    # the person's claim places a confirmed face; an edge to the same person would refold it to
    # assigned after an undo, and the next run would anchor it there for good
    faces = Faces()
    a = faces.look(0, [10, 11, 12, 13])
    lone = faces.add(_near(_look(3)), 20, POOR)  # in no group
    previous, anchors, confirmed = place_decisions(
        [repo.FacePerson(a[0], 501, 'confirmed'), repo.FacePerson(lone, 502, 'confirmed')],
        {},
        set(),
        {},
        set(),
    )
    plan = plan_people(faces.world(previous=previous, anchors=anchors, confirmed=confirmed), set())
    placed = _placed(plan)
    assert a[0] not in placed
    assert lone not in placed
    assert {placed[f] for f in a[1:]} == {(501, 'face_grouping')}


def test_two_persons_never_merge_by_the_machine() -> None:
    faces = Faces()
    a = faces.look(0, [10, 11, 12, 13])
    plan = plan_people(faces.world(anchors={a[0]: 501, a[1]: 502}), set())
    assert _person_of(plan, a[0]) == 501
    assert _person_of(plan, a[1]) == 502


def test_a_split_of_a_named_person_holds_on_the_next_run() -> None:
    # the person split faces s off person 501 into person 502: a reject on 501 and a confirm on 502
    faces = Faces()
    rest = faces.look(0, [10, 11, 12])
    split = faces.look(0, [20, 21, 22])
    plan = plan_people(
        faces.world(
            anchors=dict.fromkeys(rest, 501) | dict.fromkeys(split, 502),
            previous=dict.fromkeys(rest, 501) | dict.fromkeys(split, 502),
            refused={key: {501} for key in split},
        ),
        set(),
    )
    assert _persons(plan) == {501: set(rest), 502: set(split)}


def test_a_split_off_an_unnamed_person_holds_its_reject_and_its_confirm() -> None:
    # the person split faces s off machine person 900 into 502: a person that holds a live reject
    # counts as anchored (ruling 22 Nov), so the rest stays 900 and never joins 502
    faces = Faces()
    rest = faces.look(0, [10, 11, 12])
    split = faces.look(0, [20, 21, 22])
    refused = {key: {900} for key in split}
    people = [repo.FacePerson(k, 900, 'assigned') for k in rest]
    people += [repo.FacePerson(k, 502, 'confirmed') for k in split]
    previous, anchors, _confirmed = place_decisions(people, {}, set(), refused, set())
    plan = plan_people(faces.world(previous=previous, anchors=anchors, refused=refused), set())
    for face in rest:
        assert _person_of(plan, face) == 900
    for face in split:
        assert 900 not in _edges_of(plan, face)
        assert _person_of(plan, face) in {502, None}  # its own claim places a confirmed face


@pytest.mark.parametrize('named', [True, False])
def test_a_rejected_face_is_never_added_back_to_the_person(named: bool) -> None:
    faces = Faces()
    members = faces.look(0, [10, 11, 12, 13])
    rejected = faces.add(_near(_look(0)), 14)
    plan = plan_people(
        faces.world(
            anchors=dict.fromkeys(members, 501) if named else {},
            previous=dict.fromkeys(members, 501),
            refused={rejected: {501}},
        ),
        set(),
    )
    assert _person_of(plan, members[0]) == 501
    assert 501 not in _edges_of(plan, rejected)


def test_a_rejected_face_below_the_gate_is_never_scored_to_the_person() -> None:
    faces = Faces()
    members = faces.look(0, [10, 11, 12])
    rejected = faces.add(_near(_look(0)), 14, POOR)
    plan = plan_people(
        faces.world(previous=dict.fromkeys(members, 501), refused={rejected: {501}}), set()
    )
    assert _person_of(plan, members[0]) == 501
    assert 501 not in _edges_of(plan, rejected)


def test_a_person_under_an_open_forget_gets_no_new_face() -> None:
    faces = Faces()
    members = faces.look(0, [10, 11, 12])
    new = faces.add(_near(_look(0)), 13, POOR)
    world = faces.world(previous=dict.fromkeys(members, 501), anchors={members[0]: 501})
    assert _person_of(plan_people(world, set()), new) == 501  # the fixture is live
    assert 501 not in _edges_of(plan_people(world, {501}), new)


def test_a_full_run_keeps_every_key_of_the_run_before() -> None:
    faces = Faces()
    a = faces.look(0, [10, 11, 12, 13])
    b = faces.look(1, [20, 21, 22])
    first = plan_people(faces.world(), set())
    keys = {slot: 600 + slot for slot in first.keys}  # the persons the first run made
    previous = {e.face_key: keys[e.slot] for e in first.edges if e.analyser == 'face_grouping'}
    again = plan_people(faces.world(previous=previous), set())
    assert _persons(again) == {previous[a[0]]: set(a), previous[b[0]]: set(b)}


def test_a_person_needs_three_faces() -> None:
    assert rules.MIN_PERSON_FACES == 3
    faces = Faces()
    faces.look(0, [10, 11])
    assert plan_people(faces.world(), set()).edges == []


# --- the memory bound -----------------------------------------------------------------------------


def test_a_run_past_the_edge_bound_fails_with_its_reason_before_merging(monkeypatch) -> None:
    monkeypatch.setattr(graph, 'MAX_GROUPING_EDGES', 20)
    monkeypatch.setattr(graph, 'QUERY_CHUNK', 2)  # counted per query chunk, not at the end
    faces = Faces()
    faces.look(0, list(range(10, 20)))  # one person of ten faces: 45 edges
    with pytest.raises(graph.TooManyFaceEdgesError) as raised:
        plan_people(faces.world(), set())
    assert raised.value.code == 'too_many_face_edges'
    monkeypatch.setattr(graph, 'MAX_GROUPING_EDGES', 45)
    assert len(_persons(plan_people(faces.world(), set()))) == 1


# --- the decisions as the database holds them (pending the wave run) --------------------------------


@pytest.fixture
def people_world(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


async def _decisions_and_world(w: PeopleWorld, session):
    decisions = await read_decisions(session, w.project)
    return decisions, await read_world(session, w.project, decisions)


def test_a_person_an_exclusion_rule_names_anchors_its_faces_at_its_chain_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rule names a person by its key: a regroup that gave that person's faces to a new key would
    leave the rule covering nothing, so the person is one a person acted on (as a named one)."""

    async def persons(_s: object, _p: object) -> list[repo.PersonRow]:
        return [repo.PersonRow(1, False, 2), repo.PersonRow(2, False, None)]

    async def none(_s: object, _p: object) -> set[int]:
        return set()

    async def ruled(_s: object, _p: object) -> set[int]:
        return {1}

    monkeypatch.setattr(repo, 'persons', persons)
    monkeypatch.setattr(library_people_reads, 'persons_named_by_documents', none)
    monkeypatch.setattr(repo, 'persons_under_forget', none)
    monkeypatch.setattr(repo, 'persons_named_by_rules', ruled)
    decisions = asyncio.run(read_decisions(fake_session(), uuid.UUID(int=1)))
    assert decisions.anchored_persons == {2}
    monkeypatch.setattr(repo, 'persons', lambda _s, _p: none(_s, _p))
    monkeypatch.setattr(repo, 'persons_named_by_rules', lambda _s, _p: none(_s, _p))
    assert asyncio.run(read_decisions(fake_session(), uuid.UUID(int=1))).anchored_persons == set()


def test_an_unnamed_person_a_person_acted_on_anchors_its_faces_at_its_chain_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hiding, pinning, a chosen cover or a birth date is a decision about the person: a regroup that
    moved its faces to another key would show a hidden stranger again and lose the pin."""

    class Session:
        async def execute(self, *_: object) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(entity_key=1, named=False, merged_into=None, curated=True),
                SimpleNamespace(entity_key=2, named=False, merged_into=None, curated=False),
            ]

    async def none(_s: object, _p: object) -> set[int]:
        return set()

    monkeypatch.setattr(library_people_reads, 'persons_named_by_documents', none)
    monkeypatch.setattr(repo, 'persons_under_forget', none)
    monkeypatch.setattr(repo, 'persons_named_by_rules', none)
    decisions = asyncio.run(read_decisions(fake_session(Session()), uuid.UUID(int=1)))
    assert decisions.anchored_persons == {1}


_LINK = (
    'INSERT INTO person_links (project_id, person_entity_key, other_project_id, '
    'other_person_entity_id, state, decided_at) '
    "SELECT project_id, entity_key, project_id, gen_random_uuid(), '{state}', {decided} "
    'FROM entity_state WHERE entity_key = %s'
)
_ACTS: dict[str, tuple[str, ...]] = {
    'hidden': ('UPDATE entity_state SET hidden = true WHERE entity_key = %s',),
    'covered': (
        (
            'UPDATE entity_state SET cover_photo_key = (SELECT f.photo_key FROM face_state fs '
            'JOIN faces f ON f.face_key = fs.face_key WHERE fs.person_entity_key = entity_state.entity_key '
            'LIMIT 1) WHERE entity_key = %s'
        ),
    ),
    'pinned': (
        (
            'INSERT INTO person_details (entity_key, project_id, pinned_at) '
            'SELECT entity_key, project_id, now() FROM entity_state WHERE entity_key = %s'
        ),
    ),
    'birth-dated': (
        (
            'INSERT INTO person_details (entity_key, project_id, birth_month, birth_day) '
            'SELECT entity_key, project_id, 5, 17 FROM entity_state WHERE entity_key = %s'
        ),
    ),
    'never-shared': (
        (
            'INSERT INTO person_share_optouts (project_id, person_entity_key) '
            'SELECT project_id, entity_key FROM entity_state WHERE entity_key = %s'
        ),
    ),
    'link-accepted': (_LINK.format(state='accepted', decided='now()'),),
    'link-declined': (_LINK.format(state='refused', decided='now()'),),
    'birthday-linked': (
        (
            'INSERT INTO calendar_accounts (project_id, provider, display_name, status) '
            "SELECT project_id, 'ics_file', 'a', 'active' FROM entity_state WHERE entity_key = %s"
        ),
        (
            'INSERT INTO calendar_sources (project_id, account_key, external_id, title, time_zone) '
            "SELECT a.project_id, a.account_key, 'c', 't', 'UTC' FROM calendar_accounts a "
            'JOIN entity_state es ON es.project_id = a.project_id WHERE es.entity_key = %s'
        ),
        (
            'INSERT INTO calendar_events (project_id, source_key, external_id, summary, start_date, '
            'time_zone, event_type, status, visibility, updated_at, person_entity_key) '
            "SELECT s.project_id, s.source_key, 'b', 'x', '2026-05-17', 'UTC', 'birthday', 'confirmed', "
            "'default', now(), es.entity_key FROM calendar_sources s "
            'JOIN entity_state es ON es.project_id = s.project_id WHERE es.entity_key = %s'
        ),
    ),
}

_PERSON_TABLES = (
    (
        'CREATE TABLE entity_state (entity_key INTEGER PRIMARY KEY, project_id TEXT, kind TEXT, '
        'name TEXT, merged_into INTEGER, hidden INTEGER DEFAULT 0, cover_photo_key INTEGER)'
    ),
    'CREATE TABLE faces (face_key INTEGER PRIMARY KEY, photo_key INTEGER)',
    'CREATE TABLE face_state (face_key INTEGER PRIMARY KEY, person_entity_key INTEGER)',
    (
        'CREATE TABLE person_details (entity_key INTEGER PRIMARY KEY, project_id TEXT, '
        'pinned_at TEXT, birth_month INTEGER, birth_day INTEGER)'
    ),
    'CREATE TABLE person_share_optouts (project_id TEXT, person_entity_key INTEGER)',
    (
        'CREATE TABLE person_links (project_id TEXT, person_entity_key INTEGER, other_project_id TEXT, '
        'other_person_entity_id TEXT, state TEXT, decided_at TEXT)'
    ),
    (
        'CREATE TABLE calendar_accounts (account_key INTEGER PRIMARY KEY, project_id TEXT, '
        'provider TEXT, display_name TEXT, status TEXT)'
    ),
    (
        'CREATE TABLE calendar_sources (source_key INTEGER PRIMARY KEY, project_id TEXT, '
        'account_key INTEGER, external_id TEXT, title TEXT, time_zone TEXT)'
    ),
    (
        'CREATE TABLE calendar_events (project_id TEXT, source_key INTEGER, external_id TEXT, '
        'summary TEXT, start_date TEXT, time_zone TEXT, event_type TEXT, status TEXT, '
        'visibility TEXT, updated_at TEXT, person_entity_key INTEGER)'
    ),
)


def _curated_after(*statements: str) -> set[int]:
    """Run the statements on person 1 of two unnamed persons, then the repository's own person
    read (plain SQL, so SQLite answers it): the persons it says a person acted on."""
    db = sqlite3.connect(':memory:')
    db.create_function('now', 0, lambda: '2026-05-17')
    db.create_function('gen_random_uuid', 0, lambda: uuid.uuid4().hex)
    for table in _PERSON_TABLES:
        db.execute(table)
    db.executemany(
        "INSERT INTO entity_state (entity_key, project_id, kind) VALUES (?, 'p', 'person')",
        [(1,), (2,)],
    )
    db.execute('INSERT INTO faces VALUES (1, 7)')
    db.execute('INSERT INTO face_state VALUES (1, 1)')
    for statement in statements:
        db.execute(statement.replace('%s', '?'), (1,))
    rows = db.execute(repo._PERSONS.text, {'p': 'p'}).fetchall()
    db.close()
    return {key for key, _named, _merged, curated in rows if curated}


@pytest.mark.parametrize('act', sorted(_ACTS))
def test_the_person_read_counts_every_act_of_a_person_on_an_unnamed_person(act: str) -> None:
    """Each act names the person by key, so a regroup that moved its faces would drop it: a
    never-share mark would no longer keep the person out of shares."""
    assert _curated_after(*_ACTS[act]) == {1}


def test_a_proposed_link_nobody_decided_is_no_act_of_a_person() -> None:
    assert _curated_after(_LINK.format(state='proposed', decided='NULL')) == set()


# A saved document names a person by wire id; these build one inside the statement that selects the
# person's row. ``::jsonb`` and ``::text`` are PostgreSQL's, taken out for SQLite.
_ID_SQL = "' || entity_id::text || '"
_RULE = (
    '{"match": "all", "rules": [{"field": "person", "op": "contains_all", "value": ["'
    + _ID_SQL
    + '"]}]}'
)
_PRINT_SOURCE = '{"selection": {"filter": {"person_any": ["' + _ID_SQL + '"]}}}'


def _smart_album(state: str) -> str:
    return (
        'INSERT INTO smart_albums (project_id, title, kind, rule, rule_version, revision, state) '
        f"SELECT project_id, 'a', 'smart_album', ('{_RULE}')::jsonb, 1, 1, '{state}' "
        'FROM entities WHERE entity_key = %s'
    )


_DOCUMENT_ACTS: dict[str, tuple[str, ...]] = {
    'named-by-saved-album': (_smart_album('saved'),),
    'named-by-print-source': (
        (
            'INSERT INTO print_documents (project_id, kind, title, source_kind, source_body, '
            'profile_id, page_size_id, options, layout, state, n_photos) '
            f"SELECT project_id, 'book', 't', 'selection', ('{_PRINT_SOURCE}')::jsonb, 'p', 's', "
            "'{}'::jsonb, '{}'::jsonb, 'draft', 1 FROM entities WHERE entity_key = %s"
        ),
    ),
    'named-by-automation': (
        (
            'INSERT INTO config_documents (project_id, kind, name, current_revision, updated_by) '
            "SELECT project_id, 'library_automation', 'r' || entity_key::text, 1, 't' "
            'FROM entities WHERE entity_key = %s'
        ),
        (
            'INSERT INTO config_revisions (config_id, revision, body, body_sha256, created_by) '
            f'SELECT d.id, 1, (\'{{"filter": {_RULE.replace("entity_id", "e.entity_id")}}}\')::jsonb, '
            "'x', 't' FROM entities e JOIN config_documents d ON d.project_id = e.project_id "
            "AND d.name = 'r' || e.entity_key::text WHERE e.entity_key = %s"
        ),
    ),
}

_DOCUMENT_TABLES = (
    'CREATE TABLE entities (entity_key INTEGER PRIMARY KEY, project_id TEXT, entity_id TEXT)',
    (
        'CREATE TABLE smart_albums (project_id TEXT, title TEXT, kind TEXT, rule TEXT, '
        'rule_version INTEGER, revision INTEGER, state TEXT)'
    ),
    (
        'CREATE TABLE print_documents (project_id TEXT, kind TEXT, title TEXT, source_kind TEXT, '
        'source_body TEXT, profile_id TEXT, page_size_id TEXT, options TEXT, layout TEXT, state TEXT, '
        'n_photos INTEGER)'
    ),
    (
        'CREATE TABLE config_documents (id INTEGER PRIMARY KEY, project_id TEXT, kind TEXT, name TEXT, '
        'current_revision INTEGER, updated_by TEXT)'
    ),
    (
        'CREATE TABLE config_revisions (config_id INTEGER, revision INTEGER, body TEXT, '
        'body_sha256 TEXT, created_by TEXT)'
    ),
)


def _anchored_after(monkeypatch: pytest.MonkeyPatch, *statements: str) -> set[int]:
    """Write the document for person 1 of two unnamed persons, then read the decisions, the
    repository's own document statement answered by SQLite: the persons a regroup keeps."""
    db = sqlite3.connect(':memory:')
    for table in _DOCUMENT_TABLES:
        db.execute(table)
    ids = {uuid.UUID(int=key): key for key in (1, 2)}
    db.executemany(
        "INSERT INTO entities VALUES (?, 'p', ?)", [(key, str(i)) for i, key in ids.items()]
    )
    for statement in statements:
        plain = statement.replace('::jsonb', '').replace('::text', '').replace('%s', '?')
        db.execute(plain, (1,))

    class Session:
        async def execute(self, statement: Any, _params: object) -> list[SimpleNamespace]:
            rows = db.execute(statement.text, {'p': 'p'}).fetchall()
            return [SimpleNamespace(body=body) for (body,) in rows]

    async def persons(_s: object, _p: object) -> list[repo.PersonRow]:
        return [repo.PersonRow(key, False, None) for key in ids.values()]

    async def none(_s: object, _p: object) -> set[int]:
        return set()

    async def end_keys(_s: object, _p: object, given: Iterable[uuid.UUID]) -> dict[Any, int | None]:
        return {i: ids.get(i) for i in given}

    monkeypatch.setattr(repo, 'persons', persons)
    monkeypatch.setattr(repo, 'persons_under_forget', none)
    monkeypatch.setattr(repo, 'persons_named_by_rules', none)
    monkeypatch.setattr(library_people_reads, 'person_end_keys', end_keys)
    decisions = asyncio.run(read_decisions(fake_session(Session()), uuid.UUID(int=1)))
    db.close()
    return decisions.anchored_persons


@pytest.mark.parametrize('act', sorted(_DOCUMENT_ACTS))
def test_a_person_a_saved_document_names_anchors_its_faces(
    monkeypatch: pytest.MonkeyPatch, act: str
) -> None:
    """The document names the person by id: a regroup that moved its faces would leave the album,
    the rule or the print finding nothing."""
    assert _anchored_after(monkeypatch, *_DOCUMENT_ACTS[act]) == {1}


def test_an_album_only_suggested_is_no_act_of_a_person(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _anchored_after(monkeypatch, _smart_album('suggested')) == set()


@pytest.mark.db
@pytest.mark.parametrize('act', sorted(_ACTS | _DOCUMENT_ACTS))
def test_a_regroup_keeps_an_unnamed_person_a_person_acted_on(
    people_world: PeopleWorld, act: str
) -> None:
    """A small person joined to a larger one: without the anchor its faces would move to the larger
    person's key (3 of 11 faces is below the overlap that keeps a key)."""
    w = people_world
    small, large = w.person(), w.person()
    held = put_faces(w, [(look(0), n) for n in (1, 2, 3)])
    for face in held:
        w.assign(face, small)
    for face in put_faces(w, [(look(0), n) for n in range(4, 12)]):
        w.assign(face, large)
    for statement in (_ACTS | _DOCUMENT_ACTS)[act]:
        w.sql(statement, small)
    plan, analysers = w.run(lambda s: _plan(w, s))
    _write(w, plan, analysers)
    assert [w.state(f) for f in held] == [(small, 'assigned')] * 3


@pytest.mark.db
def test_a_regroup_keeps_the_key_of_a_person_a_rule_names(people_world: PeopleWorld) -> None:
    w = people_world
    ruled = w.person()
    faces = put_faces(w, [(look(0), 1), (look(0), 2), (look(0), 3)])
    for face in faces:
        w.assign(face, ruled)
    w.sql(
        'INSERT INTO exclusion_rules (project_id, subject_kind, subject, level, revision) '
        "VALUES (%s, 'person', jsonb_build_object('entity_key', %s::bigint), 'hide', 1)",
        w.project, ruled,
    )  # fmt: skip
    decisions, world = w.run(lambda s: _decisions_and_world(w, s))
    assert ruled in decisions.anchored_persons
    assert world.anchors == dict.fromkeys(faces, ruled)


@pytest.mark.db
def test_merge_chains_end_at_the_live_person_and_named_persons_anchor(
    people_world: PeopleWorld,
) -> None:
    w = people_world
    first, second, end, named = (w.person() for _ in range(4))
    w.merge(first, second)
    w.merge(second, end)
    w.name(named, 'Ada')
    faces = put_faces(w, [(look(0), 1), (look(0), 2), (look(1), 3)])
    w.assign(faces[0], first)
    w.assign(faces[1], named)
    w.assign(faces[2], end, state='suggested')
    decisions, world = w.run(lambda s: _decisions_and_world(w, s))
    assert decisions.merged == {first: second, second: end}
    assert decisions.anchored_persons == {end, named}
    assert world.anchors == {faces[0]: end, faces[1]: named}
    assert world.previous == {faces[0]: end, faces[1]: named}


@pytest.mark.db
def test_a_person_under_an_open_forget_is_closed_and_its_faces_left_out(
    people_world: PeopleWorld,
) -> None:
    w = people_world
    person, kept = w.person(), w.person()
    faces = put_faces(w, [(look(0), 1), (look(1), 2)])
    w.assign(faces[0], person)
    w.assign(faces[1], kept)
    w.forget(person)
    decisions, world = w.run(lambda s: _decisions_and_world(w, s))
    assert decisions.closed == {person}
    assert [f.face_key for f in world.faces] == [faces[1]]


@pytest.mark.db
def test_the_world_records_the_highest_face_key_it_read_even_of_a_forgetting_person(
    people_world: PeopleWorld,
) -> None:
    w = people_world
    person = w.person()
    faces = put_faces(w, [(look(0), 1), (look(1), 2)])
    w.assign(faces[1], person)
    w.forget(person)
    _decisions, world = w.run(lambda s: _decisions_and_world(w, s))
    assert [f.face_key for f in world.faces] == [faces[0]]
    assert world.through == max(faces), 'the next run counts the faces above this key'


@pytest.mark.db
def test_the_last_full_run_mark_is_the_newest_finished_runs_and_none_before_one(
    people_world: PeopleWorld,
) -> None:
    w = people_world

    def mark() -> int | None:
        return w.run(lambda s: repo.last_full_run_mark(s, w.project, 'library_people_group'))

    assert mark() is None
    insert_row(w.pg, w.project, 'failed', 'library_people_group')
    insert_row(w.pg, w.project, 'running', 'library_people_assign')
    assert mark() is None, 'a failed run, or another kind, is not a full run'
    insert_row(w.pg, w.project, 'completed', 'library_people_group', result=Jsonb({'faces': 3}))
    assert mark() == 0, 'a run from before the mark counts every face as new'
    insert_row(
        w.pg, w.project, 'completed', 'library_people_group', result=Jsonb({'face_key_max': 41})
    )
    assert mark() == 41


@pytest.mark.db
def test_the_last_full_run_carries_the_grouping_digest_it_recorded(
    people_world: PeopleWorld,
) -> None:
    w = people_world

    def last() -> repo.FullRun | None:
        return w.run(lambda s: repo.last_full_run(s, w.project, 'library_people_group'))

    assert last() is None
    insert_row(
        w.pg, w.project, 'completed', 'library_people_group', result=Jsonb({'face_key_max': 7})
    )
    assert last() == repo.FullRun(7, None), 'a run from before the digest records none'
    result = {'face_key_max': 9, 'grouping_config': FACE_GROUPING_CONFIG}
    insert_row(w.pg, w.project, 'completed', 'library_people_group', result=Jsonb(result))
    assert last() == repo.FullRun(9, FACE_GROUPING_CONFIG)


@pytest.mark.db
def test_unheld_faces_since_counts_faces_above_the_mark_that_no_person_holds(
    people_world: PeopleWorld,
) -> None:
    w = people_world
    person = w.person()
    faces = put_faces(w, [(look(0), 1), (look(1), 2), (look(2), 3), (look(3), 4)])
    w.assign(faces[1], person)
    w.assign(faces[2], person, state='suggested')

    def unheld(mark: int, cap: int = 100) -> int:
        return w.run(lambda s: repo.unheld_faces_since(s, w.project, mark, cap=cap))

    assert unheld(faces[0]) == 2, 'the held face and the one at the mark do not count'
    assert unheld(faces[0], cap=1) == 1
    assert unheld(faces[3]) == 0


@pytest.mark.db
def test_a_refusal_is_read_at_the_end_of_the_persons_merge_chain(
    people_world: PeopleWorld,
) -> None:
    w = people_world
    old, end = w.person(), w.person()
    (face,) = put_faces(w, [(look(0), 1)])
    w.reject(face, old)
    w.merge(old, end)
    _decisions, world = w.run(lambda s: _decisions_and_world(w, s))
    assert world.refused == {face: {end}}


@pytest.mark.db
def test_a_machine_person_a_face_was_rejected_from_anchors_its_other_faces(
    people_world: PeopleWorld,
) -> None:
    w = people_world
    machine, other = w.person(), w.person()
    rest, split = put_faces(w, [(look(0), 1), (look(0), 2)])
    w.assign(rest, machine)
    w.assign(split, machine)
    w.reject(split, machine)
    w.claim(split, other, 'face_confirmed')
    _decisions, world = w.run(lambda s: _decisions_and_world(w, s))
    assert world.anchors == {rest: machine, split: other}


# --- the writes of a run, against a real PostgreSQL (pending the wave run) ---------------------------


async def _plan(w: PeopleWorld, session) -> tuple[Plan, Analysers]:
    decisions, world = await _decisions_and_world(w, session)
    return plan_people(world, decisions.closed), await people_analysers(session)


def _write(w: PeopleWorld, plan: Plan, analysers: Analysers) -> None:
    assert w.record.lock_key is not None
    lock_key = w.record.lock_key
    for chunk in chunks(plan.faces):
        w.run(lambda s, c=chunk: write_chunk(s, w.project, lock_key, plan, c, analysers))


def _edge_persons(w: PeopleWorld, face: int) -> set[int]:
    rows = w.sql(
        "SELECT entity_key FROM entity_edges WHERE subject_kind = 'face' AND subject_key = %s", face
    )
    return {r[0] for r in rows}


def _a_person_and_a_new_face(w: PeopleWorld) -> tuple[int, list[int], int, Plan, Analysers]:
    """A machine person of three faces and a new face of the same look, planned into it."""
    person = w.person()
    members = put_faces(w, [(look(0), n) for n in (1, 2, 3)])
    for face in members:
        w.assign(face, person)
    (new,) = put_faces(w, [(look(0), 4)])
    plan, analysers = w.run(lambda s: _plan(w, s))
    assert any(e.face_key == new and plan.keys[e.slot] == person for e in plan.edges)
    return person, members, new, plan, analysers


@pytest.mark.db
@pytest.mark.parametrize('gone', ['forget', 'deleted'])
def test_a_forget_or_delete_after_the_read_gets_no_face_from_the_write(
    people_world: PeopleWorld, gone: str
) -> None:
    w = people_world
    person, members, new, plan, analysers = _a_person_and_a_new_face(w)
    if gone == 'forget':
        w.forget(person)
    else:
        w.delete_person(person)
    _write(w, plan, analysers)
    assert person not in _edge_persons(w, new)
    assert w.state(new) == (None, 'unassigned')
    if gone == 'forget':  # the forgetting person's faces are left as they were
        assert [w.state(f) for f in members] == [(person, 'assigned')] * 3


@pytest.mark.db
def test_the_first_run_makes_its_new_persons_with_one_statement_a_table(
    people_world: PeopleWorld,
) -> None:
    from sqlalchemy import event
    from sqlalchemy.engine import Engine

    w = people_world
    for axis in range(4):  # four looks of three faces: four new persons, one chunk
        put_faces(w, [(look(axis), 10 * axis + n) for n in (1, 2, 3)])
    plan, analysers = w.run(lambda s: _plan(w, s))
    assert sum(v is None for v in plan.keys.values()) == 4
    inserts: list[str] = []

    def capture(_conn: object, _cursor: object, statement: str, *_: object) -> None:
        head = statement.lstrip().upper()
        if head.startswith(('INSERT INTO ENTITIES', 'INSERT INTO ENTITY_STATE')):
            inserts.append(' '.join(head.split()[:3]))

    event.listen(Engine, 'before_cursor_execute', capture)
    try:
        _write(w, plan, analysers)
    finally:
        event.remove(Engine, 'before_cursor_execute', capture)

    assert sorted(inserts) == ['INSERT INTO ENTITIES', 'INSERT INTO ENTITY_STATE']
    made = w.sql(
        "SELECT count(*) FROM entities WHERE kind = 'person' AND entity_key = ANY(%s)",
        list(plan.keys.values()),
    )
    assert made[0][0] == 4
    assert all(key is not None for key in plan.keys.values())
    assert len(set(plan.keys.values())) == 4, 'each slot got its own person'


@pytest.mark.db
def test_a_face_erased_after_the_read_gets_no_edge(people_world: PeopleWorld) -> None:
    w = people_world
    _person, _members, new, plan, analysers = _a_person_and_a_new_face(w)
    w.sql('DELETE FROM faces WHERE face_key = %s', new)
    _write(w, plan, analysers)
    assert _edge_persons(w, new) == set()


@pytest.mark.db
def test_a_library_past_the_face_bound_fails_before_any_vector_is_read(
    people_world: PeopleWorld, monkeypatch
) -> None:
    w = people_world
    put_faces(w, [(look(0), 1), (look(1), 2)])
    monkeypatch.setattr(graph, 'MAX_GROUPING_FACES', 1)

    async def no_vectors(*_args: object) -> None:
        raise AssertionError('the vectors were read past the bound')

    monkeypatch.setattr(grouping, 'face_vectors', no_vectors)
    with pytest.raises(graph.TooManyFacesError) as raised:
        w.run(lambda s: _decisions_and_world(w, s))
    assert raised.value.code == 'too_many_faces'


@pytest.mark.db
def test_a_merge_reverted_after_a_run_gives_the_person_its_faces_back(
    people_world: PeopleWorld,
) -> None:
    # a run reads chains from the current state and keeps each face's edge on the person it names,
    # so withdrawing the merge refolds the faces to their own person
    w = people_world
    ada, bea = w.person(), w.person()
    w.name(ada, 'Ada')
    w.name(bea, 'Bea')
    of_ada = put_faces(w, [(look(0), n) for n in (1, 2, 3)])
    of_bea = put_faces(w, [(look(1), n) for n in (4, 5, 6)])
    for face in of_ada:
        w.assign(face, ada)
    for face in of_bea:
        w.assign(face, bea)
    w.merge(ada, bea)
    w.fold(of_ada)
    plan, analysers = w.run(lambda s: _plan(w, s))
    _write(w, plan, analysers)
    assert [w.state(f) for f in of_ada] == [(bea, 'assigned')] * 3
    w.sql('UPDATE entity_state SET merged_into = NULL WHERE entity_key = %s', ada)
    w.fold(of_ada)
    assert [w.state(f) for f in of_ada] == [(ada, 'assigned')] * 3
    assert [w.state(f) for f in of_bea] == [(bea, 'assigned')] * 3


@pytest.mark.db
def test_a_face_confirmed_after_the_read_keeps_its_edges_through_the_write(
    people_world: PeopleWorld,
) -> None:
    # F is the machine's in X and planned into Y; a person confirms F into Z mid-run: the write
    # must not move F's machine edge, so an undo of the confirm gives F back to X
    w = people_world
    x, y, z = w.person(), w.person(), w.person()
    of_y = put_faces(w, [(look(0), n) for n in (1, 2, 3)])
    for face in of_y:
        w.assign(face, y)
    (f,) = put_faces(w, [(look(0), 4)])
    w.assign(f, x)
    plan, analysers = w.run(lambda s: _plan(w, s))
    assert any(e.face_key == f and plan.keys[e.slot] == y for e in plan.edges)
    w.claim(f, z, 'face_confirmed')
    _write(w, plan, analysers)
    assert w.state(f) == (z, 'confirmed')
    assert _edge_persons(w, f) == {x}
