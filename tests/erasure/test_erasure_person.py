"""Step 4 of lane ER-a: the subject ``person`` (a person and every person merged into it).

Database tests (``-m db``): a library with persons A, B (merged into A) and C, faces in every person
state, the claims and operations of a person's acts, a machine edge and a smart album whose rule names
A. Erasing A removes A and B with their assigned and confirmed faces, detaches the suggested face,
deletes the person operations and turns the rule's clause into ``forgotten``; C, its operation and the
photos stay. With ``keep_faces`` every face stays and folds to ``unassigned``.
"""

from __future__ import annotations

import asyncio
import json
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.domain.derived_keys import box_id
from src.services.erasure import files, runner


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))

TIMEOUT_S = 120
BOX = [0.1, 0.2, 0.3, 0.4]
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.fixture
def front(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    client.forget_derived = AsyncMock(return_value=1)
    client.forget_originals = AsyncMock(return_value=1)
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: client)
    return client


@dataclass(frozen=True)
class World:
    project: uuid.UUID
    photos: list[int]
    persons: dict[str, int]  # A, B (merged into A), C
    person_ids: dict[str, uuid.UUID]
    faces: dict[str, int]  # confirmed_a, assigned_b, suggested_a, assigned_c
    face_ids: dict[str, uuid.UUID]
    image_ids: dict[int, uuid.UUID]
    ops: dict[str, uuid.UUID]  # face_confirm_a, person_edit_b, person_edit_c
    album: int


def _seed(pg: Any, project: uuid.UUID, photos: list[int]) -> World:
    import psycopg
    from _storage_seed import analyser

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        detector = analyser(conn, 'face_detector', 'scrfd')
        grouper = analyser(conn, 'score', 'person-grouper')
        persons, person_ids = {}, {}
        for name in ('A', 'B', 'C'):
            ((key, wire),) = conn.execute(
                "INSERT INTO entities (project_id, kind) VALUES (%s, 'person') "
                'RETURNING entity_key, entity_id',
                (project,),
            ).fetchall()
            persons[name], person_ids[name] = key, wire
        for name in ('A', 'B', 'C'):
            conn.execute(
                'INSERT INTO entity_state (entity_key, project_id, kind, name, merged_into, state, '
                "revision, updated_at) VALUES (%s, %s, 'person', %s, %s, 'active', 1, now())",
                (persons[name], project, f'name-{name}', persons['A'] if name == 'B' else None),
            )
        faces, face_ids = {}, {}
        placed = (
            ('confirmed_a', 0, 'A', 'confirmed'),
            ('assigned_b', 1, 'B', 'assigned'),
            ('suggested_a', 2, 'A', 'suggested'),
            ('assigned_c', 2, 'C', 'assigned'),
        )
        for face, photo, person, state in placed:
            ((key, wire),) = conn.execute(
                'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, '
                "det_score) VALUES (%s, %s, %s, %s, %s::real[], '{0,0,0,0,0,0,0,0,0,0}', 0.9) "
                'RETURNING face_key, face_id',
                (project, photos[photo], uuid.uuid4(), detector, BOX),
            ).fetchall()
            faces[face], face_ids[face] = key, wire
            conn.execute(
                'INSERT INTO face_state (face_key, project_id, person_entity_key, person_state) '
                'VALUES (%s, %s, %s, %s)',
                (key, project, persons[person], state),
            )
        conn.execute(
            'INSERT INTO entity_edges (entity_key, project_id, subject_kind, subject_key, '
            "analyser_id, weight) VALUES (%s, %s, 'face', %s, %s, 0.6)",
            (persons['A'], project, faces['suggested_a'], grouper),
        )
        ops = {name: uuid.uuid4() for name in ('face_confirm_a', 'person_edit_b', 'person_edit_c')}
        for name, op in ops.items():
            conn.execute(
                'INSERT INTO label_operations (id, project_id, kind, status, params, created_by) '
                "VALUES (%s, %s, %s, 'written', %s, 'test')",
                (op, project, name.rsplit('_', 1)[0], json.dumps({'name': name})),
            )
        claim = (
            'INSERT INTO claims (project_id, actor_kind, actor, op_id, kind, subject_kind, '
            "photo_key, subject_face_id, subject_entity_key, payload) VALUES (%s, 'human', 'h', "
            '%s, %s, %s, %s, %s, %s, %s)'
        )
        conn.execute(
            claim,
            (
                project,
                ops['face_confirm_a'],
                'face_confirmed',
                'face',
                photos[0],
                face_ids['confirmed_a'],
                persons['A'],
                json.dumps({'person_entity_id': str(person_ids['A'])}),
            ),
        )
        for name, person in (('person_edit_b', 'B'), ('person_edit_c', 'C')):
            conn.execute(
                claim,
                (project, ops[name], 'entity_named', 'entity', None, None, persons[person], '{}'),
            )
        rule = {
            'match': 'all',
            'rules': [
                {'field': 'person', 'op': 'contains_all', 'value': [str(person_ids['A'])]},
                {'field': 'person_any', 'op': 'contains_any', 'value': [str(person_ids['C'])]},
            ],
        }
        ((album,),) = conn.execute(
            'INSERT INTO smart_albums (project_id, title, kind, rule, rule_version, revision) '
            "VALUES (%s, 'With A', 'smart_album', %s, 1, 1) RETURNING smart_album_key",
            (project, json.dumps(rule)),
        ).fetchall()
        image_ids: dict[int, uuid.UUID] = dict(
            conn.execute(
                'SELECT photo_key, image_id FROM photos WHERE photo_key = ANY(%s)', (photos,)
            ).fetchall()
        )
    return World(project, photos, persons, person_ids, faces, face_ids, image_ids, ops, album)


def _rows(pg: Any, sql: str, *params: Any) -> list[tuple[Any, ...]]:
    import psycopg

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(sql, params).fetchall()


def _job(pg: Any, project: uuid.UUID) -> uuid.UUID:
    job = uuid.uuid4()
    _rows(
        pg,
        'INSERT INTO jobs (id, project_id, kind, queue, status, max_queue_wait, requested_by) '
        "VALUES (%s, %s, 'library_erasure', 'library', 'queued', interval '1 hour', 'test') "
        'RETURNING id',
        job,
        project,
    )
    return job


def _world(pg: Any, slug: str) -> World:
    from _library_gf_seed import library_photos, library_project

    project = library_project(pg, slug)
    photos = asyncio.run(library_photos(project, 3))
    return _seed(pg, project, photos)


def _erase(pg: Any, world: World, *, keep_faces: bool) -> runner.ErasureResult:
    job = _job(pg, world.project)

    async def scenario() -> runner.ErasureResult:
        async with asyncio.timeout(TIMEOUT_S):
            first = await runner.erase_person(
                job, world.project, world.persons['A'], keep_faces=keep_faces
            )
            again = await runner.erase_person(
                job, world.project, world.persons['A'], keep_faces=keep_faces
            )
        assert again == first
        return first

    return asyncio.run(scenario())


def _faces(pg: Any, world: World) -> dict[int, tuple[Any, str]]:
    rows = _rows(
        pg,
        'SELECT face_key, person_entity_key, person_state FROM face_state WHERE project_id = %s',
        world.project,
    )
    return {k: (p, s) for k, p, s in rows}


def test_a_person_goes_with_its_merged_persons_faces_operations_and_rule_clause(
    pg: Any, front: MagicMock
) -> None:
    world = _world(pg, 'forget-a')
    purges = "SELECT count(*) FROM privacy_purges WHERE kind = 'person'"
    (before,) = _rows(pg, purges)
    result = _erase(pg, world, keep_faces=False)

    assert (result.n_photos, result.n_items, result.n_faces, result.n_files) == (0, 0, 2, 2)
    entities = 'SELECT entity_key FROM entities WHERE project_id = %s'
    assert _rows(pg, entities, world.project) == [(world.persons['C'],)]
    states = 'SELECT entity_key FROM entity_state WHERE project_id = %s'
    assert _rows(pg, states, world.project) == [(world.persons['C'],)]
    assert _faces(pg, world) == {
        world.faces['suggested_a']: (None, 'unassigned'),
        world.faces['assigned_c']: (world.persons['C'], 'assigned'),
    }
    faces = 'SELECT face_key FROM faces WHERE project_id = %s ORDER BY face_key'
    assert _rows(pg, faces, world.project) == sorted(
        [(world.faces['suggested_a'],), (world.faces['assigned_c'],)]
    )
    claims = 'SELECT kind, subject_entity_key FROM claims WHERE project_id = %s AND op_id = ANY(%s)'
    assert _rows(pg, claims, world.project, list(world.ops.values())) == [
        ('entity_named', world.persons['C'])
    ]
    edges = "SELECT count(*) FROM entity_edges WHERE project_id = %s AND subject_kind = 'face'"
    assert _rows(pg, edges, world.project) == [(0,)]
    ops = 'SELECT id FROM label_operations WHERE project_id = %s'
    assert _rows(pg, ops, world.project) == [(world.ops['person_edit_c'],)]
    ((rule, revision),) = _rows(
        pg, 'SELECT rule, revision FROM smart_albums WHERE smart_album_key = %s', world.album
    )
    assert rule['rules'][0]['value'] == [runner.repo.FORGOTTEN]
    assert rule['rules'][1]['value'] == [str(world.person_ids['C'])]
    assert revision == 2
    photos = 'SELECT count(*) FROM photos WHERE project_id = %s'
    assert _rows(pg, photos, world.project) == [(3,)]
    sent = [c.kwargs['boxes'] for c in front.forget_derived.await_args_list if 'boxes' in c.kwargs]
    assert sent == [
        {
            world.image_ids[world.photos[0]].hex: [box_id(BOX)],
            world.image_ids[world.photos[1]].hex: [box_id(BOX)],
        }
    ]
    (after,) = _rows(pg, purges)
    assert after[0] == before[0] + 1
    ((counts,),) = _rows(
        pg, "SELECT counts FROM privacy_purges WHERE kind = 'person' ORDER BY at DESC LIMIT 1"
    )
    assert counts == {
        'persons': 2,
        'faces': 2,
        'faces_unassigned': 1,
        'files': 2,
        'operations': 2,
        'smart_albums': 1,
    }
    jobs = 'SELECT state, entity_key, pending_files FROM erasure_jobs WHERE project_id = %s'
    assert _rows(pg, jobs, world.project) == [('done', None, [])]


def test_keep_faces_keeps_every_face_as_unassigned(pg: Any, front: MagicMock) -> None:
    world = _world(pg, 'forget-keep')
    result = _erase(pg, world, keep_faces=True)

    assert (result.n_faces, result.n_files) == (0, 0)
    assert _faces(pg, world) == {
        world.faces['confirmed_a']: (None, 'unassigned'),
        world.faces['assigned_b']: (None, 'unassigned'),
        world.faces['suggested_a']: (None, 'unassigned'),
        world.faces['assigned_c']: (world.persons['C'], 'assigned'),
    }
    entities = 'SELECT entity_key FROM entities WHERE project_id = %s'
    assert _rows(pg, entities, world.project) == [(world.persons['C'],)]
    assert not [c for c in front.forget_derived.await_args_list if 'boxes' in c.kwargs]


# --- an assignment racing the erase ----------------------------------------------------------------

STALE = (
    'SELECT count(*) FROM face_state WHERE project_id = %s AND person_entity_key IS NULL '
    "AND person_state <> 'unassigned'"
)


def _assign_late(conn: Any, world: World) -> int:
    """What an assignment run writes: a new face of photo 1 placed on A (its edge and its state)."""
    from _storage_seed import analyser

    detector = analyser(conn, 'face_detector', 'scrfd')
    grouper = analyser(conn, 'score', 'person-grouper')
    ((face,),) = conn.execute(
        'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, '
        "det_score) VALUES (%s, %s, %s, %s, %s::real[], '{0,0,0,0,0,0,0,0,0,0}', 0.9) "
        'RETURNING face_key',
        (world.project, world.photos[1], uuid.uuid4(), detector, [0.5, 0.5, 0.7, 0.7]),
    ).fetchall()
    conn.execute(
        'INSERT INTO entity_edges (entity_key, project_id, subject_kind, subject_key, '
        "analyser_id, weight) VALUES (%s, %s, 'face', %s, %s, 0.8)",
        (world.persons['A'], world.project, face, grouper),
    )
    conn.execute(
        'INSERT INTO face_state (face_key, project_id, person_entity_key, person_state) '
        "VALUES (%s, %s, %s, 'assigned')",
        (face, world.project, world.persons['A']),
    )
    return face


def _at_the_entity_lock(
    monkeypatch: pytest.MonkeyPatch, *, before: Any = None, after: Any = None
) -> list[int]:
    """Run ``before``/``after`` around the first time the erase locks the person set for its delete."""
    original = runner.repo.lock_entities_for_erase
    calls: list[int] = []

    async def hooked(session: Any, project_id: uuid.UUID, keys: Any) -> list[int]:
        calls.append(1)
        if len(calls) == 1 and before is not None:
            before()
        locked = await original(session, project_id, keys)
        if len(calls) == 1 and after is not None:
            after()
        return locked

    monkeypatch.setattr(runner.repo, 'lock_entities_for_erase', hooked)
    return calls


def _waiting_on_a_lock(pg: Any, application_name: str) -> bool:
    rows = _rows(
        pg,
        "SELECT count(*) FROM pg_stat_activity WHERE application_name = %s AND wait_event_type = 'Lock'",
        application_name,
    )
    return rows[0][0] > 0


def test_an_assignment_committed_just_before_the_delete_leaves_no_stale_face(
    pg: Any, front: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    import psycopg

    world = _world(pg, 'forget-race-committed')
    late: list[int] = []
    marker: list[Any] = []

    def assign() -> None:
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            marker.extend(
                conn.execute(
                    'SELECT entity_key FROM erasure_jobs WHERE project_id = %s '
                    "AND subject_kind = 'person' AND state = 'running'",
                    (world.project,),
                ).fetchall()
            )
            late.append(_assign_late(conn, world))

    calls = _at_the_entity_lock(monkeypatch, before=assign)
    result = _erase(pg, world, keep_faces=False)

    assert calls
    assert late
    assert marker == [(world.persons['A'],)]  # what the people service reads as "under a forget"
    assert _rows(pg, STALE, world.project) == [(0,)]
    assert _rows(pg, 'SELECT count(*) FROM faces WHERE face_key = %s', late[0]) == [(0,)]
    assert result.n_faces == 3


def test_an_assignment_open_while_the_erase_locks_the_person_is_erased_after_it_commits(
    pg: Any, front: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    import psycopg

    world = _world(pg, 'forget-race-open')
    conn = psycopg.connect(pg.conninfo('super'))
    late: list[int] = []
    timer = threading.Timer(1.0, conn.commit)

    def assign_and_hold() -> None:
        late.append(_assign_late(conn, world))  # holds FOR KEY SHARE on A until the timer commits
        timer.start()

    _at_the_entity_lock(monkeypatch, before=assign_and_hold)
    try:
        result = _erase(pg, world, keep_faces=False)
    finally:
        timer.join(TIMEOUT_S)
        conn.close()

    assert _rows(pg, STALE, world.project) == [(0,)]
    assert _rows(pg, 'SELECT count(*) FROM faces WHERE face_key = %s', late[0]) == [(0,)]
    assert result.n_faces == 3


def test_an_assignment_after_the_erase_locks_the_person_waits_and_then_fails(
    pg: Any, front: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    import time

    import psycopg

    world = _world(pg, 'forget-race-after')
    ((lock_key,),) = _rows(pg, 'SELECT lock_key FROM projects WHERE id = %s', world.project)
    people_lock_free: list[bool] = []
    errors: list[BaseException] = []
    name = f'late-assign-{uuid.uuid4().hex[:8]}'

    def assign() -> None:
        with psycopg.connect(pg.conninfo('super'), application_name=name) as conn:
            conn.execute("SET lock_timeout = '60s'")
            try:
                _assign_late(conn, world)
                conn.commit()
            except psycopg.Error as exc:
                errors.append(exc)

    worker = threading.Thread(target=assign)

    def assign_now() -> None:
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as probe:
            ((free,),) = probe.execute(
                'SELECT pg_try_advisory_xact_lock(%s, %s)',
                (runner.repo.LIBRARY_PERSON_ASSIGN, lock_key),
            ).fetchall()
            people_lock_free.append(free)
        worker.start()
        deadline = time.monotonic() + 10
        while not _waiting_on_a_lock(pg, name) and time.monotonic() < deadline:
            time.sleep(0.05)

    _at_the_entity_lock(monkeypatch, after=assign_now)
    result = _erase(pg, world, keep_faces=False)
    worker.join(TIMEOUT_S)

    assert people_lock_free == [
        False
    ]  # the transaction that deletes the person holds the people lock
    assert len(errors) == 1
    assert isinstance(errors[0], psycopg.errors.ForeignKeyViolation)
    assert _rows(pg, STALE, world.project) == [(0,)]
    assert result.n_faces == 2
