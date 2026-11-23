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
