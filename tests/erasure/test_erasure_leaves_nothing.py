"""Step 8 of lane ER-a: an erased library photo and a forgotten person leave nothing behind.

Database test (``-m db``). A library with an uploaded photo (an item, an album that has it as its
cover and member, its original in the store), a photo read in place under a source root (a face, an
album and a keyword member, its sidecar) and a third photo holding the confirmed face of person A,
into whom person B was merged; A and B have named operations. The two photos are erased, then A.
Afterwards no table of the catalogue holds a key or an id of what went (the photo search copy
included), the front was told to remove every derived file, the sidecar, the face crop and the
original, no ``label_operations`` row of the persons' operations remains, and after one
``compact_batch`` no pending count delta names an erased photo. (A copy in another project is lane
ER-b's test.)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.services.erasure import catalogue, files, runner


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))

TIMEOUT_S = 120
BOX = [0.1, 0.2, 0.3, 0.4]
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _sql(pg: Any, sql: str, *params: Any) -> list[tuple[Any, ...]]:
    import psycopg

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(sql, params).fetchall()


def _job(pg: Any, project: uuid.UUID) -> uuid.UUID:
    job = uuid.uuid4()
    _sql(
        pg,
        'INSERT INTO jobs (id, project_id, kind, queue, status, max_queue_wait, requested_by) '
        "VALUES (%s, %s, 'library_erasure', 'library', 'queued', interval '1 hour', 'test') "
        'RETURNING id',
        job,
        project,
    )
    return job


def _entity(conn: Any, project: uuid.UUID, kind: str, **state: Any) -> int:
    ((key,),) = conn.execute(
        'INSERT INTO entities (project_id, kind) VALUES (%s, %s) RETURNING entity_key',
        (project, kind),
    ).fetchall()
    conn.execute(
        'INSERT INTO entity_state (entity_key, project_id, kind, name, merged_into, cover_photo_key, '
        "state, revision, updated_at) VALUES (%s, %s, %s, %s, %s, %s, 'active', 1, now())",
        (key, project, kind, state.get('name'), state.get('merged_into'), state.get('cover')),
    )
    return key


def _face(conn: Any, project: uuid.UUID, photo: int, detector: int) -> tuple[int, uuid.UUID]:
    ((key, wire),) = conn.execute(
        'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, det_score) '
        "VALUES (%s, %s, %s, %s, %s::real[], '{0,0,0,0,0,0,0,0,0,0}', 0.9) "
        'RETURNING face_key, face_id',
        (project, photo, uuid.uuid4(), detector, BOX),
    ).fetchall()
    return key, wire


def _seed(pg: Any) -> dict[str, Any]:
    import psycopg
    from _library_gf_seed import library_photos, library_project
    from _storage_seed import analyser

    project = library_project(pg, 'leaves-nothing')
    photos = asyncio.run(library_photos(project, 3))
    sha = hashlib.sha256(uuid.uuid4().bytes).digest()
    w: dict[str, Any] = {'project': project, 'photos': photos, 'ops': []}
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        ((lock_key,),) = conn.execute(
            'SELECT lock_key FROM projects WHERE id = %s', (project,)
        ).fetchall()
        w['lock_key'] = lock_key
        w['original'] = f'store/projects/{lock_key}/originals/{sha.hex()[:2]}/{sha.hex()}'
        w['source'] = f'source/roots/pics/{uuid.uuid4().hex}.jpg'
        conn.execute(
            'UPDATE photos SET storage_key = %s, content_sha256 = %s WHERE photo_key = %s',
            (w['original'], sha, photos[0]),
        )
        conn.execute(
            'UPDATE photos SET storage_key = %s WHERE photo_key = %s', (w['source'], photos[1])
        )
        conn.execute(
            'INSERT INTO items (project_id, photo_key, crop_id) VALUES (%s, %s, %s)',
            (project, photos[0], uuid.uuid4()),
        )
        detector = analyser(conn, 'face_detector', 'scrfd')
        _face(conn, project, photos[1], detector)
        album = _entity(conn, project, 'album', name='Trip', cover=photos[0])
        keyword = _entity(conn, project, 'keyword', name='beach')
        for entity, photo in ((album, photos[0]), (album, photos[1]), (keyword, photos[1])):
            conn.execute(
                'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, '
                "source) VALUES (%s, %s, 'photo', %s, 'human')",
                (entity, project, photo),
            )
        a = _entity(conn, project, 'person', name='name-a')
        b = _entity(conn, project, 'person', name='name-b', merged_into=a)
        face_a, face_a_id = _face(conn, project, photos[2], detector)
        conn.execute(
            'INSERT INTO face_state (face_key, project_id, person_entity_key, person_state) '
            "VALUES (%s, %s, %s, 'confirmed')",
            (face_a, project, a),
        )
        for kind, person, face_id in (('face_confirm', a, face_a_id), ('person_edit', b, None)):
            op = uuid.uuid4()
            w['ops'].append(op)
            conn.execute(
                'INSERT INTO label_operations (id, project_id, kind, status, params, created_by) '
                "VALUES (%s, %s, %s, 'written', %s, 'test')",
                (op, project, kind, json.dumps({'name': f'name-of-{person}'})),
            )
            conn.execute(
                'INSERT INTO claims (project_id, actor_kind, actor, op_id, kind, subject_kind, '
                "photo_key, subject_face_id, subject_entity_key, payload) VALUES (%s, 'human', "
                "'h', %s, %s, %s, %s, %s, %s, '{}')",
                (
                    project,
                    op,
                    'face_confirmed' if face_id else 'entity_named',
                    'face' if face_id else 'entity',
                    photos[2] if face_id else None,
                    face_id,
                    person,
                ),
            )
        w.update(album=album, keyword=keyword, persons=[a, b], face_a=face_a)
        for name, sql in (
            ('photo_key', 'SELECT photo_key FROM photos WHERE photo_key = ANY(%(p)s)'),
            ('item_key', 'SELECT item_key FROM items WHERE photo_key = ANY(%(p)s)'),
            (
                'face_key',
                'SELECT face_key FROM faces WHERE photo_key = ANY(%(p)s) OR face_key = %(f)s',
            ),
        ):
            w[name] = [r[0] for r in conn.execute(sql, {'p': photos[:2], 'f': face_a})]
        w['ints'] = w['photo_key'] + w['item_key'] + w['face_key']
        w['uuids'] = [
            r[0]
            for r in conn.execute(
                'SELECT image_id FROM photos WHERE photo_key = ANY(%(p)s) '
                'UNION ALL SELECT crop_id FROM items WHERE photo_key = ANY(%(p)s) '
                'UNION ALL SELECT face_id FROM faces WHERE photo_key = ANY(%(p)s) OR face_key = %(f)s',
                {'p': photos[:2], 'f': face_a},
            )
        ]
        w['image_ids'] = [
            r[0]
            for r in conn.execute(
                'SELECT image_id FROM photos WHERE photo_key = ANY(%s) ORDER BY photo_key',
                (photos[:2],),
            )
        ]
    return w


def _left(pg: Any, w: dict[str, Any]) -> list[str]:
    """Every catalogue entry that still holds a key or an id of what was erased, in the project."""
    found = []
    for entry in catalogue.CATALOGUE:
        if entry.table == 'erasure_jobs':
            continue  # the job's own row, its subject columns nulled at done (asserted below)
        if entry.table == 'phone_sync_marks':
            continue  # a tombstone outlives its photo on purpose (catalogue.py); asserted below
        ((kind,),) = _sql(
            pg,
            'SELECT data_type FROM information_schema.columns WHERE table_name = %s '
            'AND column_name = %s',
            entry.table,
            entry.column,
        )
        if kind in ('bigint', 'integer'):
            keys: list[Any] = (
                w['persons']
                if entry.via == 'entities'
                else w['photo_key']
                if entry.column in ('photo_key', 'cover_photo_key')
                else w.get(entry.column, w['ints'])
            )
            cast = 'bigint[]'
        elif kind == 'uuid':
            keys, cast = w['uuids'], 'uuid[]'
        else:
            keys = [u.hex for u in w['uuids']] + [str(u) for u in w['uuids']]
            cast = 'text[]'
        scoped = _sql(
            pg,
            'SELECT 1 FROM information_schema.columns WHERE table_name = %s '
            "AND column_name = 'project_id'",
            entry.table,
        )
        where = f'{entry.column} = ANY(CAST(%s AS {cast}))'
        ((n,),) = (
            _sql(
                pg,
                f'SELECT count(*) FROM {entry.table} WHERE project_id = %s AND {where}',
                w['project'],
                keys,
            )
            if scoped
            else _sql(pg, f'SELECT count(*) FROM {entry.table} WHERE {where}', keys)
        )
        if n:
            found.append(f'{entry.table}.{entry.column}: {n}')
    return found


def test_an_erased_photo_and_a_forgotten_person_leave_nothing(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.db.repos.sum_compact import compact_batch
    from src.db.session import async_session_factory, project_tx

    client = MagicMock()
    client.forget_derived = AsyncMock(return_value=1)
    client.forget_originals = AsyncMock(return_value=1)
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: client)
    w = _seed(pg)
    project, photos = w['project'], w['photos']
    photo_job, person_job = _job(pg, project), _job(pg, project)

    async def scenario() -> None:
        async with asyncio.timeout(TIMEOUT_S):
            await runner.erase_photos(
                photo_job, project, runner.PhotoKeys(tuple(photos[:2])), reach_copies=False
            )
            await runner.erase_person(person_job, project, w['persons'][0], keep_faces=False)
            async with async_session_factory()() as session, project_tx(session, project):
                await compact_batch(session, project)

    asyncio.run(scenario())

    assert _left(pg, w) == []
    # what a phone is told of an erased photo: its mark stays as a tombstone (key and wire id, no content)
    marks = _sql(
        pg,
        'SELECT deleted FROM phone_sync_marks WHERE project_id = %s AND kind = 1 AND key1 = ANY(%s)',
        project,
        photos[:2],
    )
    assert marks == [(True,), (True,)]
    deltas = 'SELECT count(*) FROM sum_deltas WHERE project_id = %s AND photo_key = ANY(%s)'
    assert _sql(pg, deltas, project, photos[:2]) == [(0,)]
    ops = 'SELECT count(*) FROM label_operations WHERE id = ANY(%s)'
    assert _sql(pg, ops, w['ops']) == [(0,)]
    spaces = _sql(
        pg, 'SELECT target, space_key FROM embedding_spaces WHERE project_id = %s', project
    )
    for target, space in spaces:  # no nearest-neighbour hit: the vector rows are gone
        table = catalogue.vector_delete_statement(w['lock_key'], target, space).split()[2]
        hits = f'SELECT count(*) FROM {table} WHERE subject_key = ANY(%s)'
        assert _sql(pg, hits, w['ints']) == [(0,)], table
    jobs = 'SELECT state, photo_keys, entity_key, pending_files FROM erasure_jobs WHERE project_id = %s'
    assert _sql(pg, jobs, project) == [('done', None, None, []), ('done', None, None, [])]
    kept = 'SELECT cover_photo_key FROM entity_state WHERE entity_key = %s'
    assert _sql(pg, kept, w['album']) == [(None,)]
    derived = sorted(
        i for c in client.forget_derived.await_args_list if len(c.args) > 1 for i in c.args[1]
    )
    assert derived == sorted(u.hex for u in w['image_ids'])
    paths = [p for c in client.forget_derived.await_args_list for p in c.kwargs.get('paths') or []]
    assert paths == [files._sidecar(w['source'])[0].split(':', 1)[1]]
    boxes = [
        c.kwargs['boxes'] for c in client.forget_derived.await_args_list if 'boxes' in c.kwargs
    ]
    assert len(boxes) == 1
    sent = [k for c in client.forget_originals.await_args_list for k in c.args[1]]
    assert sent == [w['original']]
