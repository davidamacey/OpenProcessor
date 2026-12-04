"""Revision 0048_phone_features on a real PostgreSQL (pending the wave run): the column, the two tables, the
marking function of ``photo_capture`` and the cross-library read of shared marks (chapter 17 INTERFACE sections 4 and 8).

Rows are written as the superuser, past row-level security, and read as the application role where a test is
about what the application can see. The up, down, up test uses its own database (``pg_own``): it changes what
the module's shared database holds.
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Any

import psycopg
import pytest
from fixtures.job_rows import make_project, sql


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
_app_plan = __import__('_app_plan')
_storage_seed = __import__('_storage_seed')

pytestmark = pytest.mark.db


# --- helpers ------------------------------------------------------------------------------------------


def _library(pg: Any) -> uuid.UUID:
    project = make_project(pg)
    sql(pg, "UPDATE projects SET kind = 'library' WHERE id = %s", project)
    return project


def _photo(pg: Any, project: uuid.UUID) -> int:
    return sql(
        pg,
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
        "frame, decode_route, source) VALUES (%s, %s, %s, %s, 10, 640, 480, 1, 'gpu', 'test') "
        'RETURNING photo_key',
        project,
        uuid.uuid4(),
        uuid.uuid4().bytes,
        f'source/{uuid.uuid4().hex}.jpg',
    )[0][0]


def _capture(pg: Any, project: uuid.UUID, photo: int) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        analyser = _storage_seed.analyser(conn)
    sql(
        pg,
        'INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status) '
        "VALUES (%s, %s, %s, 'ok')",
        photo,
        project,
        analyser,
    )


def _entity(pg: Any, project: uuid.UUID, kind: str) -> int:
    return sql(
        pg,
        'INSERT INTO entities (project_id, kind) VALUES (%s, %s) RETURNING entity_key',
        project,
        kind,
    )[0][0]


def _album(pg: Any, project: uuid.UUID) -> int:
    """An album with its state row, which is what marks it (T5)."""
    key = _entity(pg, project, 'album')
    sql(
        pg,
        'INSERT INTO entity_state (entity_key, project_id, kind, name, state, revision, updated_at) '
        "VALUES (%s, %s, 'album', 'Lisbon', 'active', 1, now())",
        key,
        project,
    )
    return key


def _member(pg: Any, project: uuid.UUID, album: int, photo: int) -> None:
    sql(
        pg,
        'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source, '
        "position) VALUES (%s, %s, 'photo', %s, 'human', 1)",
        album,
        project,
        photo,
    )


def _device(pg: Any, project: uuid.UUID) -> int:
    return sql(
        pg,
        'INSERT INTO phone_devices (project_id, device_id, credential_ref, name, platform, os_version, '
        "app_version) VALUES (%s, gen_random_uuid(), gen_random_uuid(), 'Anna iPhone', 'ios', '26.1', "
        "'1.0') RETURNING device_key",
        project,
    )[0][0]


def _hint(
    pg: Any, project: uuid.UUID, photo: int, kind: str = 'labels', payload: Any = None
) -> None:
    sql(
        pg,
        'INSERT INTO phone_hints (photo_key, kind, project_id, model, payload) '
        "VALUES (%s, %s, %s, 'Vision, iOS 26.1', %s::jsonb)",
        photo,
        kind,
        project,
        json.dumps(payload if payload is not None else {'labels': []}),
    )


def _draft(pg: Any, project: uuid.UUID, memory: int, **fields: Any) -> None:
    values = {'draft': 'Five days in Lisbon', 'facts_revision': 3, 'state': 'offered', **fields}
    sql(
        pg,
        'INSERT INTO memory_title_drafts (memory_entity_key, project_id, draft, facts_revision, state) '
        'VALUES (%s, %s, %s, %s, %s)',
        memory,
        project,
        values['draft'],
        values['facts_revision'],
        values['state'],
    )


def _count(pg: Any, table: str, column: str, key: int) -> int:
    return sql(pg, f'SELECT count(*) FROM {table} WHERE {column} = %s', key)[0][0]


# --- the tables: checks, cascades, isolation -----------------------------------------------------------


def test_a_hint_kind_a_payload_shape_and_a_draft_state_outside_their_lists_are_refused(
    pg: Any,
) -> None:
    project = _library(pg)
    photo = _photo(pg, project)
    memory = _entity(pg, project, 'memory')
    with pytest.raises(psycopg.errors.CheckViolation, match='ck_phone_hints_kind'):
        _hint(pg, project, photo, kind='faces')
    with pytest.raises(psycopg.errors.CheckViolation, match='ck_phone_hints_payload'):
        _hint(pg, project, photo, payload=['not', 'an', 'object'])
    with pytest.raises(psycopg.errors.CheckViolation, match='ck_memory_title_drafts_state'):
        _draft(pg, project, memory, state='accepted')
    _hint(pg, project, photo)
    _draft(pg, project, memory)
    assert _count(pg, 'phone_hints', 'photo_key', photo) == 1
    assert _count(pg, 'memory_title_drafts', 'memory_entity_key', memory) == 1


def test_a_hint_payload_over_the_bound_and_a_draft_over_80_characters_are_refused(pg: Any) -> None:
    project = _library(pg)
    photo = _photo(pg, project)
    memory = _entity(pg, project, 'memory')
    with pytest.raises(psycopg.errors.CheckViolation, match='ck_phone_hints_payload_size'):
        _hint(pg, project, photo, payload={'labels': ['x' * 70_000]})
    _draft(pg, project, memory, draft='x' * 80)
    other = _entity(pg, project, 'memory')
    with pytest.raises(psycopg.errors.CheckViolation, match='ck_memory_title_drafts_draft'):
        _draft(pg, project, other, draft='x' * 81)
    with pytest.raises(psycopg.errors.CheckViolation, match='ck_memory_title_drafts_draft'):
        _draft(pg, project, other, draft='')


def test_a_photo_has_one_hint_per_kind_and_a_memory_one_live_draft(pg: Any) -> None:
    project = _library(pg)
    photo = _photo(pg, project)
    memory = _entity(pg, project, 'memory')
    _hint(pg, project, photo, 'labels')
    _hint(pg, project, photo, 'text', {'lines': []})
    with pytest.raises(psycopg.errors.UniqueViolation):
        _hint(pg, project, photo, 'labels')
    _draft(pg, project, memory)
    with pytest.raises(psycopg.errors.UniqueViolation):
        _draft(pg, project, memory)


def test_erasing_a_photo_removes_its_hints_and_deleting_a_memory_removes_its_draft(pg: Any) -> None:
    project = _library(pg)
    photo, kept = _photo(pg, project), _photo(pg, project)
    memory, other = _entity(pg, project, 'memory'), _entity(pg, project, 'memory')
    for p in (photo, kept):
        _hint(pg, project, p)
    for m in (memory, other):
        _draft(pg, project, m)
    sql(pg, 'DELETE FROM photos WHERE photo_key = %s', photo)
    sql(pg, 'DELETE FROM entities WHERE entity_key = %s', memory)
    assert _count(pg, 'phone_hints', 'photo_key', photo) == 0
    assert _count(pg, 'phone_hints', 'photo_key', kept) == 1
    assert _count(pg, 'memory_title_drafts', 'memory_entity_key', memory) == 0
    assert _count(pg, 'memory_title_drafts', 'memory_entity_key', other) == 1


def test_a_forgotten_phone_leaves_its_hints_and_drafts_with_no_device(pg: Any) -> None:
    project = _library(pg)
    photo = _photo(pg, project)
    memory = _entity(pg, project, 'memory')
    device = _device(pg, project)
    _hint(pg, project, photo)
    _draft(pg, project, memory)
    sql(pg, 'UPDATE phone_hints SET device_key = %s WHERE photo_key = %s', device, photo)
    sql(
        pg,
        'UPDATE memory_title_drafts SET device_key = %s WHERE memory_entity_key = %s',
        device,
        memory,
    )
    sql(pg, 'DELETE FROM phone_devices WHERE device_key = %s', device)
    assert sql(pg, 'SELECT device_key FROM phone_hints WHERE photo_key = %s', photo) == [(None,)]
    assert sql(
        pg, 'SELECT device_key FROM memory_title_drafts WHERE memory_entity_key = %s', memory
    ) == [(None,)]


def test_hints_and_drafts_of_another_library_are_invisible_as_the_application_role(pg: Any) -> None:
    mine, theirs = _library(pg), _library(pg)
    for project in (mine, theirs):
        _hint(pg, project, _photo(pg, project))
        _draft(pg, project, _entity(pg, project, 'memory'))
    with psycopg.connect(pg.conninfo('super')) as conn, _app_plan.as_app(conn, mine) as app:
        hints = {r[0] for r in app.execute('SELECT DISTINCT project_id FROM phone_hints')}
        drafts = {r[0] for r in app.execute('SELECT DISTINCT project_id FROM memory_title_drafts')}
    assert hints == drafts == {mine}


def test_an_hdr_kind_outside_the_list_is_refused_and_a_checkpoint_may_be_kind_4_or_5(
    pg: Any,
) -> None:
    project = _library(pg)
    photo = _photo(pg, project)
    _capture(pg, project, photo)
    for kind in ('none', 'gain_map', 'pq', 'hlg'):
        sql(pg, 'UPDATE photo_capture SET hdr_kind = %s WHERE photo_key = %s', kind, photo)
    with pytest.raises(psycopg.errors.CheckViolation, match='ck_photo_capture_hdr_kind'):
        sql(pg, "UPDATE photo_capture SET hdr_kind = 'dolby' WHERE photo_key = %s", photo)
    device = _device(pg, project)
    for number in (4, 5):
        sql(
            pg,
            'INSERT INTO phone_sync_checkpoints (device_key, project_id, kind, ack_xid, ack_key1, '
            "ack_key2) VALUES (%s, %s, %s, '1'::xid8, 0, 0)",
            device,
            project,
            number,
        )
    with pytest.raises(psycopg.errors.CheckViolation, match='ck_phone_sync_checkpoints_kind'):
        sql(
            pg,
            'INSERT INTO phone_sync_checkpoints (device_key, project_id, kind, ack_xid, ack_key1, '
            "ack_key2) VALUES (%s, %s, 6, '1'::xid8, 0, 0)",
            device,
            project,
        )
    with pytest.raises(psycopg.errors.CheckViolation, match='ck_phone_sync_marks_kind'):
        sql(
            pg,
            'INSERT INTO phone_sync_marks (project_id, kind, key1, wire1, deleted) '
            'VALUES (%s, 4, 1, gen_random_uuid(), false)',
            project,
        )
