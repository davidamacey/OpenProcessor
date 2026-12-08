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
from alembic import command
from alembic.script import ScriptDirectory
from fixtures.job_rows import make_project, sql

from scripts.db import migrate
from src.db.models.phone import MARK_ALBUM, MARK_ALBUM_MEMBER, MARK_PHOTO


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
_app_plan = __import__('_app_plan')
_accounts_rows = __import__('_accounts_rows')
_sharing_rows = __import__('_sharing_rows')
_storage_seed = __import__('_storage_seed')
_installed = __import__('test_installed_catchup')

pytestmark = pytest.mark.db

PREVIOUS = '0047_colour_strengths'
HEAD = ScriptDirectory.from_config(migrate.alembic_config()).get_current_head()
"""The script head: the upgrade ends at whatever revision is newest, not at the one this file tests."""
SHARED_MARKS = (
    'SELECT project_id, kind, key1, key2, wire1, wire2, deleted, sync_xid::text::bigint '
    'FROM op_phone_shared_marks(%s, %s::xid8, %s, %s, %s::xid8, %s)'
)
_CAPTURE_MARKS = (
    'SELECT sync_xid::text::bigint FROM phone_sync_marks WHERE project_id = %s AND kind = %s '
    'AND key1 = %s'
)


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


# --- T8: the capture's marking function reads hdr_kind --------------------------------------------------


def test_a_changed_hdr_kind_marks_the_photo_and_a_column_no_phone_reads_does_not(pg: Any) -> None:
    project = _library(pg)
    photo = _photo(pg, project)
    _capture(pg, project, photo)
    sql(pg, "UPDATE photo_capture SET camera_make = 'Apple' WHERE photo_key = %s", photo)
    quiet = sql(pg, _CAPTURE_MARKS, project, MARK_PHOTO, photo)
    sql(
        pg,
        "UPDATE photo_capture SET camera_make = 'Apple', camera_model = 'X' WHERE photo_key = %s",
        photo,
    )
    assert sql(pg, _CAPTURE_MARKS, project, MARK_PHOTO, photo) == quiet
    sql(pg, "UPDATE photo_capture SET hdr_kind = 'gain_map' WHERE photo_key = %s", photo)
    marked = sql(pg, _CAPTURE_MARKS, project, MARK_PHOTO, photo)
    assert marked != quiet
    sql(pg, "UPDATE photo_capture SET hdr_kind = 'gain_map' WHERE photo_key = %s", photo)
    assert sql(pg, _CAPTURE_MARKS, project, MARK_PHOTO, photo) == marked, (
        'the same kind marks nothing'
    )
    sql(pg, "UPDATE photo_capture SET hdr_kind = 'none' WHERE photo_key = %s", photo)
    assert sql(pg, _CAPTURE_MARKS, project, MARK_PHOTO, photo) != marked


def test_photo_capture_has_the_two_triggers_of_revision_0039_and_no_other(pg: Any) -> None:
    rows = sql(
        pg,
        "SELECT tgname FROM pg_trigger WHERE tgrelid = 'public.photo_capture'::regclass "
        'AND NOT tgisinternal ORDER BY tgname',
    )
    assert [r[0] for r in rows] == ['phone_marks_insert', 'phone_marks_update']


# --- up, down, up --------------------------------------------------------------------------------------


def _downgrade_to(pg: Any, revision: str) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, revision)
        conn.commit()
    engine.dispose()


def _scalar(conn: psycopg.Connection[Any], query: str) -> Any:
    row = conn.execute(query).fetchone()
    assert row is not None
    return row[0]


def test_the_revision_goes_down_and_up_and_the_catalogue_equals_a_fresh_head(pg_own: Any) -> None:
    fresh = _installed.catalogue(pg_own)
    _downgrade_to(pg_own, PREVIOUS)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        assert _scalar(conn, "SELECT to_regclass('public.phone_hints') IS NULL")
        assert _scalar(conn, "SELECT to_regclass('public.memory_title_drafts') IS NULL")
        assert _scalar(
            conn,
            "SELECT NOT EXISTS (SELECT 1 FROM pg_attribute WHERE attrelid = 'public.photo_capture'::regclass "
            "AND attname = 'hdr_kind' AND NOT attisdropped)",
        )
        assert _scalar(
            conn,
            "SELECT to_regprocedure('public.op_phone_shared_marks(bigint, xid8, bigint, bigint, xid8, integer)') IS NULL",
        )
        assert 'hdr_kind' not in _scalar(
            conn, "SELECT pg_get_functiondef('public.phone_marks_photo_capture()'::regprocedure)"
        )
        # the old function must still run: a capture row is written and updated with the column gone
        project = make_project(pg_own)
        conn.execute("UPDATE projects SET kind = 'library' WHERE id = %s", (project,))
        photo = _photo(pg_own, project)
        _capture(pg_own, project, photo)
        conn.execute(
            "UPDATE photo_capture SET projection = 'equirectangular' WHERE photo_key = %s", (photo,)
        )
    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
    assert migrate.current(pg_own.settings) == HEAD
    _downgrade_to(pg_own, PREVIOUS)
    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
    after = _installed.catalogue(pg_own)
    for kind in _installed.CATALOGUE:
        assert sorted(set(fresh[kind]) ^ set(after[kind]), key=repr) == [], kind
    migrate.check(pg_own.settings)


# --- op_phone_shared_marks ------------------------------------------------------------------------------


class World:
    """Two libraries with albums shared with a person in different ways, and one not shared with them."""

    def __init__(self, pg: Any) -> None:
        self.pg = pg
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            self.person = _accounts_rows.person(conn)
            self.owner_a = _accounts_rows.person(conn)
            self.owner_b = _accounts_rows.person(conn)
            self.group = _sharing_rows.group(conn, self.owner_b)
            _sharing_rows.group_member(conn, self.group, self.person)
        self.lib_a = self._library(self.owner_a)
        self.lib_b = self._library(self.owner_b)
        # direct grant: album A1 with two photos; a second, unshared album A3 in the same library
        self.a1, self.a1_photos, self.a1_share = self._shared(self.lib_a, 2, user=self.person)
        self.a3, self.a3_photos, _ = self._shared(self.lib_a, 1, user=self.owner_b)
        # a group grant: album B1 with one photo; an album with no share: B2
        self.b1, self.b1_photos, self.b1_share = self._shared(self.lib_b, 1, group_key=self.group)
        self.b2 = _album(pg, self.lib_b)

    def _library(self, owner: int) -> uuid.UUID:
        project = _library(self.pg)
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            _accounts_rows.member(conn, project, owner)
        return project

    def _shared(
        self,
        project: uuid.UUID,
        photos: int,
        *,
        user: int | None = None,
        group_key: int | None = None,
    ) -> tuple[int, list[int], int]:
        album = _album(self.pg, project)
        keys = []
        for _ in range(photos):
            photo = _photo(self.pg, project)
            _member(self.pg, project, album, photo)
            keys.append(photo)
        with psycopg.connect(self.pg.conninfo('super'), autocommit=True) as conn:
            share = _sharing_rows.album_share(conn, project, album)
            conn.execute(
                'INSERT INTO share_grants (project_id, share_key, grantee_user_key, grantee_group_key, role) '
                "VALUES (%s, %s, %s, %s, 'viewer')",
                (project, share, user, group_key),
            )
        return album, keys, share

    def expected(self) -> set[tuple[int, int, int]]:
        """``(kind, key1, key2)`` of every mark of the two albums the person may read."""
        out = {(MARK_ALBUM, self.a1, 0), (MARK_ALBUM, self.b1, 0)}
        out |= {(MARK_ALBUM_MEMBER, self.a1, p) for p in self.a1_photos}
        out |= {(MARK_ALBUM_MEMBER, self.b1, p) for p in self.b1_photos}
        return out


def _shared_marks(
    pg: Any,
    user: int,
    *,
    after: tuple[int, int, int] = (0, 0, 0),
    horizon: int | None = None,
    page: int = 1000,
    project: uuid.UUID | None = None,
    actor: int | None = None,
) -> list[tuple[Any, ...]]:
    """The function as the application role: the system actor in deployment scope unless told otherwise.
    ``horizon`` is past every committed mark unless given."""
    with (
        psycopg.connect(pg.conninfo('super')) as conn,
        _app_plan.as_app(conn, project, actor=actor) as app,
    ):
        if horizon is None:
            row = app.execute('SELECT pg_snapshot_xmax(pg_current_snapshot())::text').fetchone()
            assert row is not None
            horizon = int(row[0])
        params = (user, str(after[0]), after[1], after[2], str(horizon), page)
        return app.execute(SHARED_MARKS, params).fetchall()


def _keys(rows: list[tuple[Any, ...]]) -> list[tuple[int, int, int]]:
    return [(r[1], r[2], r[3]) for r in rows]


def test_the_function_returns_the_marks_of_the_albums_the_person_may_read_and_no_other(
    pg: Any,
) -> None:
    world = World(pg)
    rows = _shared_marks(pg, world.person)
    assert set(_keys(rows)) == world.expected()
    assert len(rows) == len(world.expected())
    assert {r[0] for r in rows} == {world.lib_a, world.lib_b}, 'two libraries in one answer'
    assert not any(r[6] for r in rows)


def test_the_marks_come_in_one_global_order_and_a_cursor_pages_through_them(pg: Any) -> None:
    world = World(pg)
    rows = _shared_marks(pg, world.person)
    order = [(r[7], r[2], r[3]) for r in rows]
    assert order == sorted(order)
    assert len(set(order)) == len(order), 'the three numbers are a unique cursor for both kinds'
    seen: list[tuple[int, int, int]] = []
    cursor = (0, 0, 0)
    for _ in range(10):
        page = _shared_marks(pg, world.person, after=cursor, page=2)
        assert len(page) <= 2
        if not page:
            break
        seen += [(r[7], r[2], r[3]) for r in page]
        cursor = seen[-1]
    assert seen == order


def test_the_horizon_is_a_strict_bound(pg: Any) -> None:
    world = World(pg)
    rows = _shared_marks(pg, world.person)
    first = min(r[7] for r in rows)
    assert _shared_marks(pg, world.person, horizon=first) == []
    below = _shared_marks(pg, world.person, horizon=first + 1)
    assert {r[7] for r in below} == {first}


def test_a_revoked_grant_a_left_group_a_disabled_person_and_an_inactive_owner_read_nothing(
    pg: Any,
) -> None:
    world = World(pg)
    assert _shared_marks(pg, world.person)
    sql(pg, 'INSERT INTO share_grant_exits (share_key, user_key, project_id) VALUES (%s, %s, %s)',
        world.b1_share, world.person, world.lib_b)  # fmt: skip
    after_exit = _shared_marks(pg, world.person)
    assert {(r[1], r[2]) for r in after_exit} == {
        (k, a) for k, a, _ in world.expected() if a == world.a1
    }
    sql(pg, 'DELETE FROM share_grants WHERE share_key = %s', world.a1_share)
    assert _shared_marks(pg, world.person) == []
    # a disabled person and a library whose owner is not active read nothing either
    back = World(pg)
    sql(pg, "UPDATE users SET state = 'disabled' WHERE user_key = %s", back.person)
    assert _shared_marks(pg, back.person) == []
    again = World(pg)
    sql(pg, "UPDATE users SET state = 'disabled' WHERE user_key = %s", again.owner_a)
    assert {(r[1], r[2]) for r in _shared_marks(pg, again.person)} == {
        (k, a) for k, a, _ in again.expected() if a == again.b1
    }


def test_a_deleted_member_of_a_shared_album_is_a_tombstone_in_the_answer(pg: Any) -> None:
    world = World(pg)
    sql(pg, 'DELETE FROM photos WHERE photo_key = %s', world.a1_photos[0])
    rows = {(r[1], r[2], r[3]): r[6] for r in _shared_marks(pg, world.person)}
    assert rows[(MARK_ALBUM_MEMBER, world.a1, world.a1_photos[0])] is True
    assert rows[(MARK_ALBUM_MEMBER, world.a1, world.a1_photos[1])] is False


def test_only_the_system_actor_in_deployment_scope_may_ask(pg: Any) -> None:
    world = World(pg)
    with pytest.raises(psycopg.errors.InsufficientPrivilege, match='actor_not_set'):
        _shared_marks(pg, world.person, project=world.lib_a)
    with pytest.raises(psycopg.errors.InsufficientPrivilege, match='actor_not_set'):
        _shared_marks(pg, world.person, actor=world.person)
