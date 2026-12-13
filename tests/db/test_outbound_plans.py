"""Plans of the reads and writes of the burned copies (Q14 to Q17, plan 15 section 4.10), as the application role
(pending the wave run: needs PostgreSQL 18).

Two projects of the same size (``ROWS`` photos, one picture copy each in one of five privacy revisions, the oldest
ones failed or not served for months) side by side, so a project filter is selective. Every statement is the one the
code sends (``src.db.repos.outbound_copies``). A select is explained with ``EXPLAIN (ANALYZE, FORMAT JSON)`` as the
application role bound to the first project; a statement that writes is explained without ``ANALYZE`` (it would run).
Pass rule: the plan names the index plan 15 names, no sequential scan of the table, and the rows a page reads stay a
small multiple of the rows it returns.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _app_plan import app_explain, rows_read
from _item_read_support import new_project, seed_items
from sqlalchemy.dialects import postgresql

from src.db.repos import outbound_copies as copies, photo_reads


if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.db

ROWS = 20_000
REVISIONS = 5
SMALL = 4 * copies.CHUNK
"""Rows a page may touch: a few per row returned."""


class World:
    def __init__(self, project: uuid.UUID, keys: list[int], copy_keys: list[int]) -> None:
        self.project, self.keys, self.copy_keys = project, keys, copy_keys


def _seed(conn: psycopg.Connection[Any], project: uuid.UUID) -> tuple[list[int], list[int]]:
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key', (project,)
        )
    ]
    conn.execute(
        'INSERT INTO outbound_copies (project_id, photo_key, part, privacy_revision, styles, box_digest, '
        'recipe, state, reason, used_at) '
        "SELECT project_id, photo_key, 'pictures', photo_key %% %s, 'face=blur;plate=show', "
        'md5(photo_key::text) || md5(photo_key::text), 1, '
        "CASE WHEN photo_key %% 50 = 0 THEN 'failed' ELSE 'ready' END, "
        "CASE WHEN photo_key %% 50 = 0 THEN 'render_failed' END, "
        "now() - ((photo_key %% 90) || ' days')::interval FROM photos WHERE project_id = %s",
        (REVISIONS, project),
    )
    copy_keys = [
        r[0]
        for r in conn.execute(
            'SELECT copy_key FROM outbound_copies WHERE project_id = %s ORDER BY copy_key',
            (project,),
        )
    ]
    return keys, copy_keys


@pytest.fixture(scope='module')
def world(pg: Any) -> Iterator[tuple[psycopg.Connection[Any], World]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        a, b = new_project(conn), new_project(conn)
        seed_items(conn, a, ROWS)
        seed_items(conn, b, ROWS)
        keys, copy_keys = _seed(conn, a)
        _seed(conn, b)
        for table in ('photos', 'outbound_copies'):
            conn.execute(f'VACUUM ANALYZE {table}')  # nosec B608  fixed names
        yield conn, World(a, keys, copy_keys)


def _psycopg(statement: Any) -> str:
    """The statement as the driver sends it: the bind types of the code (an array parameter is cast) are kept."""
    return str(statement.compile(dialect=postgresql.psycopg.dialect()))


def _plan(
    conn: psycopg.Connection[Any],
    statement: Any,
    params: dict[str, Any],
    project: uuid.UUID,
    *,
    analyze: bool = True,
) -> dict[str, Any]:
    head = 'EXPLAIN (ANALYZE, FORMAT JSON) ' if analyze else 'EXPLAIN (FORMAT JSON) '
    rows = app_explain(conn, head + _psycopg(statement), params, project=project).fetchall()
    plan = rows[0][0]
    return (plan if isinstance(plan, list) else json.loads(plan))[0]['Plan']


def _nodes(node: dict[str, Any]) -> Iterator[dict[str, Any]]:
    yield node
    for child in node.get('Plans', []):
        yield from _nodes(child)


def _uses(plan: dict[str, Any], index: str, table: str = 'outbound_copies') -> None:
    names = {n['Index Name'] for n in _nodes(plan) if 'Index Name' in n}
    arbiters = {i for n in _nodes(plan) for i in n.get('Conflict Arbiter Indexes', [])}
    assert any(re.search(index, name) for name in names | arbiters), json.dumps(plan)[:700]
    scans = [
        n for n in _nodes(plan) if n['Node Type'] == 'Seq Scan' and n.get('Relation Name') == table
    ]
    assert not scans, f'a sequential scan of {table}: {json.dumps(plan)[:700]}'


KEY = {
    'revision': 2,
    'styles': 'face=blur;plate=show',
    'recipe': 1,
    'part': 'pictures',
}
PRIMARY = 'outbound_copies_pkey|pk_outbound_copies'
READ_KEY = 'uq_outbound_copies_key|ix_outbound_copies_photo_key'
"""The unique key, or the index of the photo key: a photo key is global, so either reaches the same few rows and the
``rows_read`` bound of each test is what rules out a read of the project's copies."""


def test_q14_one_copy_is_read_by_its_unique_key(world: Any) -> None:
    conn, w = world
    key = w.keys[7]
    digest = conn.execute(
        'SELECT box_digest FROM outbound_copies WHERE photo_key = %s', (key,)
    ).fetchone()[0]
    plan = _plan(
        conn,
        copies.BY_KEY_SQL,
        {**KEY, 'project': w.project, 'photo': key, 'digest': digest},
        w.project,
    )
    _uses(plan, READ_KEY)
    assert rows_read(plan, 'outbound_copies') <= 5


def test_q14_the_insert_that_joins_an_existing_copy_arbitrates_on_the_unique_key(
    world: Any,
) -> None:
    conn, w = world
    params = {
        **KEY,
        'project': w.project,
        'photo': w.keys[9],
        'digest': 'a' * 64,
        'stamp': None,
    }
    _uses(
        _plan(conn, copies.INSERT_SQL, params, w.project, analyze=False), 'uq_outbound_copies_key'
    )


@pytest.mark.parametrize(
    ('statement', 'extra'),
    [
        (copies.TOUCH_SQL, {'every_s': 3600.0}),
        (copies.RESTART_SQL, {'after_s': 3600.0}),
        (copies.READY_SQL, {'method': 'segments', 'fallback': None, 'bytes': 10}),
        (copies.FAILED_SQL, {'reason': 'render_failed'}),
    ],
)
def test_a_state_change_goes_through_the_primary_key(
    world: Any, statement: Any, extra: dict[str, Any]
) -> None:
    conn, w = world
    _uses(
        _plan(
            conn,
            statement,
            {'project': w.project, 'copy': w.copy_keys[3], **extra},
            w.project,
            analyze=False,
        ),
        PRIMARY,
    )


def test_a_copy_named_by_its_wire_id_is_read_by_the_unique_copy_id(world: Any) -> None:
    """The byte-range check of a video copy (plan 15 section 4.10) reads the row a share file URL names."""
    conn, w = world
    copy_id = conn.execute(
        'SELECT copy_id FROM outbound_copies WHERE copy_key = %s', (w.copy_keys[5],)
    ).fetchone()[0]
    plan = _plan(conn, copies.BY_COPY_ID_SQL, {'project': w.project, 'copy_id': copy_id}, w.project)
    _uses(plan, 'uq_outbound_copies_copy_id')
    assert rows_read(plan, 'outbound_copies') <= 5


@pytest.mark.parametrize('statement', [copies.BY_COPY_KEYS_SQL, copies.DELETE_SQL])
def test_the_copies_of_a_page_are_read_and_deleted_by_the_primary_key(
    world: Any, statement: Any
) -> None:
    conn, w = world
    page = w.copy_keys[: copies.CHUNK]
    _uses(
        _plan(conn, statement, {'project': w.project, 'keys': page}, w.project, analyze=False),
        PRIMARY,
    )


def test_q15_the_copies_of_an_older_revision_are_a_keyset_walk_of_the_revision_index(
    world: Any,
) -> None:
    conn, w = world
    params = {
        'project': w.project,
        'current': 3,
        'after_revision': 0,
        'after_key': 0,
        'limit': copies.CHUNK,
    }
    plan = _plan(conn, copies.OLDER_REVISION_SQL, params, w.project)
    _uses(plan, 'ix_outbound_copies_revision')
    assert rows_read(plan, 'outbound_copies') <= SMALL
    later = {**params, 'after_revision': 1, 'after_key': w.copy_keys[ROWS // 2]}
    _uses(_plan(conn, copies.OLDER_REVISION_SQL, later, w.project), 'ix_outbound_copies_revision')


def test_q16_the_idle_and_failed_copies_are_a_keyset_walk_of_the_used_index(world: Any) -> None:
    conn, w = world
    now = dt.datetime.now(dt.UTC)
    params = {
        'project': w.project,
        'unused_before': now - dt.timedelta(days=30),
        'failed_before': now - dt.timedelta(days=1),
        'after_used': copies.EPOCH,
        'after_key': 0,
        'limit': copies.CHUNK,
    }
    plan = _plan(conn, copies.IDLE_SQL, params, w.project)
    _uses(plan, 'ix_outbound_copies_used')
    assert rows_read(plan, 'outbound_copies') <= SMALL


def test_the_photos_of_a_page_of_copies_are_read_by_their_primary_key(world: Any) -> None:
    conn, w = world
    page = w.keys[: copies.CHUNK]
    plan = _plan(
        conn, photo_reads.PHOTO_SOURCES_BY_KEY_SQL, {'project': w.project, 'keys': page}, w.project
    )
    _uses(plan, 'photos_pkey|pk_photos', 'photos')
    assert rows_read(plan, 'photos') <= SMALL


def test_q17_the_copy_state_of_a_page_reads_the_unique_key_by_the_pages_photo_keys(
    world: Any,
) -> None:
    """A page of 200 share or zip items: one statement, ``photo_key = ANY`` behind the project, no scan."""
    conn, w = world
    page = w.keys[:200]
    plan = _plan(
        conn,
        copies.STATES_SQL,
        {**KEY, 'project': w.project, 'keys': page},
        w.project,
    )
    _uses(plan, READ_KEY)
    assert rows_read(plan, 'outbound_copies') <= SMALL


def test_q17_the_batch_that_makes_the_missing_copies_arbitrates_on_the_unique_key(
    world: Any,
) -> None:
    conn, w = world
    params = {
        **KEY,
        'project': w.project,
        'photos': w.keys[:200],
        'digests': ['c' * 64] * 200,
    }
    _uses(
        _plan(conn, copies.INSERT_MANY_SQL, params, w.project, analyze=False),
        'uq_outbound_copies_key',
    )


def test_q17v_the_batch_that_makes_the_missing_video_copies_arbitrates_on_the_unique_key(
    world: Any,
) -> None:
    conn, w = world
    params = {
        **KEY,
        'part': 'video',
        'project': w.project,
        'photos': w.keys[:200],
        'digests': ['c' * 64] * 200,
        'stamps': ['e' * 64] * 200,
    }
    _uses(
        _plan(conn, copies.INSERT_MANY_VIDEO_SQL, params, w.project, analyze=False),
        'uq_outbound_copies_key',
    )


@pytest.mark.parametrize(
    ('statement', 'extra'),
    [
        (copies.TOUCH_MANY_SQL, {'every_s': 3600.0}),
        (copies.RESTART_MANY_SQL, {'after_s': 3600.0}),
    ],
)
def test_q17v_the_touch_and_the_restart_of_a_slice_go_through_the_primary_key(
    world: Any, statement: Any, extra: dict[str, Any]
) -> None:
    conn, w = world
    _uses(
        _plan(
            conn,
            statement,
            {'project': w.project, 'copies': w.copy_keys[:200], **extra},
            w.project,
            analyze=False,
        ),
        PRIMARY,
    )
