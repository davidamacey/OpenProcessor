"""The three definer readers of revision 0092 answer the bound project's rows only, and refuse with no project bound
(plan 15 card PV5; pending the wave run, needs PostgreSQL 18).

Each function (``src/db/migrations/schema_0092/definer_reads.py``) reads its index past row-level security, as its
owner, so the project clause in its body is the one barrier between projects. Two projects hold the same plates here,
and one plate that only each holds, so a body that lost its clause would answer the other project's rows too. A call
outside project scope (no scope bound, or deployment scope) must raise, never fall back to every project.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import APP_ROLE, as_app
from _vehicle_world import PG_SEED
from fixtures.seed_cache import seed_handle
from psycopg import sql

from src.domain.region_text import lookalike_key


pytestmark = pytest.mark.db

ONLY_A = 'ZZONLYA1'
ONLY_B = 'ZZONLYB1'
BOX = '((-9.0,38.0),(-9.2,39.0))'


@pytest.fixture(scope='module')
def world(pg: Any) -> Any:
    handle = seed_handle(pg, PG_SEED)
    a, b = uuid.UUID(handle['project']), uuid.UUID(handle['other'])
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        for project, only in ((a, ONLY_A), (b, ONLY_B)):
            conn.execute(
                'UPDATE box_state SET text = %s, text_fold = %s WHERE project_id = %s AND item_key = (SELECT '
                'min(item_key) FROM box_state WHERE project_id = %s AND text_fold IS NOT NULL)',
                (only, only, project, project),
            )
            conn.execute(
                'UPDATE video_still_boxes SET text = %s, text_fold = %s WHERE still_box_key = (SELECT min(still_box_key) '
                "FROM video_still_boxes WHERE project_id = %s AND source = 'region')",
                (only, only, project),
            )
        yield conn, a, b


def _calls(keys: list[str]) -> dict[str, tuple[str, tuple[Any, ...]]]:
    return {
        'op_video_plate_near_keys': (
            'SELECT * FROM public.op_video_plate_near_keys(%s, 2, 10001)',
            (lookalike_key(ONLY_A),),
        ),
        'op_video_plate_fragment_keys': (
            'SELECT * FROM public.op_video_plate_fragment_keys(%s, 10001)',
            (lookalike_key('ZZONLY'),),
        ),
        'op_tracks_in_box': ('SELECT photo_key FROM public.op_tracks_in_box(%s::box)', (BOX,)),
    }


def test_the_video_keys_of_a_project_are_its_own_and_never_the_others(world: Any) -> None:
    conn, a, b = world
    for project, own, other in ((a, ONLY_A, ONLY_B), (b, ONLY_B, ONLY_A)):
        with as_app(conn, project) as app:
            fragment = {
                r[0]
                for r in app.execute(
                    'SELECT * FROM public.op_video_plate_fragment_keys(%s, 10001)',
                    (lookalike_key('ZZONLY'),),
                )
            }
            near = {
                r[0]
                for r in app.execute(
                    'SELECT * FROM public.op_video_plate_near_keys(%s, 2, 10001)',
                    (lookalike_key(own),),
                )
            }
        assert lookalike_key(own) in fragment
        assert lookalike_key(other) not in fragment
        assert lookalike_key(own) in near
        assert lookalike_key(other) not in near


def test_the_tracks_in_a_box_are_the_bound_projects_tracks(world: Any) -> None:
    conn, a, b = world
    for project, other in ((a, b), (b, a)):
        owned = {
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM video_object_tracks WHERE project_id = %s', (project,)
            )
        }
        foreign = {
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM video_object_tracks WHERE project_id = %s', (other,)
            )
        }
        with as_app(conn, project) as app:
            got = {r[0] for r in app.execute(_calls([])['op_tracks_in_box'][0], (BOX,))}
        assert got
        assert got <= owned
        assert not got & foreign


@pytest.mark.parametrize('name', sorted(_calls([])))
def test_a_call_with_no_project_bound_is_refused(world: Any, name: str) -> None:
    conn, *_ = world
    statement, params = _calls([lookalike_key(ONLY_A)])[name]
    with conn.transaction(force_rollback=True):
        conn.execute(sql.SQL('SET LOCAL ROLE {}').format(sql.Identifier(APP_ROLE)))
        with pytest.raises(psycopg.errors.InsufficientPrivilege, match='project_scope_required'):
            conn.execute(statement, params)


@pytest.mark.parametrize('name', sorted(_calls([])))
def test_a_call_in_deployment_scope_is_refused(world: Any, name: str) -> None:
    conn, *_ = world
    statement, params = _calls([lookalike_key(ONLY_A)])[name]
    with (
        pytest.raises(psycopg.errors.InsufficientPrivilege, match='project_scope_required'),
        as_app(conn, None) as app,
    ):
        app.execute(statement, params)


@pytest.mark.parametrize('name', sorted(_calls([])))
def test_each_function_is_a_pinned_definer_the_public_cannot_call(world: Any, name: str) -> None:
    conn, *_ = world
    row = conn.execute(
        'SELECT p.prosecdef, p.proconfig, coalesce(p.proacl::text[], ARRAY[]::text[]), '
        'has_function_privilege(%s, p.oid, $$EXECUTE$$) FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace '
        'WHERE n.nspname = $$public$$ AND p.proname = %s',
        (APP_ROLE, name),
    ).fetchone()
    assert row is not None, name
    definer, config, acl, app_may = row
    assert definer, name
    assert 'search_path=pg_catalog, pg_temp' in config, (name, config)
    assert not [a for a in acl if a.startswith('=')], (name, acl)
    assert app_may, name
