"""The definer key readers of revision 0024 answer the bound project's rows only, and refuse unbound.

Each function (``src/db/migrations/schema_0024/definer_reads.py``) reads its index past row-level
security, as its owner, so the project clause in its body is the one barrier between projects. Two
projects hold the same rows here (the same words, positions, track span and rule), so a body that lost
its clause would answer the other project's keys too. A call outside project scope (no scope bound, or
deployment scope) must raise, never fall back to every project.

The tables the functions read must keep the one direct policy the bodies reproduce: a policy that
gained a condition would need the same condition in each body.
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from psycopg import sql


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'db'))
from _app_plan import APP_ROLE, as_app
from _plan_seed import photos_only
from _research_seed import make_project
from _storage_seed import analyser

from src.db.migrations.schema_0024 import definer_reads
from src.db.migrations.schema_0047 import changes as colour_changes
from src.db.migrations.schema_0067 import apply as search_weight


if TYPE_CHECKING:
    from collections.abc import Iterator

    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

PHOTOS = 12
RULE = 'rule-shared'
BOX = 'box(point(10, 40), point(11, 41))'

# function -> (the call, the superuser statement of the keys it must answer for project %s)
CASES: dict[str, tuple[str, str]] = {
    'op_photos_matching': (
        "SELECT * FROM public.op_photos_matching(to_tsquery('simple', 'shared'), true)",
        'SELECT photo_key FROM photo_search WHERE project_id = %s',
    ),
    'op_state_photos_in_box': (
        f'SELECT * FROM public.op_state_photos_in_box({BOX})',
        'SELECT photo_key FROM photo_state WHERE project_id = %s AND lat IS NOT NULL',
    ),
    'op_capture_photos_in_box': (
        f'SELECT * FROM public.op_capture_photos_in_box({BOX})',
        'SELECT photo_key FROM photo_capture WHERE project_id = %s AND lat IS NOT NULL',
    ),
    'op_capture_photos_in_polygon': (
        "SELECT * FROM public.op_capture_photos_in_polygon(polygon '((10,40),(11,40),(11,41),(10,41))')",
        'SELECT photo_key FROM photo_capture WHERE project_id = %s AND lat IS NOT NULL',
    ),
    'op_tracks_spanning': (
        "SELECT * FROM public.op_tracks_spanning(TIMESTAMPTZ '2019-01-01 00:30+00')",
        'SELECT track_key FROM media_tracks WHERE project_id = %s',
    ),
    'op_rule_decision_claims': (
        f"SELECT photo_key FROM public.op_rule_decision_claims('{RULE}')",
        'SELECT photo_key FROM claims WHERE project_id = %s AND kind = $$exclusion_forced$$',
    ),
}
TABLES = ('photo_search', 'photo_signals', 'photo_state', 'photo_capture', 'media_tracks', 'claims')


def _seed(conn: Any, project: uuid.UUID, det: int) -> None:
    """``PHOTOS`` photos of ``project``, every one located in ``BOX``, matching the word ``shared``, coloured 2 and 3, and
    decided under ``RULE``; two tracks over the same hour."""
    photos_only(conn, project, PHOTOS)
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, taken_utc, time_source, lat, '
        'lon, location_source, favourite, hidden, archived, trashed_at, revision, updated_at) '
        "SELECT photo_key, project_id, TIMESTAMP '2019-01-01', NULL, 'exif', 40.5, 10.5, 'exif', "
        'false, false, false, NULL, 1, now() FROM photos WHERE project_id = %s',
        (project,),
    )
    conn.execute(
        'INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status, has_location, '
        "lat, lon) SELECT photo_key, project_id, %s, 'ok', true, 40.5, 10.5 FROM photos "
        'WHERE project_id = %s',
        (det, project),
    )
    conn.execute(
        'INSERT INTO photo_signals (photo_key, project_id, analyser_id, sharpness) '
        'SELECT photo_key, project_id, %s, 30 FROM photos WHERE project_id = %s',
        (det, project),
    )
    conn.execute(
        'INSERT INTO photo_search (photo_key, project_id, doc) '
        "SELECT photo_key, project_id, to_tsvector('simple', 'shared ' || photo_key) FROM photos "
        'WHERE project_id = %s',
        (project,),
    )
    conn.execute(
        'INSERT INTO media_tracks (project_id, source_kind, file_name, start_utc, end_utc, n_points, '
        'min_lat, min_lon, max_lat, max_lon, simplified, policy_applied) '
        "SELECT %s, 'gpx_file', 'track-' || g || '.gpx', TIMESTAMPTZ '2019-01-01 00:00+00', "
        "TIMESTAMPTZ '2019-01-01 01:00+00', 2, 40, 10, 41, 11, '[]', 'store' "
        'FROM generate_series(1, 2) AS g',
        (project,),
    )
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, payload) '
        "SELECT project_id, 'human', 'human', 'exclusion_forced', 'photo', photo_key, "
        "jsonb_build_object('rule_id', %s::text) FROM photos WHERE project_id = %s",
        (RULE, project),
    )


@pytest.fixture(scope='module')
def world(pg: PgDatabase) -> Iterator[tuple[Any, uuid.UUID, uuid.UUID]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        det = analyser(conn)
        tag = uuid.uuid4().hex[:6]
        alpha = make_project(conn, f'definer-a-{tag}')
        beta = make_project(conn, f'definer-b-{tag}')
        for project in (alpha, beta):
            _seed(conn, project, det)
        yield conn, alpha, beta


def _keys(conn: Any, statement: str, params: Any = None) -> set[int]:
    return {r[0] for r in conn.execute(statement, params).fetchall()}


#: what revision 0024 made, less what 0047 dropped (the colour filter reads ``photo_colours`` by its own index) and
#: with the word search as 0067 made it (a second argument: whether text read on objects may match)
LIVE_SIGNATURES = [
    s.replace('op_photos_matching(tsquery)', search_weight.NEW_SIGNATURE.removeprefix('public.'))
    for s in definer_reads.SIGNATURES
    if s not in colour_changes.DROPPED_FUNCTIONS
]


def test_every_definer_read_has_a_case() -> None:
    assert set(CASES) == {s.split('(')[0] for s in LIVE_SIGNATURES}


@pytest.mark.parametrize('name', sorted(CASES))
def test_a_call_bound_to_one_project_answers_its_rows_and_never_the_others(
    world: Any, name: str
) -> None:
    conn, alpha, beta = world
    call, owned = CASES[name]
    for bound, other in ((alpha, beta), (beta, alpha)):
        expected = _keys(conn, owned, (bound,))
        foreign = _keys(conn, owned, (other,))
        assert expected, f'{name}: the seed gave the project no rows'
        with as_app(conn, bound) as app:
            got = _keys(app, call)
        assert got == expected, name
        assert not got & foreign, name


@pytest.mark.parametrize('name', sorted(CASES))
def test_a_call_with_no_project_bound_is_refused(world: Any, name: str) -> None:
    conn, *_ = world
    call, _ = CASES[name]
    with conn.transaction(force_rollback=True):
        conn.execute(sql.SQL('SET LOCAL ROLE {}').format(sql.Identifier(APP_ROLE)))
        with pytest.raises(psycopg.errors.InsufficientPrivilege, match='project_scope_required'):
            conn.execute(call)


@pytest.mark.parametrize('name', sorted(CASES))
def test_a_call_in_deployment_scope_is_refused(world: Any, name: str) -> None:
    conn, *_ = world
    call, _ = CASES[name]
    with (
        pytest.raises(psycopg.errors.InsufficientPrivilege, match='project_scope_required'),
        as_app(conn, None) as app,
    ):
        app.execute(call)


def test_each_function_is_a_pinned_definer_the_public_cannot_call(world: Any) -> None:
    conn, *_ = world
    for signature in LIVE_SIGNATURES:
        row = conn.execute(
            'SELECT p.prosecdef, p.proconfig, coalesce(p.proacl::text[], ARRAY[]::text[]), '
            'has_function_privilege(%s, p.oid, $$EXECUTE$$) FROM pg_proc p '
            'WHERE p.oid = %s::regprocedure',
            (APP_ROLE, f'public.{signature}'),
        ).fetchone()
        assert row is not None, signature
        definer, config, acl, app_may = row
        assert definer, signature
        assert 'search_path=pg_catalog, pg_temp' in config, (signature, config)
        assert not [a for a in acl if a.startswith('=')], (signature, acl)
        assert app_may, signature


def test_the_tables_read_keep_the_one_direct_policy_the_bodies_reproduce(world: Any) -> None:
    conn, *_ = world
    rows = conn.execute(
        'SELECT tablename, count(*), min(qual), bool_and(permissive = $$PERMISSIVE$$) '
        'FROM pg_policies WHERE schemaname = $$public$$ AND tablename = ANY(%s) GROUP BY tablename',
        (list(TABLES),),
    ).fetchall()
    assert {r[0] for r in rows} == set(TABLES)
    quals = {r[2] for r in rows}
    assert all(r[1] == 1 and r[3] for r in rows), rows
    assert len(quals) == 1, quals
    (qual,) = quals
    assert 'op_scope_is_deployment()' in qual, qual
    assert 'project_id = ( SELECT op_scope_project()' in qual, qual
