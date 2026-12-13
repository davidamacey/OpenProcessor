"""Plans of the reads the new indexes of revisions 0081 and 0082 serve, as the application role (pending the wave run:
needs PostgreSQL 18).

Two projects of the same size (``ROWS``) side by side, so a project filter is selective, then ``EXPLAIN (ANALYZE, FORMAT
JSON)`` of one statement as the application role bound to the first (``_app_plan.app_explain``): row-level security
makes a policy qual a barrier, and a user qual may serve as an index condition only when every function and operator in
it is leakproof (https://www.postgresql.org/docs/18/ddl-rowsecurity.html, ``LEAKPROOF`` in
https://www.postgresql.org/docs/18/sql-createfunction.html). Equality and ordering of ``text``, ``bigint`` and
``timestamptz`` are; ``txt.lookalike_key`` (only a superuser may mark a function leakproof), ``LIKE``, array containment
and ``point <@ box`` are not: so the key of a photo's plate is the stored column ``box_state.text_key`` (revision
0091), compared by equality, never the function over ``text_fold``. Pass rule: the plan names the index and the rows
it reads stay a small multiple of the rows it returns.

The look-alike key on ``box_state`` has two tests: the index is used and no sequential scan runs (the plan of the card),
and the key is an index condition (the rows read stay near the rows returned). The second is the requirement under
row-level security; the expression index of revision 0081 failed it (the key read every plate row of the project), and
revision 0091's stored column is the fix.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import _storage_seed as seed
import psycopg
import pytest
from _app_plan import app_explain, rows_read
from _item_read_support import new_project, seed_photos
from sqlalchemy.dialects import postgresql

from src.db.repos import following_alerts
from src.domain.region_text import lookalike_key


pytestmark = pytest.mark.db

ROWS = 20_000
SMALL = 60
"""Rows a keyed read may touch: the matches and a page or two of slack."""


class World:
    def __init__(self, a: uuid.UUID, b: uuid.UUID, clip: dict[str, Any]) -> None:
        self.a, self.b, self.clip = a, b, clip


def _seed_project(conn: psycopg.Connection[Any], project: uuid.UUID) -> dict[str, Any]:
    photos = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key', (project,)
        )
    ]
    conn.execute(
        'INSERT INTO items (project_id, photo_key, crop_id) SELECT project_id, photo_key, gen_random_uuid() '
        'FROM photos WHERE project_id = %s',
        (project,),
    )
    # one plate box per item: the fold is distinct, and one in fifty ends in a letter that has a look-alike
    conn.execute(
        'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, score, detector, text, text_fold, '
        "ordinal) SELECT project_id, item_key, 'b0', '{0.1,0.1,0.2,0.3}', 'accepted', 0.9, 'plate_detector', "
        "'P' || item_key, 'P' || item_key || CASE WHEN item_key %% 50 = 0 THEN 'O' ELSE '' END, 0 "
        'FROM items WHERE project_id = %s',
        (project,),
    )
    analyser = seed.analyser(conn, 'video_objects', 'plans.objects', '1')
    reads = seed.analyser(conn, 'video_object_reads', 'plans.reads', '1')
    clip = photos[0]
    frame = seed.scalar(
        conn,
        'INSERT INTO video_frames (project_id, photo_key, t_s, segment_no) VALUES (%s, %s, 1, 0) '
        'RETURNING video_frame_key',
        (project, clip),
    )
    parent = seed.scalar(
        conn,
        'INSERT INTO video_still_boxes (project_id, photo_key, video_frame_key, source, ordinal, track_no, '
        "class_name, analyser_id, box, score) VALUES (%s, %s, %s, 'object', 0, 1, 'car', %s, "
        "'{0.1,0.1,0.5,0.6}', 0.9) RETURNING still_box_key",
        (project, clip, frame, analyser),
    )
    conn.execute(
        'INSERT INTO video_still_boxes (project_id, photo_key, video_frame_key, source, ordinal, track_no, '
        'class_name, analyser_id, box, score, parent_still_box_key, text, text_fold, text_tier) '
        "SELECT %s, %s, %s, 'region', g, 1, 'plate', %s, '{0.2,0.2,0.3,0.25}', 0.8, %s, 'R' || g, "
        "'R' || g || CASE WHEN g %% 50 = 0 THEN 'O' ELSE '' END, 'confident' FROM generate_series(1, %s) g",
        (project, clip, frame, analyser, parent, ROWS),
    )
    conn.execute(
        'INSERT INTO video_object_tracks (project_id, photo_key, track_no, class_name, start_s, end_s, best_t_s, '
        "best_box, score, n_frames, start_utc, end_utc) SELECT project_id, photo_key, 1, 'car', 0, 5, 1, "
        "'{0.1,0.1,0.5,0.6}', 0.9, 3, timestamptz '2026-01-01' + photo_key * interval '1 minute', "
        "timestamptz '2026-01-01' + photo_key * interval '1 minute' + interval '5 seconds' FROM photos "
        'WHERE project_id = %s',
        (project,),
    )
    conn.execute(
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        "SELECT photo_key, project_id, 'video_object_reads', %s, 'done' FROM photos WHERE project_id = %s",
        (reads, project),
    )
    conn.execute(
        'INSERT INTO following_alerts (project_id, identity_kind, first_utc, last_utc, span_s, path_m, '
        'n_sightings, n_episodes, n_places, n_turns, rule_digest, state) '
        "SELECT %s, 'text', timestamptz '2026-01-01' + g * interval '1 minute', "
        "timestamptz '2026-01-01' + g * interval '1 minute' + interval '10 minutes', 600, 5000, 3, 3, 3, 2, "
        "'d', CASE WHEN g %% 10 = 0 THEN 'open' ELSE 'dismissed' END FROM generate_series(1, %s) g",
        (project, ROWS // 4),
    )
    # the first half of the alerts has a member, the rest none: the memberless delete finds the second half
    conn.execute(
        'INSERT INTO following_alert_sightings (alert_key, photo_key, track_no, project_id) '
        'SELECT a.alert_key, p.photo_key, 1, a.project_id FROM (SELECT alert_key, project_id, '
        'row_number() OVER (ORDER BY alert_key) AS n FROM following_alerts WHERE project_id = %s) a '
        'JOIN (SELECT photo_key, row_number() OVER (ORDER BY photo_key) AS n FROM photos WHERE project_id = %s) p '
        'ON p.n = a.n WHERE a.n <= %s',
        (project, project, ROWS // 8),
    )
    conn.execute(
        'INSERT INTO outbound_copies (project_id, photo_key, part, privacy_revision, styles, box_digest, recipe, '
        "used_at) SELECT %s, %s, 'pictures', 1 + g %% 5, 'face=show;plate=blur', md5(g::text) || md5(g::text), 1, "
        "now() - g * interval '1 minute' FROM generate_series(1, %s) g",
        (project, clip, ROWS),
    )
    return {'photos': photos, 'clip': clip}


@pytest.fixture(scope='module')
def world(pg) -> Iterator[tuple[psycopg.Connection[Any], World]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        # the seed writes as a recipe does, JIT off (``seed_cache.RECIPE_OPTIONS``): the text keys of each
        # still box are a function call per row, which JIT compiled again for every row
        conn.execute('SET jit = off')
        a, b = new_project(conn), new_project(conn)
        seed_photos(conn, [a, b], ROWS)
        clip_a = _seed_project(conn, a)
        _seed_project(conn, b)
        conn.execute('RESET jit')
        for table in (
            'photos',
            'items',
            'box_state',
            'video_frames',
            'video_still_boxes',
            'video_object_tracks',
            'analysis_ledger',
            'following_alerts',
            'following_alert_sightings',
            'outbound_copies',
        ):
            conn.execute(f'VACUUM ANALYZE {table}')  # nosec B608  fixed names
        yield conn, World(a, b, clip_a)


def _plan(
    conn: psycopg.Connection[Any], sql: str, params: dict[str, Any], project: uuid.UUID
) -> dict[str, Any]:
    rows = app_explain(
        conn, 'EXPLAIN (ANALYZE, FORMAT JSON) ' + sql, params, project=project
    ).fetchall()
    plan = rows[0][0]
    plan = plan if isinstance(plan, list) else json.loads(plan)
    return plan[0]['Plan']


def _nodes(node: dict[str, Any]) -> Iterator[dict[str, Any]]:
    yield node
    for child in node.get('Plans', []):
        yield from _nodes(child)


def _uses(plan: dict[str, Any], index: str, table: str) -> None:
    assert index in {n['Index Name'] for n in _nodes(plan) if 'Index Name' in n}, json.dumps(plan)[
        :700
    ]
    found = [
        n for n in _nodes(plan) if n['Node Type'] == 'Seq Scan' and n.get('Relation Name') == table
    ]
    assert not found, f'a sequential scan of {table}: {json.dumps(plan)[:700]}'


# --- the look-alike key of a stored fold on box_state (0081) -----------------------------------------

KEY_QUERY = (
    'SELECT b.item_key FROM box_state b WHERE b.project_id = %(p)s AND b.text_key = ANY(%(k)s)'
)


def test_the_look_alike_key_read_of_box_state_uses_its_index_and_never_scans_the_table(
    world,
) -> None:
    conn, w = world
    keys = [lookalike_key('P50O'), lookalike_key('P100O')]
    plan = _plan(conn, KEY_QUERY, {'p': w.a, 'k': keys}, w.a)
    _uses(plan, 'ix_box_state_text_key', 'box_state')


def test_the_look_alike_key_is_an_index_condition_so_the_read_touches_only_its_matches(
    world,
) -> None:
    """A qual on ``txt.lookalike_key`` is not leakproof, so under row-level security it is a filter over the project's
    plate rows, not an index condition; the stored column is. This test is the requirement: the rows the scans read
    stay near the rows returned."""
    conn, w = world
    plan = _plan(conn, KEY_QUERY, {'p': w.a, 'k': [lookalike_key('P50O')]}, w.a)
    assert rows_read(plan, 'box_state') <= SMALL, rows_read(plan, 'box_state')


def test_the_strict_fold_read_of_box_state_is_still_an_index_condition(world) -> None:
    conn, w = world
    plan = _plan(
        conn,
        'SELECT b.item_key FROM box_state b WHERE b.project_id = %(p)s AND b.text_fold = ANY(%(f)s)',
        {'p': w.a, 'f': ['P50O', 'P100O']},
        w.a,
    )
    _uses(plan, 'ix_box_state_text', 'box_state')
    assert rows_read(plan, 'box_state') <= SMALL


# --- the plate readings of a video (0082) -----------------------------------------------------------------


def test_a_video_plate_by_its_strict_fold_and_by_its_key_reads_its_matches_only(world) -> None:
    conn, w = world
    by_fold = _plan(
        conn,
        'SELECT r.still_box_key FROM video_still_boxes r WHERE r.project_id = %(p)s AND r.text_fold = ANY(%(f)s)',
        {'p': w.a, 'f': ['R50O']},
        w.a,
    )
    _uses(by_fold, 'ix_video_still_boxes_text', 'video_still_boxes')
    assert rows_read(by_fold, 'video_still_boxes') <= SMALL
    by_key = _plan(
        conn,
        'SELECT r.still_box_key FROM video_still_boxes r WHERE r.project_id = %(p)s AND r.text_key = ANY(%(k)s)',
        {'p': w.a, 'k': [lookalike_key('R50O')]},
        w.a,
    )
    _uses(by_key, 'ix_video_still_boxes_key', 'video_still_boxes')
    assert rows_read(by_key, 'video_still_boxes') <= SMALL


def test_the_tracks_of_a_window_of_time_walk_the_seen_index(world) -> None:
    """Q6: the window is a range on a ``timestamptz`` column, which is leakproof."""
    conn, w = world
    start = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=10_000)
    plan = _plan(
        conn,
        'SELECT t.photo_key, t.track_no FROM video_object_tracks t WHERE t.project_id = %(p)s '
        "AND t.start_utc >= %(a)s AND t.start_utc < %(b)s AND t.class_name = 'car'",
        {'p': w.a, 'a': start, 'b': start + timedelta(minutes=30)},
        w.a,
    )
    _uses(plan, 'ix_video_object_tracks_seen', 'video_object_tracks')
    assert rows_read(plan, 'video_object_tracks') <= 4 * 30


def test_the_sweep_work_list_after_a_cursor_walks_the_ledger_index(world) -> None:
    """Q12: the videos whose reads became done after ``(updated_at, photo_key)``, a page of them."""
    conn, w = world
    plan = _plan(
        conn,
        "SELECT l.photo_key FROM analysis_ledger l WHERE l.project_id = %(p)s AND l.kind IN ('video_track_places', "
        "'video_object_reads') AND l.state = 'done' AND l.updated_at >= %(t)s "
        'ORDER BY l.updated_at, l.photo_key LIMIT 500',
        {'p': w.a, 't': datetime(2020, 1, 1, tzinfo=UTC)},
        w.a,
    )
    _uses(plan, 'ix_analysis_ledger_video_done', 'analysis_ledger')
    assert rows_read(plan, 'analysis_ledger') <= 4 * 500


# --- the alerts and the burned copies (0082) --------------------------------------------------------------


def test_the_open_alerts_newest_first_are_a_page_of_the_open_index(world) -> None:
    """Q7."""
    conn, w = world
    plan = _plan(
        conn,
        "SELECT a.alert_key FROM following_alerts a WHERE a.project_id = %(p)s AND a.state = 'open' "
        'ORDER BY a.last_utc DESC, a.alert_key DESC LIMIT 50',
        {'p': w.a},
        w.a,
    )
    _uses(plan, 'ix_following_alerts_open', 'following_alerts')
    assert rows_read(plan, 'following_alerts') <= 4 * 50


def test_one_burned_copy_by_its_key_is_the_unique_index(world) -> None:
    """Q14."""
    conn, w = world
    plan = _plan(
        conn,
        'SELECT c.copy_key FROM outbound_copies c WHERE c.project_id = %(p)s AND c.photo_key = %(ph)s '
        "AND c.part = 'pictures' AND c.privacy_revision = 3 AND c.styles = 'face=show;plate=blur' "
        'AND c.box_digest = md5(%(g)s) || md5(%(g)s) AND c.recipe = 1',
        {'p': w.a, 'ph': w.clip['clip'], 'g': '3'},
        w.a,
    )
    _uses(plan, 'uq_outbound_copies_key', 'outbound_copies')
    assert rows_read(plan, 'outbound_copies') <= 5


def test_the_copies_of_an_older_revision_and_the_unused_ones_are_pages_of_their_indexes(
    world,
) -> None:
    """Q15 and Q16."""
    conn, w = world
    older = _plan(
        conn,
        'SELECT c.copy_key FROM outbound_copies c WHERE c.project_id = %(p)s AND c.privacy_revision < 3 '
        'ORDER BY c.privacy_revision, c.copy_key LIMIT 500',
        {'p': w.a},
        w.a,
    )
    _uses(older, 'ix_outbound_copies_revision', 'outbound_copies')
    assert rows_read(older, 'outbound_copies') <= 4 * 500
    unused = _plan(
        conn,
        'SELECT c.copy_key FROM outbound_copies c WHERE c.project_id = %(p)s AND c.used_at < %(t)s '
        'ORDER BY c.used_at, c.copy_key LIMIT 500',
        {'p': w.a, 't': datetime.now(UTC) - timedelta(days=5)},
        w.a,
    )
    _uses(unused, 'ix_outbound_copies_used', 'outbound_copies')
    assert rows_read(unused, 'outbound_copies') <= 4 * 500


# --- the memberless-alert delete (the one statement this lane adds) -----------------------------------------


def test_the_memberless_delete_reads_the_projects_alerts_and_probes_the_members_by_key(
    world,
) -> None:
    conn, w = world
    # the statement the repository runs, compiled as the driver sends it, never a copy of its text
    compiled = following_alerts.delete_memberless_statement(w.a).compile(
        dialect=postgresql.dialect()
    )
    # EXPLAIN ANALYZE inside the rolled-back transaction of as_app
    plan = _plan(conn, str(compiled), compiled.params, w.a)
    names = {n['Index Name'] for n in _nodes(plan) if 'Index Name' in n}
    assert (
        'pk_following_alert_sightings' in names or 'ix_following_alert_sightings_track' in names
    ), json.dumps(plan)[:700]
    found = [
        n
        for n in _nodes(plan)
        if n['Node Type'] == 'Seq Scan' and n.get('Relation Name') == 'following_alert_sightings'
    ]
    assert not found or found[0]['Plan Rows'] < 1000, json.dumps(plan)[:700]
