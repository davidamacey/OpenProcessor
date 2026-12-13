"""Plans of the library queries (pending the wave run: needs PostgreSQL 18 and about 100,000 photos).

Each statement below is the query a library lane runs and each index is the one revision ``0019_library``
made for it (``schema_0019/indexes.py``): the plan must name that index and hold no sequential scan of its
large table. The planner keeps its defaults. Following ``test_state_plans.py``: when ``OP_CH2_SEED_PROJECT``
names a project, the plans are read against that project's tables as the harness owner role (no set-up);
otherwise ``_library_seed.seed_library`` builds a library of 100,000 photos beside a neighbour's rows.
"""

from __future__ import annotations

import os
import uuid
from typing import Any

import _library_seed as seed
import psycopg
import pytest
from _app_plan import app_explain, app_plan_with_bodies
from fixtures.seed_cache import Seed, seed_handle


pytestmark = pytest.mark.db

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')
TAKEN_AFTER = '2023-01-01'
NOW = '2026-01-01'
TAKEN = 'ORDER BY taken_local DESC NULLS LAST, photo_key DESC LIMIT 100'

# (index, large table, statement with :p the project); a name may be asked of several statements
CASES: tuple[tuple[str, str, str], ...] = (
    (
        'ix_photo_state_taken',
        'photo_state',
        f"SELECT photo_key FROM photo_state WHERE project_id = %(p)s AND taken_local < '{NOW}' {TAKEN}",
    ),
    (
        'ix_photo_state_favourite',
        'photo_state',
        f'SELECT photo_key FROM photo_state WHERE project_id = %(p)s AND favourite {TAKEN}',
    ),
    (
        'ix_photo_state_hidden_archived',
        'photo_state',
        f'SELECT photo_key FROM photo_state WHERE project_id = %(p)s AND (hidden OR archived) {TAKEN}',
    ),
    (
        'ix_photo_state_trashed',
        'photo_state',
        ('SELECT photo_key FROM photo_state WHERE project_id = %(p)s AND trashed_at IS NOT NULL '
        'ORDER BY trashed_at DESC, photo_key DESC LIMIT 100'),
    ),
    (
        'ix_photo_state_added',
        'photo_state',
        'SELECT photo_key FROM photo_state WHERE project_id = %(p)s ORDER BY photo_key DESC LIMIT 100',
    ),
    (
        'ix_photo_state_location',
        'photo_state',
        'SELECT * FROM public.op_state_photos_in_box(box(point(-5, 31), point(-4.5, 31.5)))',
    ),
    (
        'ix_geo_places_point',
        'geo_places',
        'SELECT geonames_id FROM geo_places ORDER BY point(lon, lat) <-> point(11.5, 48.1) LIMIT 1',
    ),
    (
        'ix_photo_capture_serial',
        'photo_capture',
        "SELECT photo_key FROM photo_capture WHERE project_id = %(p)s AND camera_serial = 'SN10'",
    ),
    (
        'ix_photo_places_filter',
        'photo_places',
        ('SELECT admin1, geonames_id, count(*) FROM photo_places WHERE project_id = %(p)s '
        "AND country_code = 'DE' GROUP BY admin1, geonames_id"),
    ),
    (
        'ix_membership_state_subject',
        'membership_state',
        ('SELECT entity_key FROM membership_state WHERE project_id = %(p)s AND subject_kind = %(photo)s '
        'AND subject_key = ANY(%(keys)s)'),
    ),
    (
        'ix_entity_edges_subject',
        'entity_edges',
        ("SELECT entity_key FROM entity_edges WHERE project_id = %(p)s AND subject_kind = 'face' "
        'AND subject_key = ANY(%(keys)s)'),
    ),
    (
        'ix_entity_state_list',
        'entity_state',
        ("SELECT entity_key FROM entity_state WHERE project_id = %(p)s AND kind = 'keyword' "
        'ORDER BY member_count DESC, entity_key LIMIT 100'),
    ),
    (
        'ix_claims_entity_fields',
        'claims',
        ("SELECT claim_id FROM claims WHERE subject_entity_key = %(entity)s AND subject_kind = 'entity' "
        "AND kind NOT IN ('member_added', 'member_removed') ORDER BY claim_id"),
    ),
    (
        'ix_photo_provenance_origin',
        'photo_provenance',
        ("SELECT photo_key FROM photo_provenance WHERE origin_project_slug = 'src-0' "
        'AND origin_image_id = %(image)s'),
    ),
    (
        'ix_photo_files_sha256',
        'photo_files',
        ('SELECT photo_key FROM photo_files WHERE project_id = %(p)s '
        "AND content_sha256 = sha256(convert_to('s10', 'UTF8'))"),
    ),
    (
        'ix_label_operations_recent',
        'label_operations',
        'SELECT id FROM label_operations WHERE project_id = %(p)s ORDER BY created_at DESC, id DESC LIMIT 50',
    ),
    (
        'ix_media_tracks_start',
        'media_tracks',
        ('SELECT track_key FROM media_tracks WHERE project_id = %(p)s '
        "AND start_utc <= TIMESTAMPTZ '2019-06-01' ORDER BY start_utc DESC, track_key DESC LIMIT 1"),
    ),
    (
        'ix_media_track_points_time',
        'media_track_points',
        ('SELECT seq FROM media_track_points WHERE track_key = %(track)s '
        "AND t_utc >= TIMESTAMPTZ '2019-01-02' ORDER BY t_utc LIMIT 1"),
    ),
    (
        'ix_library_videos_recent',
        'library_videos',
        'SELECT video_key FROM library_videos WHERE project_id = %(p)s ORDER BY video_key DESC LIMIT 100',
    ),
    (
        'ix_library_videos_time',
        'library_videos',
        ('SELECT video_key FROM library_videos WHERE project_id = %(p)s '
        "AND start_utc >= TIMESTAMPTZ '2019-03-01' AND start_utc <= TIMESTAMPTZ '2019-03-02' "
        'ORDER BY start_utc, video_key LIMIT 100'),
    ),
    (
        'ix_media_tracks_video',
        'media_tracks',
        'SELECT track_key FROM media_tracks WHERE video_key = %(video)s',
    ),
    (
        'ix_video_playables_lru',
        'video_playables',
        ("SELECT playable_key FROM video_playables WHERE state = 'ready' "
        'ORDER BY last_played_at, playable_key LIMIT 100'),
    ),
    (
        'ix_photo_search_doc',
        'photo_search',
        "SELECT * FROM public.op_photos_matching(plainto_tsquery('op_simple', 'word42'), false)",
    ),
)  # fmt: skip


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    return {'project': str(seed.seed_library(conn))}


PG_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def planner(pg):
    """``(connection, params)``: the harness project of the gate, or a library of our own."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        if SEED_PROJECT:
            row = conn.execute(
                'SELECT id FROM projects WHERE slug = %s', (SEED_PROJECT,)
            ).fetchone()
            assert row, f'OP_CH2_SEED_PROJECT names no project: {SEED_PROJECT}'
            project = row[0]
        else:
            project = uuid.UUID(seed_handle(pg, PG_SEED)['project'])
        entity = conn.execute(
            'SELECT entity_key FROM entities WHERE project_id = %s ORDER BY entity_key LIMIT 1',
            (project,),
        ).fetchone()
        track = conn.execute(
            'SELECT track_key FROM media_tracks WHERE project_id = %s ORDER BY track_key LIMIT 1',
            (project,),
        ).fetchone()
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 50',
                (project,),
            )
        ]
        video = conn.execute(
            'SELECT video_key FROM media_tracks WHERE project_id = %s AND video_key IS NOT NULL '
            'ORDER BY track_key LIMIT 1',
            (project,),
        ).fetchone()
        yield (
            conn,
            {
                'video': video[0] if video else 0,
                'p': project,
                'photo': 'photo',
                'keys': keys,
                'entity': entity[0] if entity else 0,
                'track': track[0] if track else 0,
                'image': uuid.uuid4(),
            },
        )


def explain(conn: Any, statement: str, params: dict[str, Any]) -> str:
    """The plan as the application role; a statement that calls a definer function (its body reads the
    index for the bound project, ``schema_0024/definer_reads.py``) is run bound to ``p`` and its plan
    carries the body's."""
    if 'public.op_' in statement:
        return app_plan_with_bodies(conn, statement, params, project=params['p'])
    plan = app_explain(conn, 'EXPLAIN ' + statement, params)
    return '\n'.join(r[0] for r in plan.fetchall())


@pytest.mark.parametrize(('index', 'table', 'statement'), CASES, ids=[c[0] for c in CASES])
def test_each_library_query_uses_its_index_and_never_scans_its_table(
    planner, index: str, table: str, statement: str
) -> None:
    conn, params = planner
    plan = explain(conn, statement, params)
    assert index in plan, f'{index} is not used:\n{plan}'
    assert f'Seq Scan on {table}' not in plan, plan
    assert f'Parallel Seq Scan on {table}' not in plan, plan


def test_the_per_project_word_search_reads_the_project_and_the_words_in_one_gin_scan(
    planner,
) -> None:
    """``gin (project_id, doc)``: both conditions are the index's own, none is left to a filter."""
    conn, params = planner
    plan = explain(
        conn,
        "SELECT * FROM public.op_photos_matching(websearch_to_tsquery('op_simple', 'word42'))",
        params,
    )
    assert 'ix_photo_search_doc' in plan, plan
    assert 'Seq Scan on photo_search' not in plan, plan
    conditions = [line for line in plan.splitlines() if 'Index Cond' in line]
    assert any('project_id' in line and 'doc @@' in line for line in conditions), plan
    assert 'Filter: (project_id' not in plan, plan


def test_the_search_index_is_a_two_column_gin_over_the_project_and_the_words(pg) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            "SELECT indexdef FROM pg_indexes WHERE indexname = 'ix_photo_search_doc'"
        ).fetchone()
    assert row is not None
    assert 'USING gin (project_id, doc)' in row[0], row[0]


def test_every_index_the_migration_made_for_a_library_query_has_a_case() -> None:
    from _library_plan import CONCURRENT_INDEXES, PARTIAL_INDEXES, PLAIN_INDEXES

    # the foreign-key indexes of the new tables serve cascades, not a library query
    foreign_keys = {
        'ix_video_playables_video_key',
        'ix_media_track_points_project_id',
        'ix_photo_search_project_id',
    }
    queried = (PARTIAL_INDEXES | PLAIN_INDEXES) - foreign_keys
    assert queried == {c[0] for c in CASES}, sorted(queried ^ {c[0] for c in CASES})
    assert set(CONCURRENT_INDEXES) <= queried
