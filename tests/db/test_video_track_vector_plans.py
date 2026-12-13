"""Plan tests of the statements of a track's appearance vector (plan 14 section 4.8, card TK11a).

Every plan runs as the application role (``_app_plan.app_explain``) on a database seeded with 30,000 videos and three
object tracks in each (a neighbour project holds as many), the vectors of every track in a ``video_track`` space with
the ``vchordrq`` index the build makes. A function names the statement, the index it must use and the table it must not
scan; run with ``OP_CH2_SEED_DATABASE`` set. Pending the wave run (R9, R10).
"""

from __future__ import annotations

import asyncio
import re
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from _app_plan import APP_ROLE
from _library9_frame import (
    assert_plan,
    explain,
    named,
    planner_frame,
    planner_tables,
    psycopg_style,
    seed_planner,
    seeded_registry,
)
from fixtures.seed_cache import Seed

from src.db import vector_ddl
from src.db.repos import video_track_vectors
from src.domain.embedding_spaces import VectorIndexSpec
from src.services.erasure import catalogue
from src.services.vector_index.statements import create_index_statement


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

PHOTOS = 300_000
VIDEO_EVERY = 10
VIDEOS = PHOTOS // VIDEO_EVERY
TRACKS_PER_VIDEO = 3
SEEDED, seeded = seeded_registry()


@seeded('photo_state')
def _photo_states(conn: Any, project: uuid.UUID, base: int) -> None:
    """300,000 photos in time order, one in ten a video."""
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, revision, updated_at, media_kind) '
        "SELECT %(base)s + g, %(p)s, TIMESTAMP '2015-01-01' + g * interval '10 minutes', 1, now(), "
        "CASE WHEN g %% %(every)s = 0 THEN 'video' ELSE 'photo' END FROM generate_series(1, %(n)s) g",
        {'p': project, 'base': base, 'n': PHOTOS, 'every': VIDEO_EVERY},
    )


@seeded('video_object_tracks')
def _object_tracks(conn: Any, project: uuid.UUID, base: int) -> None:
    """Three tracks in each video (``track_key`` is the identity column: the loader never writes it)."""
    conn.execute(
        'INSERT INTO video_object_tracks (project_id, photo_key, track_no, class_name, start_s, end_s, '
        'best_t_s, best_box, score, n_frames) SELECT %(p)s, %(base)s + v * %(every)s, t, '
        "(ARRAY['car','person','dog','bike'])[1 + (v + t) %% 4], t, t + 30, t + 10, '{0.1,0.1,0.5,0.6}', 0.9, 30 "
        'FROM generate_series(1, %(n)s) v CROSS JOIN generate_series(1, %(per)s) t ORDER BY v, t',
        {'p': project, 'base': base, 'n': VIDEOS, 'every': VIDEO_EVERY, 'per': TRACKS_PER_VIDEO},
    )


@pytest.fixture(scope='module')
def world(planner: tuple[Any, dict[str, Any]]) -> tuple[Any, dict[str, Any]]:
    """``(connection, params)``: the project, some videos with tracks, and its ``video_track`` space of vectors."""
    conn, params = planner
    project = params['p']
    videos = [
        r[0]
        for r in conn.execute(
            'SELECT DISTINCT photo_key FROM video_object_tracks WHERE project_id = %s '
            'ORDER BY photo_key LIMIT 50',
            (project,),
        )
    ]
    lock_key = conn.execute('SELECT lock_key FROM projects WHERE id = %s', (project,)).fetchone()[0]
    table = vector_ddl.qualified(lock_key, 'video_track', 'plan_tracks')
    for statement in vector_ddl.create_statements(
        lock_key, 'video_track', 'plan_tracks', 8, app_role=APP_ROLE
    ):
        conn.execute(statement)
    conn.execute(
        f'INSERT INTO {table} (subject_key, project_id, input_rev, embedding) '  # nosec B608  validated name
        "SELECT track_key, project_id, 0, ('[' || array_to_string(ARRAY(SELECT ((track_key * k) % 97) / 97.0 "
        "FROM generate_series(1, 8) k), ',') || ']')::halfvec "
        'FROM video_object_tracks WHERE project_id = %s',
        (project,),
    )
    # the build's statement, made in the frame's connection (CONCURRENTLY cannot run in a transaction block)
    conn.execute(
        create_index_statement(table, VectorIndexSpec(lists=16, build_threads=2)).replace(
            'CONCURRENTLY ', ''
        )
    )
    conn.execute(f'VACUUM ANALYZE {table}')  # nosec B608  validated name
    return conn, {
        **params,
        'video': videos[0],
        'videos': videos,
        'table': table,
        'lock_key': lock_key,
    }


def test_the_track_keys_of_a_video_are_read_by_the_primary_key(world) -> None:
    conn, params = world
    assert_plan(
        conn,
        {**params, 'photo': params['video'], 'numbers': [1, 2, 3]},
        named(video_track_vectors._TRACK_KEYS),
        'video_object_tracks',
        'pk_video_object_tracks',
    )


def test_the_track_keys_of_a_set_of_videos_are_read_by_the_primary_key(world) -> None:
    conn, params = world
    assert_plan(
        conn,
        {**params, 'photos': params['videos']},
        named(video_track_vectors._KEYS_OF_VIDEOS),
        'video_object_tracks',
        'pk_video_object_tracks',
    )


def test_one_tracks_vector_is_read_by_the_primary_key_of_the_track_and_of_the_vector(world) -> None:
    conn, params = world
    found = explain(
        conn,
        psycopg_style(video_track_vectors.read_sql(params['table'])),
        {'photo': params['video'], 'number': 1},
        project=params['p'],
    )
    assert 'pk_video_object_tracks' in found, found
    assert re.search(r'_pkey', found), found
    assert 'Seq Scan on video_object_tracks' not in found, found
    assert not re.search(r'Seq Scan on v\d+_k_plan_tracks', found), found


def test_a_videos_track_vectors_are_deleted_by_the_tracks_read_in_the_statement(world) -> None:
    conn, params = world
    statement = psycopg_style(
        catalogue.video_track_vector_delete_statement(params['lock_key'], 'plan_tracks')
    ).replace(':keys', '%(keys)s')
    found = explain(conn, statement, {'keys': params['videos']}, project=params['p'])
    assert 'pk_video_object_tracks' in found, found
    assert 'Seq Scan on video_object_tracks' not in found, found


@pytest.mark.parametrize('after', [False, True])
def test_the_nearest_tracks_are_an_ordered_scan_of_the_vchordrq_index_and_join_the_tracks_by_key(
    world, after: bool
) -> None:
    """The statement ``video_track_vectors.nearest_tracks`` runs, with the index's probes set: the vectors come from
    the index in distance order and each candidate track is joined by ``uq_video_object_tracks_key`` and its video's
    state by primary key, never a scan."""
    conn, params = world
    sql = psycopg_style(video_track_vectors.nearest_sql(params['table'], after=after))
    bound: dict[str, Any] = {
        'project': params['p'],
        'vector': '[0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5]',
        'k': 50,
    }
    if after:
        bound |= {'after_distance': 0.01, 'after_key': 1}
    found = explain(conn, sql, bound, project=params['p'])
    assert re.search(r'Index Scan using r[qs]_\w+', found), found
    assert 'Seq Scan on video_object_tracks' not in found, found
    assert 'Seq Scan on photo_state' not in found, found


class _NoRows:
    def __iter__(self) -> Any:
        return iter(())

    def scalar_one_or_none(self) -> None:
        return None


class _Recorder:
    """The session the repository functions run on in the two tests below: it keeps the statement and the binds the
    function sends, so the plan is that of the statement the function runs and never a copy of its text."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, dict[str, Any]]] = []

    async def execute(self, statement: Any, params: dict[str, Any]) -> Any:
        self.sent.append((psycopg_style(statement), params))
        return _NoRows()

    def only(self) -> tuple[str, dict[str, Any]]:
        assert len(self.sent) == 1, self.sent
        return self.sent[0]


def test_read_vector_sends_the_statement_the_primary_key_plan_covers(world) -> None:
    conn, params = world
    session = _Recorder()
    space: Any = SimpleNamespace(vector_table=params['table'])
    asyncio.run(video_track_vectors.read_vector(session, space, params['video'], 1))  # type: ignore[arg-type]
    sql, bound = session.only()
    found = explain(conn, sql, bound, project=params['p'])
    assert 'pk_video_object_tracks' in found, found
    assert 'Seq Scan on video_object_tracks' not in found, found


def test_nearest_tracks_sends_the_ordered_index_scan_of_its_page(world) -> None:
    conn, params = world
    session = _Recorder()
    space: Any = SimpleNamespace(vector_table=params['table'])
    asyncio.run(
        video_track_vectors.nearest_tracks(
            session,  # type: ignore[arg-type]
            params['p'],
            space,
            '[0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5]',
            k=50,
        )
    )
    sql, bound = session.only()
    found = explain(conn, sql, bound, project=params['p'])
    assert re.search(r'Index Scan using r[qs]_\w+', found), found
    assert 'Seq Scan on video_object_tracks' not in found, found


def _seed(conn: Any) -> dict[str, str]:
    return seed_planner(conn, SEEDED)


PG_MODULE_OWN_SEED = Seed(_seed, defer_foreign_keys=planner_tables(SEEDED))
"""Keep last: the tables are those of every loader above."""


@pytest.fixture(scope='module')
def planner(pg_module_own: Any) -> Any:
    yield from planner_frame(pg_module_own, PG_MODULE_OWN_SEED)
