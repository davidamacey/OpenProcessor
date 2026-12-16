"""Plans of the statements the re-analysis of videos reads (pending the wave run: PostgreSQL 18).

Read against the library of ``test_video_plans``, through its ``world`` fixture, as the application role under
row-level security: each statement is the repository's own text, not a copy. A statement that walks the library's
videos or ledger rows must use its index and never scan the table.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import pytest
import test_video_plans as video_plans
from _site_plan import assert_statement_plan
from _storage_seed import analyser
from _video_world import VIDEO_WORLD_SEED
from fixtures.postgres import point_settings_at
from fixtures.seed_cache import Seed

from src.db.repos import video_moment_reads, video_reanalysis_reads as reads
from src.db.session import async_session_factory, project_tx


pytestmark = pytest.mark.db

planner = video_plans.planner
world = video_plans.world


def _extras(conn: Any, handle: dict[str, str]) -> dict[str, str]:
    """The video world, and a ``video_reanalysis`` refusal for every fourth video of each project: the ledger the
    missing-stage read excludes by key holds thousands of rows of that kind, as a library that has run nightly
    passes does, so a probe per candidate video, not one pass over a near-empty kind, is the plan to read."""
    conn.execute(
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state, reason) '
        "SELECT v.photo_key, v.project_id, %(kind)s, %(a)s, 'skipped', %(reason)s FROM library_videos v "
        'WHERE (v.photo_key / 10) %% 4 = 0',
        {'kind': reads.SKIPPED_KIND, 'reason': reads.WOULD_DROP, 'a': analyser(conn)},
    )
    conn.execute('VACUUM ANALYZE analysis_ledger')
    return handle


PG_MODULE_OWN_SEED = Seed(_extras, on=VIDEO_WORLD_SEED)


@pytest.fixture
def pg_env(pg_module_own: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> Any:
    """The settings point at the module's own database, the one ``world`` reads, so a service the test calls
    through ``bound_async_engine`` sees the videos the plans are explained over."""
    yield from point_settings_at(pg_module_own, monkeypatch, tmp_path)


def test_the_stored_choice_of_a_set_of_videos_is_read_by_their_key(world) -> None:
    conn, params = world
    bound = {**params, 'project': params['p'], 'keys': params['videos']}
    assert_statement_plan(
        conn,
        bound,
        video_plans._own(reads._CHOICES_OF),
        'library_videos',
        'uq_library_videos_photo',
    )


def test_the_videos_that_lack_a_stage_walk_the_videos_by_key_and_read_each_ledger_row_by_its_key(
    world,
) -> None:
    conn, params = world
    bound = {
        **params,
        'project': params['p'],
        'after': 0,
        'stage': 'ocr',
        'skipped': reads.SKIPPED_KIND,
        'would_drop': reads.WOULD_DROP,
        'n': 1_001,
    }
    sql = video_plans._own(reads._MISSING_STAGE)
    assert_statement_plan(conn, bound, sql, 'library_videos', 'uq_library_videos_photo')
    assert_statement_plan(
        conn, bound, sql, 'analysis_ledger', 'analysis_ledger_pkey|pk_analysis_ledger'
    )


@pytest.mark.parametrize('kind', [reads.ANALYSIS_KIND, reads.SKIPPED_KIND])
def test_the_refusals_a_night_may_open_are_read_by_the_partial_index(world, kind: str) -> None:
    conn, params = world
    bound = {
        **params,
        'project': params['p'],
        'kind': kind,
        'after': 0,
        'n': 100,
    }
    assert_statement_plan(
        conn, bound, video_plans._own(reads._REOPEN), 'analysis_ledger', 'ix_analysis_ledger_reopen'
    )


def test_the_videos_waiting_on_a_refusal_are_counted_from_the_same_index(world) -> None:
    conn, params = world
    bound = {
        **params,
        'project': params['p'],
        'kinds': [reads.ANALYSIS_KIND, reads.SKIPPED_KIND],
    }
    assert_statement_plan(
        conn,
        bound,
        video_plans._own(reads._WAITING),
        'analysis_ledger',
        'ix_analysis_ledger_reopen',
    )


def test_the_sample_step_of_a_frame_is_one_probe_of_the_videos_unique_key(world) -> None:
    """The spacing joins: ``step_of`` is a scalar probe of ``uq_library_videos_photo`` per returned row."""
    conn, params = world
    sql = f'SELECT f.video_frame_key, {video_moment_reads.step_of("f.photo_key")} FROM video_frames f WHERE f.photo_key = %(video)s LIMIT 5'
    assert_statement_plan(conn, params, sql, 'library_videos', 'uq_library_videos_photo')


def _keys_of(conn: Any, project: uuid.UUID) -> set[int]:
    return {
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM library_videos WHERE project_id = %s', (project,)
        )
    }


@pytest.mark.usefixtures('bound_async_engine')
def test_a_project_reads_the_choices_and_refusals_of_its_own_videos_only(world) -> None:
    """Both projects of the frame hold videos and refusal rows. Read as the application role in the scope of one,
    every statement of the re-analysis returns that project's rows and never the neighbour's (the project filter and
    the row-level-security scope each hold)."""
    conn, params = world
    mine = params['p']
    other = conn.execute(
        'SELECT project_id FROM library_videos WHERE project_id <> %s LIMIT 1', (mine,)
    ).fetchone()[0]
    mine_keys, other_keys = _keys_of(conn, mine), _keys_of(conn, other)
    assert mine_keys
    assert other_keys
    assert mine_keys.isdisjoint(other_keys)

    async def read(project: uuid.UUID) -> dict[str, Any]:
        async with async_session_factory()() as session, project_tx(session, project):
            return {
                'choices': await reads.choices_of(session, project, sorted(mine_keys | other_keys)),
                'missing': await reads.videos_missing_stage(session, project, 'ocr', 0, 5_000),
                'analysis': await reads.reopenable(session, project, reads.ANALYSIS_KIND, 0, 5_000),
                'skipped': await reads.reopenable(session, project, reads.SKIPPED_KIND, 0, 5_000),
            }

    own = asyncio.run(read(mine))
    neighbour = asyncio.run(read(other))
    assert {r.photo_key for r in own['choices']} == mine_keys
    assert {r.photo_key for r in neighbour['choices']} == other_keys
    for name, scope, foreign in (('own', own, other_keys), ('neighbour', neighbour, mine_keys)):
        for part in ('missing', 'analysis', 'skipped'):
            assert not {r.photo_key for r in scope[part]} & foreign, (name, part)
