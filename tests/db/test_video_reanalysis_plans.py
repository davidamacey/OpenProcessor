"""Plans of the statements the re-analysis of videos reads (pending the wave run: PostgreSQL 18).

Read against the library of ``test_video_plans``, through its ``world`` fixture, as the application role under
row-level security: each statement is the repository's own text, not a copy. A statement that walks the library's
videos or ledger rows must use its index and never scan the table.
"""

from __future__ import annotations

import pytest
import test_video_plans as video_plans
from _library9_frame import assert_plan

from src.db.repos import video_moment_reads, video_reanalysis_reads as reads
from src.domain.video_analysis import REOPEN_REASONS


pytestmark = pytest.mark.db

planner = video_plans.planner
world = video_plans.world


def test_the_stored_choice_of_a_set_of_videos_is_read_by_their_key(world) -> None:
    conn, params = world
    bound = {**params, 'project': params['p'], 'keys': params['videos']}
    assert_plan(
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
    assert_plan(conn, bound, sql, 'library_videos', 'uq_library_videos_photo')
    assert_plan(conn, bound, sql, 'analysis_ledger', 'analysis_ledger_pkey|pk_analysis_ledger')


@pytest.mark.parametrize('kind', [reads.ANALYSIS_KIND, reads.SKIPPED_KIND])
def test_the_refusals_a_night_may_open_are_read_by_the_partial_index(world, kind: str) -> None:
    conn, params = world
    bound = {
        **params,
        'project': params['p'],
        'kind': kind,
        'after': 0,
        'n': 100,
        'reasons': list(REOPEN_REASONS),
    }
    assert_plan(
        conn, bound, video_plans._own(reads._REOPEN), 'analysis_ledger', 'ix_analysis_ledger_reopen'
    )


def test_the_videos_waiting_on_a_refusal_are_counted_from_the_same_index(world) -> None:
    conn, params = world
    bound = {
        **params,
        'project': params['p'],
        'kinds': [reads.ANALYSIS_KIND, reads.SKIPPED_KIND],
        'reasons': list(REOPEN_REASONS),
    }
    assert_plan(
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
    assert_plan(conn, params, sql, 'library_videos', 'uq_library_videos_photo')
