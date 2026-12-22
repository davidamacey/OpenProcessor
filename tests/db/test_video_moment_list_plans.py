"""Plan of the statement the lists that find a video by a person read (pending the wave run: PostgreSQL 18).

Read against the library of ``test_video_plans``, through its ``world`` fixture, as the application role under
row-level security: the statement is the repository's own text, not a copy.
"""

from __future__ import annotations

import pytest
import test_video_plans as video_plans
from _site_plan import assert_statement_plan
from _video_world import VIDEO_WORLD_SEED


pytestmark = pytest.mark.db

planner = video_plans.planner
world = video_plans.world


PG_MODULE_OWN_SEED = VIDEO_WORLD_SEED


def test_the_person_moments_of_a_page_of_videos_read_the_tracks_by_the_primary_key_and_the_rest_by_key(
    world,
) -> None:
    """Pending the wave run: the moment of each video a person list holds (``video_people_reads.person_tracks_in``),
    one statement for the page: the tracks by ``pk_video_face_tracks``, the exemplar's state, face and frame by
    their primary keys."""
    from src.db.repos import video_people_reads

    conn, params = world
    page = {
        **params,
        'project': params['p'],
        'keys': params['videos'],
        'persons': [1, 2],
        'states': ['assigned', 'confirmed'],
        'cap': 2_000,
    }
    sql = video_plans._own(video_people_reads._PERSON_TRACKS)
    # a person of a few tracks: their faces are fewer than the tracks of the page, and the exemplar key leads there
    few = 'pk_video_face_tracks|ix_video_face_tracks_exemplar'
    assert_statement_plan(conn, page, sql, 'video_face_tracks', few)
    with conn.transaction(force_rollback=True):
        # a person met in a third of the videos: only the tracks of the page may be read
        conn.execute(
            'UPDATE face_state SET person_entity_key = 1 '
            "WHERE project_id = %s AND person_state = 'assigned'",
            (params['p'],),
        )
        conn.execute('ANALYZE face_state')
        for table in ('video_face_tracks', 'faces', 'video_frames', 'face_state'):
            assert_statement_plan(conn, page, sql, table, f'pk_{table}')
