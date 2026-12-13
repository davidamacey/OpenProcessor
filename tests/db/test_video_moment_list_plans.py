"""Plan of the statement the lists that find a video by a person read (pending the wave run: PostgreSQL 18).

Read against the library of ``test_video_plans``, through its ``world`` fixture, as the application role under
row-level security: the statement is the repository's own text, not a copy.
"""

from __future__ import annotations

from typing import Any

import pytest
import test_video_plans as video_plans
from _library9_frame import assert_plan
from fixtures.seed_cache import Seed


pytestmark = pytest.mark.db

planner = video_plans.planner
world = video_plans.world


def _seed(conn: Any) -> dict[str, str]:
    return video_plans.seed_video_world(conn)


PG_MODULE_OWN_SEED = Seed(_seed, defer_foreign_keys=video_plans.VIDEO_WORLD_TABLES)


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
    assert_plan(conn, page, sql, 'video_face_tracks', 'pk_video_face_tracks')
    assert_plan(conn, page, sql, 'faces', 'pk_faces')
    assert_plan(conn, page, sql, 'video_frames', 'pk_video_frames')
