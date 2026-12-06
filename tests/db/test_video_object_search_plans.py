"""Plan of the object arm of the library search (pending the wave run: PostgreSQL 18).

Read against the library of ``test_video_plans``, through its ``world`` fixture, as the application role under
row-level security: the statement is the repository's own text, not a copy.
"""

from __future__ import annotations

import pytest
import test_video_plans as video_plans
from _library9_frame import explain, named


pytestmark = pytest.mark.db

planner = video_plans.planner
world = video_plans.world

_WHERE = ['s.trashed_at IS NULL', 'NOT s.locked']


def test_v45_the_videos_of_a_typed_class_walk_the_class_index_and_probe_each_videos_state_by_key(
    world,
) -> None:
    """Pending the wave run: V45, the object arm (``video_object_reads.best_tracks``). The tracks of the named
    classes are read by ``ix_video_object_tracks_class`` (the project and the class, newest video first, at most
    the read bound), reduced to one per video, and each video is kept by a primary-key probe of ``photo_state``;
    neither table is scanned."""
    from src.db.repos import video_object_reads as reads

    conn, params = world
    bound = {
        **params,
        'object_project': params['p'],
        'object_names': ['dog', 'cat'],
        'object_read_cap': reads.BEST_READ_MAX,
        'object_cap': 500,
    }
    found = explain(conn, named(reads.best_tracks_text(_WHERE)), bound, project=params['p'])
    assert 'ix_video_object_tracks_class' in found, found
    assert 'Seq Scan on video_object_tracks' not in found, found
    assert 'Seq Scan on photo_state' not in found, found
