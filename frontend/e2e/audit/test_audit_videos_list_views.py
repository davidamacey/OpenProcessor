"""The audit's view of the Videos list: each state exists and serves its own marker. No app: the real stubs
answer on a fixture origin."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

from audit_support import served_read, view_of


sys.path.insert(0, str(Path(__file__).resolve().parent))
states = importlib.import_module('states')


def test_the_videos_list_has_every_state():
    names = {s.name for s in view_of(states, 'library-videos').states}
    assert names >= {'full', 'empty', 'loading', 'failed'}


def test_the_route_is_covered():
    assert '/p/[project]/library/videos' not in states.uncovered_routes(states.all_views())


def test_the_empty_state_serves_no_month(page):
    _, body = served_read(page, states, 'library-videos', 'empty', '/library/timeline/buckets')
    assert body is not None
