"""The audit's view of the locked folder: each state exists and serves its own marker. No app: the real stubs
answer on a fixture origin."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

from audit_support import served_read, view_of


sys.path.insert(0, str(Path(__file__).resolve().parent))
states = importlib.import_module('states')

LOCKED = {
    'no-pin',
    'shut',
    'wrong-pin',
    'open',
    'empty',
    'selected',
    'loading',
    'failed',
}


def test_the_locked_folder_has_every_state():
    assert {s.name for s in view_of(states, 'library-locked').states} >= LOCKED


def test_the_route_is_covered():
    assert '/p/[project]/library/locked' not in states.uncovered_routes(states.all_views())


def test_the_shut_folder_refuses_the_photos(page):
    status, _ = served_read(page, states, 'library-locked', 'shut', '/library/locked/photos')
    assert status == 423
