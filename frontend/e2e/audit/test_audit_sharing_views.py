"""The audit's view of the links and partners page: each state exists and serves its own marker. No app: the real stubs
answer on a fixture origin."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

from audit_support import served_read, view_of


sys.path.insert(0, str(Path(__file__).resolve().parent))
states = importlib.import_module('states')

HELD = {'loading', 'failed'}
SHARING = HELD | {
    'full',
    'empty',
    'partners-loading',
    'partners-failed',
    'new-address-dialog',
    'new-address-shown',
    'stop-link-dialog',
    'add-partner',
    'stop-partner',
}


def test_the_sharing_page_has_every_state():
    assert {s.name for s in view_of(states, 'library-sharing').states} >= SHARING


def test_the_route_is_covered():
    assert '/p/[project]/library/sharing' not in states.uncovered_routes(states.all_views())


def test_the_empty_state_serves_no_link_and_no_partner(page):
    _, links = served_read(page, states, 'library-sharing', 'empty', '/library/shares/links')
    _, partners = served_read(page, states, 'library-sharing', 'empty', '/library/partners')
    assert links['links'] == [] and partners['partners'] == []
