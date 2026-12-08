"""The audit's views of the administrator's users and audit log: every state and dialog exists, and
each state serves its own marker. No app: the real stubs answer on a fixture origin."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

from audit_support import served_read, view_of


sys.path.insert(0, str(Path(__file__).resolve().parent))
states = importlib.import_module('states')

HELD = {'loading', 'failed'}
EXPECTED = {
    'admin-users': HELD
    | {
        'full',
        'empty',
        'add-dialog',
        'setup-link-shown',
        'delete-ask',
        'edit-drawer',
        'end-sessions',
    },
    'admin-audit': HELD | {'full', 'empty', 'filtered'},
}


def test_every_admin_screen_has_its_states():
    for view_id, names in EXPECTED.items():
        assert {s.name for s in view_of(states, view_id).states} >= names, view_id


def test_the_routes_are_covered():
    left = set(states.uncovered_routes(states.all_views()))
    assert not left & {'/admin/users', '/admin/audit'}


def test_the_empty_users_state_serves_no_one(page):
    _, body = served_read(page, states, 'admin-users', 'empty', '/admin/users')
    assert body['users'] == []


def test_the_failed_users_state_is_the_served_refusal(page):
    status, body = served_read(page, states, 'admin-users', 'failed', '/admin/users')
    assert status == 403 and body['detail']['error'] == 'admin_required'
