"""The audit's views of sign-in, the setup link and the account tabs: every screen exists with the
states a person meets (signed out, a refused sign-in, an expired or used link, each tab full, empty,
loading and failed, and the dialogs the tabs open), and each state serves its own marker. No app:
the real stubs answer on a fixture origin."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

from audit_support import served_read, view_of


sys.path.insert(0, str(Path(__file__).resolve().parent))
states = importlib.import_module('states')

HELD = {'loading', 'failed'}
EXPECTED = {
    'login': {'full', 'methods-off', 'setup-required', 'refused', 'loading', 'failed'},
    'setup': {'full', 'link-used', 'link-expired', 'loading', 'failed'},
    'account': HELD | {'full', 'signed-out'},
    'account-sign-in': HELD | {'full'},
    'account-sessions': HELD | {'full', 'sign-out-dialog', 'step-up-dialog'},
    'account-api-keys': HELD | {'full', 'empty', 'create-dialog', 'secret-shown', 'revoke-dialog'},
    'account-locked-folder': {'no-pin', 'pin-set', 'set-pin-dialog'},
    'account-activity': HELD | {'full', 'empty'},
}


def test_every_account_screen_has_its_states():
    for view_id, names in EXPECTED.items():
        assert {s.name for s in view_of(states, view_id).states} >= names, view_id


def test_the_routes_are_covered():
    left = set(states.uncovered_routes(states.all_views()))
    assert not left & {'/account', '/login', '/setup/[token]'}


def test_a_used_and_an_expired_link_serve_their_own_sentence(page):
    _, used = served_read(page, states, 'setup', 'link-used', '/auth/setup/tok-abc')
    _, expired = served_read(page, states, 'setup', 'link-expired', '/auth/setup/tok-abc')
    assert 'used' in used['detail']['message']
    assert 'expired' in expired['detail']['message']


def test_signed_out_serves_no_session(page):
    status, _ = served_read(page, states, 'account', 'signed-out', '/auth/session')
    assert status == 401


def test_the_empty_key_list_serves_no_key(page):
    _, body = served_read(page, states, 'account-api-keys', 'empty', '/account/api_keys')
    assert body['keys'] == []


def test_the_methods_off_state_serves_the_reasons(page):
    _, body = served_read(page, states, 'login', 'methods-off', '/auth/status')
    assert [m['offered'] for m in body['methods'] if m['method'] == 'password'] == [False]
