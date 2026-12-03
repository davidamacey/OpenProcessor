"""The audit's views of the Phones page and of the page the phone app opens: the list, its empty,
loading and failed states, the connect and forget dialogs, and the connect page's refused and
incomplete states. No app: the real stubs answer on a fixture origin."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

from audit_support import served_read, view_of


sys.path.insert(0, str(Path(__file__).resolve().parent))
states = importlib.import_module('states')

HELD = {'loading', 'failed'}
EXPECTED = {
    'library-phones': HELD | {'full', 'empty', 'connect-dialog', 'forget-dialog', 'forget-refused'},
    'connect-phone': {'full', 'refused', 'connected'},
    'connect-phone-incomplete': {'incomplete'},
}


def test_every_phone_screen_has_its_states():
    for view_id, names in EXPECTED.items():
        assert {s.name for s in view_of(states, view_id).states} >= names, view_id


def test_the_routes_are_covered():
    left = set(states.uncovered_routes(states.all_views()))
    assert not left & {'/connect/phone', '/p/[project]/library/phones'}


def test_the_empty_state_serves_no_phone(page):
    _, body = served_read(page, states, 'library-phones', 'empty', '/library/phone/devices')
    assert body['devices'] == []


def test_the_connect_page_serves_the_server_and_library(page):
    _, body = served_read(page, states, 'connect-phone', 'full', '/library/phone/connect')
    assert body['library'] == 'holiday'
