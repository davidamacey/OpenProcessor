"""The audit's views of the server pages (Add a detector, Server settings, Remote access, a project's
Features, the page of an email's unsubscribe link): every route has a view and every state shows its
own marker on the built app, answered by the stubs."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest
from playwright.sync_api import expect


sys.path.insert(0, str(Path(__file__).resolve().parent))
states = importlib.import_module('states')
server_pages_views = importlib.import_module('server_pages_views')

ROUTES = {
    '/admin/models',
    '/admin/settings',
    '/admin/remote-access',
    '/p/[project]/settings/features',
    '/unsubscribe/[token]',
}
CASES = [
    pytest.param(view, state, id=f'{view.id}-{state.name}')
    for view in server_pages_views.build()
    for state in view.states
]


def test_every_server_page_route_has_a_view():
    assert not ROUTES & set(states.uncovered_routes(states.all_views()))


@pytest.mark.parametrize(('view', 'state'), CASES)
def test_a_state_shows_its_marker(page, app_url, view, state):
    states.open_state(page, app_url, view, state)
    assert state.ready
    expect(page.locator(state.ready).first).to_be_visible()
