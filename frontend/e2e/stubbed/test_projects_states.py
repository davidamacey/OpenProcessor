"""The /projects page's states and labels (UX rule 5, 3.2, 3.7, 7.3): a skeleton while the list
loads, the served sentence and Retry when it fails, visible labels on the two selects, and
24px targets for Show archived and the way back. The page's own list read carries a query
(`limit`, `sort`); the app shell's read of the project list does not, and keeps working."""

from __future__ import annotations

import re

from fixtures.wire import project, projects_response, session_info, user_self
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect


API_PREFIX = '/curation'
SENTENCE = 'The projects could not be read. Try again in a moment.'
PROJECTS = rf'^{re.escape(API_PREFIX)}/projects(\?|$)'


def _list():
    return projects_response(
        API_PREFIX, [project(API_PREFIX, 'default', is_default=True, deletable=False)]
    )


def _serve(stub, page, *, page_read):
    """The shell's read answers; the page's own read (with a query) is `page_read(request)`."""
    page.set_viewport_size({'width': 1440, 'height': 900})
    stub.on(
        'GET',
        PROJECTS,
        lambda request, _m: _list() if '?' not in request.url else page_read(request),
    )


def test_a_held_project_list_shows_a_skeleton(stub, page, app_url):
    _serve(stub, page, page_read=lambda _request: _list())
    page.goto(f'{app_url}/projects')
    expect(page.get_by_test_id('project-row-default')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    # From here the page's own read never answers: it stays pending and the page keeps loading.
    page.route(
        re.compile(rf'.*{re.escape(API_PREFIX)}/projects\?.*'),
        lambda _route: None,
    )
    page.reload()
    expect(page.get_by_test_id('projects-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('projects-table')).to_have_count(0)


def test_a_failed_project_list_shows_the_served_sentence_and_retry_loads_it(stub, page, app_url):
    failing = {'on': True}

    def page_read(_request):
        return (500, {'detail': SENTENCE}) if failing['on'] else _list()

    _serve(stub, page, page_read=page_read)
    page.goto(f'{app_url}/projects')
    error = page.get_by_test_id('error-state')
    expect(error).to_contain_text(SENTENCE, timeout=ACTION_TIMEOUT_MS)
    expect(error).to_contain_text('Your projects did not load')
    failing['on'] = False
    error.get_by_role('button', name='Retry').click()
    expect(page.get_by_test_id('project-row-default')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_the_selects_have_visible_labels_and_the_small_targets_are_24px(stub, page, app_url):
    _serve(stub, page, page_read=lambda _request: _list())
    page.goto(f'{app_url}/projects')
    expect(page.get_by_test_id('project-row-default')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.locator('label', has_text='Status')).to_be_visible()
    expect(page.locator('label', has_text='Sort by')).to_be_visible()
    expect(page.get_by_label('Status')).to_have_attribute('data-testid', 'projects-status-filter')
    expect(page.get_by_label('Sort by')).to_have_attribute('data-testid', 'projects-sort')
    archived = page.get_by_test_id('projects-include-archived').locator('xpath=..')
    assert archived.bounding_box()['height'] >= 24
    assert page.get_by_test_id('page-back').bounding_box()['height'] >= 24


def test_a_member_without_the_default_project_reaches_the_account_and_never_asks_for_it(
    stub, page, app_url
):
    """The member's list holds only their project: the served default slug is not read by name (a
    404 and a console error on every page), and the header's account menu leads to the account."""
    listed = projects_response(API_PREFIX, [project(API_PREFIX, 'mine')])
    stub.on('GET', PROJECTS, listed)
    stub.on(
        'GET',
        r'/auth/session$',
        session_info(user=user_self(role='user', role_label='Member', is_owner=False)),
    )
    asked = []
    page.on('request', lambda request: asked.append(request.url))
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.goto(f'{app_url}/projects')
    expect(page.get_by_test_id('project-row-mine')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('account-menu').click()
    page.get_by_test_id('account-menu-account').click()
    page.wait_for_url('**/account**', timeout=ACTION_TIMEOUT_MS)
    assert [u for u in asked if re.search(r'/projects/default(\?|$)', u)] == []
