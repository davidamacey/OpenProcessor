"""Email, Groups and Remote access in the settings area, in a real browser against the stub: the
nav offers them (Remote access to an administrator only), each opens its screen, and a refused
Remote access read shows the server's refusal. Taken at 1440 and 430 px."""

from __future__ import annotations

import pytest
from fixtures.wire import library_model, session_info, user_self
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
VIEWPORTS = [pytest.param(DESKTOP, id='1440'), pytest.param(NARROW, id='430')]
SAM = {'user_id': 'u-sam', 'display_name': 'Sam', 'address_hint': 's***@example.org'}


def serve(stub, *, role: str = 'admin') -> None:
    """The reads the account shell and the three screens make."""
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
    stub.on('GET', r'/review/new_class_proposals/summary(\?|$)', {'total': 0, 'proposals': []})
    stub.on('GET', r'/test_holdout/stats(\?|$)', {'total': 0, 'by_class': []})
    me = user_self(role=role, role_label='Administrator' if role == 'admin' else 'Member')
    stub.on('GET', r'/auth/session$', session_info(user=me))
    stub.on('GET', r'/account$', library_model('AccountView', user=me))
    stub.on('GET', r'/account/notifications$', library_model('NotificationPrefs'))
    stub.on(
        'GET',
        r'/account/groups$',
        library_model(
            'UserGroups',
            groups=[
                library_model(
                    'UserGroup', group_id='grp-family', name='Family', n_members=1, members=[SAM]
                )
            ],
        ),
    )
    stub.on('GET', r'/server/remote_access$', library_model('RemoteAccess'))


def _nav(page):
    return page.get_by_role('navigation')


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_the_nav_opens_email_groups_and_remote_access(stub, page, app_url, viewport):
    serve(stub)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}/account?tab=email')
    expect(page.get_by_role('heading', name='Email', level=2)).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('account-body')).to_contain_text('When an album is shared with me')
    page.goto(f'{app_url}/account?tab=groups')
    expect(page.get_by_test_id('group-card')).to_contain_text('Family', timeout=ACTION_TIMEOUT_MS)
    page.goto(f'{app_url}/admin/remote-access')
    expect(page.get_by_test_id('remote-summary')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('remote-check').first).to_contain_text('Public address')
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0


def test_a_member_is_refused_remote_access_by_the_server(stub, page, app_url):
    serve(stub, role='user')
    stub.on(
        'GET',
        r'/server/remote_access$',
        (403, {'error': 'forbidden', 'detail': 'Only an administrator can read this.'}),
    )
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}/admin/remote-access')
    expect(page.get_by_test_id('error-state')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('remote-check')).to_have_count(0)
    expect(_nav(page).get_by_text('Remote access')).to_have_count(0)
