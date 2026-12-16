"""Admin, Server settings in a real browser against the stub: every section shows the served words and
options, a save sends only the changed sections with the revision read, and a stale save shows the
server's message and loads the current values. Taken at 1440 and 430 px. Pending wave run (not run in
the lane)."""

from __future__ import annotations

import copy

import pytest
from fixtures.wire import library_model, session_info, user_self
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
VIEWPORTS = [pytest.param(DESKTOP, id='1440'), pytest.param(NARROW, id='430')]

ANSWER = {
    'revision': 3,
    'sign_in': {
        'password_sign_in': True,
        'password_min_length': 12,
        'oidc_issuer': None,
        'oidc_client_id': None,
        'oidc_scopes': ['openid', 'profile'],
        'oidc_role_claim': None,
        'oidc_quota_claim': None,
        'oidc_admin_group': 'admins',
        'oidc_allow_http': False,
        'oidc_auto_create': True,
        'oidc_button_text': 'Sign in with SSO',
    },
    'email': {'host': None, 'port': None, 'security': 'starttls', 'username': None, 'sender': None},
    'phones': {'hints': True, 'title_drafts': True},
    'videos': {'transcode': 'nvenc'},
    'exports': {'keep_last': 5},
    'sections': [
        {'key': 'sign_in', 'title': 'Sign-in', 'help': 'How people sign in.'},
        {'key': 'email', 'title': 'Email', 'help': 'The mail account that sends share emails.'},
        {'key': 'phones', 'title': 'Phones', 'help': 'What this server accepts from phone apps.'},
        {'key': 'videos', 'title': 'Videos', 'help': 'How videos are prepared.'},
        {'key': 'exports', 'title': 'Exports', 'help': 'How many exports a project keeps.'},
    ],
    'settings': [
        {'field': 'email.host', 'label': 'Mail server', 'help': 'Empty turns email off.'},
        {'field': 'email.sender', 'label': 'Sender address', 'help': 'Where emails come from.'},
        {'field': 'exports.keep_last', 'label': 'Exports kept', 'help': '0 keeps every one.'},
        {'field': 'videos.transcode', 'label': 'Video versions', 'help': 'Who prepares them.'},
        {'field': 'sign_in.password_sign_in', 'label': 'Password sign-in', 'help': 'On or off.'},
    ],
    'options': {
        'smtp_security': [
            {'value': 'starttls', 'label': 'STARTTLS'},
            {'value': 'tls', 'label': 'TLS'},
        ],
        'media_transcode': [
            {'value': 'nvenc', 'label': 'Graphics card'},
            {'value': 'off', 'label': 'Off'},
        ],
        'smtp_default_ports': {'starttls': 587, 'tls': 465},
        'password_min_length': {'minimum': 8, 'maximum': 128, 'default': 12},
        'smtp_port': {'minimum': 1, 'maximum': 65535, 'default': None},
        'export_keep_last': {'minimum': 0, 'maximum': None, 'default': 5},
        'oidc_default_scopes': ['openid', 'profile'],
    },
}


def _serve(stub, *, patch=None):
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
    stub.on('GET', r'/review/new_class_proposals/summary(\?|$)', {'total': 0, 'proposals': []})
    stub.on('GET', r'/test_holdout/stats(\?|$)', {'total': 0, 'by_class': []})
    me = user_self(role='admin', role_label='Administrator')
    stub.on('GET', r'/auth/session$', session_info(user=me))
    stub.on('GET', r'/account$', library_model('AccountView', user=me))
    stub.on('GET', r'/admin/settings$', lambda _r, _m: copy.deepcopy(ANSWER))
    if patch is not None:
        stub.on('PATCH', r'/admin/settings$', patch)


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_the_sections_show_served_words_and_options(stub, page, app_url, viewport):
    _serve(stub)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}/admin/settings')
    body = page.get_by_test_id('server-settings')
    expect(body).to_contain_text('Mail server', timeout=ACTION_TIMEOUT_MS)
    for title in ('Sign-in', 'Email', 'Phones', 'Videos', 'Exports'):
        expect(page.get_by_role('heading', name=title, level=2)).to_be_visible()
    expect(page.locator('#ss-security option')).to_have_text(['STARTTLS', 'TLS'])
    expect(page.locator('#ss-port')).to_have_attribute('placeholder', '587')
    expect(page.locator('#ss-transcode option')).to_have_text(['Graphics card', 'Off'])
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0


def test_a_save_sends_only_the_changed_section_with_the_revision(stub, page, app_url):
    sent = []

    def patch(request, _m):
        sent.append(request.post_data_json)
        out = copy.deepcopy(ANSWER)
        out['revision'] = 4
        out['exports']['keep_last'] = 9
        return out

    _serve(stub, patch=patch)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}/admin/settings')
    page.locator('#ss-keep').fill('9', timeout=ACTION_TIMEOUT_MS)
    page.get_by_role('button', name='Save').click()
    expect(page.get_by_test_id('save-bar')).to_contain_text('No changes', timeout=ACTION_TIMEOUT_MS)
    assert sent == [{'expected_revision': 3, 'exports': {'keep_last': 9}}]
    expect(page.locator('#ss-keep')).to_have_value('9')


def test_a_stale_save_shows_the_servers_message_and_reloads(stub, page, app_url):
    def patch(_request, _m):
        return (
            409,
            {
                'detail': {
                    'error': 'revision_conflict',
                    'message': 'the server settings are at revision 4',
                    'current_revision': 4,
                }
            },
        )

    _serve(stub, patch=patch)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}/admin/settings')
    page.locator('#ss-keep').fill('9', timeout=ACTION_TIMEOUT_MS)
    page.get_by_role('button', name='Save').click()
    expect(page.get_by_test_id('server-settings-refusal')).to_contain_text(
        'the server settings are at revision 4', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.locator('#ss-keep')).to_have_value('5')
