"""Sign-in, setup and the account screens, in a real browser against the stub.

The server is the stub: the screens must show what it serves (ways in, reasons, sentences) and
send what it expects. The browser's passkey prompt is replaced by a script at
`navigator.credentials.get`, under the library's own `startAuthentication`.
"""

from __future__ import annotations

import json

import pytest
from fixtures.wire import auth_method_offer, auth_methods, auth_status, session_info, session_view
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import expect_handled, wait_for_paint
from playwright.sync_api import expect


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
VIEWPORTS = [pytest.param(DESKTOP, id='1440'), pytest.param(NARROW, id='430')]

NOT_SIGNED_IN = (
    401,
    {'detail': {'error': 'not_signed_in', 'message': 'Sign in to continue.'}},
)

FAKE_PASSKEY = """
() => {
  const buf = (...b) => new Uint8Array(b).buffer;
  navigator.credentials.get = async () => ({
    id: 'AQID', rawId: buf(1, 2, 3), type: 'public-key', authenticatorAttachment: 'platform',
    response: {
      clientDataJSON: buf(4), authenticatorData: buf(5), signature: buf(6), userHandle: buf(7),
    },
    getClientExtensionResults: () => ({}),
  });
  navigator.credentials.create = async () => ({
    id: 'AQID', rawId: buf(1, 2, 3), type: 'public-key', authenticatorAttachment: 'platform',
    response: {
      clientDataJSON: buf(4), attestationObject: buf(5),
      getTransports: () => ['internal'], getPublicKeyAlgorithm: () => -7,
      getPublicKey: () => buf(8), getAuthenticatorData: () => buf(5),
    },
    getClientExtensionResults: () => ({}),
  });
}
"""
OPTIONS = {
    'flow_id': 'flow-1',
    'options': {
        'challenge': 'AQID',
        'rpId': 'localhost',
        'timeout': 60000,
        'userVerification': 'required',
        'allowCredentials': [],
        'rp': {'id': 'localhost', 'name': 'Cropwright'},
        'user': {'id': 'AQID', 'name': 'sam', 'displayName': 'Sam'},
        'pubKeyCredParams': [{'type': 'public-key', 'alg': -7}],
    },
}


class SignedIn:
    """The stub's session: signed out until a sign-in route answers."""

    def __init__(self, stub, signed_in: bool = False) -> None:
        self.on = signed_in
        stub.on('GET', r'/auth/session$', self._session)

    def _session(self, request, match):
        return session_info() if self.on else NOT_SIGNED_IN

    def sign_in(self, _request=None, _match=None):
        self.on = True
        return session_info()


def _sign_in_page(stub, page, app_url, status=None, path='/login?return_to=%2Faccount'):
    stub.on('GET', r'/auth/status$', status or auth_status())
    page.goto(f'{app_url}{path}')
    page.get_by_role('heading', name='Sign in').wait_for(timeout=ACTION_TIMEOUT_MS)
    wait_for_paint(page)


def _landing(page, app_url) -> None:
    """The start page is another screen's business: a signed-in person who lands on `/` gets a
    blank document, so no request leaves the stub's list."""
    page.route(
        f'{app_url}/',
        lambda route: route.fulfill(
            body='<!doctype html><title>landed</title>', content_type='text/html'
        ),
    )


def _no_sideways_scroll(page) -> None:
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 1


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_a_signed_out_visit_lands_on_sign_in_with_the_path_kept(stub, page, app_url, viewport):
    page.set_viewport_size(viewport)
    SignedIn(stub)
    stub.on('GET', r'/auth/status$', auth_status())
    page.goto(f'{app_url}/account?tab=sessions')
    page.wait_for_url('**/login?return_to=*', timeout=ACTION_TIMEOUT_MS)
    assert 'return_to=%2Faccount%3Ftab%3Dsessions' in page.url
    page.get_by_role('heading', name='Sign in').wait_for(timeout=ACTION_TIMEOUT_MS)
    _no_sideways_scroll(page)


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_sign_in_with_a_password_goes_back_to_where_the_person_was(stub, page, app_url, viewport):
    page.set_viewport_size(viewport)
    state = SignedIn(stub)
    stub.on('POST', r'/auth/login$', state.sign_in)
    stub.on('GET', r'/account$', _account())
    _sign_in_page(stub, page, app_url)
    email = page.get_by_label('Email')
    password = page.get_by_label('Password')
    assert email.get_attribute('autocomplete') == 'username'
    assert password.get_attribute('autocomplete') == 'current-password'
    email.fill('sam@example.test')
    password.fill('a long enough pass phrase')
    _no_sideways_scroll(page)
    with expect_handled(page, lambda r: r.method == 'POST' and r.url.endswith('/auth/login')) as h:
        page.get_by_role('button', name='Sign in', exact=True).click()
    assert json.loads(h.value.post_data) == {
        'email': 'sam@example.test',
        'password': 'a long enough pass phrase',
    }
    page.get_by_role('heading', name='Account').wait_for(timeout=ACTION_TIMEOUT_MS)
    assert page.url.endswith('/account')


def test_a_refused_sign_in_shows_the_served_sentence(stub, page, app_url):
    SignedIn(stub)
    stub.on(
        'POST',
        r'/auth/login$',
        (
            429,
            {
                'detail': {
                    'error': 'too_many_attempts',
                    'message': 'Too many attempts. Try again in 60 seconds.',
                }
            },
        ),
    )
    _sign_in_page(stub, page, app_url)
    page.get_by_label('Email').fill('sam@example.test')
    page.get_by_label('Password').fill('x')
    page.get_by_role('button', name='Sign in', exact=True).click()
    expect(page.get_by_test_id('signin-error')).to_have_text(
        'Too many attempts. Try again in 60 seconds.', timeout=ACTION_TIMEOUT_MS
    )
    assert '/login' in page.url


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_the_ways_in_and_the_reasons_a_way_is_off_are_the_served_ones(
    stub, page, app_url, viewport
):
    page.set_viewport_size(viewport)
    SignedIn(stub)
    status = auth_status(
        methods=auth_methods(
            password={
                'offered': False,
                'reason': 'Open this server over HTTPS to sign in with a password.',
            },
            oidc={'offered': False, 'reason': 'No provider is set up on this server.'},
        )
    )
    _sign_in_page(stub, page, app_url, status)
    expect(page.get_by_test_id('signin-password-reason')).to_contain_text('over HTTPS')
    expect(page.get_by_test_id('signin-oidc-reason')).to_contain_text('No provider')
    expect(page.get_by_test_id('signin-submit')).to_have_attribute('aria-disabled', 'true')
    expect(page.get_by_test_id('signin-passkey')).to_be_enabled()
    _no_sideways_scroll(page)


def test_a_server_not_set_up_shows_the_command_sentence_and_no_form(stub, page, app_url):
    SignedIn(stub)
    status = auth_status(
        setup_required=True,
        setup_message='This server has no account yet. Run "openprocessor owner-link" on it.',
    )
    _sign_in_page(stub, page, app_url, status)
    expect(page.get_by_test_id('setup-required')).to_contain_text('owner-link')
    expect(page.get_by_label('Password')).to_have_count(0)


def test_sign_in_with_a_passkey(stub, page, app_url):
    page.add_init_script(f'({FAKE_PASSKEY})()')
    state = SignedIn(stub)
    stub.on('POST', r'/auth/passkey/sign_in/options$', OPTIONS)
    stub.on('POST', r'/auth/passkey/sign_in/verify$', state.sign_in)
    stub.on('GET', r'/account$', _account())
    _sign_in_page(stub, page, app_url)
    with expect_handled(page, lambda r: r.url.endswith('/passkey/sign_in/verify')) as h:
        page.get_by_role('button', name='Sign in with a passkey').click()
    sent = json.loads(h.value.post_data)
    assert sent['flow_id'] == 'flow-1'
    assert sent['credential']['id'] == 'AQID'
    assert sent['credential']['response']['signature'] == 'Bg'
    page.get_by_role('heading', name='Account').wait_for(timeout=ACTION_TIMEOUT_MS)


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_set_up_from_a_link_with_a_password(stub, page, app_url, viewport):
    page.set_viewport_size(viewport)
    state = SignedIn(stub)
    stub.on('GET', r'/auth/setup/tok-abc$', _setup_info())
    stub.on('POST', r'/auth/setup/tok-abc/password$', state.sign_in)
    _landing(page, app_url)
    page.goto(f'{app_url}/setup/tok-abc')
    page.get_by_role('heading', name='Set up your account').wait_for(timeout=ACTION_TIMEOUT_MS)
    page.wait_for_url('**/setup', timeout=ACTION_TIMEOUT_MS)
    assert 'tok-abc' not in page.url
    assert page.locator('meta[name="referrer"]').get_attribute('content') == 'no-referrer'
    password = page.get_by_label('Password')
    assert password.get_attribute('autocomplete') == 'new-password'
    expect(page.get_by_text('At least 15 characters.')).to_be_visible()
    # Paste must work: a password manager and a pasted pass phrase both arrive this way.
    page.evaluate(
        """() => {
          const el = document.getElementById('setup-password');
          const data = new DataTransfer();
          data.setData('text', 'pasted pass phrase 123');
          const ev = new ClipboardEvent('paste', {clipboardData: data, bubbles: true, cancelable: true});
          window.__pasteAllowed = el.dispatchEvent(ev);
        }"""
    )
    assert page.evaluate('window.__pasteAllowed') is True
    password.fill('a long enough pass phrase')
    _no_sideways_scroll(page)
    with expect_handled(page, lambda r: r.url.endswith('/tok-abc/password')) as h:
        page.get_by_role('button', name='Set password').click()
    assert json.loads(h.value.post_data) == {
        'display_name': 'Alex Guest',
        'email': None,
        'password': 'a long enough pass phrase',
    }
    page.wait_for_url(f'{app_url}/', timeout=ACTION_TIMEOUT_MS)


def test_a_used_link_shows_the_served_sentence(stub, page, app_url):
    SignedIn(stub)
    stub.on('GET', r'/auth/status$', auth_status())
    stub.on(
        'GET',
        r'/auth/setup/tok-old$',
        (
            410,
            {
                'detail': {
                    'error': 'setup_link_invalid',
                    'message': 'This link has already been used or has expired.',
                }
            },
        ),
    )
    page.goto(f'{app_url}/setup/tok-old')
    expect(page.get_by_test_id('setup-link-refused')).to_contain_text(
        'already been used or has expired', timeout=ACTION_TIMEOUT_MS
    )
    page.get_by_role('link', name='Go to sign in').click()
    page.get_by_role('heading', name='Sign in').wait_for(timeout=ACTION_TIMEOUT_MS)


def test_set_up_with_a_passkey(stub, page, app_url):
    page.add_init_script(f'({FAKE_PASSKEY})()')
    state = SignedIn(stub)
    stub.on('GET', r'/auth/setup/tok-abc$', _setup_info())
    stub.on('POST', r'/auth/setup/tok-abc/passkey/options$', OPTIONS)
    stub.on('POST', r'/auth/setup/tok-abc/passkey/verify$', state.sign_in)
    _landing(page, app_url)
    page.goto(f'{app_url}/setup/tok-abc')
    page.get_by_role('button', name='Use a passkey instead').wait_for(timeout=ACTION_TIMEOUT_MS)
    with expect_handled(page, lambda r: r.url.endswith('/passkey/verify')) as h:
        page.get_by_role('button', name='Use a passkey instead').click()
    sent = json.loads(h.value.post_data)
    assert sent['flow_id'] == 'flow-1'
    assert sent['credential']['response']['attestationObject'] == 'BQ'
    page.wait_for_url(f'{app_url}/', timeout=ACTION_TIMEOUT_MS)


class Sessions:
    """A stateful list of the person's sessions."""

    def __init__(self, stub) -> None:
        self.rows = [
            session_view(id='cur', device_label='Chrome on Linux', current=True),
            session_view(id='phone', device_label='Safari on iPhone', current=False),
        ]
        self.revoked: list[str] = []
        self.need_step_up = True
        stub.on('GET', r'/account/sessions(\?|$)', self._list)
        stub.on('DELETE', r'/account/sessions/([^/]+)$', self._revoke)
        stub.on('POST', r'/auth/reauth$', (204, '', 'text/plain'))

    def _list(self, request, match):
        return {'items': self.rows, 'next_cursor': None}

    def _revoke(self, request, match):
        if self.need_step_up:
            self.need_step_up = False
            return (
                403,
                {'detail': {'error': 'reauth_required', 'message': 'Confirm it is you first.'}},
            )
        sid = match.group(1)
        self.revoked.append(sid)
        self.rows = [r for r in self.rows if r['id'] != sid]
        return (204, '', 'text/plain')


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_revoke_another_session_after_a_fresh_proof(stub, page, app_url, viewport):
    page.set_viewport_size(viewport)
    SignedIn(stub, signed_in=True)
    stub.on('GET', r'/account$', _account())
    sessions = Sessions(stub)
    page.goto(f'{app_url}/account?tab=sessions')
    row = page.get_by_test_id('session-phone')
    row.wait_for(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('session-cur')).to_contain_text('This session')
    expect(page.get_by_test_id('session-cur').get_by_role('button', name='Sign out')).to_have_count(
        0
    )
    _no_sideways_scroll(page)
    row.get_by_role('button', name='Sign out').click()
    page.get_by_role('dialog').get_by_role('button', name='Sign out', exact=True).click()
    # The server asks for a fresh proof: the step-up dialog, then the same act runs again.
    dialog = page.get_by_role('dialog', name='Confirm it is you')
    dialog.get_by_label('Password').fill('my password')
    dialog.get_by_role('button', name='Confirm').click()
    expect(page.get_by_test_id('session-phone')).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
    assert sessions.revoked == ['phone']


def _account(**over):
    return {
        'display_name': 'Sam Owner',
        'email': 'sam@example.test',
        'email_editable': True,
        'role_label': 'Owner',
        'is_owner': True,
        'has_password': True,
        'password_hint': 'At least 15 characters.',
        'pin_set': False,
        'created_at': '2026-10-01T08:00:00Z',
        'last_sign_in_at': '2026-12-01T08:00:00Z',
        **over,
    }


def _setup_info(**over):
    return {
        'display_name': 'Alex Guest',
        'email': 'alex@example.test',
        'email_editable': False,
        'password_hint': 'At least 15 characters.',
        'methods': [
            auth_method_offer('password', 'Set password'),
            auth_method_offer('passkey', 'Use a passkey instead'),
        ],
        **over,
    }
