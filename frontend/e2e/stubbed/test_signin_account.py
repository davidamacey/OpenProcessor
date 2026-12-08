"""Sign-in, setup and the account screens, in a real browser against the stub.

The server is the stub: the screens must show what it serves (ways in, reasons, sentences) and
send what it expects. The browser's passkey prompt is replaced by a script at
`navigator.credentials.get`, under the library's own `startAuthentication`.
"""

from __future__ import annotations

import json

import pytest
from fixtures.wire import (
    auth_method_offer,
    auth_methods,
    auth_status,
    library_model,
    session_info,
    session_view,
    usage_view,
    user_self,
)
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import expect_handled, scroll_to_end, wait_for_paint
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


@pytest.fixture
def shot(page, screenshots_dir, request):
    """`shot('name')` saves a full-page picture of the current view when `--screenshots-dir` is
    given (the UX hand-over); the test id says the width."""

    def take(name: str) -> None:
        if screenshots_dir is None:
            return
        width = page.viewport_size['width'] if page.viewport_size else 0
        screenshots_dir.mkdir(parents=True, exist_ok=True)
        wait_for_paint(page)
        page.screenshot(path=str(screenshots_dir / f'{name}_{width}.png'), full_page=True)

    return take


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


def _open_tab(page, label: str) -> None:
    """The account sections are links of the settings nav; on a phone the nav is a list behind the
    "Settings" back control."""
    to_list = page.get_by_test_id('settings-to-list')
    if to_list.count():
        to_list.click()
        page.get_by_test_id('settings-list').get_by_role('link', name=label, exact=True).click()
    else:
        page.get_by_test_id('sidebar-nav').get_by_role('link', name=label, exact=True).click()


def _no_sideways_scroll(page) -> None:
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 1


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_a_signed_out_visit_lands_on_sign_in_with_the_path_kept(
    stub, page, app_url, viewport, shot
):
    page.set_viewport_size(viewport)
    SignedIn(stub)
    stub.on('GET', r'/auth/status$', auth_status())
    page.goto(f'{app_url}/account?tab=sessions')
    page.wait_for_url('**/login?return_to=*', timeout=ACTION_TIMEOUT_MS)
    assert 'return_to=%2Faccount%3Ftab%3Dsessions' in page.url
    page.get_by_role('heading', name='Sign in').wait_for(timeout=ACTION_TIMEOUT_MS)
    _no_sideways_scroll(page)
    shot('login_default')


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_sign_in_with_a_password_goes_back_to_where_the_person_was(
    stub, page, app_url, viewport, shot
):
    page.set_viewport_size(viewport)
    state = SignedIn(stub)
    stub.on('POST', r'/auth/login$', state.sign_in)
    stub.on('GET', r'/account$', _account())
    stub.on('GET', r'/account/usage$', usage_view())
    _sign_in_page(stub, page, app_url)
    email = page.get_by_label('Email')
    password = page.get_by_label('Password', exact=True)
    assert email.get_attribute('autocomplete') == 'username'
    assert password.get_attribute('autocomplete') == 'current-password'
    email.fill('sam@example.test')
    password.fill('a long enough pass phrase')
    _no_sideways_scroll(page)
    shot('login_filled')
    with expect_handled(page, lambda r: r.method == 'POST' and r.url.endswith('/auth/login')) as h:
        page.get_by_role('button', name='Sign in', exact=True).click()
    assert json.loads(h.value.post_data) == {
        'email': 'sam@example.test',
        'password': 'a long enough pass phrase',
    }
    page.get_by_role('heading', name='Account').wait_for(timeout=ACTION_TIMEOUT_MS)
    assert page.url.endswith('/account')


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_the_password_can_be_shown_while_typed_and_is_hidden_on_submit(
    stub, page, app_url, viewport, shot
):
    """A long password typed on a phone (the phone app signs in through this page) must be
    checkable: the toggle shows it, by keyboard too, and submitting hides it again."""
    page.set_viewport_size(viewport)
    state = SignedIn(stub)
    stub.on('POST', r'/auth/login$', state.sign_in)
    stub.on('GET', r'/account$', _account())
    stub.on('GET', r'/account/usage$', usage_view())
    _sign_in_page(stub, page, app_url)
    password = page.get_by_label('Password', exact=True)
    toggle = page.get_by_role('button', name='Show password')
    expect(password).to_have_attribute('type', 'password')
    expect(toggle).to_have_attribute('aria-pressed', 'false')
    page.get_by_label('Email').fill('sam@example.test')
    password.fill('a very long pass phrase typed on a phone')
    toggle.focus()
    page.keyboard.press('Space')
    expect(password).to_have_attribute('type', 'text')
    expect(toggle).to_have_attribute('aria-pressed', 'true')
    expect(password).to_have_attribute('autocomplete', 'current-password')
    expect(password).to_have_value('a very long pass phrase typed on a phone')
    _no_sideways_scroll(page)
    shot('login_password_shown')
    # Read the type during the submit itself: the browser files the field at that moment. A sign-in
    # leaves by a full page load, so the reading is kept in sessionStorage, which the new page shares.
    page.evaluate(
        """() => {
          const el = document.getElementById('signin-password');
          el.form.addEventListener('submit', () => { sessionStorage.setItem('typeOnSubmit', el.type); });
        }"""
    )
    with expect_handled(page, lambda r: r.method == 'POST' and r.url.endswith('/auth/login')) as h:
        password.press('Enter')
    assert json.loads(h.value.post_data)['password'] == 'a very long pass phrase typed on a phone'
    page.get_by_role('heading', name='Account').wait_for(timeout=ACTION_TIMEOUT_MS)
    assert page.evaluate("sessionStorage.getItem('typeOnSubmit')") == 'password'


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_a_refused_sign_in_shows_the_served_sentence(stub, page, app_url, viewport, shot):
    page.set_viewport_size(viewport)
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
    page.get_by_label('Password', exact=True).fill('x')
    page.get_by_role('button', name='Sign in', exact=True).click()
    expect(page.get_by_test_id('signin-error')).to_have_text(
        'Too many attempts. Try again in 60 seconds.', timeout=ACTION_TIMEOUT_MS
    )
    assert '/login' in page.url
    shot('login_refused')


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_the_ways_in_and_the_reasons_a_way_is_off_are_the_served_ones(
    stub, page, app_url, viewport, shot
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
    shot('login_methods_off')


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_a_server_not_set_up_shows_the_command_sentence_and_no_form(
    stub, page, app_url, viewport, shot
):
    page.set_viewport_size(viewport)
    SignedIn(stub)
    status = auth_status(
        setup_required=True,
        setup_message='This server has no account yet. Run "openprocessor owner-link" on it.',
    )
    _sign_in_page(stub, page, app_url, status)
    expect(page.get_by_test_id('setup-required')).to_contain_text('owner-link')
    expect(page.get_by_label('Password', exact=True)).to_have_count(0)
    shot('login_setup_required')


def test_sign_in_with_a_passkey(stub, page, app_url):
    page.add_init_script(f'({FAKE_PASSKEY})()')
    state = SignedIn(stub)
    stub.on('POST', r'/auth/passkey/sign_in/options$', OPTIONS)
    stub.on('POST', r'/auth/passkey/sign_in/verify$', state.sign_in)
    stub.on('GET', r'/account$', _account())
    stub.on('GET', r'/account/usage$', usage_view())
    _sign_in_page(stub, page, app_url)
    with expect_handled(page, lambda r: r.url.endswith('/passkey/sign_in/verify')) as h:
        page.get_by_role('button', name='Sign in with a passkey').click()
    sent = json.loads(h.value.post_data)
    assert sent['flow_id'] == 'flow-1'
    assert sent['credential']['id'] == 'AQID'
    assert sent['credential']['response']['signature'] == 'Bg'
    page.get_by_role('heading', name='Account').wait_for(timeout=ACTION_TIMEOUT_MS)


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_set_up_from_a_link_with_a_password(stub, page, app_url, viewport, shot):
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
    password = page.get_by_label('Password', exact=True)
    assert password.get_attribute('autocomplete') == 'new-password'
    expect(page.get_by_text(_setup_info()['password_hint'])).to_be_visible()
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
    shot('setup_filled')
    with expect_handled(page, lambda r: r.url.endswith('/tok-abc/password')) as h:
        page.get_by_role('button', name='Set password').click()
    assert json.loads(h.value.post_data) == {
        'display_name': 'Alex Guest',
        'email': None,
        'password': 'a long enough pass phrase',
    }
    page.wait_for_url(f'{app_url}/', timeout=ACTION_TIMEOUT_MS)


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_a_used_link_shows_the_served_sentence(stub, page, app_url, viewport, shot):
    page.set_viewport_size(viewport)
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
    shot('setup_link_refused')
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
            session_view(session_id='cur', device='Chrome on Linux', current=True),
            session_view(session_id='phone', device='Safari on iPhone', current=False),
        ]
        self.revoked: list[str] = []
        self.need_step_up = True
        stub.on('GET', r'/account/sessions(\?|$)', self._list)
        stub.on('DELETE', r'/account/sessions/([^/]+)$', self._revoke)
        stub.on('POST', r'/auth/reauth$', (204, '', 'text/plain'))

    def _list(self, request, match):
        return {'sessions': self.rows, 'next_cursor': None}

    def _revoke(self, request, match):
        if self.need_step_up:
            self.need_step_up = False
            return (
                403,
                {'detail': {'error': 'reauth_required', 'message': 'Confirm it is you first.'}},
            )
        sid = match.group(1)
        self.revoked.append(sid)
        self.rows = [r for r in self.rows if r['session_id'] != sid]
        return (204, '', 'text/plain')


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_revoke_another_session_after_a_fresh_proof(stub, page, app_url, viewport, shot):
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
    shot('account_sessions')
    row.get_by_role('button', name='Sign out').click()
    page.get_by_role('dialog').get_by_role('button', name='Sign out', exact=True).click()
    # The server asks for a fresh proof: the step-up dialog, then the same act runs again.
    dialog = page.get_by_role('dialog', name='Confirm it is you')
    dialog.get_by_label('Password', exact=True).fill('my password')
    shot('step_up_dialog')
    dialog.get_by_role('button', name='Confirm').click()
    expect(page.get_by_test_id('session-phone')).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
    assert sessions.revoked == ['phone']


def _account(**over):
    user = over.pop('user', {})
    return library_model('AccountView', **{'user': user_self(**user), **over})


def _setup_info(**over):
    return library_model(
        'SetupInfo',
        **{
            'display_name': 'Alex Guest',
            'email': 'alex@example.test',
            'email_editable': False,
            'methods': [
                auth_method_offer('password', 'Set password'),
                auth_method_offer('passkey', 'Use a passkey instead'),
            ],
            **over,
        },
    )


SECRET = 'op_abcd1234_' + 'x' * 40


def _key(**over):
    return library_model(
        'ApiKeyView',
        **{
            'key_id': 'k1',
            'scopes': ['library.read'],
            'project_id': None,
            'project_name': None,
            **over,
        },
    )


class Keys:
    """A stateful list of the person's API keys; a key's secret is only in the create answer."""

    def __init__(self, stub) -> None:
        self.rows = [_key()]
        self.created_body = None
        self.revoked: list[str] = []
        stub.on('GET', r'/account/api_keys(\?|$)', self._list)
        stub.on('POST', r'/account/api_keys$', self._create)
        stub.on('DELETE', r'/account/api_keys/([^/]+)$', self._revoke)

    def _list(self, request, match):
        return library_model(
            'ApiKeyPage',
            keys=self.rows,
            next_cursor=None,
            scope_options=[
                {
                    'scope': 'library.read',
                    'label': 'Read photos',
                    'help': 'See and download your photos.',
                },
                {
                    'scope': 'upload',
                    'label': 'Upload photos',
                    'help': 'Add photos to your library.',
                },
            ],
            library_options=[{'value': 'lib-1', 'label': 'Family photos'}],
        )

    def _create(self, request, match):
        self.created_body = json.loads(request.post_data)
        key = _key(key_id='k2', name=self.created_body['name'], scopes=['upload'])
        self.rows = [*self.rows, key]
        return library_model(
            'ApiKeyCreated',
            key=key,
            secret=SECRET,
            warning='Copy this key now. It is shown once.',
        )

    def _revoke(self, request, match):
        self.revoked.append(match.group(1))
        self.rows = [r for r in self.rows if r['key_id'] != match.group(1)]
        return (204, '', 'text/plain')


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_create_a_key_see_its_secret_once_then_revoke_it(stub, page, app_url, viewport, shot):
    page.set_viewport_size(viewport)
    SignedIn(stub, signed_in=True)
    stub.on('GET', r'/account$', _account())
    keys = Keys(stub)
    page.goto(f'{app_url}/account?tab=api-keys')
    page.get_by_test_id('api-key-k1').wait_for(timeout=ACTION_TIMEOUT_MS)
    _no_sideways_scroll(page)
    shot('account_api_keys')
    page.get_by_role('button', name='Create a key').click()
    dialog = page.get_by_role('dialog', name='Create an API key')
    dialog.get_by_label('Name').fill('Phone uploader')
    expect(dialog.get_by_role('button', name='Create key')).to_have_attribute(
        'aria-disabled', 'true'
    )
    dialog.get_by_label('Upload photos').check()
    dialog.get_by_test_id('api-key-library').select_option('lib-1')
    shot('api_key_create')
    with expect_handled(page, lambda r: r.method == 'POST' and r.url.endswith('/account/api_keys')):
        dialog.get_by_role('button', name='Create key').click()
    assert keys.created_body['scopes'] == ['upload']
    assert keys.created_body['project_id'] == 'lib-1'
    shown = page.get_by_role('dialog', name='Your new API key')
    expect(shown.get_by_test_id('api-key-secret')).to_have_text(SECRET, timeout=ACTION_TIMEOUT_MS)
    expect(shown).to_contain_text('is shown once')
    shot('api_key_secret')
    shown.get_by_role('button', name='Done').click()
    expect(page.get_by_role('dialog')).to_have_count(0)
    # The secret is on the page only while the dialog is open; the list never has it.
    assert SECRET not in page.content()
    row = page.get_by_test_id('api-key-k2')
    row.wait_for(timeout=ACTION_TIMEOUT_MS)
    row.get_by_role('button', name='Revoke').click()
    page.get_by_role('dialog').get_by_role('button', name='Revoke key').click()
    expect(page.get_by_test_id('api-key-k2')).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
    assert keys.revoked == ['k2']


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_set_a_locked_folder_pin(stub, page, app_url, viewport, shot):
    page.set_viewport_size(viewport)
    SignedIn(stub, signed_in=True)
    state = {'pin_set': False}
    stub.on(
        'GET',
        r'/account$',
        lambda r, m: _account(user={'has_pin': state['pin_set']}),
    )
    sent: list = []

    def put_pin(request, match):
        sent.append(json.loads(request.post_data))
        state['pin_set'] = True
        return (204, '', 'text/plain')

    stub.on('PUT', r'/account/pin$', put_pin)
    page.goto(f'{app_url}/account?tab=locked-folder')
    expect(page.get_by_test_id('pin-status')).to_have_text(
        'No PIN is set yet.', timeout=ACTION_TIMEOUT_MS
    )
    _no_sideways_scroll(page)
    shot('account_locked_folder')
    page.get_by_role('button', name='Set a PIN').click()
    dialog = page.get_by_role('dialog', name='Set a PIN')
    pin = dialog.get_by_label('New PIN')
    assert pin.get_attribute('inputmode') == 'numeric'
    pin.fill('123456')
    dialog.get_by_label('Type it again').fill('123457')
    expect(dialog.get_by_role('button', name='Set PIN')).to_have_attribute('aria-disabled', 'true')
    dialog.get_by_label('Type it again').fill('123456')
    shot('pin_dialog')
    dialog.get_by_role('button', name='Set PIN').click()
    expect(page.get_by_test_id('pin-status')).to_have_text(
        'A PIN is set.', timeout=ACTION_TIMEOUT_MS
    )
    assert sent == [{'pin': '123456'}]
    expect(page.get_by_role('button', name='Change PIN')).to_be_visible()


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_the_activity_tab_pages_through_the_served_rows(stub, page, app_url, viewport, shot):
    page.set_viewport_size(viewport)
    SignedIn(stub, signed_in=True)
    stub.on('GET', r'/account$', _account())

    def row(i, **over):
        return library_model(
            'AuditEventView',
            **{
                'event_id': f'e{i}',
                'summary': f'You signed in with a password ({i}).',
                **over,
            },
        )

    def page_of(request, match):
        if 'cursor=c2' in request.url:
            return {'events': [row(3)], 'next_cursor': None}
        return {
            'events': [
                row(1),
                row(
                    2, outcome='refused', outcome_label='Refused', summary='A sign-in was refused.'
                ),
            ],
            'next_cursor': 'c2',
        }

    stub.on('GET', r'/account/activity(\?|$)', page_of)
    page.goto(f'{app_url}/account?tab=activity')
    page.get_by_test_id('activity-e2').wait_for(timeout=ACTION_TIMEOUT_MS)
    _no_sideways_scroll(page)
    shot('account_activity')
    scroll_to_end(page, 'list-more')
    page.get_by_test_id('activity-e3').wait_for(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('list-more')).to_have_count(0)


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_the_profile_and_sign_in_tabs(stub, page, app_url, viewport, shot):
    page.set_viewport_size(viewport)
    SignedIn(stub, signed_in=True)
    stub.on('GET', r'/account$', _account())
    stub.on('GET', r'/account/usage$', usage_view())
    patched: list = []

    def patch(request, match):
        patched.append(json.loads(request.post_data))
        return _account(user={'display_name': 'Sam O'})

    stub.on('PATCH', r'/account$', patch)
    stub.on('POST', r'/account/password$', (204, '', 'text/plain'))
    stub.on('GET', r'/auth/status$', auth_status())
    stub.on(
        'GET',
        r'/account/passkeys(\?|$)',
        {
            'passkeys': [library_model('PasskeyView', passkey_id='p1', name='Laptop')],
            'next_cursor': None,
        },
    )
    page.goto(f'{app_url}/account')
    page.get_by_test_id('profile-form').wait_for(timeout=ACTION_TIMEOUT_MS)
    _no_sideways_scroll(page)
    shot('account_profile')
    page.get_by_label('Name').fill('Sam O')
    page.get_by_role('button', name='Save changes').click()
    expect(page.get_by_text('Profile saved')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert patched == [{'display_name': 'Sam O', 'email': 'sam@example.test'}]
    _open_tab(page, 'Sign-in')
    page.get_by_test_id('passkey-p1').wait_for(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('passkey-p1')).to_contain_text('Synced across your devices')
    _no_sideways_scroll(page)
    shot('account_sign_in')
    page.get_by_label('Current password', exact=True).fill('the old pass phrase')
    page.get_by_label('New password', exact=True).fill('a brand new long pass phrase')
    page.get_by_role('button', name='Change password').click()
    expect(page.get_by_text('Password changed')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_lists_show_their_empty_and_failed_states(stub, page, app_url, viewport, shot):
    page.set_viewport_size(viewport)
    SignedIn(stub, signed_in=True)
    stub.on('GET', r'/account$', _account())
    stub.on(
        'GET',
        r'/account/api_keys(\?|$)',
        library_model('ApiKeyPage', keys=[], scope_options=[], library_options=[]),
    )
    stub.on(
        'GET',
        r'/account/activity(\?|$)',
        (500, {'detail': 'The activity could not be read.'}),
    )
    page.goto(f'{app_url}/account?tab=api-keys')
    page.get_by_test_id('empty-state').wait_for(timeout=ACTION_TIMEOUT_MS)
    shot('account_api_keys_empty')
    _open_tab(page, 'Activity')
    page.get_by_test_id('error-state').wait_for(timeout=ACTION_TIMEOUT_MS + 15000)
    expect(page.get_by_test_id('error-state-message')).to_contain_text('could not be read')
    shot('account_activity_failed')


@pytest.mark.parametrize('viewport', VIEWPORTS)
def test_the_account_menu_names_the_person_and_signs_out(stub, page, app_url, viewport, shot):
    page.set_viewport_size(viewport)
    state = SignedIn(stub, signed_in=True)
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
    stub.on('GET', r'/review/new_class_proposals/summary(\?|$)', {'total': 0, 'proposals': []})
    stub.on('GET', r'/test_holdout/stats(\?|$)', {'total': 0, 'by_class': []})
    stub.on('GET', r'/auth/status$', auth_status())

    def sign_out(request, match):
        state.on = False
        return {'end_session_url': None}

    stub.on('POST', r'/auth/logout$', sign_out)
    page.goto(f'{app_url}/p/default/classes')
    menu = page.get_by_test_id('account-menu')
    menu.wait_for(timeout=ACTION_TIMEOUT_MS)
    assert menu.get_attribute('aria-label') == 'Account: Sam Owner'
    box = menu.bounding_box()
    assert box and box['width'] >= 24 and box['height'] >= 24, box
    _no_sideways_scroll(page)
    menu.click()
    expect(page.get_by_test_id('account-menu-who')).to_have_text('Sam Owner (Owner)')
    shot('account_menu_open')
    page.get_by_test_id('account-menu-sign-out').click()
    page.wait_for_url('**/login', timeout=ACTION_TIMEOUT_MS)
    page.get_by_role('heading', name='Sign in').wait_for(timeout=ACTION_TIMEOUT_MS)
