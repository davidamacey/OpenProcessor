"""Live tier (writes): passkeys against a real deployment, in Chromium with a virtual authenticator.

The authenticator is Chromium's own WebAuthn test device, driven through the DevTools protocol
(https://chromedevtools.github.io/devtools-protocol/tot/WebAuthn/). The page makes each ceremony with the
browser's JSON-aware WebAuthn calls (`PublicKeyCredential.parseCreationOptionsFromJSON`, `toJSON`) against the
options the API serves, so the credential is a real one and the API's checks are the ones under test.

It needs a stack with HTTPS on a certificate Chromium accepts (the gate's test certificate, accepted here with
`ignore_https_errors`), `OP_CROPWRIGHT_LIVE_URL` (the https origin), and the people the evaluation kit makes
(`scripts/bench/accounts_eval.py --row passkeys` sets these and runs this file):

    OP_PASSKEY_USER, OP_PASSKEY_PASSWORD_FILE    a person with a password and no passkey
    OP_PASSKEY_ADMIN, OP_PASSKEY_ADMIN_PASSWORD_FILE   the owner, who makes and changes people

Passwords are read from files, never from the environment or an argument.
"""

from __future__ import annotations

import base64
import http.cookiejar
import json
import os
import re
import ssl
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import pytest


pytestmark = pytest.mark.writes

API = '/curation'
SETUP_TOKEN = re.compile(r'/setup/([A-Za-z0-9_-]+)')
PARSE_CREATE = """async (options) => {
  const c = await navigator.credentials.create(
    {publicKey: PublicKeyCredential.parseCreationOptionsFromJSON(options)});
  return c.toJSON();
}"""
PARSE_GET = """async (options) => {
  const c = await navigator.credentials.get(
    {publicKey: PublicKeyCredential.parseRequestOptionsFromJSON(options)});
  return c.toJSON();
}"""
FETCH = """async ([method, path, body]) => {
  const r = await fetch(path, {method, credentials: 'same-origin',
    headers: {'content-type': 'application/json'}, body: body === null ? undefined : JSON.stringify(body)});
  return {status: r.status, text: await r.text()};
}"""


def _need(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        pytest.skip(
            f'{name} is not set: run this file through scripts/bench/accounts_eval.py --row passkeys'
        )
    return value


def _password(file_env: str) -> str:
    return Path(_need(file_env)).read_text(encoding='utf-8').rstrip('\r\n')


class Reply:
    def __init__(self, status: int, text: str) -> None:
        self.status_code = status
        self.text = text

    def json(self) -> Any:
        return json.loads(self.text)


class Owner:
    """The owner's calls over HTTP (people are made and changed here, outside the browser)."""

    def __init__(self, origin: str) -> None:
        self.origin = origin
        context = ssl.create_default_context()
        context.check_hostname = False  # the gate's own test certificate
        context.verify_mode = ssl.CERT_NONE
        self.opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()),
            urllib.request.HTTPSHandler(context=context),
        )
        self.password = _password('OP_PASSKEY_ADMIN_PASSWORD_FILE')
        login = self.call(
            'POST',
            f'{API}/auth/login',
            {'email': _need('OP_PASSKEY_ADMIN'), 'password': self.password},
        )
        assert login.status_code == 200, login.text

    def call(self, method: str, path: str, body: Any = None) -> Reply:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(
            self.origin + path, data=data, method=method,
            headers={'Origin': self.origin, 'Content-Type': 'application/json'},
        )  # fmt: skip
        try:
            with self.opener.open(request, timeout=30) as response:
                return Reply(response.status, response.read().decode())
        except urllib.error.HTTPError as exc:
            return Reply(exc.code, exc.read().decode())

    def step_up(self) -> None:
        assert self.call('POST', f'{API}/auth/reauth', {'password': self.password}).status_code in (
            200,
            204,
        )

    def new_person(self) -> tuple[str, str, str]:
        """(email, id, setup token) of a person made now."""
        self.step_up()
        email = f'pk-{uuid.uuid4().hex[:10]}@example.test'
        body = {'email': email, 'display_name': 'passkey test', 'role': 'user', 'quota_bytes': None}
        made = self.call('POST', f'{API}/admin/users', body)
        assert made.status_code in (200, 201), made.text
        token = SETUP_TOKEN.search(made.text)
        assert token, 'the admin route answered no setup link'
        return email, str(_find(made.json(), 'user_id')), token.group(1)


def _find(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for value in obj.values():
            found = _find(value, key)
            if found is not None:
                return found
    return None


@pytest.fixture(scope='module')
def origin(_require_live_url: None) -> str:
    return os.environ['OP_CROPWRIGHT_LIVE_URL'].rstrip('/')


@pytest.fixture(scope='module')
def owner(origin: str) -> Owner:
    return Owner(origin)


@pytest.fixture
def page(browser: Any, origin: str) -> Any:
    context = browser.new_context(ignore_https_errors=True)
    page = context.new_page()
    page.goto(f'{origin}/')
    page.wait_for_url(
        '**/login**'
    )  # the app redirects an anonymous visitor; evaluating before it races the navigation
    cdp = context.new_cdp_session(page)
    cdp.send('WebAuthn.enable')
    page.authenticator = cdp.send(
        'WebAuthn.addVirtualAuthenticator',
        {'options': {'protocol': 'ctap2', 'transport': 'internal', 'hasResidentKey': True,
                     'hasUserVerification': True, 'isUserVerified': True, 'automaticPresenceSimulation': True}},
    )['authenticatorId']  # fmt: skip
    page.cdp = cdp
    yield page
    context.close()


def call(page: Any, method: str, path: str, body: Any = None) -> tuple[int, Any]:
    out = page.evaluate(FETCH, [method, path, body])
    try:
        return out['status'], json.loads(out['text'])
    except ValueError:
        return out['status'], None


def error_of(body: Any) -> str | None:
    detail = body.get('detail') if isinstance(body, dict) else None
    return detail.get('error') if isinstance(detail, dict) else None


def sign_up_with_password(page: Any, email: str, password: str) -> None:
    status, _ = call(page, 'POST', f'{API}/auth/login', {'email': email, 'password': password})
    assert status == 200


def register(page: Any, password: str) -> dict[str, Any]:
    assert call(page, 'POST', f'{API}/auth/reauth', {'password': password})[0] in (200, 204)
    status, answer = call(page, 'POST', f'{API}/account/passkeys/options', {})
    assert status == 200, answer
    credential = page.evaluate(PARSE_CREATE, answer['options'])
    status, view = call(
        page,
        'POST',
        f'{API}/account/passkeys',
        {'flow_id': answer['flow_id'], 'credential': credential},
    )
    assert status in (200, 201), view
    return dict(view)


def passkey_sign_in_body(page: Any) -> dict[str, Any]:
    status, answer = call(page, 'POST', f'{API}/auth/passkey/sign_in/options', {})
    assert status == 200, answer
    credential = page.evaluate(PARSE_GET, answer['options'])
    return {'flow_id': answer['flow_id'], 'credential': credential}


def sign_count(page: Any) -> int:
    creds = page.cdp.send('WebAuthn.getCredentials', {'authenticatorId': page.authenticator})[
        'credentials'
    ]
    assert len(creds) == 1
    return int(creds[0]['signCount'])


@pytest.fixture
def person(owner: Owner) -> tuple[str, str]:
    """The kit's person with a password and no passkey; signed in and ready."""
    return _need('OP_PASSKEY_USER'), _password('OP_PASSKEY_PASSWORD_FILE')


def test_register_sign_in_twice_rename_and_remove(page: Any, person: tuple[str, str]) -> None:
    email, password = person
    sign_up_with_password(page, email, password)
    view = register(page, password)
    call(page, 'POST', f'{API}/auth/logout')
    counts = []
    for _ in range(2):
        status, _ = call(
            page, 'POST', f'{API}/auth/passkey/sign_in/verify', passkey_sign_in_body(page)
        )
        assert status == 200
        counts.append(sign_count(page))
        call(page, 'POST', f'{API}/auth/logout')
    assert counts[1] > counts[0], f'the counter did not rise: {counts}'
    sign_up_with_password(page, email, password)
    assert call(page, 'POST', f'{API}/auth/reauth', {'password': password})[0] in (200, 204)
    assert (
        call(page, 'PATCH', f'{API}/account/passkeys/{view["passkey_id"]}', {'name': 'renamed'})[0]
        == 200
    )
    assert call(page, 'DELETE', f'{API}/account/passkeys/{view["passkey_id"]}')[0] in (200, 204)


def _tamper_origin(credential: dict[str, Any], origin: str) -> dict[str, Any]:
    data = credential['response']['clientDataJSON']
    parsed = json.loads(base64.urlsafe_b64decode(data + '=' * (-len(data) % 4)))
    parsed['origin'] = origin
    forged = base64.urlsafe_b64encode(json.dumps(parsed).encode()).rstrip(b'=').decode()
    return {**credential, 'response': {**credential['response'], 'clientDataJSON': forged}}


def test_an_assertion_for_another_site_a_replay_and_a_lower_counter_are_refused(
    page: Any, owner: Owner
) -> None:
    _, _, token = owner.new_person()
    password = uuid.uuid4().hex + uuid.uuid4().hex[:8]
    status, _ = call(page, 'POST', f'{API}/auth/setup/{token}/password', {'password': password})
    assert status == 200
    register(page, password)
    call(page, 'POST', f'{API}/auth/logout')
    body = passkey_sign_in_body(page)
    forged = {**body, 'credential': _tamper_origin(body['credential'], 'https://evil.example')}
    status, answer = call(page, 'POST', f'{API}/auth/passkey/sign_in/verify', forged)
    assert status in (400, 401, 403) and error_of(answer) == 'passkey_failed'
    body = passkey_sign_in_body(page)
    assert call(page, 'POST', f'{API}/auth/passkey/sign_in/verify', body)[0] == 200
    status, answer = call(page, 'POST', f'{API}/auth/passkey/sign_in/verify', body)
    assert status in (400, 401, 403) and error_of(answer) == 'passkey_failed', (
        'a replayed challenge was accepted'
    )
    call(page, 'POST', f'{API}/auth/logout')
    for _ in range(2):
        call(page, 'POST', f'{API}/auth/passkey/sign_in/verify', passkey_sign_in_body(page))
        call(page, 'POST', f'{API}/auth/logout')
    creds = page.cdp.send('WebAuthn.getCredentials', {'authenticatorId': page.authenticator})[
        'credentials'
    ]
    lowered = {**creds[0], 'signCount': 0}
    page.cdp.send(
        'WebAuthn.removeCredential',
        {'authenticatorId': page.authenticator, 'credentialId': creds[0]['credentialId']},
    )
    page.cdp.send(
        'WebAuthn.addCredential', {'authenticatorId': page.authenticator, 'credential': lowered}
    )
    status, answer = call(
        page, 'POST', f'{API}/auth/passkey/sign_in/verify', passkey_sign_in_body(page)
    )
    assert status in (400, 401, 403) and error_of(answer) == 'passkey_failed', (
        'a lower counter was accepted'
    )


def test_a_passkey_only_account_signs_in(page: Any, owner: Owner) -> None:
    _, _, token = owner.new_person()
    status, answer = call(page, 'POST', f'{API}/auth/setup/{token}/passkey/options', {})
    assert status == 200, answer
    credential = page.evaluate(PARSE_CREATE, answer['options'])
    verify = {'flow_id': answer['flow_id'], 'credential': credential}
    status, _ = call(page, 'POST', f'{API}/auth/setup/{token}/passkey/verify', verify)
    assert status == 200, 'the setup link did not make a passkey-only account'
    call(page, 'POST', f'{API}/auth/logout')
    assert (
        call(page, 'POST', f'{API}/auth/passkey/sign_in/verify', passkey_sign_in_body(page))[0]
        == 200
    )


def test_require_passkey_refuses_a_password_sign_in(page: Any, owner: Owner) -> None:
    email, user_id, token = owner.new_person()
    password = uuid.uuid4().hex + uuid.uuid4().hex[:8]
    assert (
        call(page, 'POST', f'{API}/auth/setup/{token}/password', {'password': password})[0] == 200
    )
    register(page, password)
    call(page, 'POST', f'{API}/auth/logout')
    owner.step_up()
    assert (
        owner.call('PATCH', f'{API}/admin/users/{user_id}', {'require_passkey': True}).status_code
        == 200
    )
    status, answer = call(page, 'POST', f'{API}/auth/login', {'email': email, 'password': password})
    assert status in (400, 401, 403)
    assert error_of(answer) == 'passkey_required'
