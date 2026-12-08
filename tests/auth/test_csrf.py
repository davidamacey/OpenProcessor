"""The cross-site request rule, case by case (chapter 13 INTERFACE section 6, finding B7)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

from src.core.csrf import csrf_applies, is_public_auth_post, request_allowed


ALLOWED = ('https://photos.example.test', 'http://localhost:5184')


def _ok(
    method: str = 'POST', *, cookie: bool = True, public_post: bool = False, **headers: Any
) -> bool:
    return request_allowed(
        method,
        {k.replace('_', '-'): v for k, v in headers.items()},
        ALLOWED,
        has_cookie=cookie,
        public_auth_post=public_post,
    )


@pytest.mark.parametrize(
    ('headers', 'allowed'),
    [
        ({'origin': 'http://localhost:5184'}, True),
        ({'origin': 'https://photos.example.test'}, True),
        ({'origin': 'https://evil.example.test'}, False),
        ({'origin': 'http://localhost:9999'}, False),
        ({'origin': 'null'}, False),
        ({'origin': ''}, False),
        ({'origin': 'http://localhost:5184', 'sec_fetch_site': 'cross-site'}, False),
        ({'origin': 'https://photos.example.test', 'sec_fetch_site': 'cross-site'}, False),
        ({'origin': 'http://localhost:5184', 'sec_fetch_site': 'same-site'}, True),
        ({'origin': 'http://localhost:5184', 'sec_fetch_site': 'same-origin'}, True),
        ({'origin': 'http://localhost:5184', 'sec_fetch_site': 'none'}, True),
        ({'origin': 'http://localhost:5184', 'sec_fetch_site': 'CROSS-SITE'}, False),
        ({'origin': 'https://evil.example.test', 'sec_fetch_site': 'same-origin'}, False),
        ({'origin': 'null', 'sec_fetch_site': 'same-origin'}, False),
        ({'sec_fetch_site': 'same-origin'}, True),
        ({'sec_fetch_site': 'none'}, True),
        ({'sec_fetch_site': 'same-site'}, False),
        ({'sec_fetch_site': 'cross-site'}, False),
        ({}, False),
    ],
    ids=lambda v: (
        str(v) if isinstance(v, bool) else ','.join(f'{k}={x}' for k, x in v.items()) or 'neither'
    ),
)
def test_a_cookie_request_is_judged_by_origin_first_then_fetch_metadata(
    headers: dict[str, str], allowed: bool
) -> None:
    assert _ok(**cast('dict[str, Any]', headers)) is allowed


def test_a_same_site_request_with_no_origin_is_never_allowed() -> None:
    assert _ok(sec_fetch_site='same-site') is False


@pytest.mark.parametrize('method', ['GET', 'HEAD', 'OPTIONS'])
def test_safe_methods_are_exempt(method: str) -> None:
    assert _ok(method, origin='https://evil.example.test') is True


def test_a_key_request_with_no_cookie_is_exempt() -> None:
    assert _ok(cookie=False, origin='https://evil.example.test') is True


def test_a_public_sign_in_post_is_judged_with_or_without_a_cookie() -> None:
    assert _ok(cookie=False, public_post=True, origin='https://evil.example.test') is False
    assert _ok(cookie=False, public_post=True, origin='http://localhost:5184') is True
    assert _ok(cookie=True, public_post=True) is False


def test_the_rule_applies_only_to_unsafe_methods_with_a_cookie_or_a_public_sign_in_post() -> None:
    assert csrf_applies('POST', has_cookie=True, public_auth_post=False)
    assert csrf_applies('DELETE', has_cookie=False, public_auth_post=True)
    assert not csrf_applies('POST', has_cookie=False, public_auth_post=False)
    assert not csrf_applies('GET', has_cookie=True, public_auth_post=True)


def test_a_public_sign_in_post_is_a_post_to_a_public_auth_route() -> None:
    assert is_public_auth_post('public', 'POST', '/curation/auth/login')
    assert is_public_auth_post('public', 'POST', '/curation/auth/setup/{token}/password')
    assert not is_public_auth_post('public', 'GET', '/curation/auth/status')
    assert not is_public_auth_post('public', 'POST', '/search')
    assert not is_public_auth_post('session', 'POST', '/curation/auth/logout')


def test_the_phone_apps_code_exchange_is_not_judged_by_the_browser_rule() -> None:
    """The native app trades its one-time code and PKCE verifier from outside any browser, so it sends no
    Origin and no Sec-Fetch-Site (RFC 8252 section 8.1); the exchange sets no cookie, so a cross-site form
    gains nothing from it. With no cookie the rule leaves it alone; a cookie-carrying call is still judged."""
    assert not is_public_auth_post('public', 'POST', '/curation/auth/device/token')
    assert _ok(cookie=False, public_post=False)
    assert not _ok(cookie=True, public_post=False)


def test_the_phone_apps_pairing_calls_are_not_judged_by_the_browser_rule() -> None:
    """The pairing's preview, claim and poll come from the native app too (no Origin, no Sec-Fetch-Site; RFC 8252
    section 8.1). None sets a cookie: the claim and the poll are bound to the one-time pairing code and the PKCE
    verifier, and the key comes back in the body, so a cross-site form gains nothing."""
    for path in ('preview', 'claim', 'token'):
        assert not is_public_auth_post('public', 'POST', f'/curation/auth/device/pairing/{path}'), (
            path
        )


def test_the_case_file_equals_the_rule() -> None:
    """The file is generated; this checks its meaning against hand-written facts, not only its bytes."""
    root = Path(__file__).resolve().parents[2]
    document = json.loads((root / 'contracts' / 'json' / 'csrf_cases.json').read_text('utf-8'))
    cases = document['cases']
    assert len(cases) > 100
    for case in cases:
        got = request_allowed(
            case['method'],
            case['headers'],
            document['allowed_origins'],
            has_cookie=case['has_cookie'],
            public_auth_post=case['public_auth_post'],
        )
        assert got is case['allowed']
    judged = [c for c in cases if c['method'] == 'POST' and c['has_cookie']]
    assert {c['allowed'] for c in judged if c['headers'].get('origin') == 'null'} == {False}
    assert {c['allowed'] for c in judged if c['headers'] == {'sec-fetch-site': 'same-site'}} == {
        False
    }
    assert {c['allowed'] for c in cases if c['method'] == 'GET'} == {True}
