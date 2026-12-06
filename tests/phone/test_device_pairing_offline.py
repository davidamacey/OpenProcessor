"""The pairing of a phone on the signed-in computer, offline (lane c-pwsignin; RFC 8628 section 3.5): the state the
computer shows, the answer the phone's poll gets, the separation from the browser path's codes, and the routes'
classes. The database half (claims, verdicts, the key, the audit rows) is ``tests/phone/test_device_pairing.py``."""

from __future__ import annotations

import datetime as dt

import pytest

from src.db.repos import phone_connect, phone_pairing
from src.domain import access, phone_words
from src.routers._access import ROUTE_ACCESS
from src.services.accounts import device_pairing


NOW = dt.datetime(2026, 12, 6, 15, 0, tzinfo=dt.UTC)
LATER = NOW + dt.timedelta(minutes=5)


def _claimed(**over: object) -> phone_pairing.Claimed:
    fields: dict[str, object] = {
        'user_key': 7,
        'device_name': "Anna's iPhone",
        'challenge': 'c' * 43,
        'approved_at': None,
        'denied_at': None,
        'polled_at': None,
        'expires_at': LATER,
    }
    fields.update(over)
    return phone_pairing.Claimed(**fields)  # type: ignore[arg-type]


def _status(**over: object) -> phone_pairing.Status:
    fields: dict[str, object] = {
        'device_name': None,
        'platform': None,
        'claimed_at': None,
        'approved_at': None,
        'denied_at': None,
        'used_at': None,
        'expires_at': LATER,
    }
    fields.update(over)
    return phone_pairing.Status(**fields)  # type: ignore[arg-type]


def test_the_phone_waits_until_the_computer_answers() -> None:
    assert device_pairing.poll_outcome(_claimed(), NOW) == 'authorization_pending'


def test_a_poll_inside_the_interval_is_slowed_and_one_after_it_waits_again() -> None:
    soon = _claimed(polled_at=NOW - dt.timedelta(seconds=2))
    assert device_pairing.poll_outcome(soon, NOW) == 'slow_down'
    late = _claimed(polled_at=NOW - device_pairing.POLL_INTERVAL)
    assert device_pairing.poll_outcome(late, NOW) == 'authorization_pending'


def test_approval_hands_over_the_key_even_to_a_hasty_poll() -> None:
    approved = _claimed(approved_at=NOW, polled_at=NOW)
    assert device_pairing.poll_outcome(approved, NOW) == 'approved'


def test_a_denial_and_the_clock_end_the_wait_and_an_approval_does_not_outlive_the_code() -> None:
    assert device_pairing.poll_outcome(_claimed(denied_at=NOW), NOW) == 'access_denied'
    assert device_pairing.poll_outcome(_claimed(expires_at=NOW), NOW) == 'expired_token'
    assert (
        device_pairing.poll_outcome(_claimed(approved_at=NOW, expires_at=NOW), NOW)
        == 'expired_token'
    )


@pytest.mark.parametrize(
    ('over', 'state'),
    [
        ({}, 'open'),
        ({'claimed_at': NOW, 'device_name': 'Phone', 'platform': 'ios'}, 'waiting'),
        ({'claimed_at': NOW, 'approved_at': NOW}, 'approved'),
        ({'claimed_at': NOW, 'denied_at': NOW}, 'denied'),
        ({'claimed_at': NOW, 'approved_at': NOW, 'used_at': NOW, 'expires_at': NOW}, 'connected'),
        ({'expires_at': NOW}, 'expired'),
        ({'claimed_at': NOW, 'expires_at': NOW}, 'expired'),
    ],
)
def test_the_computer_sees_where_the_pairing_stands(over: dict[str, object], state: str) -> None:
    assert device_pairing.state_of(_status(**over), NOW) == state


def test_the_browser_path_never_redeems_a_pairing_code() -> None:
    # a claimed pairing holds a challenge: without this guard the browser token route would mint a key for a phone
    # the computer never approved
    assert 'pairing_id IS NULL' in str(phone_connect.LOCK_SQL)


def test_every_pairing_read_and_write_is_limited_to_pairing_rows() -> None:
    for statement in (
        phone_pairing.PREVIEW_SQL,
        phone_pairing.CLAIM_SQL,
        phone_pairing.LOCK_SQL,
    ):
        assert 'pairing_id IS NOT NULL' in str(statement), statement
    for statement in (phone_pairing.STATUS_SQL, phone_pairing.APPROVE_SQL, phone_pairing.DENY_SQL):
        assert 'user_key = :user' in str(statement), statement


def test_a_claim_and_a_verdict_happen_once_and_only_on_a_live_row() -> None:
    claim = str(phone_pairing.CLAIM_SQL)
    assert 'claimed_at IS NULL' in claim
    assert 'expires_at > :now' in claim
    for statement in (phone_pairing.APPROVE_SQL, phone_pairing.DENY_SQL):
        text = str(statement)
        assert 'approved_at IS NULL AND denied_at IS NULL' in text
        assert 'claimed_at IS NOT NULL' in text
        assert 'expires_at > :now' in text


def test_the_phone_routes_are_public_and_the_computer_routes_need_a_session() -> None:
    for path in ('preview', 'claim', 'token'):
        assert ('POST', f'/curation/auth/device/pairing/{path}') in access.PUBLIC_ROUTES
    base = '/curation/account/devices/pairings'
    for method, path in (
        ('POST', base),
        ('GET', f'{base}/{{pairing_id}}'),
        ('POST', f'{base}/{{pairing_id}}/approve'),
        ('POST', f'{base}/{{pairing_id}}/deny'),
    ):
        assert ROUTE_ACCESS[(method, path)] == 'session', path


def test_every_answer_of_the_wait_has_its_sentence() -> None:
    for code in ('authorization_pending', 'slow_down', 'access_denied', 'expired_token'):
        assert phone_words.REFUSAL_WORDS[code]
    assert set(access.PAIRING_AUDIT_KINDS) <= set(access.AUDIT_KINDS)
