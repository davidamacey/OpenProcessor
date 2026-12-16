"""The closed lists and constants of accounts and access (chapter 13 INTERFACE sections 5, 6, 13)."""

from __future__ import annotations

from datetime import timedelta

import pytest
from limits import parse_many

from src.domain import access


SCOPE_LIST = (
    'library.read',
    'library.write',
    'upload',
    'curation.read',
    'curation.write',
    'inference',
    'admin',
    'events.publish',
)
AUDIT_LIST = [
    'sign_in',
    'sign_in_failed',
    'sign_out',
    'session_revoked',
    'reauth',
    'setup_link_issued',
    'setup_completed',
    'password_changed',
    'passkey_added',
    'passkey_removed',
    'api_key_created',
    'api_key_revoked',
    'pin_set',
    'pin_failed',
    'locked_unlocked',
    'locked_moved_in',
    'locked_moved_out',
    'user_created',
    'user_changed',
    'user_disabled',
    'user_enabled',
    'user_delete_scheduled',
    'user_delete_cancelled',
    'user_deleted',
    'source_roots_changed',
    'oidc_claims_applied',
    'owner_setup',
    'rate_limited',
    'device_connected',
    'device_forgotten',
    'share_granted',
    'share_grant_changed',
    'share_revoked',
    'share_left',
    'share_link_created',
    'share_link_changed',
    'share_link_revoked',
    'share_link_opened',
    'share_link_password_failed',
    'partner_added',
    'partner_revoked',
    'person_link_accepted',
    'person_link_removed',
    # a phone approved or turned away on the signed-in computer (revision 0064)
    'device_pairing_approved',
    'device_pairing_denied',
    # an administrator saved a section of the server settings (revision 0103)
    'server_settings_changed',
]


def test_the_scope_tuple_is_the_interface_list_in_order() -> None:
    assert access.SCOPES == SCOPE_LIST


def test_a_person_key_never_holds_the_service_scope() -> None:
    assert 'events.publish' not in access.PERSON_KEY_SCOPES
    assert set(access.PERSON_KEY_SCOPES) == set(SCOPE_LIST) - {'events.publish'}


def test_the_audit_kinds_are_the_closed_list() -> None:
    assert list(access.AUDIT_KINDS) == AUDIT_LIST
    assert len(set(access.AUDIT_KINDS)) == len(access.AUDIT_KINDS)


def test_roles_states_methods_and_classes() -> None:
    assert access.ROLES == ('admin', 'user')
    assert access.USER_STATES == ('pending', 'active', 'disabled', 'deleting', 'deleted')
    assert access.AUTH_METHODS == ('password', 'passkey', 'oidc', 'setup')
    assert access.SIGN_IN_METHODS == ('password', 'passkey', 'oidc')
    assert access.ROUTE_CLASSES == (
        'public',
        'session',
        'member',
        'user',
        'inference',
        'admin',
        'internal',
        'link',
        'shared',
    )


def test_every_class_has_a_scope_rule_made_of_known_scopes() -> None:
    assert set(access.CLASS_SCOPES) == set(access.ROUTE_CLASSES)
    for scopes in access.CLASS_SCOPES.values():
        assert set(scopes) <= set(access.SCOPES)


def test_the_public_routes_list_the_probes_and_exclude_admin_check() -> None:
    public = set(access.PUBLIC_ROUTES)
    for probe in ('/live', '/ready', '/health', '/metrics'):
        assert ('GET', probe) in public
    assert access.ADMIN_CHECK_ROUTE == '/curation/auth/admin_check'
    assert ('GET', access.ADMIN_CHECK_ROUTE) not in public
    assert len(public) == len(access.PUBLIC_ROUTES)


def test_the_lifetimes_are_the_interface_numbers() -> None:
    assert timedelta(days=14) == access.SESSION_IDLE
    assert timedelta(days=90) == access.SESSION_ABSOLUTE
    assert timedelta(minutes=5) == access.LAST_SEEN_WRITE_EVERY
    assert timedelta(minutes=10) == access.STEP_UP_WINDOW
    assert timedelta(minutes=15) == access.ELEVATION
    assert timedelta(minutes=60) == access.ELEVATION_MAX
    assert timedelta(hours=72) == access.SETUP_LINK_TTL
    assert timedelta(minutes=5) == access.FLOW_TTL
    assert timedelta(hours=24) == access.JOB_KEY_MAX_TTL
    assert timedelta(days=400) == access.AUDIT_RETENTION
    assert timedelta(days=7) == access.DELETE_GRACE
    assert (access.PASSWORD_MIN_LENGTH_DEFAULT, access.PASSWORD_MAX_LENGTH) == (8, 256)
    assert (access.PASSWORD_MIN_LENGTH_FLOOR, access.PASSWORD_MIN_LENGTH_CEILING) == (8, 64)
    assert access.PIN_LENGTH == 6
    assert (access.HASH_CONCURRENCY, access.HASH_WAIT_SECONDS) == (2, 2.0)


@pytest.mark.parametrize('name', sorted(access.RATE_LIMITS))
def test_every_rate_limit_string_parses_with_the_limits_library(name: str) -> None:
    assert parse_many(access.RATE_LIMITS[name])


def test_the_rate_limits_are_the_interface_strings() -> None:
    assert access.RATE_LIMITS == {
        'sign_in_account': '5/minute;20/hour',
        'sign_in_failed_address': '30/minute',
        'sign_in_requests': '300/minute',
        'setup_link_address': '10/minute',
        'passkey_verify_address': '30/minute',
        'step_up_person': '5/minute',
        'pin_person': '5/15 minutes',
        'pin_cumulative': '15/year',
        'failed_key_address': '60/minute',
        'flow_create_address': '60/minute',
        'people_search_person': '60/minute',
        'share_address': '30/minute',
        'share_password_wrong': '10/15 minutes',
        'share_password_link': '100/hour',
        'device_token_address': '30/minute',
        'device_code_wrong': '10/15 minutes',
    }
