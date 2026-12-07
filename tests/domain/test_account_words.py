"""Every code, scope, role, method, kind and state of the chapter has served words."""

from __future__ import annotations

import re
from typing import get_args

import pytest

from src.domain import access, account_words as words
from src.schemas.curation.config_common import ErrorCode


SECTION_8_CODES = [
    'not_signed_in',
    'setup_required',
    'session_expired',
    'login_failed',
    'two_credentials',
    'scope_missing',
    'admin_required',
    'reauth_required',
    'csrf_origin_mismatch',
    'too_many_attempts',
    'rate_limiter_unavailable',
    'password_too_short',
    'password_too_long',
    'password_common',
    'setup_link_invalid',
    'email_taken',
    'email_required',
    'owner_protected',
    'last_sign_in_method',
    'passkey_unavailable',
    'passkey_failed',
    'oidc_not_configured',
    'oidc_failed',
    'oidc_account_not_linked',
    'pin_not_set',
    'pin_wrong',
    'locked_folder_locked',
    'quota_exceeded',
    'user_not_active',
    'passkey_required',
    'https_required',
    'sign_in_busy',
    'photo_locked',
    'user_not_found',
    'model_share_other_owner',
]


def test_every_refusal_code_of_the_chapter_has_a_sentence() -> None:
    assert set(words.ACCOUNT_REFUSALS) == set(SECTION_8_CODES)


def test_every_refusal_code_is_an_error_code_the_api_error_builder_accepts() -> None:
    assert set(words.ACCOUNT_REFUSALS) <= set(get_args(ErrorCode))


@pytest.mark.parametrize('code', sorted(words.ACCOUNT_REFUSALS))
def test_a_sentence_is_plain_words_that_end_with_a_stop(code: str) -> None:
    sentence = words.ACCOUNT_REFUSALS[code]
    assert sentence.endswith('.')
    assert sentence[0].isupper()
    assert not re.search(
        r'\b(header|cookie|csrf|token|argon|database|rls|oidc|webauthn)\b', sentence, re.I
    )


def test_the_login_sentence_does_not_say_which_part_was_wrong() -> None:
    sentence = words.ACCOUNT_REFUSALS['login_failed'].lower()
    for giveaway in ('no account', 'not found', 'unknown'):
        assert giveaway not in sentence


def test_the_labels_cover_every_closed_list() -> None:
    assert set(words.SCOPE_LABELS) == set(access.SCOPES)
    assert set(words.ROLE_LABELS) == set(access.ROLES)
    assert set(words.USER_STATE_LABELS) == set(access.USER_STATES)
    assert set(words.SIGN_IN_METHOD_LABELS) == set(access.SIGN_IN_METHODS)
    assert set(words.SIGN_IN_BUTTON_LABELS) == set(access.SIGN_IN_METHODS)
    assert set(words.AUTH_METHOD_LABELS) == set(access.AUTH_METHODS)
    assert set(words.SESSION_STATE_LABELS) == set(access.SESSION_STATES)
    assert set(words.SESSION_REVOKED_LABELS) == set(access.SESSION_REVOKED_REASONS)
    assert set(words.AUDIT_KIND_LABELS) == set(access.AUDIT_KINDS)
    assert set(words.AUDIT_OUTCOME_LABELS) == set(access.AUDIT_OUTCOMES)
    assert set(words.KEY_STATE_LABELS) == {'active', 'expired', 'revoked'}


def test_every_label_is_filled_and_scope_help_is_a_sentence() -> None:
    for table in (
        words.ROLE_LABELS,
        words.USER_STATE_LABELS,
        words.SIGN_IN_METHOD_LABELS,
        words.AUTH_METHOD_LABELS,
        words.SESSION_STATE_LABELS,
        words.SESSION_REVOKED_LABELS,
        words.AUDIT_KIND_LABELS,
        words.AUDIT_OUTCOME_LABELS,
        words.KEY_STATE_LABELS,
    ):
        assert all(label.strip() for label in table.values())
    for label, help_line in words.SCOPE_LABELS.values():
        assert label
        assert help_line.endswith('.')


def test_the_pin_words_name_the_constants() -> None:
    assert '6 digits' in words.PIN_WORDS['format']
    assert '5 wrong' in words.PIN_WORDS['locked']
    assert '15 minutes' in words.PIN_WORDS['locked']


def test_the_login_error_codes_each_have_their_refusal_sentence() -> None:
    assert set(words.LOGIN_MESSAGES) == set(words.LOGIN_ERROR_CODES)
    for code, sentence in words.LOGIN_MESSAGES.items():
        assert sentence == words.ACCOUNT_REFUSALS[code]


def test_the_password_words_name_no_length_the_deployment_sets() -> None:
    assert not any(ch.isdigit() for ch in words.PASSWORD_HINT)
    assert words.PASSWORD_HINT.endswith('.')
    assert 'password_list_unavailable' not in words.ACCOUNT_REFUSALS


def test_the_key_sentence_says_it_is_shown_once() -> None:
    assert 'shown once' in words.API_KEY_SHOWN_ONCE
    assert words.API_KEY_SHOWN_ONCE.endswith('.')


def test_the_setup_link_sentence_says_it_is_shown_once() -> None:
    assert 'shown once' in words.SETUP_LINK_SHOWN_ONCE
    assert words.SETUP_LINK_SHOWN_ONCE.endswith('.')
