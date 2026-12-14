"""Wire models of accounts, the admin's people and the locked folder (chapter 13 INTERFACE
section 8): examples, refusals, the rules the interface sets."""

from __future__ import annotations

import re
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from scripts.codegen import export_api_contracts as export
from src.schemas.curation import accounts, admin_accounts, library_locked
from src.schemas.curation.accounts import (
    AccountPatch,
    ApiKeyCreate,
    AuditQuery,
    PasskeyPatch,
    PinSet,
    PinUnlock,
    SessionInfo,
)
from src.schemas.curation.admin_accounts import (
    AdminUserCreate,
    AdminUserPatch,
    AdminUserView,
    SourceRootGrant,
)
from src.schemas.curation.internal_ingest import ProjectKeyAnswer
from src.schemas.curation.library_locked import LockedPage
from src.schemas.curation.library_organise import CountedPage, LibraryResponse, sample


MODULES = (accounts, admin_accounts, library_locked)
WIRE_MODELS = tuple(m for module in MODULES for m in module.WIRE_MODELS)
MODELS = pytest.mark.parametrize('model', WIRE_MODELS, ids=lambda m: m.__name__)
EXPECTED = {
    # the locked folder's list query (INTERFACE sections 8 and 10: GET {L}/locked/photos)
    'LockedQuery',
    # sign-in and sessions
    'LabelledChoice',
    'ScopeOption',
    'AccountPageQuery',
    'AuditQuery',
    'AuthMethodOffer',
    'AuthStatus',
    'LoginRequest',
    'UserSelf',
    'SessionInfo',
    'SessionView',
    'SessionPage',
    'ReauthRequest',
    'LogoutAnswer',
    # setup and passkeys
    'SetupInfo',
    'SetupPasswordRequest',
    'SetupPasskeyVerifyRequest',
    'PasskeyOptions',
    'PasskeyVerifyRequest',
    'PasskeyView',
    'PasskeyPage',
    'PasskeyPatch',
    # account
    'AccountView',
    'AccountPatch',
    'TileSizeRungs',
    'TileSizeRungsPatch',
    'SidebarPreferences',
    'SidebarPreferencesPatch',
    'UiPreferences',
    'UiPreferencesPatch',
    'PasswordChange',
    'ApiKeyCreate',
    'ApiKeyView',
    'ApiKeyCreated',
    'ApiKeyPage',
    'PinSet',
    'PinUnlock',
    'ElevationView',
    'UsageView',
    'AuditEventView',
    'AuditPage',
    # admin
    'AdminUsersQuery',
    'AdminUserView',
    'AdminUserPage',
    'AdminUserCreate',
    'AdminUserCreated',
    'AdminUserPatch',
    'SetupLinkAnswer',
    'SourceRootOption',
    'SourceRootOptions',
    'SourceRootGrant',
    # the locked folder
    'LockedPage',
    'LockedMoveRequest',
    'LockedMoveAnswer',
}
SECRET_FIELDS = re.compile(r'password|token|pin|hash|secret|link', re.IGNORECASE)
SERVES_ONCE = {
    ('ApiKeyCreated', 'secret'),
    ('AdminUserCreated', 'setup_link'),
    ('SetupLinkAnswer', 'setup_link'),
}


def _example(model: type[BaseModel]) -> dict[str, Any]:
    return sample(model)


def _wire_names(model: type[BaseModel]) -> set[str]:
    return {f.alias or n for n, f in model.model_fields.items()}


@MODELS
def test_every_model_has_an_example_that_validates(
    model: type[BaseModel],
) -> None:  # smoke: the model's own validation raises on an example it does not take
    model.model_validate(_example(model))


@MODELS
def test_an_unknown_field_is_refused(model: type[BaseModel]) -> None:
    with pytest.raises(ValidationError, match='extra_forbidden'):
        model.model_validate({**_example(model), 'not_a_field': 1})


@pytest.mark.parametrize(
    'model', [m for m in WIRE_MODELS if issubclass(m, LibraryResponse)], ids=lambda m: m.__name__
)
def test_an_answer_example_names_every_field(model: type[BaseModel]) -> None:
    assert set(_example(model)) == _wire_names(model)


def test_the_models_are_exactly_the_card_set() -> None:
    assert {m.__name__ for m in WIRE_MODELS} == EXPECTED
    assert all(m.__module__ in {mod.__name__ for mod in MODULES} for m in WIRE_MODELS)


def test_the_modules_are_exported_and_no_name_is_shared_with_another_module() -> None:
    own = {mod.__name__ for mod in MODULES}
    assert own <= set(export.LIBRARY_MODEL_MODULES)
    others: set[str] = set()
    for name in export.LIBRARY_MODEL_MODULES:
        if name not in own:
            others |= {m.__name__ for m in __import__(name, fromlist=['WIRE_MODELS']).WIRE_MODELS}
    assert not others & EXPECTED


def test_no_field_holds_an_integer_key() -> None:
    for model in WIRE_MODELS:
        assert not [n for n in model.model_fields if n.endswith('_key')], model.__name__
    for model in (SessionInfo, AdminUserView, accounts.UserSelf):
        assert not [n for n in model.model_fields if 'key' in n.split('_')], model.__name__


def test_only_three_answers_carry_a_secret_or_a_link() -> None:
    found = {
        (m.__name__, n)
        for m in WIRE_MODELS
        if issubclass(m, LibraryResponse)
        for n in m.model_fields
        if SECRET_FIELDS.search(n)
    }
    flags = {'has_pin', 'has_password', 'oidc_linked', 'setup_link_allowed'}  # booleans, no value
    found = {(m, n) for m, n in found if n not in flags and not n.startswith('password_')}
    assert found == SERVES_ONCE


def test_the_lists_are_keyset_pages_of_at_most_two_hundred() -> None:
    for page in (
        accounts.SessionPage,
        accounts.PasskeyPage,
        accounts.ApiKeyPage,
        accounts.AuditPage,
        admin_accounts.AdminUserPage,
    ):
        assert 'next_cursor' in page.model_fields, page.__name__
    for query in (accounts.AccountPageQuery, AuditQuery, admin_accounts.AdminUsersQuery):
        assert query.model_validate({'limit': 200}).limit == 200
        with pytest.raises(ValidationError):
            query.model_validate({'limit': 201})


# --- the rules of single models -------------------------------------------------------------


def test_a_pin_is_six_digits() -> None:
    for model in (PinSet, PinUnlock):
        assert model.model_validate({'pin': '012345'}).pin == '012345'
        for bad in ('12345', '1234567', 'abcdef', '12 456', ''):
            with pytest.raises(ValidationError):
                model.model_validate({'pin': bad})


def test_a_passkey_name_is_one_to_a_hundred_bytes() -> None:
    assert PasskeyPatch.model_validate({'name': ' Phone '}).name == 'Phone'
    for bad in ('', '   ', 'x' * 101, 'é' * 51):
        with pytest.raises(ValidationError):
            PasskeyPatch.model_validate({'name': bad})


def test_a_key_names_a_scope_once_and_only_known_scopes() -> None:
    base = _example(ApiKeyCreate)
    bad_parts: tuple[dict[str, Any], ...] = (
        {'scopes': []},
        {'scopes': ['upload', 'upload']},
        {'scopes': ['everything']},
        {'name': ''},
    )
    for bad in bad_parts:
        with pytest.raises(ValidationError):
            ApiKeyCreate.model_validate({**base, **bad})


def test_an_account_patch_changes_something_and_an_email_has_an_at_sign() -> None:
    with pytest.raises(ValidationError):
        AccountPatch.model_validate({})
    with pytest.raises(ValidationError):
        AccountPatch.model_validate({'email': 'not an email'})
    assert AccountPatch.model_validate({'email': 'a@b.test'}).email == 'a@b.test'


def test_the_admin_patch_serves_require_passkey_and_clears_a_quota_with_null() -> None:
    assert 'require_passkey' in AdminUserPatch.model_fields
    assert 'require_passkey' in AdminUserView.model_fields
    patch = AdminUserPatch.model_validate({'quota_bytes': None})
    assert patch.quota_bytes is None
    assert 'quota_bytes' in patch.model_fields_set
    with pytest.raises(ValidationError):
        AdminUserPatch.model_validate({})
    for bad in ({'quota_bytes': -1}, {'state': 'deleting'}, {'role': 'owner'}):
        with pytest.raises(ValidationError):
            AdminUserPatch.model_validate(bad)


def test_the_view_tells_the_screen_the_owner_has_no_setup_link() -> None:
    assert {'owner_protected', 'setup_link_allowed', 'is_owner'} <= set(AdminUserView.model_fields)


def test_a_new_person_has_a_role_that_defaults_to_user() -> None:
    created = AdminUserCreate.model_validate({'email': 'b@c.test', 'display_name': 'Ben'})
    assert (created.role, created.quota_bytes, created.require_passkey) == ('user', None, False)


def test_a_source_root_grant_names_folders_once_by_the_stored_pattern() -> None:
    assert SourceRootGrant.model_validate({'root_names': []}).root_names == []
    for bad in (['Family'], ['a/b'], ['a', 'a'], ['x' * 65], ['']):
        with pytest.raises(ValidationError):
            SourceRootGrant.model_validate({'root_names': bad})


def test_the_audit_query_takes_from_and_to() -> None:
    query = AuditQuery.model_validate(
        {'from': '2026-12-01T00:00:00Z', 'to': '2026-12-02T00:00:00Z'}
    )
    assert (query.from_, query.to) == ('2026-12-01T00:00:00Z', '2026-12-02T00:00:00Z')
    with pytest.raises(ValidationError):
        AuditQuery.model_validate({'kind': 'not_a_kind'})


def test_the_passkey_ceremony_carries_objects() -> None:
    options = accounts.PasskeyOptions.model_validate(_example(accounts.PasskeyOptions))
    assert isinstance(options.options, dict)
    with pytest.raises(ValidationError):
        accounts.PasskeyVerifyRequest.model_validate({'flow_id': 'x', 'credential': 'a string'})


def test_the_locked_page_is_a_counted_page_of_photos_only() -> None:
    assert issubclass(LockedPage, CountedPage)
    assert LockedPage.model_validate(_example(LockedPage)).media == 'photo'
    with pytest.raises(ValidationError):
        LockedPage.model_validate({**_example(LockedPage), 'media': 'video'})


def test_the_upload_check_answer_has_bytes_left_that_may_be_none() -> None:
    assert ProjectKeyAnswer(project_key=3).bytes_left is None
    assert ProjectKeyAnswer(project_key=3, bytes_left=0).bytes_left == 0
    assert ProjectKeyAnswer.model_json_schema()['properties']['bytes_left']['default'] is None


def test_the_screens_get_their_sentences_and_options_served() -> None:
    """The sign-in, setup, step-up, account and key screens write no sentence or option list."""
    from src.domain import account_words as words

    offer = accounts.AuthMethodOffer.model_validate(_example(accounts.AuthMethodOffer))
    assert offer.failure_message == words.ACCOUNT_REFUSALS['passkey_failed']
    status = accounts.AuthStatus.model_validate(_example(accounts.AuthStatus))
    assert set(status.messages) <= set(words.LOGIN_ERROR_CODES)
    session = SessionInfo.model_validate(_example(SessionInfo))
    assert [m.method for m in session.reauth_methods] == ['password']
    for model in (accounts.SetupInfo, accounts.AccountView):
        assert model.model_validate(_example(model)).password_hint == words.PASSWORD_HINT
    assert accounts.ApiKeyCreated.model_validate(_example(accounts.ApiKeyCreated)).warning == (
        words.API_KEY_SHOWN_ONCE
    )
    page = accounts.ApiKeyPage.model_validate(_example(accounts.ApiKeyPage))
    assert [o.label for o in page.library_options] == ['Holiday']


def test_a_served_sentence_missing_from_an_older_answer_falls_back_to_the_served_words() -> None:
    from src.domain import account_words as words

    bare = accounts.ApiKeyCreated.model_validate(
        {k: v for k, v in _example(accounts.ApiKeyCreated).items() if k != 'warning'}
    )
    assert bare.warning == words.API_KEY_SHOWN_ONCE
    assert (
        accounts.AuthStatus.model_validate(
            {k: v for k, v in _example(accounts.AuthStatus).items() if k != 'messages'}
        ).messages
        == words.LOGIN_MESSAGES
    )


def test_the_admin_screens_get_their_options_and_sentences_served() -> None:
    from src.domain import account_words as words

    page = admin_accounts.AdminUserPage.model_validate(_example(admin_accounts.AdminUserPage))
    assert {o.value for o in page.role_options} == {'user', 'admin'}
    assert [o.value for o in page.state_options] == ['active', 'disabled']
    for model in (admin_accounts.AdminUserCreated, admin_accounts.SetupLinkAnswer):
        assert model.model_validate(_example(model)).warning == words.SETUP_LINK_SHOWN_ONCE
    audit = accounts.AuditPage.model_validate(_example(accounts.AuditPage))
    assert [o.value for o in audit.kind_options] == ['sign_in']


def test_a_list_answer_without_its_options_still_validates_with_none() -> None:
    bare = {k: v for k, v in _example(admin_accounts.AdminUserPage).items() if k != 'role_options'}
    assert admin_accounts.AdminUserPage.model_validate(bare).role_options == []
