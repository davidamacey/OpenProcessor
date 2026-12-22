"""The server settings model: the defaults and bounds of the environment readers it replaces, the half-set mail account
refused as the start check refused it, a stored document that does not validate, and the sparse document."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ValidationError

from src.config.accounts import (
    DEFAULT_OIDC_ADMIN_GROUP,
    DEFAULT_OIDC_BUTTON_TEXT,
    DEFAULT_OIDC_SCOPES,
)
from src.config.env import env_names_with_prefix
from src.config.smtp import DEFAULT_PORTS
from src.domain.access import (
    PASSWORD_MIN_LENGTH_CEILING,
    PASSWORD_MIN_LENGTH_DEFAULT,
    PASSWORD_MIN_LENGTH_FLOOR,
)
from src.domain.server_settings_words import FIELD_WORDS, SECTION_WORDS
from src.schemas.curation.admin_settings import (
    SECTIONS,
    EmailSettings,
    ExportSettings,
    ModelSettings,
    PhoneSettings,
    SignInSettings,
    VideoSettings,
)
from src.services.server_settings.model import (
    ServerSettings,
    UnreadableServerSettingsError,
    merged_document,
)


def _fields(error: ValidationError) -> set[str]:
    return {'.'.join(str(p) for p in e['loc']) for e in error.errors()}


def test_every_default_is_the_one_the_environment_reader_had(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read from the config the readers still use, with no ``OP_*`` variable set, so the two cannot drift."""
    for name in env_names_with_prefix('OP_'):
        monkeypatch.delenv(name)
    settings = ServerSettings()
    sign_in = settings.sign_in
    assert sign_in.password_sign_in is True
    assert sign_in.password_min_length == PASSWORD_MIN_LENGTH_DEFAULT
    assert sign_in.oidc_scopes == DEFAULT_OIDC_SCOPES
    assert sign_in.oidc_auto_create is True
    assert sign_in.oidc_allow_http is False
    assert sign_in.oidc_admin_group == DEFAULT_OIDC_ADMIN_GROUP
    assert sign_in.oidc_button_text == DEFAULT_OIDC_BUTTON_TEXT
    assert (sign_in.oidc_issuer, sign_in.oidc_client_id) == (None, None)
    assert settings.email == EmailSettings()
    assert settings.email.security == 'starttls'
    assert (settings.phones.hints, settings.phones.title_drafts) == (True, True)
    assert settings.videos.transcode == 'nvenc'
    assert settings.exports.keep_last == 5


@pytest.mark.parametrize('length', [PASSWORD_MIN_LENGTH_FLOOR - 1, PASSWORD_MIN_LENGTH_CEILING + 1])
def test_a_password_length_outside_its_bounds_is_refused_naming_the_field(length: int) -> None:
    with pytest.raises(ValidationError) as refused:
        SignInSettings(password_min_length=length)
    assert _fields(refused.value) == {'password_min_length'}


def test_the_bounds_of_the_other_numbers_and_choices() -> None:
    with pytest.raises(ValidationError) as refused:
        ExportSettings(keep_last=-1)
    assert _fields(refused.value) == {'keep_last'}
    assert ExportSettings(keep_last=0).keep_last == 0
    with pytest.raises(ValidationError):
        VideoSettings(transcode='cuda')
    with pytest.raises(ValidationError):
        EmailSettings(host='mail.test', sender='a@b.test', security='ssl')
    for port in (0, 65536):
        with pytest.raises(ValidationError) as refused:
            EmailSettings(host='mail.test', sender='a@b.test', port=port)
        assert _fields(refused.value) == {'port'}


def test_the_provider_scopes_must_include_openid() -> None:
    with pytest.raises(ValidationError) as refused:
        SignInSettings(oidc_scopes=('email',))
    assert _fields(refused.value) == {'oidc_scopes'}


def test_a_blank_optional_text_is_an_unset_one_and_text_is_trimmed() -> None:
    sign_in = SignInSettings(oidc_issuer='   ', oidc_client_id=' abc ')
    assert sign_in.oidc_issuer is None
    assert sign_in.oidc_client_id == 'abc'


def test_a_mail_account_with_a_stray_setting_and_no_host_is_refused() -> None:
    for stray in ({'port': 25}, {'username': 'ben'}, {'sender': 'a@b.test'}):
        with pytest.raises(ValidationError) as refused:
            EmailSettings(**stray)
        assert 'host: must be set' in str(refused.value)
    assert EmailSettings().host is None


def test_a_host_needs_a_sender_that_is_an_address_and_a_host_that_is_nothing_else() -> None:
    with pytest.raises(ValidationError, match='sender: must be set'):
        EmailSettings(host='mail.test')
    with pytest.raises(ValidationError) as refused:
        EmailSettings(host='mail.test', sender='not an address')
    assert _fields(refused.value) == {'sender'}
    for host in ('mail.test/x', 'user@mail.test', 'a b'):
        with pytest.raises(ValidationError) as refused:
            EmailSettings(host=host, sender='a@b.test')
        assert _fields(refused.value) == {'host'}
    account = EmailSettings(host='mail.test', sender='Photos <a@b.test>', security='tls')
    assert account.port is None
    assert DEFAULT_PORTS[account.security] == 465


def test_security_none_is_only_for_a_server_on_this_network() -> None:
    with pytest.raises(ValidationError, match='security: none is only for a mail server'):
        EmailSettings(host='93.184.216.34', sender='a@b.test', security='none')
    assert EmailSettings(host='mail', sender='a@b.test', security='none').security == 'none'
    assert EmailSettings(host='192.168.1.5', sender='a@b.test', security='none').host


def test_an_unknown_field_or_section_is_refused() -> None:
    with pytest.raises(ValidationError):
        PhoneSettings.model_validate({'hints': True, 'extra': 1})
    with pytest.raises(UnreadableServerSettingsError):
        ServerSettings.from_document({'sign_ins': {}})


def test_a_stored_document_that_does_not_validate_is_an_error_never_the_defaults() -> None:
    document = {'sign_in': {'password_min_length': 2}}
    with pytest.raises(UnreadableServerSettingsError, match=r'sign_in\.password_min_length'):
        ServerSettings.from_document(document)


def test_no_row_and_a_partial_document_read_over_the_defaults() -> None:
    assert ServerSettings.from_document(None) == ServerSettings()
    partial = ServerSettings.from_document({'exports': {'keep_last': 9}})
    assert partial.exports.keep_last == 9
    assert partial.sign_in == SignInSettings()


def test_the_stored_document_is_sparse_and_a_named_section_merges_field_by_field() -> None:
    first = merged_document(None, {'exports': {'keep_last': 2}})
    assert first == {'exports': {'keep_last': 2}}
    second = merged_document(first, {'phones': {'hints': False}})
    assert set(second) == {'exports', 'phones'}
    assert second['phones'] == {'hints': False, 'title_drafts': True}
    third = merged_document(second, {'phones': {'title_drafts': False}, 'exports': {}})
    assert third['phones'] == {'hints': False, 'title_drafts': False}
    assert third['exports'] == {'keep_last': 2}, 'a field the change leaves out keeps its value'


def test_a_section_that_cannot_be_read_is_replaced_by_a_change_that_is_whole() -> None:
    stored = {'videos': {'transcode': 'x'}, 'exports': {'keep_last': 3}}
    repaired = merged_document(stored, {'videos': {'transcode': 'off'}})
    assert repaired == {'videos': {'transcode': 'off'}, 'exports': {'keep_last': 3}}
    assert ServerSettings.from_document(repaired).videos.transcode == 'off'


def test_a_document_that_still_cannot_be_read_after_the_change_is_refused() -> None:
    stored = {'videos': {'transcode': 'x'}, 'exports': {'keep_last': -3}}
    with pytest.raises(UnreadableServerSettingsError, match=r'exports\.keep_last'):
        merged_document(stored, {'videos': {'transcode': 'off'}})


def test_a_repair_checks_only_the_sections_it_writes_and_sign_in_reads_only_its_own() -> None:
    stored = {'email': {'port': 9_999_999}, 'sign_in': {'password_sign_in': False}}
    with pytest.raises(UnreadableServerSettingsError, match=r'email\.port'):
        merged_document(stored, {'sign_in': {'password_sign_in': True}})
    repaired = merged_document(stored, {'sign_in': {'password_sign_in': True}}, whole=False)
    assert repaired == {'email': {'port': 9_999_999}, 'sign_in': {**repaired['sign_in']}}
    assert ServerSettings.sign_in_from_document(repaired).password_sign_in is True
    with pytest.raises(UnreadableServerSettingsError, match=r'sign_in\.password_min_length'):
        ServerSettings.sign_in_from_document({'sign_in': {'password_min_length': 1}})
    assert ServerSettings.sign_in_from_document(None) == SignInSettings()


def test_an_unknown_section_is_refused() -> None:
    with pytest.raises(ValueError, match='not a section'):
        merged_document(None, {'colours': {}})


def test_every_section_and_every_field_has_its_words() -> None:
    models: dict[str, type[BaseModel]] = {
        'sign_in': SignInSettings,
        'email': EmailSettings,
        'phones': PhoneSettings,
        'videos': VideoSettings,
        'exports': ExportSettings,
        'models': ModelSettings,
    }
    assert set(SECTION_WORDS) == set(SECTIONS) == set(models) == set(ServerSettings().model_dump())
    expected = {
        f'{section}.{field}' for section, model in models.items() for field in model.model_fields
    }
    assert set(FIELD_WORDS) == expected


def test_a_fresh_install_has_the_plate_models_off_and_a_name_listed_twice_is_stored_once() -> None:
    assert ServerSettings().models.turned_off == ('plate_detector', 'plate_reader')
    merged = merged_document(None, {'models': {'turned_off': ['a', 'b', 'a']}})
    assert merged['models'] == {'turned_off': ['a', 'b']}


def test_single_sign_on_is_on_only_while_the_issuer_and_the_client_id_are_both_set() -> None:
    assert not SignInSettings().oidc_enabled
    assert not SignInSettings(oidc_issuer='https://idp.example.test').oidc_enabled
    assert SignInSettings(oidc_issuer='https://idp.example.test', oidc_client_id='op').oidc_enabled
