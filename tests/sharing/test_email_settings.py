"""The mail account is the ``email`` section of the server settings: no host means off, a half-set account is refused
when the section is saved (never at start), ``none`` security is for a private host only, and the password comes from
its file, whose absence turns email off with a served reason."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import pytest
from pydantic import ValidationError

from src.config.env import EnvError
from src.config.smtp import SmtpSettings, mail_off_reason, smtp_account
from src.domain.share_words import MAIL_OFF_SENTENCES, PASSWORD_FILE_SENTENCE
from src.schemas.curation.admin_settings import EmailSettings


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_SMTP_PASSWORD_FILE', raising=False)
    for name in ('HOST', 'PORT', 'SECURITY', 'USERNAME', 'FROM'):
        monkeypatch.setenv(f'OP_SMTP_{name}', 'ignored.example.test')


def test_no_host_means_no_account_whatever_the_environment_says() -> None:
    assert SmtpSettings.from_section(EmailSettings()) is None
    assert smtp_account(EmailSettings()) is None
    assert mail_off_reason(EmailSettings()) == 'not_set'


def test_the_account_is_read_from_the_section_and_never_from_the_environment() -> None:
    found = SmtpSettings.from_section(
        EmailSettings(host='mail.example.test', sender='a@example.test')
    )
    assert found is not None
    assert (found.host, found.sender) == ('mail.example.test', 'a@example.test')


def test_a_setting_without_a_host_is_refused_naming_the_field() -> None:
    with pytest.raises(ValidationError) as caught:
        EmailSettings(sender='a@example.test')
    assert 'host' in str(caught.value)


def test_a_host_without_a_sender_is_refused_naming_the_sender() -> None:
    with pytest.raises(ValidationError) as caught:
        EmailSettings(host='mail.example.test')
    assert 'sender' in str(caught.value)


@pytest.mark.parametrize(('security', 'port'), [('starttls', 587), ('tls', 465), ('none', 25)])
def test_the_port_defaults_to_the_one_of_the_security(
    security: Literal['starttls', 'tls', 'none'], port: int
) -> None:
    found = SmtpSettings.from_section(
        EmailSettings(host='mailhost', security=security, sender='a@example.test')
    )
    assert found is not None
    assert (found.security, found.port) == (security, port)


def test_a_set_port_wins_over_the_default() -> None:
    found = SmtpSettings.from_section(
        EmailSettings(host='mailhost', port=2525, sender='a@example.test')
    )
    assert found is not None
    assert found.port == 2525


def test_none_security_to_a_public_address_is_refused_naming_the_security() -> None:
    with pytest.raises(ValidationError) as caught:
        EmailSettings(host='8.8.8.8', security='none', sender='a@example.test')
    assert 'security' in str(caught.value)


def test_none_security_to_a_private_address_is_allowed() -> None:
    assert EmailSettings(host='192.168.1.20', security='none', sender='a@example.test')


def test_a_sender_with_a_line_break_is_refused() -> None:
    with pytest.raises(ValidationError):
        EmailSettings(host='mailhost', sender='a@example.test\r\nBcc: x@example.test')


def test_the_password_is_read_from_its_file_only_when_asked_for(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    section = EmailSettings(host='mail.example.test', username='u', sender='a@example.test')
    monkeypatch.setenv('OP_SMTP_PASSWORD_FILE', str(tmp_path / 'none'))
    unread = SmtpSettings.from_section(section)
    assert (
        unread is not None
    )  # the API never mounts the file, so reading the account does not read it
    with pytest.raises(EnvError) as caught:
        unread.password()
    assert caught.value.name == 'OP_SMTP_PASSWORD_FILE'
    secret = tmp_path / 'password'
    secret.write_text('s3cret\n', encoding='utf-8')
    monkeypatch.setenv('OP_SMTP_PASSWORD_FILE', str(secret))
    found = SmtpSettings.from_section(section)
    assert found is not None
    assert found.password() == 's3cret'
    assert 's3cret' not in repr(found)


def test_a_user_name_with_no_readable_password_file_turns_email_off_with_a_served_reason(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    section = EmailSettings(host='mail.example.test', username='u', sender='a@example.test')
    monkeypatch.setenv('OP_SMTP_PASSWORD_FILE', str(tmp_path / 'missing'))
    assert mail_off_reason(section) == 'password_file'
    assert smtp_account(section) is None
    assert MAIL_OFF_SENTENCES['password_file'] == PASSWORD_FILE_SENTENCE
    secret = tmp_path / 'password'
    secret.write_text('s3cret', encoding='utf-8')
    monkeypatch.setenv('OP_SMTP_PASSWORD_FILE', str(secret))
    assert mail_off_reason(section) is None
    assert smtp_account(section) is not None


def test_an_open_relay_needs_no_password_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_SMTP_PASSWORD_FILE', '/nonexistent/password')
    section = EmailSettings(host='mail.example.test', sender='a@example.test')
    assert mail_off_reason(section) is None
