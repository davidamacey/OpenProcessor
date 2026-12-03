"""The mail account (``OP_SMTP_*``): unset means off, a half-set account is refused with its variable named,
``none`` security is for a private host only, and the password comes from its file."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from src.config.env import EnvError
from src.config.smtp import SmtpSettings


if TYPE_CHECKING:
    from pathlib import Path


_VARS = (
    'OP_SMTP_HOST',
    'OP_SMTP_PORT',
    'OP_SMTP_SECURITY',
    'OP_SMTP_USERNAME',
    'OP_SMTP_FROM',
    'OP_SMTP_PASSWORD_FILE',
)


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _VARS:
        monkeypatch.delenv(name, raising=False)


def _set(monkeypatch: pytest.MonkeyPatch, **values: str) -> None:
    for name, value in values.items():
        monkeypatch.setenv(f'OP_SMTP_{name.upper()}', value)


def test_no_host_means_no_account() -> None:
    assert SmtpSettings.from_env() is None


def test_a_setting_without_a_host_is_refused_naming_the_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set(monkeypatch, **{'from': 'photos@example.test'})
    with pytest.raises(EnvError) as caught:
        SmtpSettings.from_env()
    assert caught.value.name == 'OP_SMTP_HOST'


def test_a_host_without_a_sender_is_refused_naming_the_sender(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set(monkeypatch, host='mail.example.test')
    with pytest.raises(EnvError) as caught:
        SmtpSettings.from_env()
    assert caught.value.name == 'OP_SMTP_FROM'


@pytest.mark.parametrize(('security', 'port'), [('starttls', 587), ('tls', 465), ('none', 25)])
def test_the_port_defaults_to_the_one_of_the_security(
    monkeypatch: pytest.MonkeyPatch, security: str, port: int
) -> None:
    _set(monkeypatch, host='mailhost', security=security, **{'from': 'a@example.test'})
    found = SmtpSettings.from_env()
    assert found is not None
    assert (found.security, found.port) == (security, port)


def test_none_security_to_a_public_address_is_refused_naming_the_security(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set(monkeypatch, host='8.8.8.8', security='none', **{'from': 'a@example.test'})
    with pytest.raises(EnvError) as caught:
        SmtpSettings.from_env()
    assert caught.value.name == 'OP_SMTP_SECURITY'


def test_none_security_to_a_private_address_is_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    _set(monkeypatch, host='192.168.1.20', security='none', **{'from': 'a@example.test'})
    assert SmtpSettings.from_env() is not None


def test_a_sender_with_a_line_break_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _set(monkeypatch, host='mailhost', **{'from': 'a@example.test\r\nBcc: x@example.test'})
    with pytest.raises(EnvError):
        SmtpSettings.from_env()


def test_the_password_is_read_from_its_file_only_when_asked_for(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set(monkeypatch, host='mail.example.test', username='u', password_file=str(tmp_path / 'none'))
    monkeypatch.setenv('OP_SMTP_FROM', 'a@example.test')
    unread = SmtpSettings.from_env()
    assert unread is not None  # the API never mounts the file, so reading settings does not read it
    with pytest.raises(EnvError) as caught:
        unread.password()
    assert caught.value.name == 'OP_SMTP_PASSWORD_FILE'
    secret = tmp_path / 'password'
    secret.write_text('s3cret\n', encoding='utf-8')
    monkeypatch.setenv('OP_SMTP_PASSWORD_FILE', str(secret))
    found = SmtpSettings.from_env()
    assert found is not None
    assert found.password() == 's3cret'
    assert 's3cret' not in repr(found)


def test_the_app_refuses_to_start_with_a_half_set_mail_account(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.app.factory import create_app
    from src.config.smtp import smtp_settings

    _set(monkeypatch, host='mail.example.test')  # no sender
    smtp_settings.cache_clear()
    try:
        with pytest.raises(EnvError) as caught:
            create_app()
    finally:
        smtp_settings.cache_clear()
    assert caught.value.name == 'OP_SMTP_FROM'
