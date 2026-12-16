"""The OpenTranscribe user's password is a file (the Docker secrets ``_FILE`` convention,
https://docs.docker.com/compose/how-tos/use-secrets/), never an environment value: ``OP_TRANSCRIBE_PASSWORD_FILE``
names it, the default is ``secrets/transcribe/password`` as the containers see it."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from src.config import opentranscribe
from src.config.env import EnvError
from src.config.opentranscribe import TranscribeSettings


if TYPE_CHECKING:
    from pathlib import Path

URL = 'http://192.168.1.20:5174'
SECRET = 'file-borne-password-9'  # a test credential
FILE_ENV = 'OP_TRANSCRIBE_PASSWORD_FILE'


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in (
        'OP_TRANSCRIBE_USERNAME',
        'OP_TRANSCRIBE_PASSWORD',
        FILE_ENV,
        'OP_TRANSCRIBE_TOKEN_FILE',
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('OP_TRANSCRIBE_URL', URL)
    monkeypatch.setenv('OP_TRANSCRIBE_USERNAME', 'op-service')
    monkeypatch.setattr(opentranscribe, 'DEFAULT_PASSWORD_FILE', str(tmp_path / 'absent'))


def test_the_password_is_read_from_the_named_file_without_its_line_ending(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / 'password'
    path.write_text(SECRET + '\n', encoding='utf-8')
    monkeypatch.setenv(FILE_ENV, str(path))
    found = TranscribeSettings.from_env()
    assert found.password.get_secret_value() == SECRET
    assert found.missing() is None
    assert SECRET not in repr(found)
    assert SECRET not in found.config_id


def test_the_default_file_is_read_when_no_file_is_named(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    default = tmp_path / 'default_password'
    default.write_text(SECRET, encoding='utf-8')
    monkeypatch.setattr(opentranscribe, 'DEFAULT_PASSWORD_FILE', str(default))
    assert TranscribeSettings.from_env().password.get_secret_value() == SECRET


def test_an_environment_value_is_never_a_password(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_TRANSCRIBE_PASSWORD', SECRET)
    found = TranscribeSettings.from_env()
    assert found.password.get_secret_value() == ''
    assert found.missing() == FILE_ENV


def test_no_file_at_all_names_the_variable_to_set() -> None:
    assert TranscribeSettings.from_env().missing() == FILE_ENV


def test_a_named_file_that_cannot_be_read_fails_closed_naming_the_variable_not_the_value(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(FILE_ENV, str(tmp_path / 'nowhere'))
    with pytest.raises(EnvError) as raised:
        TranscribeSettings.from_env()
    assert raised.value.name == FILE_ENV


def test_a_named_empty_file_fails_closed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / 'password'
    path.write_text('\n', encoding='utf-8')
    monkeypatch.setenv(FILE_ENV, str(path))
    with pytest.raises(EnvError) as raised:
        TranscribeSettings.from_env()
    assert raised.value.name == FILE_ENV


def test_no_address_means_no_file_is_read(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv('OP_TRANSCRIBE_URL')
    monkeypatch.setenv(FILE_ENV, str(tmp_path / 'nowhere'))
    assert TranscribeSettings.from_env().password.get_secret_value() == ''
