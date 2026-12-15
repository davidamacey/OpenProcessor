"""The service-token way to sign in to OpenTranscribe (``OP_TRANSCRIBE_TOKEN_FILE``, the ``_FILE`` secret
convention): the token comes from a file, is sent as a Bearer header, never signs in and never appears in a log."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pytest
from clients._fake_opentranscribe import PASSWORD, USER, FakeOpenTranscribe
from clients.test_opentranscribe_client import URL, MemoryCache

from src.clients import opentranscribe as ot
from src.config.env import EnvError
from src.config.opentranscribe import TranscribeSettings


if TYPE_CHECKING:
    from pathlib import Path

SERVICE_TOKEN = 'service-token-of-the-tests'  # a test credential, the fake's own
_NAMES = (
    'OP_TRANSCRIBE_URL',
    'OP_TRANSCRIBE_USERNAME',
    'OP_TRANSCRIBE_PASSWORD',
    'OP_TRANSCRIBE_TOKEN_FILE',
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('OP_TRANSCRIBE_URL', URL)


def token_file(tmp_path: Path, text: str = SERVICE_TOKEN + '\n') -> Path:
    path = tmp_path / 'token'
    path.write_text(text, encoding='utf-8')
    return path


def test_the_token_is_read_from_its_file_and_trimmed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv('OP_TRANSCRIBE_TOKEN_FILE', str(token_file(tmp_path)))
    found = TranscribeSettings.from_env()
    assert found.token.get_secret_value() == SERVICE_TOKEN
    assert found.missing() is None
    assert SERVICE_TOKEN not in repr(found)
    assert SERVICE_TOKEN not in found.config_id


def test_a_missing_token_file_fails_closed_naming_the_variable_not_the_token(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv('OP_TRANSCRIBE_TOKEN_FILE', str(tmp_path / 'absent'))
    with pytest.raises(EnvError) as raised:
        TranscribeSettings.from_env()
    assert raised.value.name == 'OP_TRANSCRIBE_TOKEN_FILE'


def test_an_unreadable_token_file_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv('OP_TRANSCRIBE_TOKEN_FILE', str(tmp_path))  # a directory
    with pytest.raises(EnvError) as raised:
        TranscribeSettings.from_env()
    assert raised.value.name == 'OP_TRANSCRIBE_TOKEN_FILE'


def test_an_empty_token_file_fails_closed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv('OP_TRANSCRIBE_TOKEN_FILE', str(token_file(tmp_path, ' \n')))
    with pytest.raises(EnvError):
        TranscribeSettings.from_env()


def test_the_token_wins_when_a_user_and_password_are_set_too(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv('OP_TRANSCRIBE_TOKEN_FILE', str(token_file(tmp_path)))
    monkeypatch.setenv('OP_TRANSCRIBE_USERNAME', USER)
    monkeypatch.setenv('OP_TRANSCRIBE_PASSWORD', PASSWORD)
    assert TranscribeSettings.from_env().uses_token


def test_a_rotated_token_changes_the_config_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = token_file(tmp_path)
    monkeypatch.setenv('OP_TRANSCRIBE_TOKEN_FILE', str(path))
    first = TranscribeSettings.from_env().config_id
    path.write_text('another-token\n', encoding='utf-8')
    assert TranscribeSettings.from_env().config_id != first


def test_no_address_means_the_token_file_is_not_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv('OP_TRANSCRIBE_URL')
    monkeypatch.setenv('OP_TRANSCRIBE_TOKEN_FILE', str(tmp_path / 'absent'))
    assert not TranscribeSettings.from_env().configured


def test_an_address_with_no_credential_at_all_says_what_to_set() -> None:
    from src.domain import video_words

    found = TranscribeSettings.from_env()
    assert found.missing() == 'OP_TRANSCRIBE_USERNAME'
    assert 'OP_TRANSCRIBE_TOKEN_FILE' in video_words.LINK_CODE_WORDS['missing_user']
    assert 'OP_TRANSCRIBE_TOKEN_FILE' in video_words.LINK_CODE_WORDS['missing_login']


def token_client(fake: FakeOpenTranscribe) -> tuple[ot.OpenTranscribeClient, MemoryCache]:
    from pydantic import SecretStr

    cache = MemoryCache()
    settings = TranscribeSettings(url=URL, token=SecretStr(SERVICE_TOKEN))
    return ot.OpenTranscribeClient(settings, cache, transport=fake.transport()), cache


@pytest.mark.asyncio
async def test_every_call_carries_the_service_token_and_nothing_signs_in() -> None:
    fake = FakeOpenTranscribe()
    fake.tokens.add(SERVICE_TOKEN)
    client, cache = token_client(fake)
    file_id = fake.add_file().uuid
    await client.authenticate()
    assert await client.info(file_id) is not None
    assert await client.captions(file_id)
    assert fake.calls('POST', '/api/auth/token') == []
    assert {r.headers['authorization'] for r in fake.requests} == {f'Bearer {SERVICE_TOKEN}'}
    assert cache.sets == 0


@pytest.mark.asyncio
async def test_a_refused_service_token_is_a_refused_login_with_no_sign_in_retry() -> None:
    fake = FakeOpenTranscribe()  # the token is not one the server knows
    client, _ = token_client(fake)
    with pytest.raises(ot.TranscribeRefusedError) as raised:
        await client.info(fake.add_file().uuid)
    assert raised.value.code == 'transcribe_login'
    assert fake.calls('POST', '/api/auth/token') == []
    assert len(fake.calls('GET', '/info')) == 1


@pytest.mark.asyncio
async def test_the_service_token_is_in_no_log_record_and_no_error_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeOpenTranscribe(answer={('GET', '/info'): 503})
    fake.tokens.add(SERVICE_TOKEN)
    client, _ = token_client(fake)
    with caplog.at_level(logging.DEBUG), pytest.raises(ot.TranscribeUnreachableError) as raised:
        await client.info(fake.add_file().uuid)
    assert SERVICE_TOKEN not in caplog.text + str(raised.value) + repr(raised.value)


def test_a_docker_host_address_counts_as_this_server() -> (
    None
):  # smoke: a docker host address counts as this server
    from src.services.library.video.transcript_link import check_local

    check_local('http://host.docker.internal:5174')
