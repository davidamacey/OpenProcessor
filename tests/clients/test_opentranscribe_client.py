"""The OpenTranscribe client and its settings against a fake that serves OpenTranscribe's own shapes
(``_fake_opentranscribe.py``; no network). Every wait is the fake's: nothing here sleeps."""

from __future__ import annotations

import logging
import uuid
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from clients._fake_opentranscribe import PASSWORD, USER, FakeOpenTranscribe

from src.clients import opentranscribe as ot
from src.config.env import EnvError
from src.config.opentranscribe import TranscribeSettings


if TYPE_CHECKING:
    from pathlib import Path


URL = 'http://transcribe.home.test:5174'


class MemoryCache:
    def __init__(self, token: str | None = None) -> None:
        self.token = token
        self.ttl: int | None = None
        self.sets = 0

    async def get(self) -> str | None:
        return self.token

    async def set(self, token: str, ttl_s: int) -> None:
        self.token, self.ttl = token, ttl_s
        self.sets += 1

    async def delete(self) -> None:
        self.token = None


def settings(password: str = PASSWORD, username: str = USER) -> TranscribeSettings:
    from pydantic import SecretStr

    return TranscribeSettings(url=URL, username=username, password=SecretStr(password))


def make(
    fake: FakeOpenTranscribe, cache: MemoryCache | None = None, **kw: str
) -> tuple[ot.OpenTranscribeClient, MemoryCache]:
    cache = cache if cache is not None else MemoryCache()
    return ot.OpenTranscribeClient(settings(**kw), cache, transport=fake.transport()), cache


FILE = str(uuid.uuid4())


# --- settings -------------------------------------------------------------------------------


def test_an_empty_address_means_not_connected_and_names_nothing_missing_but_the_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ('OP_TRANSCRIBE_URL', 'OP_TRANSCRIBE_USERNAME', 'OP_TRANSCRIBE_PASSWORD_FILE'):
        monkeypatch.delenv(name, raising=False)
    found = TranscribeSettings.from_env()
    assert not found.configured
    assert found.missing() == 'OP_TRANSCRIBE_URL'


def test_an_address_without_a_user_or_password_does_not_stop_the_start_and_names_the_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_TRANSCRIBE_URL', URL + '/')
    monkeypatch.delenv('OP_TRANSCRIBE_USERNAME', raising=False)
    monkeypatch.delenv('OP_TRANSCRIBE_PASSWORD_FILE', raising=False)
    found = TranscribeSettings.from_env()
    assert found.url == URL
    assert found.missing() == 'OP_TRANSCRIBE_USERNAME'
    monkeypatch.setenv('OP_TRANSCRIBE_USERNAME', USER)
    assert TranscribeSettings.from_env().missing() == 'OP_TRANSCRIBE_PASSWORD_FILE'


@pytest.mark.parametrize(
    'bad',
    ['ftp://x.test', 'http://', 'http://u:p@x.test', 'http://x.test:99999', 'http://x.test/?a=1'],
)
def test_a_malformed_address_refuses_the_start_naming_the_variable_and_hiding_the_value(
    monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    monkeypatch.setenv('OP_TRANSCRIBE_URL', bad)
    with pytest.raises(EnvError) as raised:
        TranscribeSettings.from_env()
    assert raised.value.name == 'OP_TRANSCRIBE_URL'
    assert bad not in str(raised.value)


def test_the_config_id_follows_the_address_and_the_user_never_the_password() -> None:
    base = settings()
    assert base.config_id == settings(password='another').config_id
    assert base.config_id != settings(username='someone-else').config_id
    assert PASSWORD not in repr(base)
    assert PASSWORD not in base.config_id


# --- sign in and the token ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_sign_in_sends_the_form_fields_and_every_call_carries_the_bearer_token() -> None:
    fake = FakeOpenTranscribe()
    client, cache = make(fake)
    fake.add_file('queued')
    file_id = next(iter(fake.files))
    await client.info(file_id)
    sign_in = fake.calls('POST', '/api/auth/token')[0]
    assert sign_in.form() == {'username': USER, 'password': PASSWORD}
    assert fake.calls('GET', file_id)[0].headers['authorization'] == 'Bearer token-1'
    assert cache.token == 'token-1'
    assert cache.ttl == 3600 - ot.TOKEN_MARGIN_S


@pytest.mark.asyncio
async def test_a_cached_token_is_reused_and_nothing_signs_in() -> None:
    fake = FakeOpenTranscribe()
    fake.tokens.add('cached')
    client, _ = make(fake, MemoryCache('cached'))
    file_id = fake.add_file().uuid
    await client.info(file_id)
    await client.info(file_id)
    assert fake.calls('POST', '/api/auth/token') == []


@pytest.mark.asyncio
async def test_a_token_without_a_life_is_cached_for_the_default_life_less_the_margin() -> None:
    fake = FakeOpenTranscribe(expires_in=None)
    client, cache = make(fake)
    await client.info(fake.add_file().uuid)
    assert cache.ttl == ot.DEFAULT_TOKEN_LIFE_S - ot.TOKEN_MARGIN_S


@pytest.mark.asyncio
async def test_a_401_signs_in_once_and_repeats_the_one_call_once() -> None:
    fake = FakeOpenTranscribe()
    client, cache = make(fake, MemoryCache('revoked'))
    file_id = fake.add_file().uuid
    found = await client.info(file_id)
    assert found is not None
    assert found.status == 'completed'
    assert len(fake.calls('POST', '/api/auth/token')) == 1
    assert len(fake.calls('GET', file_id)) == 2
    assert cache.token == 'token-1'


@pytest.mark.asyncio
async def test_a_second_401_is_a_refused_login_after_exactly_one_more_sign_in() -> None:
    fake = FakeOpenTranscribe(answer={('GET', FILE): 401})
    client, _ = make(fake)
    with pytest.raises(ot.TranscribeRefusedError) as raised:
        await client.info(FILE)
    assert raised.value.code == 'transcribe_login'
    assert len(fake.calls('POST', '/api/auth/token')) == 2
    assert len(fake.calls('GET', FILE)) == 2


@pytest.mark.asyncio
async def test_wrong_credentials_are_a_refused_login_and_say_neither_password_nor_token(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeOpenTranscribe()
    client, _ = make(fake, password='not the password')
    with caplog.at_level(logging.DEBUG), pytest.raises(ot.TranscribeRefusedError) as raised:
        await client.info(FILE)
    assert raised.value.code == 'transcribe_login'
    assert 'not the password' not in repr(raised.value) + caplog.text


@pytest.mark.asyncio
async def test_a_user_with_two_step_sign_in_is_refused_as_mfa() -> None:
    fake = FakeOpenTranscribe(mfa=True)
    client, cache = make(fake)
    with pytest.raises(ot.TranscribeRefusedError) as raised:
        await client.info(FILE)
    assert raised.value.code == 'transcribe_mfa'
    assert cache.token is None


@pytest.mark.asyncio
async def test_a_missing_credential_is_not_configured_and_nothing_is_sent() -> None:
    fake = FakeOpenTranscribe()
    client, _ = make(fake, username='')
    with pytest.raises(ot.TranscribeNotConfiguredError) as raised:
        await client.info(FILE)
    assert raised.value.variable == 'OP_TRANSCRIBE_USERNAME'
    assert fake.requests == []


@pytest.mark.asyncio
async def test_the_password_and_the_token_are_in_no_log_record_and_no_error_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeOpenTranscribe(answer={('GET', FILE): 503})
    client, cache = make(fake)
    with caplog.at_level(logging.DEBUG), pytest.raises(ot.TranscribeUnreachableError) as raised:
        await client.info(FILE)
    seen = caplog.text + str(raised.value) + repr(raised.value)
    assert PASSWORD not in seen
    assert cache.token is not None
    assert cache.token not in seen


# --- failures: one request each, no hand-written retry ---------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('sent', 'waits'),
    [('30', 30), ('0', 1), ('86400', 600), (None, 30), ('Fri, 31 Dec 1999 23:59:59 GMT', 30)],
)
async def test_a_full_server_is_busy_for_as_long_as_it_says_within_bounds(
    sent: str | None, waits: int
) -> None:
    client, _ = make(FakeOpenTranscribe(places=0, retry_after=sent))
    with pytest.raises(ot.TranscribeBusyError) as busy:
        await client.prepare(
            filename='a.m4a',
            file_size=1,
            content_type='audio/mp4',
            file_hash='0' * 64,
            tag_names=[],
        )
    assert busy.value.retry_after_s == waits


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [302, 429, 503, 500])
async def test_a_redirect_a_429_and_a_5xx_are_unreachable_with_one_request_and_no_redirect_followed(
    status: int,
) -> None:
    fake = FakeOpenTranscribe(answer={('GET', FILE): status})
    client, _ = make(fake)
    with pytest.raises(ot.TranscribeUnreachableError):
        await client.info(FILE)
    assert len(fake.calls('GET', FILE)) == 1
    assert all(r.headers.get('host') != 'elsewhere.example' for r in fake.requests)


@pytest.mark.asyncio
async def test_a_read_timeout_and_a_down_server_are_unreachable_with_one_request_each() -> None:
    seen: list[httpx.Request] = []

    def slow(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        raise httpx.ReadTimeout('slow', request=request)

    cache = MemoryCache('t')
    client = ot.OpenTranscribeClient(settings(), cache, transport=httpx.MockTransport(slow))
    with pytest.raises(ot.TranscribeUnreachableError):
        await client.info(FILE)
    assert len(seen) == 1
    down = FakeOpenTranscribe(down=True)
    client, _ = make(down)
    with pytest.raises(ot.TranscribeUnreachableError):
        await client.ready()


def test_the_built_transport_retries_a_failed_connect_twice_and_the_client_never_follows_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: dict[str, object] = {}

    class Recorder:
        def __init__(self, **kwargs: object) -> None:
            built.update(kwargs)

    monkeypatch.setattr(ot.httpx, 'AsyncHTTPTransport', Recorder)
    ot.build_transport()
    assert built['retries'] == 2
    assert built['limits'] == httpx.Limits(max_connections=4)
    client = ot.OpenTranscribeClient(
        settings(), MemoryCache(), transport=FakeOpenTranscribe().transport()
    )
    assert client._http.follow_redirects is False
    assert client._http.timeout == httpx.Timeout(10.0, connect=5.0, pool=5.0)


# --- the calls ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ready_is_true_on_200_and_false_on_503_with_no_sign_in() -> None:
    fake = FakeOpenTranscribe()
    client, _ = make(fake)
    assert await client.ready() is True
    fake.ready = False
    assert await client.ready() is False
    assert fake.calls('POST', '/api/auth/token') == []


@pytest.mark.asyncio
async def test_prepare_sends_exactly_the_five_fields_and_a_known_hash_reuses_the_file() -> None:
    fake = FakeOpenTranscribe()
    client, _ = make(fake)
    args: dict[str, Any] = {
        'filename': 'clip.m4a',
        'file_size': 1234,
        'content_type': 'audio/mp4',
        'file_hash': 'ab' * 32,
        'tag_names': ['OpenProcessor'],
    }
    first = await client.prepare(**args)
    again = await client.prepare(**args)
    assert (first.is_duplicate, again.is_duplicate) == (False, True)
    assert again.file_id == first.file_id
    assert set(fake.calls('POST', '/prepare')[0].json()) == {
        'filename',
        'file_size',
        'content_type',
        'file_hash',
        'tag_names',
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('flag', 'error'),
    [('gate_closed', ot.TranscribeRefusedError), ('too_large', ot.TranscribeTooLargeError)],
)
async def test_the_processing_gate_and_the_upload_limit_are_their_own_errors(
    flag: str, error: type[Exception]
) -> None:
    fake = FakeOpenTranscribe(**{flag: True})
    client, _ = make(fake)
    with pytest.raises(error) as raised:
        await client.prepare(
            filename='a.m4a', file_size=1, content_type='audio/mp4', file_hash='h', tag_names=[]
        )
    if flag == 'gate_closed':
        assert isinstance(raised.value, ot.TranscribeRefusedError)
        assert raised.value.code == 'transcribe_not_allowed'


@pytest.mark.asyncio
async def test_the_upload_is_multipart_with_the_three_headers_and_no_summary(
    tmp_path: Path,
) -> None:
    fake = FakeOpenTranscribe()
    client, _ = make(fake)
    prepared = await client.prepare(
        filename='a.m4a', file_size=5, content_type='audio/mp4', file_hash='cd' * 32, tag_names=[]
    )
    audio = tmp_path / 'a.m4a'
    audio.write_bytes(b'12345')
    uploaded = await client.upload(prepared.file_id, audio, 'cd' * 32)
    sent = fake.calls('POST', '/api/files')[0]
    assert uploaded == ot.Uploaded(prepared.file_id, 'queued')
    assert sent.headers['x-file-id'] == prepared.file_id
    assert sent.headers['x-file-hash'] == 'cd' * 32
    assert sent.headers['x-skip-summary'] == 'true'
    assert sent.headers['content-type'].startswith('multipart/form-data')
    assert b'name="file"; filename="a.m4a"' in sent.body
    assert b'12345' in sent.body


@pytest.mark.asyncio
async def test_an_upload_repeated_after_a_401_sends_the_whole_file_again(tmp_path: Path) -> None:
    fake = FakeOpenTranscribe()
    client, _ = make(fake, MemoryCache('revoked'))
    file_id = fake.add_file('pending').uuid
    audio = tmp_path / 'a.m4a'
    audio.write_bytes(b'abcdef')
    await client.upload(file_id, audio, 'h')
    assert fake.files[file_id].bytes_received > 6
    assert b'abcdef' in fake.calls('POST', '/api/files')[-1].body


@pytest.mark.asyncio
async def test_an_upload_for_an_id_the_server_dropped_answers_with_the_new_files_id(
    tmp_path: Path,
) -> None:
    fake = FakeOpenTranscribe()
    client, _ = make(fake)
    audio = tmp_path / 'a.m4a'
    audio.write_bytes(b'abcdef')
    uploaded = await client.upload(FILE, audio, 'h')
    assert uploaded.file_id != FILE
    assert uploaded.file_id in fake.files


@pytest.mark.asyncio
async def test_the_poll_asks_for_the_file_itself_and_never_for_all_its_segments() -> None:
    fake = FakeOpenTranscribe()
    client, _ = make(fake)
    file = fake.add_file()
    await client.info(file.uuid)
    (polled,) = fake.calls('GET', file.uuid)
    assert polled.path == f'/api/files/{file.uuid}'
    assert polled.query == {'segment_limit': '1'}


@pytest.mark.asyncio
async def test_only_a_pending_file_whose_bytes_never_came_awaits_its_upload() -> None:
    fake = FakeOpenTranscribe()
    client, _ = make(fake)
    prepared, retried = fake.add_file('pending'), fake.add_file('pending')
    retried.bytes_received = 1000
    for file, awaits in ((prepared, True), (retried, False), (fake.add_file('queued'), False)):
        found = await client.info(file.uuid)
        assert found is not None
        assert found.awaits_upload is awaits


@pytest.mark.asyncio
async def test_info_reads_each_status_opentranscribe_defines_and_none_when_gone() -> None:
    fake = FakeOpenTranscribe()
    client, _ = make(fake)
    from src.domain.video_transcript import FILE_STATUSES

    for status in sorted(set(FILE_STATUSES) - {'quarantined'}):
        file = fake.add_file(status)
        found = await client.info(file.uuid)
        assert found is not None
        assert found.status == status
        assert found.language == 'en'
    assert await client.info(str(uuid.uuid4())) is None
    assert await client.info(fake.add_file('quarantined').uuid) is None


@pytest.mark.asyncio
async def test_a_status_opentranscribe_does_not_define_is_an_answer_error() -> None:
    fake = FakeOpenTranscribe()
    client, _ = make(fake)
    with pytest.raises(ot.TranscribeAnswerError):
        await client.info(fake.add_file('thinking').uuid)


@pytest.mark.asyncio
async def test_a_file_id_that_is_not_a_uuid_never_reaches_a_path() -> None:
    fake = FakeOpenTranscribe()
    client, _ = make(fake)
    with pytest.raises(ot.TranscribeAnswerError):
        await client.info('../../etc/passwd')
    assert fake.requests == []


@pytest.mark.asyncio
async def test_captions_ask_for_the_speaker_placeholder_and_say_not_ready_or_none() -> None:
    fake = FakeOpenTranscribe()
    client, _ = make(fake)
    done = fake.add_file('completed')
    text = await client.captions(done.uuid)
    assert isinstance(text, str)
    assert text.startswith('WEBVTT')
    assert fake.calls('GET', '/captions')[0].query == {'speaker_placeholder': 'Speaker {number}'}
    for status, expected in (
        (409, ot.Captions.NOT_READY),
        (503, ot.Captions.NOT_READY),
        (404, ot.Captions.NONE),
    ):
        fake.captions_status = status
        assert await client.captions(done.uuid) is expected


@pytest.mark.asyncio
async def test_captions_that_are_not_webvtt_are_an_answer_error() -> None:
    fake = FakeOpenTranscribe(vtt='<html>nope</html>')
    client, _ = make(fake)
    with pytest.raises(ot.TranscribeAnswerError):
        await client.captions(fake.add_file().uuid)


@pytest.mark.asyncio
async def test_a_purge_is_accepted_until_the_file_is_gone_and_only_then_says_so() -> None:
    fake = FakeOpenTranscribe()
    client, _ = make(fake)
    file = fake.add_file()
    await client.delete(file.uuid)
    assert await client.purge(file.uuid) is ot.Purge.ACCEPTED
    await client.delete(file.uuid)
    assert await client.purge(file.uuid) is ot.Purge.ACCEPTED
    fake.finish_purges()
    await client.delete(file.uuid)
    assert await client.purge(file.uuid) is ot.Purge.GONE


@pytest.mark.asyncio
async def test_a_held_file_is_a_409_the_caller_can_tell_from_a_refusal() -> None:
    fake = FakeOpenTranscribe()
    client, _ = make(fake)
    file = fake.add_file()
    file.held = True
    with pytest.raises(ot.TranscribeHeldError):
        await client.delete(file.uuid)
    file.trashed = True
    with pytest.raises(ot.TranscribeHeldError):
        await client.purge(file.uuid)


@pytest.mark.asyncio
async def test_a_token_that_may_not_delete_is_told_from_one_file_it_may_not_delete() -> None:
    fake = FakeOpenTranscribe()
    client, _ = make(fake)
    file = fake.add_file()
    file.foreign = True
    with pytest.raises(ot.TranscribeDeleteRefusedError) as raised:
        await client.delete(file.uuid)
    assert raised.value.code == 'transcribe_delete_file'
    fake.may_delete = False
    for call in (client.delete, client.purge):
        with pytest.raises(ot.TranscribeDeleteRefusedError) as raised:
            await call(file.uuid)
        assert raised.value.code == 'transcribe_delete_scope'
