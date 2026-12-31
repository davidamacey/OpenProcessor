"""The per-video transcript job (``services/library/video/transcript_job.py``) against the fake OpenTranscribe of
``tests/clients/_fake_opentranscribe.py`` and an in-memory database: every refusal and what it writes, the
extraction arguments, the send that survives a crash, a file that is already there, a finished, failed and deleted
file. The real statements are in ``tests/db/test_video_plans.py`` (pending the wave run)."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _playables import FakeJobContext, seed_video
from clients._fake_opentranscribe import PASSWORD, USER, FakeOpenTranscribe, use_password_file

from src.clients import opentranscribe as ot
from src.clients.storage.roots import RootedStore
from src.config.opentranscribe import TranscribeSettings
from src.db.repos import video_transcripts as repo
from src.domain.job_failure import JobFailedError
from src.domain.webvtt import Cue
from src.services.library.video import captions, ffmpeg, transcript_job as job
from tests._fake_args import present


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


PROJECT = uuid.UUID(int=7)
IMAGE = uuid.UUID(int=9)
NOW = dt.datetime(2026, 12, 3, 12, 0, tzinfo=dt.UTC)
URL = 'http://transcribe.home.test:5174'


def video(**kw: Any) -> repo.VideoRow:
    base: dict[str, Any] = {
        'photo_key': 41,
        'image_id': IMAGE,
        'path': 'source/home/2026/birthday.mov',
        'source_state': 'present',
        'container': 'mov',
        'audio_codec': 'aac',
        'trashed': False,
        'locked': False,
    }
    return repo.VideoRow(**{**base, **kw})


@dataclass
class FakeDb:
    row: repo.VideoRow | None = field(default_factory=video)
    switch: bool = True
    ledger: repo.LedgerRow | None = None
    speech: repo.SpeechRow | None = None
    ledger_writes: list[tuple[str, str | None]] = field(default_factory=list)
    stored: list[tuple[int, str | None]] = field(default_factory=list)
    track_cues: tuple[Cue, ...] = ()
    track_vtt: str = ''

    async def video(self, image_id: uuid.UUID) -> repo.VideoRow | None:
        return self.row

    async def switch_on(self) -> bool:
        return self.switch

    async def state(self, photo_key: int) -> tuple[repo.LedgerRow | None, repo.SpeechRow | None]:
        return self.ledger, self.speech

    async def set_ledger(self, photo_key: int, state: str, reason: str | None) -> None:
        self.ledger_writes.append((state, reason))
        self.ledger = repo.LedgerRow(state, reason, NOW)

    async def begin_send(self, video: repo.VideoRow, file_id: str, reason: str) -> None:
        self.speech = repo.SpeechRow(1, file_id, 0, None)
        await self.set_ledger(video.photo_key, 'pending', reason)

    async def store_track(
        self,
        video: repo.VideoRow,
        speech: repo.SpeechRow,
        vtt: str,
        cues: tuple[Cue, ...],
        language: str | None,
    ) -> None:
        self.stored.append((len(cues), language))
        self.track_cues, self.track_vtt = cues, vtt
        await self.set_ledger(video.photo_key, 'done', None)


@dataclass
class FakeLink:
    ok: bool = True
    refused: list[str] = field(default_factory=list)
    held_for: list[int] = field(default_factory=list)
    full: bool = False

    async def busy(self) -> bool:
        return self.full

    async def hold(self, seconds: int) -> None:
        self.held_for.append(seconds)
        self.full = True

    async def usable(self) -> bool:
        return self.ok

    async def refuse(self, code: str) -> None:
        self.refused.append(code)


@dataclass
class FakeMedia:
    folder: Path
    audio_bytes: bytes = b'm4a-bytes'
    fails: str | None = None
    extracted: list[repo.VideoRow] = field(default_factory=list)

    @contextlib.asynccontextmanager
    async def audio(self, video: repo.VideoRow) -> AsyncIterator[Path]:
        if self.fails:
            raise job_common_failure(self.fails)
        self.extracted.append(video)
        path = self.folder / 'audio.m4a'
        path.write_bytes(self.audio_bytes)
        yield path


def job_common_failure(reason: str) -> JobFailedError:
    from src.services.library.video import job_common

    return job_common.failure(reason)


class MemoryCache:
    def __init__(self) -> None:
        self.token: str | None = None

    async def get(self) -> str | None:
        return self.token

    async def set(self, token: str, ttl_s: int) -> None:
        self.token = token

    async def delete(self) -> None:
        self.token = None


@dataclass
class World:
    fake: FakeOpenTranscribe
    db: FakeDb
    link: FakeLink
    media: FakeMedia
    ports: job.Ports
    closers: list[Any] = field(default_factory=list)


def world(tmp_path: Path, **fake_kw: Any) -> World:
    from pydantic import SecretStr

    fake = FakeOpenTranscribe(**fake_kw)
    db, link, media = FakeDb(), FakeLink(), FakeMedia(tmp_path)
    settings = TranscribeSettings(url=URL, username=USER, password=SecretStr(PASSWORD))
    client = ot.OpenTranscribeClient(settings, MemoryCache(), transport=fake.transport())

    async def get_client() -> ot.OpenTranscribeClient:
        return client

    ports = job.Ports(PROJECT, db, link, media, get_client)
    return World(fake, db, link, media, ports)


async def run(w: World, *, refresh: bool = False) -> dict[str, Any]:
    return await job.transcribe(w.ports, IMAGE, refresh=refresh)


def submitted(w: World, status: str = 'completed') -> str:
    """A video whose sound is with OpenTranscribe: its ``speech`` row and ledger, and the file in the fake."""
    file = w.fake.add_file(status, file_hash=job.file_hash_of(PROJECT, IMAGE))
    w.db.speech = repo.SpeechRow(1, file.uuid, 0, None)
    w.db.ledger = repo.LedgerRow('pending', 'submitted', NOW)
    return file.uuid


# --- extraction arguments --------------------------------------------------------------------


def test_aac_sound_is_copied_and_any_other_codec_is_encoded_to_aac_and_no_picture_is_ever_written() -> (
    None
):
    src, dst = Path('/src/a.mov'), Path('/out/audio.m4a')
    copied = job.audio_argv('mov', 'aac', src, dst)
    encoded = job.audio_argv('mov', 'pcm_s16le', src, dst)
    assert copied[copied.index('-c:a') : copied.index('-c:a') + 2] == ['-c:a', 'copy']
    assert encoded[encoded.index('-c:a') : encoded.index('-c:a') + 4] == [
        '-c:a',
        'aac',
        '-b:a',
        '128k',
    ]
    for argv in (copied, encoded):
        assert {'-vn', '-sn', '-dn'} <= set(argv)
        assert argv[argv.index('-map') : argv.index('-map') + 2] == ['-map', '0:a:0']
        assert argv[argv.index('-map_metadata') + 1] == '-1'
        assert argv[-1] == str(dst)
        assert '0:v' not in ' '.join(argv)


def test_a_video_with_no_container_or_a_relative_path_cannot_be_built_into_an_argv() -> None:
    with pytest.raises(ffmpeg.InputRefusedError):
        job.audio_argv(None, 'aac', Path('/a.mov'), Path('/o.m4a'))
    with pytest.raises(ffmpeg.InputRefusedError):
        job.audio_argv('mov', 'aac', Path('a.mov'), Path('/o.m4a'))


def test_the_file_hash_is_the_sha256_of_the_two_ids_and_differs_between_libraries() -> None:
    first = job.file_hash_of(PROJECT, IMAGE)
    assert len(first) == 64
    assert first == job.file_hash_of(PROJECT, IMAGE)
    assert first != job.file_hash_of(uuid.UUID(int=8), IMAGE)


# --- refusals: the ledger row, and nothing sent ----------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('setup', 'writes', 'why'),
    [
        ({'switch': False}, [], 'off'),
        ({'row': None}, [], 'gone'),
        ({'row': video(trashed=True)}, [], 'gone'),
        ({'row': video(locked=True)}, [('skipped', 'locked')], 'locked'),
        ({'row': video(audio_codec=None)}, [('skipped', 'no_audio')], 'no sound'),
    ],
)
async def test_each_refusal_writes_its_ledger_state_and_sends_nothing(
    tmp_path: Path, setup: dict[str, Any], writes: list[tuple[str, str | None]], why: str
) -> None:
    w = world(tmp_path)
    for name, value in setup.items():
        setattr(w.db, name, value)
    answer = await run(w)
    assert 'skipped' in answer
    assert w.db.ledger_writes == writes
    assert w.fake.requests == []
    assert w.media.extracted == []


@pytest.mark.asyncio
async def test_a_video_waits_for_the_connection_without_extracting_or_asking_anything(
    tmp_path: Path,
) -> None:
    w = world(tmp_path)
    w.link.ok = False
    await run(w)
    assert w.db.ledger_writes == [('pending', 'not_connected')]
    assert w.fake.requests == []
    assert w.media.extracted == []


@pytest.mark.asyncio
async def test_a_finished_transcript_is_not_overwritten_by_a_lock_a_missing_connection_or_a_repeat(
    tmp_path: Path,
) -> None:
    w = world(tmp_path)
    w.db.ledger = repo.LedgerRow('done', None, NOW)
    assert await run(w) == {'skipped': 'already transcribed'}
    w.link.ok = False
    w.db.row = video(locked=True)
    await run(w, refresh=True)
    assert w.db.ledger_writes == []


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [200, 400, 403], ids=['no_webvtt', 'bad_answer', 'not_allowed'])
async def test_a_refresh_that_fails_leaves_a_finished_transcript_finished(
    tmp_path: Path, status: int
) -> None:
    """The weekly read again: an answer that cannot be used says nothing about the text already stored, and one
    file it may not read says nothing about the connection. The row is written again, so it is read in a week."""
    w = world(tmp_path)
    submitted(w)
    w.db.ledger = repo.LedgerRow('done', None, NOW)
    w.fake.captions_status = status
    await run(w, refresh=True)
    assert w.db.ledger_writes == [('done', None)]
    assert w.db.stored == []
    assert w.link.refused == []
    assert any(r.path.endswith('/captions') for r in w.fake.requests)


# --- the send --------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_sound_is_prepared_then_the_speech_row_is_written_then_it_is_uploaded(
    tmp_path: Path,
) -> None:
    w = world(tmp_path)
    answer = await run(w)
    assert 'sent' in answer
    prepare = w.fake.calls('POST', '/prepare')[0].json()
    assert prepare['filename'] == 'birthday.m4a'
    assert prepare['content_type'] == 'audio/mp4'
    assert prepare['tag_names'] == ['OpenProcessor']
    assert prepare['file_hash'] == job.file_hash_of(PROJECT, IMAGE)
    assert w.db.ledger_writes == [('pending', 'uploading'), ('pending', 'submitted')]
    upload = w.fake.calls('POST', '/api/files')[0]
    assert upload.headers['x-file-id'] == present(w.db.speech).external_ref
    assert b'm4a-bytes' in upload.body


@pytest.mark.asyncio
async def test_a_crash_after_the_row_resumes_with_the_same_file_id_and_prepares_once(
    tmp_path: Path,
) -> None:
    w = world(tmp_path, answer={('POST', '/api/files'): 503})
    answer = await run(w)
    assert 'unreachable' in answer
    assert w.db.ledger is not None
    assert (w.db.ledger.state, w.db.ledger.reason) == ('pending', 'uploading')
    first_id = present(w.db.speech).external_ref
    w.fake.answer.clear()
    assert 'sent' in await run(w)
    assert len(w.fake.calls('POST', '/prepare')) == 1
    assert [r.headers['x-file-id'] for r in w.fake.calls('POST', '/api/files')] == [
        first_id,
        first_id,
    ]
    assert w.db.ledger.reason == 'submitted'


@pytest.mark.asyncio
async def test_a_file_already_in_opentranscribe_is_reused_and_nothing_is_uploaded(
    tmp_path: Path,
) -> None:
    w = world(tmp_path)
    existing = w.fake.add_file('queued', file_hash=job.file_hash_of(PROJECT, IMAGE))
    await run(w)
    assert w.db.speech is not None
    assert present(w.db.speech).external_ref == existing.uuid
    assert w.fake.calls('POST', '/api/files') == []
    assert w.db.ledger_writes == [('pending', 'submitted')]


@pytest.mark.asyncio
async def test_a_prepared_file_whose_bytes_never_came_gets_them_instead_of_counting_as_sent(
    tmp_path: Path,
) -> None:
    """A crash after the prepare and before the row: the next prepare calls that empty file a duplicate."""
    w = world(tmp_path)
    prepared = w.fake.add_file('pending', file_hash=job.file_hash_of(PROJECT, IMAGE))
    await run(w)
    (upload,) = w.fake.calls('POST', '/api/files')
    assert upload.headers['x-file-id'] == prepared.uuid
    assert w.db.ledger_writes == [('pending', 'uploading'), ('pending', 'submitted')]
    assert list(w.fake.files) == [prepared.uuid]


@pytest.mark.asyncio
async def test_a_failed_upload_whose_record_is_gone_is_prepared_again_and_its_new_id_is_kept(
    tmp_path: Path,
) -> None:
    w = world(tmp_path, upload_fails_with=503)
    assert 'unreachable' in await run(w)
    first = present(w.db.speech).external_ref
    assert w.fake.files == {}
    w.fake.upload_fails_with = None
    assert 'sent' in await run(w)
    (held,) = w.fake.files
    assert held != first
    assert present(w.db.speech).external_ref == held
    assert len(w.fake.calls('POST', '/prepare')) == 2
    assert present(w.db.ledger).reason == 'submitted'


@pytest.mark.asyncio
async def test_the_id_in_the_answer_to_an_upload_is_the_one_that_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record goes between the prepare and the upload: the server files the bytes under a new id."""
    w = world(tmp_path)
    begin = w.db.begin_send

    async def begin_then_lose_the_record(row: repo.VideoRow, file_id: str, reason: str) -> None:
        await begin(row, file_id, reason)
        if reason == 'uploading':
            w.fake.files.clear()

    monkeypatch.setattr(w.db, 'begin_send', begin_then_lose_the_record)
    await run(w)
    (held,) = w.fake.files
    assert present(w.db.speech).external_ref == held
    assert w.db.ledger_writes[-1] == ('pending', 'submitted')


@pytest.mark.asyncio
async def test_a_sound_that_arrived_before_the_answer_was_lost_is_not_sent_twice(
    tmp_path: Path,
) -> None:
    w = world(tmp_path)
    file_id = submitted(w, 'processing')
    w.db.ledger = repo.LedgerRow('pending', 'uploading', NOW)
    await run(w)
    assert w.media.extracted == []
    assert w.fake.calls('POST', '/api/files') == []
    assert w.fake.calls('POST', '/prepare') == []
    assert present(w.db.speech).external_ref == file_id
    assert w.db.ledger_writes == [('pending', 'submitted')]


@pytest.mark.asyncio
async def test_a_video_erased_while_its_sound_was_being_sent_leaves_no_recording_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = world(tmp_path)
    begin = w.db.begin_send

    async def begin_then_erase(row: repo.VideoRow, file_id: str, reason: str) -> None:
        await begin(row, file_id, reason)
        w.db.row = None
        w.fake.files.clear()  # the erasure deleted the empty file, so the upload makes a new one

    monkeypatch.setattr(w.db, 'begin_send', begin_then_erase)
    answer = await run(w)
    assert 'gone' in answer
    (left,) = w.fake.files.values()
    assert left.purge_queued
    assert w.db.ledger_writes == [('pending', 'uploading')], 'an erased video gets no row again'


@pytest.mark.asyncio
async def test_a_recording_that_could_not_be_withdrawn_fails_the_job_and_names_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = world(tmp_path, may_delete=False)
    begin = w.db.begin_send

    async def begin_then_erase(row: repo.VideoRow, file_id: str, reason: str) -> None:
        await begin(row, file_id, reason)
        w.db.row = None
        w.fake.files.clear()

    monkeypatch.setattr(w.db, 'begin_send', begin_then_erase)
    with pytest.raises(JobFailedError) as raised:
        await run(w)
    assert raised.value.code == 'transcript_recording_left'
    (left,) = w.fake.files
    assert left in str(raised.value)
    assert w.link.refused == []


@pytest.mark.asyncio
async def test_a_video_opentranscribe_has_no_place_for_waits_its_turn_and_is_sent_later(
    tmp_path: Path,
) -> None:
    w = world(tmp_path, places=1)
    other = w.fake.add_file('processing')
    assert await run(w) == {'busy': 'OpenTranscribe has no free place'}
    assert w.db.ledger_writes == [('pending', 'ot_busy')]
    assert w.link.held_for == [30]
    assert w.db.speech is None

    # while the hold lasts nothing is extracted and nothing is asked
    asked = len(w.fake.requests)
    assert await run(w) == {'busy': 'OpenTranscribe has no free place'}
    assert (len(w.media.extracted), len(w.fake.requests)) == (1, asked)

    other.status, w.link.full = 'completed', False
    assert await run(w) == {'sent': 'the sound was uploaded'}
    assert w.db.ledger_writes[-1] == ('pending', 'submitted')


@pytest.mark.asyncio
async def test_a_failed_video_that_met_a_full_server_is_sent_when_its_turn_comes(
    tmp_path: Path,
) -> None:
    w = world(tmp_path, places=1)
    old = submitted(w, 'error')
    w.db.ledger = repo.LedgerRow('failed', 'ot_failed', NOW)
    other = w.fake.add_file('processing')
    assert await run(w, refresh=True) == {'busy': 'OpenTranscribe has no free place'}
    other.status, w.link.full = 'completed', False
    # the sweep's job carries no refresh flag and the old file id is still on the row
    assert await run(w) == {'sent': 'the sound was uploaded'}
    assert w.db.speech is not None
    assert w.db.speech.external_ref != old


@pytest.mark.asyncio
async def test_a_file_over_the_upload_limit_fails_with_its_reason(tmp_path: Path) -> None:
    w = world(tmp_path, too_large=True)
    await run(w)
    assert w.db.ledger_writes == [('failed', 'too_large')]
    assert w.db.speech is None


@pytest.mark.asyncio
async def test_the_processing_gate_fails_the_video_and_marks_the_connection_refused(
    tmp_path: Path,
) -> None:
    w = world(tmp_path, gate_closed=True)
    await run(w)
    assert w.db.ledger_writes == [('failed', 'not_allowed')]
    assert w.link.refused == ['transcribe_not_allowed']


@pytest.mark.asyncio
async def test_a_refused_sign_in_marks_the_connection_refused_and_leaves_the_video_waiting(
    tmp_path: Path,
) -> None:
    w = world(tmp_path, mfa=True)
    await run(w)
    assert w.link.refused == ['transcribe_mfa']
    assert w.db.ledger_writes == []


@pytest.mark.asyncio
async def test_a_sound_the_server_cannot_read_is_a_video_with_no_sound_but_a_full_disk_is_tried_again(
    tmp_path: Path,
) -> None:
    w = world(tmp_path)
    w.media.fails = 'source_unreadable'
    assert 'skipped' in await run(w)
    assert w.db.ledger_writes == [('skipped', 'no_audio')]
    w2 = world(tmp_path)
    w2.media.fails = 'out_of_space'
    with pytest.raises(JobFailedError):
        await run(w2)
    assert w2.db.ledger_writes == []


# --- reading the answer ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_finished_file_is_stored_with_its_cues_its_language_and_the_ledger_done(
    tmp_path: Path,
) -> None:
    w = world(tmp_path)
    submitted(w)
    await run(w)
    assert w.db.stored == [(3, 'en')]
    assert [c.speaker for c in w.db.track_cues] == ['Ana Souza', 'Ana Souza', 'Speaker 2']
    assert w.db.track_vtt.startswith('WEBVTT')
    assert w.db.ledger is not None
    assert (w.db.ledger.state, w.db.ledger.reason) == ('done', None)


@pytest.mark.asyncio
async def test_a_file_still_processing_or_with_captions_not_ready_writes_nothing(
    tmp_path: Path,
) -> None:
    w = world(tmp_path)
    submitted(w, 'processing')
    assert 'waiting' in await run(w)
    w2 = world(tmp_path, captions_status=409)
    submitted(w2)
    assert 'waiting' in await run(w2)
    assert w.db.ledger_writes == w2.db.ledger_writes == []
    assert 'waiting' in await run(w2, refresh=True), 'a refresh reads again and sends nothing'
    assert w2.fake.calls('POST', '/prepare') == []
    w2.fake.captions_status = None
    await run(w2)
    assert w2.db.stored == [(3, 'en')]


@pytest.mark.asyncio
async def test_a_finished_file_with_no_captions_is_done_with_no_cue_and_so_no_track(
    tmp_path: Path,
) -> None:
    w = world(tmp_path, captions_status=404)
    submitted(w)
    await run(w)
    assert w.db.stored == [(0, 'en')]
    assert w.db.ledger is not None
    assert w.db.ledger.state == 'done'


@pytest.mark.asyncio
@pytest.mark.parametrize('status', ['error', 'cancelled', 'orphaned'])
async def test_a_file_that_failed_in_opentranscribe_fails_the_video(
    tmp_path: Path, status: str
) -> None:
    w = world(tmp_path)
    submitted(w, status)
    await run(w)
    assert w.db.ledger_writes == [('failed', 'ot_failed')]


@pytest.mark.asyncio
async def test_a_file_deleted_in_opentranscribe_before_it_finished_fails_the_video(
    tmp_path: Path,
) -> None:
    w = world(tmp_path)
    submitted(w, 'quarantined')  # under a takedown it answers 404 too
    await run(w)
    assert w.db.ledger_writes == [('failed', 'ot_deleted')]
    w = world(tmp_path)
    submitted(w)
    w.fake.files.clear()
    await run(w)
    assert w.db.ledger_writes == [('failed', 'ot_deleted')]
    assert w.fake.calls('POST', '/prepare') == []


@pytest.mark.asyncio
async def test_a_finished_transcript_whose_file_is_gone_keeps_its_local_copy_on_refresh(
    tmp_path: Path,
) -> None:
    w = world(tmp_path)
    submitted(w)
    w.db.ledger = repo.LedgerRow('done', None, NOW)
    w.fake.files.clear()
    await run(w, refresh=True)
    assert w.db.ledger_writes == [('done', 'ot_deleted')]
    assert w.db.stored == []


@pytest.mark.asyncio
async def test_a_failed_video_is_sent_again_only_when_a_refresh_asks(tmp_path: Path) -> None:
    w = world(tmp_path)
    w.db.ledger = repo.LedgerRow('failed', 'ot_deleted', NOW)
    w.db.speech = repo.SpeechRow(1, str(uuid.uuid4()), 0, None)
    assert 'skipped' in await run(w)
    assert w.fake.requests == []
    assert 'sent' in await run(w, refresh=True)
    assert len(w.fake.calls('POST', '/prepare')) == 1


# --- what a video's page says ----------------------------------------------------------------


@pytest.fixture
def page(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """The reads behind ``read_transcript``, replaced: the library's switch, the ledger and speech row of the
    video, and the link the sweep stored."""
    from types import SimpleNamespace

    from src.services.library import settings as library_settings
    from src.services.library.video import transcript_link as link

    world = SimpleNamespace(
        switch=True,
        detail=repo.DetailRow(None, None, False, True),
        link=None,
        reads=0,
        analysing=True,
    )

    async def analysis_running() -> bool:
        return world.analysing

    async def read_values(_s: Any, _p: Any) -> Any:
        return SimpleNamespace(video_transcript=world.switch)

    async def detail_row(_s: Any, _k: int) -> repo.DetailRow:
        return world.detail

    async def read_link() -> Any:
        world.reads += 1
        return world.link

    monkeypatch.setattr(library_settings, 'read_values', read_values)
    monkeypatch.setattr(repo, 'detail_row', detail_row)
    monkeypatch.setattr(link, 'read_link', read_link)
    monkeypatch.setattr(link, 'analysis_running', analysis_running)
    monkeypatch.setenv('OP_TRANSCRIBE_URL', URL)
    monkeypatch.setenv('OP_TRANSCRIBE_USERNAME', USER)
    use_password_file(monkeypatch, tmp_path)
    return world


def stored_link(state: str = 'connected', **kw: Any) -> Any:
    from src.services.library.video import transcript_link as link

    found = TranscribeSettings.from_env()
    return link.Link(state, kw.get('code'), NOW, kw.get('config_id', found.config_id), 0)


@pytest.mark.asyncio
async def test_a_page_says_off_when_the_library_switch_is_off(page: Any) -> None:
    from src.services.library.video import transcript_link as link

    page.switch = False
    shown = await link.read_transcript(None, PROJECT, 41)
    assert shown.state == 'off'


@pytest.mark.asyncio
async def test_a_page_says_not_connected_with_the_variable_to_set_and_never_calls_the_link_when_unset(
    page: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.library.video import transcript_link as link

    monkeypatch.delenv('OP_TRANSCRIBE_URL')
    shown = await link.read_transcript(None, PROJECT, 41)
    assert shown.state == 'not_connected'
    assert page.reads == 0
    monkeypatch.setenv('OP_TRANSCRIBE_URL', URL)
    monkeypatch.delenv('OP_TRANSCRIBE_PASSWORD_FILE')
    page.link = stored_link(
        'not_configured', code='missing_login', config_id=TranscribeSettings.from_env().config_id
    )
    shown = await link.read_transcript(None, PROJECT, 41)
    assert (shown.state, 'OP_TRANSCRIBE_PASSWORD_FILE' in shown.words) == ('not_connected', True)


@pytest.mark.asyncio
async def test_a_page_follows_the_ledger_and_the_link(page: Any) -> None:
    from src.services.library.video import transcript_link as link

    page.link = stored_link('connected')
    assert (await link.read_transcript(None, PROJECT, 41)).state == 'waiting'
    page.detail = repo.DetailRow('pending', 'submitted', True, True)
    assert (await link.read_transcript(None, PROJECT, 41)).state == 'transcribing'
    page.detail = repo.DetailRow('done', None, True, True)
    page.link = stored_link('unreachable')
    assert (await link.read_transcript(None, PROJECT, 41)).state == 'done'
    page.detail = repo.DetailRow('skipped', 'no_audio', False, True)
    assert (await link.read_transcript(None, PROJECT, 41)).state == 'no_audio'


@pytest.mark.asyncio
async def test_a_page_says_when_a_video_waits_for_an_analysis_that_does_not_run(page: Any) -> None:
    from src.domain.video_words import TRANSCRIPT_NO_ANALYSIS_WORDS as NO_ANALYSIS
    from src.services.library.video import transcript_link as link

    page.link = stored_link('connected')

    async def shown() -> tuple[str, bool]:
        found = await link.read_transcript(None, PROJECT, 41)
        return found.state, found.words == NO_ANALYSIS

    page.detail = repo.DetailRow(None, None, False, False)
    assert await shown() == ('waiting', False)  # its analysis is still to come
    page.analysing = False
    assert await shown() == ('waiting', True)
    page.detail = repo.DetailRow('skipped', 'locked', False, False)
    assert await shown() == ('waiting', False)
    page.detail = repo.DetailRow(None, None, False, True)
    assert await shown() == ('waiting', False)  # analysed before it was switched off: it is sent


@pytest.mark.asyncio
async def test_a_link_stored_for_another_address_or_user_is_not_believed(page: Any) -> None:
    from src.services.library.video import transcript_link as link

    page.link = stored_link('connected', config_id='0' * 64)
    assert (await link.read_transcript(None, PROJECT, 41)).state == 'not_connected'


def caption(source: str) -> Any:
    from src.schemas.curation.library_organise import sample
    from src.schemas.curation.library_video_analysis import CaptionTrack

    return CaptionTrack.model_validate({**sample(CaptionTrack), 'source': source, 'speakers': []})


@pytest.mark.asyncio
async def test_the_speakers_of_a_speech_track_are_read_once_and_a_video_without_one_reads_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.library.video import transcript_link as link

    asked: list[tuple[int, int]] = []

    async def speakers(_s: Any, photo_key: int, limit: int) -> list[str]:
        asked.append((photo_key, limit))
        return ['Ana Souza', 'Speaker 2']

    monkeypatch.setattr(repo, 'speakers', speakers)
    plain = [caption('sidecar')]
    assert await link.with_speakers(None, 41, plain) == plain
    assert asked == []
    tracks = await link.with_speakers(None, 41, [caption('sidecar'), caption('speech')])
    assert [t.speakers for t in tracks] == [[], ['Ana Souza', 'Speaker 2']]
    assert asked == [(41, 50)]


# --- the speech track through the one caption store (PostgreSQL, pending the wave run) -------------

PROJECT_KEY = 7


def _rows(pg: Any, sql: str, *args: Any) -> list[tuple[Any, ...]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(sql, args).fetchall()


@pytest.mark.db
def test_the_speech_row_the_stored_track_and_a_language_change_go_through_the_caption_store(
    pg_env, bound_async_engine, tmp_path: Path
) -> None:
    from fixtures.job_rows import make_project

    (tmp_path / 'source').mkdir()
    store = RootedStore({'store': tmp_path / 'store'}, {'photos': tmp_path / 'source'})
    project = make_project(pg_env)
    video_key, image_id = seed_video(pg_env, project, path='source/photos/clip.mp4')
    [(photo_key,)] = _rows(
        pg_env, 'SELECT photo_key FROM library_videos WHERE video_key = %s', video_key
    )
    db = job._Db(FakeJobContext(project, uuid.uuid4(), {}), project, PROJECT_KEY, store)
    row = video(photo_key=photo_key, image_id=image_id)

    def key_of(language: str | None) -> str:
        return captions.vtt_key(
            PROJECT_KEY, image_id, captions.caption_wire_id(image_id, 'speech', language)
        )

    def track() -> list[tuple[Any, ...]]:
        return _rows(
            pg_env,
            'SELECT source, language, label, cue_count, vtt_key, external_ref FROM video_captions '
            'WHERE photo_key = %s',
            photo_key,
        )

    def state() -> list[tuple[Any, ...]]:
        return _rows(
            pg_env,
            "SELECT state, reason FROM analysis_ledger WHERE photo_key = %s AND kind = 'video_transcript'",
            photo_key,
        )

    asyncio.run(db.begin_send(row, 'file-1', 'uploading'))
    assert track() == [
        ('speech', None, captions.track_label('speech', None), 0, key_of(None), 'file-1')
    ]
    assert state() == [('pending', 'uploading')]

    _ledger, speech = asyncio.run(db.state(photo_key))
    assert speech is not None
    cues = (Cue(1000, 3500, 'hello', 'Ana'), Cue(4000, 5000, 'again', None))
    asyncio.run(db.store_track(row, speech, 'WEBVTT\n\nen', cues, 'en'))
    assert track() == [
        ('speech', 'en', captions.track_label('speech', 'en'), 2, key_of('en'), 'file-1')
    ]
    assert store.local_path_for(key_of('en')).read_text() == 'WEBVTT\n\nen'
    assert _rows(
        pg_env, 'SELECT seq, start_s, text, speaker FROM video_caption_text ORDER BY seq'
    ) == [
        (0, 1.0, 'hello', 'Ana'),
        (1, 4.0, 'again', None),
    ]
    assert state() == [('done', None)]

    _ledger, speech = asyncio.run(db.state(photo_key))
    assert speech is not None
    asyncio.run(db.store_track(row, speech, 'WEBVTT\n\nfr', cues[:1], 'fr'))
    assert [(r[1], r[3], r[4]) for r in track()] == [('fr', 1, key_of('fr'))]
    assert store.local_path_for(key_of('fr')).is_file()
    assert not store.local_path_for(key_of('en')).exists(), (
        'the old language file goes after the commit'
    )

    _ledger, speech = asyncio.run(db.state(photo_key))
    assert speech is not None
    asyncio.run(db.store_track(row, speech, '', (), 'fr'))
    assert [(r[1], r[3]) for r in track()] == [('fr', 0)]
    assert not store.local_path_for(key_of('fr')).exists()
    assert state() == [('done', None)]


@pytest.mark.db
def test_the_sweep_reaches_every_analysed_video_however_old_and_again_when_a_job_was_lost(
    pg_env, bound_async_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Transcripts switched on later: far more analysed videos than a sweep looks through. The job of a video
    writes its ledger row first; one whose job is lost writes none and is found again on the next pass."""
    from fixtures.job_rows import make_project

    from src.db.repos.analysers import get_or_create_analyser
    from src.db.session import async_session_factory, project_tx
    from src.services.library.video import transcript_link as link

    project = make_project(pg_env)
    videos = [
        seed_video(pg_env, project, path=f'source/photos/{n}.mov', analysed_at=NOW)
        for n in range(11)
    ]
    keys = {image_id: photo_key for photo_key, image_id in videos}
    oldest = videos[0][1]
    started: list[uuid.UUID] = []

    async def start(
        _project: uuid.UUID, _kind: str, _key: str, *, params: Any, new_only: bool = False
    ) -> bool:
        image_id = uuid.UUID(params['image_id'])
        started.append(image_id)
        if image_id == oldest and started.count(oldest) == 1:
            return True  # the job is lost before its first write
        async with async_session_factory()() as session, project_tx(session, project):
            analyser = await get_or_create_analyser(
                session, kind=repo.KIND, name='opentranscribe', version='1', params={}
            )
            await repo.set_ledger(
                session, project, keys[image_id], analyser, 'pending', 'submitted'
            )
        return True

    monkeypatch.setattr(link, 'start_job_or_busy', start)
    monkeypatch.setattr(link, 'SWEEP_BATCH', 2)

    for _ in range(16):
        asyncio.run(link.queue_unsent(project, NOW))

    assert set(started) == set(keys)
    assert started.count(oldest) == 2


@pytest.mark.db
def test_the_videos_waiting_for_a_place_are_listed_newest_first(pg_env, bound_async_engine) -> None:
    """A new video must not wait behind every older one that OpenTranscribe had no place for."""
    from fixtures.job_rows import make_project

    from src.db.repos.analysers import get_or_create_analyser
    from src.db.session import async_session_factory, project_tx

    project = make_project(pg_env)
    videos = [
        seed_video(pg_env, project, path=f'source/photos/{n}.mov', analysed_at=NOW)
        for n in range(4)
    ]

    async def run() -> list[uuid.UUID]:
        async with async_session_factory()() as session, project_tx(session, project):
            analyser = await get_or_create_analyser(
                session, kind=repo.KIND, name='opentranscribe', version='1', params={}
            )
            for photo_key, _image_id in videos:
                await repo.set_ledger(session, project, photo_key, analyser, 'pending', 'ot_busy')
            return [image_id for _, image_id in await repo.held(session, project, 3)]

    assert asyncio.run(run()) == [image_id for _, image_id in reversed(videos)][:3]
