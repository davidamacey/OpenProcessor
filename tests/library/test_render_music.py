"""Music of the render lane: the starter manifest and its checked fetch, the beat analysis around
Beat This! (faked here), and the analysis job's outcomes."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shutil
import subprocess
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx
import numpy as np
import pytest

from src.db.repos import music_tracks
from src.domain.job_failure import JobFailedError
from src.services.library.render import beats, music, music_job
from src.services.library.video import ffmpeg


if TYPE_CHECKING:
    from pathlib import Path

MOODS = ('calm', 'warm', 'upbeat')


# --- the manifest ---------------------------------------------------------------------------


def test_the_starter_set_has_two_tracks_of_each_mood_all_cc0_from_the_source_page() -> None:
    tracks = music.starter_tracks()
    for mood in MOODS:
        assert sum(t.mood == mood for t in tracks) >= 2, mood
    assert {t.licence for t in tracks} == {'cc0'}
    assert {t.licence_url for t in tracks} == {'http://creativecommons.org/publicdomain/zero/1.0/'}
    assert {t.source_page for t in tracks} == {'https://archive.org/details/musopen-chopin'}


def test_every_track_is_pinned_by_a_sha1_and_a_size_and_named_once() -> None:
    tracks = music.starter_tracks()
    assert len({t.slug for t in tracks}) == len(tracks)
    assert len({t.file_name for t in tracks}) == len(tracks)
    for t in tracks:
        assert re.fullmatch(r'[0-9a-f]{40}', t.sha1), t.slug
        assert t.size_bytes > 100_000, t.slug
        assert t.url.startswith('https://archive.org/download/musopen-chopin/'), t.url
        assert ' ' not in t.url, 'the file name is percent-encoded'
        assert t.duration_s > 60, t.slug


def test_a_stored_file_name_finds_its_starter_track_and_an_upload_does_not() -> None:
    first = music.starter_tracks()[0]
    key = music.music_key('home', first.file_name)
    assert key == f'projects/home/library/music/{first.file_name}'
    assert music.starter_for_key(key) == first
    assert music.starter_for_key(music.music_key('home', 'a-3f2c.mp3')) is None


# --- the checked fetch ----------------------------------------------------------------------


class _Store:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}

    def write_atomic(self, key: str, data: bytes) -> None:
        self.files[key] = data


def _track_of(body: bytes) -> music.StarterTrack:
    base = music.starter_tracks()[0]
    return music.StarterTrack(
        **{
            **base.__dict__,
            'sha1': hashlib.sha1(body, usedforsecurity=False).hexdigest(),
            'size_bytes': len(body),
        }
    )


def _client(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_the_fetch_stores_a_file_whose_size_and_sha1_match() -> None:
    body = b'a' * 4096
    store = _Store()
    music.fetch_starter(
        _track_of(body),
        store,
        'k',
        client=_client(lambda r: httpx.Response(200, content=body)),
    )
    assert store.files == {'k': body}


@pytest.mark.parametrize(
    ('answer', 'why'),
    [
        (httpx.Response(200, content=b'b' * 4096), 'same size, other bytes'),
        (httpx.Response(200, content=b'a' * 4095), 'short'),
        (httpx.Response(200, content=b'a' * 9000), 'long'),
        (httpx.Response(404), 'not found'),
    ],
)
def test_the_fetch_refuses_and_stores_nothing_for_a_file_the_manifest_does_not_name(
    answer: httpx.Response, why: str
) -> None:
    store = _Store()
    with pytest.raises(music.StarterFetchError):
        music.fetch_starter(
            _track_of(b'a' * 4096),
            store,
            'k',
            client=_client(lambda r: answer),
        )
    assert store.files == {}, why


def test_a_transport_error_is_a_fetch_error() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError('no route', request=request)

    with pytest.raises(music.StarterFetchError, match='ConnectError'):
        music.fetch_starter(_track_of(b'a' * 4096), _Store(), 'k', client=_client(boom))


def _redirecting(to: str, body: bytes = b'a' * 4096) -> Any:
    """A source that sends the manifest URL to ``to`` and answers there with ``body``."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == 'archive.org':
            return httpx.Response(302, headers={'location': to})
        return httpx.Response(200, content=body)

    return handler


def test_the_fetch_follows_the_archive_redirect_to_its_own_storage_node() -> None:
    body = b'a' * 4096
    store = _Store()
    music.fetch_starter(
        _track_of(body),
        store,
        'k',
        client=_client(_redirecting('https://ia800000.us.archive.org/1/items/x/y.mp3', body)),
    )
    assert store.files == {'k': body}


@pytest.mark.parametrize(
    'target',
    [
        'https://example.com/y.mp3',
        'https://notarchive.org/y.mp3',
        'http://ia800000.us.archive.org/y.mp3',
    ],
)
def test_the_fetch_refuses_a_redirect_off_the_source_or_off_https(target: str) -> None:
    store = _Store()
    with pytest.raises(music.StarterFetchError, match='redirected'):
        music.fetch_starter(
            _track_of(b'a' * 4096), store, 'k', client=_client(_redirecting(target))
        )
    assert store.files == {}


def test_the_fetch_gives_up_after_a_few_redirects() -> None:
    loop = _client(lambda r: httpx.Response(302, headers={'location': 'https://archive.org/again'}))
    with pytest.raises(music.StarterFetchError, match='redirects'):
        music.fetch_starter(_track_of(b'a' * 4096), _Store(), 'k', client=loop)


# --- beats ----------------------------------------------------------------------------------


def test_the_tempo_is_sixty_over_the_median_gap_and_none_for_fewer_than_two_beats() -> None:
    assert beats.bpm_of([0.0, 0.5, 1.0, 1.5, 2.1]) == 120.0
    assert beats.bpm_of([1.0]) is None
    assert beats.bpm_of([]) is None


def test_the_loudness_is_the_rms_of_each_second_with_the_partial_last_one() -> None:
    signal = np.concatenate(
        [np.full(beats.SAMPLE_RATE, 0.5), np.zeros(beats.SAMPLE_RATE), np.full(100, 1.0)]
    ).astype('<f4')
    assert beats.rms_per_second(signal) == (0.5, 0.0, 1.0)


def test_a_missing_beat_model_is_refused_before_beat_this_could_download_one(
    tmp_path: Path,
) -> None:
    with pytest.raises(beats.AnalysisError) as raised:
        beats.beat_this_tracker(tmp_path / 'nope.ckpt')
    assert raised.value.reason == 'model_unavailable'


needs_ffmpeg = pytest.mark.skipif(
    shutil.which('ffmpeg') is None or shutil.which('setpriv') is None,
    reason='needs ffmpeg and setpriv (the render image has both)',
)


@pytest.fixture
def host_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ffmpeg, 'FFMPEG', shutil.which('ffmpeg') or '')


def _sine(path: Path, seconds: int) -> None:
    done = subprocess.run(  # nosec B603 B607 - fixed argv, test fixture
        [
            'ffmpeg',
            '-v',
            'error',
            '-y',
            '-f',
            'lavfi',
            '-i',
            f'sine=frequency=440:duration={seconds}',
            str(path),
        ],
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr


@needs_ffmpeg
def test_a_file_is_decoded_to_the_beat_models_rate_and_handed_to_the_tracker(
    host_ffmpeg: None, tmp_path: Path
) -> None:
    audio = tmp_path / 'tone.wav'
    _sine(audio, 3)
    seen: list[tuple[int, int]] = []

    def tracker(signal: Any, sample_rate: int) -> tuple[list[float], list[float]]:
        seen.append((signal.size, sample_rate))
        return [0.5, 1.0, 1.5, 2.0], [0.5, 2.0]

    result = beats.analyse(audio, tracker)
    assert seen == [(3 * beats.SAMPLE_RATE, beats.SAMPLE_RATE)]
    assert result.bpm == 120.0
    assert result.duration_s == pytest.approx(3.0, abs=0.05)
    assert len(result.rms_per_s) == 3
    assert result.document()['beats'] == [0.5, 1.0, 1.5, 2.0]


@needs_ffmpeg
def test_a_file_that_is_not_audio_is_refused_with_a_closed_reason(
    host_ffmpeg: None, tmp_path: Path
) -> None:
    bad = tmp_path / 'notes.mp3'
    bad.write_text('not audio at all', encoding='utf-8')
    with pytest.raises(beats.AnalysisError) as raised:
        beats.analyse(bad, lambda s, r: ([], []))
    assert raised.value.reason == 'unsupported_audio'


# --- the job --------------------------------------------------------------------------------

PROJECT = '11111111-1111-4111-8111-111111111111'
TRACK = '22222222-2222-4222-8222-222222222222'


class _JobStore:
    def __init__(self, present: dict[str, bytes]) -> None:
        self.files = dict(present)
        self.deleted: list[str] = []
        self.root: Path | None = None

    def exists(self, key: str) -> bool:
        return key in self.files

    def write_atomic(self, key: str, data: bytes) -> None:
        self.files[key] = data

    def local_path_for(self, key: str) -> Path:
        assert self.root is not None
        path = self.root / key.replace('/', '_')
        path.write_bytes(self.files.get(key, b''))
        return path

    def delete_prefix(self, key: str) -> int:
        self.deleted.append(key)
        self.files.pop(key, None)
        return 1


@pytest.fixture
def job(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """A fake context and store; ``set`` records what the job stored."""
    state = SimpleNamespace(stored=[], track=None, store=_JobStore({}), analysis=None, error=None)
    state.store.root = tmp_path

    async def file_of(session: Any, project: Any, track_id: Any) -> Any:
        return state.track

    async def set_analysis(session: Any, key: int, **fields: Any) -> bool:
        state.stored.append((key, fields))
        return state.stored_ok

    state.stored_ok = True
    state.attempted = []

    async def mark_analysis_attempted(session: Any, project: Any, track_id: Any) -> None:
        state.attempted.append(track_id)

    def analyse(path: Any, tracker: Any) -> Any:
        if state.error is not None:
            raise state.error
        return state.analysis

    @asynccontextmanager
    async def session() -> Any:
        yield object()

    monkeypatch.setattr(music_tracks, 'file_of', file_of)
    monkeypatch.setattr(music_tracks, 'set_analysis', set_analysis)
    monkeypatch.setattr(
        music_tracks, 'mark_analysis_attempted', mark_analysis_attempted, raising=False
    )
    monkeypatch.setattr(music_job, 'build_rooted_store', lambda paths: state.store)
    monkeypatch.setattr(music_job, 'storage_root_paths', lambda: None)
    monkeypatch.setattr(beats, 'analyse', analyse)
    monkeypatch.setattr(beats, 'beat_this_tracker', lambda: object())
    state.ctx = SimpleNamespace(
        project_id=PROJECT, project_slug='home', params={'track_id': TRACK}, session=session
    )
    state.analysis = beats.Analysis((0.5, 1.0), (0.5,), 120.0, 2.0, (0.1, 0.2))
    return state


def _run(job: SimpleNamespace) -> dict[str, Any]:
    return asyncio.run(music_job.run(job.ctx))


def test_an_uploaded_track_is_analysed_and_its_beats_file_is_stored(job: SimpleNamespace) -> None:
    job.track = music_tracks.TrackFile(7, 'projects/home/library/music/a-3f2c.mp3')
    job.store.files[job.track.storage_key] = b'audio'
    out = _run(job)
    key = 'projects/home/library/music/a-3f2c.beats.json'
    assert json.loads(job.store.files[key])['beats'] == [0.5, 1.0]
    assert job.stored == [(7, {'bpm': 120.0, 'duration_s': 2.0, 'beats_key': key})]
    assert out['bpm'] == 120.0


def test_running_the_analysis_marks_the_track_attempted_even_when_the_file_is_broken(
    job: SimpleNamespace,
) -> None:
    job.track = music_tracks.TrackFile(7, 'projects/home/library/music/gone.mp3')
    job.store.exists = lambda key: False
    job.store.local_path_for = lambda key: job.store.root / 'gone'
    with pytest.raises(JobFailedError):
        _run(job)
    assert job.attempted == [uuid.UUID(TRACK)]


def test_a_deleted_track_ends_quietly(job: SimpleNamespace) -> None:
    assert 'skipped' in _run(job)
    assert job.stored == []


def test_a_starter_track_is_fetched_once_when_its_file_is_not_stored(
    job: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    starter = music.starter_tracks()[0]
    key = music.music_key('home', starter.file_name)
    job.track = music_tracks.TrackFile(8, key)
    fetched: list[str] = []

    def fetch(track: Any, store: Any, k: str) -> None:
        fetched.append(k)
        store.files[k] = b'audio'

    monkeypatch.setattr(music, 'fetch_starter', fetch)
    _run(job)
    _run(job)
    assert fetched == [key]


def test_a_starter_that_cannot_be_fetched_fails_the_job_with_its_reason(
    job: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    job.track = music_tracks.TrackFile(
        8, music.music_key('home', music.starter_tracks()[0].file_name)
    )

    def fetch(*_: Any) -> None:
        raise music.StarterFetchError('x')

    monkeypatch.setattr(music, 'fetch_starter', fetch)
    with pytest.raises(JobFailedError) as raised:
        _run(job)
    assert raised.value.code == 'starter_unavailable'
    assert job.stored == []


def test_an_analysis_error_fails_the_job_with_the_closed_reason(job: SimpleNamespace) -> None:
    job.track = music_tracks.TrackFile(7, 'projects/home/library/music/a-3f2c.mp3')
    job.store.files[job.track.storage_key] = b'audio'
    job.error = beats.AnalysisError('unsupported_audio', 'x')
    with pytest.raises(JobFailedError) as raised:
        _run(job)
    assert raised.value.code == 'unsupported_audio'


def test_a_track_deleted_during_the_analysis_leaves_no_beats_file(job: SimpleNamespace) -> None:
    job.track = music_tracks.TrackFile(7, 'projects/home/library/music/a-3f2c.mp3')
    job.store.files[job.track.storage_key] = b'audio'
    job.stored_ok = False
    out = _run(job)
    assert 'skipped' in out
    assert job.store.deleted == ['projects/home/library/music/a-3f2c.beats.json']
