"""Captions of a video: a ``.srt`` or ``.vtt`` beside it, and the subtitle streams inside it (chapter 14, L-VCAP).

The groups without the ``db`` mark are offline. The ``db`` group runs the link functions against a real
PostgreSQL (pending the wave run: needs PostgreSQL 18).
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import psycopg
import pytest
from _playables import FakeJobContext, seed_video

from src.clients.storage.roots import RootedStore
from src.config.job_kinds import KINDS
from src.config.queue import TaskQueues
from src.config.task_routes import ROUTES
from src.db.repos.video_captions import TrackRow
from src.domain import accepted_formats, video_keys, video_words
from src.domain.job_failure import JobFailedError
from src.domain.webvtt import MAX_BYTES, MAX_TRACKS, REFUSALS, Track, normalise
from src.domain.wire_ids import to_wire
from src.services.curation.bulk_ingest.limits import MEMBER_EXTENSIONS
from src.services.library.metadata.bundles import (
    ROLE_BY_SUFFIX,
    MemberFile,
    link_members,
    photo_candidates,
)
from src.services.library.video import captions, captions_job, ffmpeg
from src.services.library.video.captions_job import Candidate, Gathered


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from fixtures.postgres import PgDatabase

DIR = 'source/media/trip/'
VIDEO = f'{DIR}clip.mp4'


def test_a_srt_and_a_vtt_are_accepted_member_files_and_name_their_role() -> None:
    kinds = {r.extension: r.kind for r in accepted_formats.ROWS}
    assert kinds['.srt'] == kinds['.vtt'] == 'member'
    assert {'.srt', '.vtt'} <= set(MEMBER_EXTENSIONS)
    assert ROLE_BY_SUFFIX['.srt'] == ROLE_BY_SUFFIX['.vtt'] == 'subtitle'


def test_a_subtitle_belongs_to_the_video_of_its_stem_in_either_case() -> None:
    candidates = photo_candidates(f'{DIR}clip.srt', 'subtitle')
    assert VIDEO in candidates
    assert f'{DIR}clip.MOV' in candidates
    assert not any(c.endswith(('.jpg', '.heic')) for c in candidates), 'not a still'
    assert photo_candidates(f'{DIR}clip.vtt', 'subtitle') == candidates


def test_a_renamed_pair_finds_its_video_by_the_new_stem() -> None:
    assert f'{DIR}holiday.mp4' in photo_candidates(f'{DIR}holiday.srt', 'subtitle')
    assert VIDEO not in photo_candidates(f'{DIR}holiday.srt', 'subtitle')


class _Ctx:
    def __init__(self, project: uuid.UUID) -> None:
        self.project = project

    @asynccontextmanager
    async def session(self) -> AsyncIterator[Any]:
        from src.db.session import async_session_factory, project_tx

        async with async_session_factory()() as session, project_tx(session, self.project):
            yield session


@pytest.fixture
def project(pg: PgDatabase) -> uuid.UUID:
    from _research_seed import make_project

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return make_project(conn, f'caps-{uuid.uuid4().hex[:8]}')


def _video(pg: PgDatabase, project: uuid.UUID, storage_key: str) -> int:
    from _storage_seed import wire

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
            'frame, decode_route, source, media_kind) VALUES (%s, %s, %s, %s, 10, 640, 480, 1, '
            "'video_gpu', 'test', 'video') RETURNING photo_key",
            (project, wire(project, storage_key), bytes(16), storage_key),
        ).fetchone()
    assert row is not None
    return int(row[0])


def _files(pg: PgDatabase, project: uuid.UUID, table: str) -> list[tuple[Any, ...]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(  # a fixed table name of this test
            f'SELECT role, storage_key FROM {table} WHERE project_id = %s ORDER BY storage_key',
            (project,),
        ).fetchall()


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_sidecar_becomes_the_videos_subtitle_member_and_names_the_video_to_caption(
    pg: PgDatabase, project: uuid.UUID
) -> None:
    photo = _video(pg, project, VIDEO)
    async with _Ctx(project).session() as session:
        done = await link_members(
            session, project, 7, [MemberFile('subtitle', f'{DIR}clip.srt', 900)]
        )
    assert done.linked == {f'{DIR}clip.srt': photo}
    assert done.subtitled == [photo]
    assert _files(pg, project, 'photo_files') == [('subtitle', f'{DIR}clip.srt')]


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_sidecar_renamed_with_its_video_links_again_under_the_new_stem(
    pg: PgDatabase, project: uuid.UUID
) -> None:
    first = _video(pg, project, VIDEO)
    async with _Ctx(project).session() as session:
        await link_members(session, project, 7, [MemberFile('subtitle', f'{DIR}clip.srt', 900)])
    second = _video(pg, project, f'{DIR}holiday.mp4')
    async with _Ctx(project).session() as session:
        done = await link_members(
            session, project, 7, [MemberFile('subtitle', f'{DIR}holiday.srt', 900)]
        )
    assert done.linked == {f'{DIR}holiday.srt': second}
    assert done.subtitled == [second]
    assert first != second
    assert [r[1] for r in _files(pg, project, 'photo_files')] == [
        f'{DIR}clip.srt',
        f'{DIR}holiday.srt',
    ]


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_sidecar_with_no_video_is_an_orphan_and_captions_nothing(
    pg: PgDatabase, project: uuid.UUID
) -> None:
    async with _Ctx(project).session() as session:
        done = await link_members(session, project, 7, [MemberFile('subtitle', f'{DIR}x.vtt', 5)])
    assert done.orphaned == [f'{DIR}x.vtt']
    assert done.subtitled == []
    assert _files(pg, project, 'orphan_files') == [('subtitle', f'{DIR}x.vtt')]


# --- the tracks of a video: names, keys and the sidecar reader (offline) ---------------------------

IMAGE = uuid.UUID('11111111-2222-4333-8444-555555555555')
SRT = b'1\n00:00:01,000 --> 00:00:02,000\nhello\n\n2\n00:00:03,000 --> 00:00:04,000\nthere\n'


@pytest.fixture
def store(tmp_path: Path) -> RootedStore:
    (tmp_path / 'source').mkdir()
    return RootedStore({'store': tmp_path / 'store'}, {'photos': tmp_path / 'source'})


def _sidecar(store: RootedStore, name: str, data: bytes) -> str:
    key = f'source/photos/{name}'
    store.local_path_for(key).write_bytes(data)
    return key


def test_the_job_kind_runs_on_the_remux_queue_one_video_at_a_time() -> None:
    kind = KINDS['library_video_captions']
    assert kind.queue == TaskQueues.MEDIA_REMUX
    assert (kind.project_scope, kind.exclusive_group, kind.exclusive_scope) == (
        'project',
        'library_video_captions',
        'image_id',
    )
    assert kind.soft_limit_s == 600
    assert ROUTES[kind.task_name] == TaskQueues.MEDIA_REMUX


def test_a_track_keeps_its_wire_id_and_its_file_lies_under_the_videos_own_folder() -> None:
    first = captions.caption_wire_id(IMAGE, 'sidecar', None)
    assert captions.caption_wire_id(IMAGE, 'sidecar', None) == first
    assert (
        len(
            {
                first,
                captions.caption_wire_id(IMAGE, 'sidecar', 'en'),
                captions.caption_wire_id(IMAGE, 'embedded', None),
            }
        )
        == 3
    )
    key = captions.vtt_key(7, IMAGE, first)
    assert key == f'store/projects/7/derived/video/{to_wire(IMAGE)}/captions/{first}.vtt'
    assert key.startswith(video_keys.video_folder(7, IMAGE) + '/'), (
        'erasing the video erases the file'
    )


def test_a_stream_language_is_a_subtag_or_nothing() -> None:
    assert [captions.language_of(t) for t in ('eng', 'EN', 'und', '', None, 'e', 'english', 'en-GB')] == [
        'eng', 'en', None, None, None, None, None, None
    ]  # fmt: skip


def test_the_label_names_the_source_and_the_language() -> None:
    assert captions.track_label('sidecar', None) == video_words.CAPTION_SOURCE_WORDS['sidecar']
    assert (
        captions.track_label('embedded', 'eng')
        == f'{video_words.CAPTION_SOURCE_WORDS["embedded"]} (eng)'
    )


def test_every_refusal_has_a_sentence_and_the_files_reasons_and_the_jobs_are_all_of_them() -> None:
    jobs = {'caption_duplicate', 'caption_too_many_tracks'}
    assert set(REFUSALS) | jobs == set(video_words.CAPTION_REFUSAL_WORDS)


def test_a_sidecar_is_read_into_a_track_with_no_language(store: RootedStore) -> None:
    found = Gathered()
    captions_job.gather_sidecars(store, [_sidecar(store, 'clip.srt', SRT)], found)
    assert found.refused == []
    [only] = found.tracks
    assert (only.source, only.language) == ('sidecar', None)
    assert [c.text for c in only.track.cues] == ['hello', 'there']


def test_a_sidecar_over_the_bound_is_refused_with_its_sentence_and_the_others_are_kept(
    store: RootedStore,
) -> None:
    found = Gathered()
    big = _sidecar(store, 'clip.srt', b'x' * (MAX_BYTES + 1))
    small = _sidecar(store, 'clip.vtt', b'WEBVTT\n\n00:01.000 --> 00:02.000\nhi\n')
    captions_job.gather_sidecars(store, [big, small], found)
    assert found.refused == [
        {
            'file': 'clip.srt',
            'reason': 'caption_too_large',
            'words': video_words.CAPTION_REFUSAL_WORDS['caption_too_large'],
        }
    ]
    assert [c.track.cues[0].text for c in found.tracks] == ['hi']


def test_two_files_of_one_source_and_language_keep_the_first_by_name(store: RootedStore) -> None:
    found = Gathered()
    keys = [
        _sidecar(store, 'clip.vtt', b'WEBVTT\n\n00:01.000 --> 00:02.000\nvtt\n'),
        _sidecar(store, 'clip.srt', SRT),
    ]
    captions_job.gather_sidecars(store, keys, found)
    assert [c.track.cues[0].text for c in found.tracks] == ['hello']
    assert [r['reason'] for r in found.refused] == ['caption_duplicate']


def test_a_missing_file_is_refused_as_unreadable_not_raised(store: RootedStore) -> None:
    found = Gathered()
    captions_job.gather_sidecars(store, ['source/photos/gone.srt'], found)
    assert [r['reason'] for r in found.refused] == ['caption_unreadable']


def test_a_video_keeps_at_most_twenty_tracks() -> None:
    found = Gathered()
    track = Track('WEBVTT\n', ())
    for n in range(MAX_TRACKS + 1):
        found.add(f'{n}.srt', Candidate('embedded', f'l{n:02d}', track))
    assert len(found.tracks) == MAX_TRACKS
    assert [r['reason'] for r in found.refused] == ['caption_too_many_tracks']


# --- the embedded streams: one ffmpeg run per stream (a fake child, and the real one when it is here) ---

EMBEDDED_VIDEO = {'path': 'source/photos/clip.mp4', 'source_state': 'present', 'container': 'mp4'}
META = ';FFMETADATA1\nmajor_brand=isom\n[STREAM]\nlanguage={language}\nhandler_name=SubtitleHandler\n[CHAPTER]\nTIMEBASE=1/1000\n'
NO_SUCH_STREAM = (
    "Stream map '0:s:{n}' matches no streams.\nError opening output files: Invalid argument"
)


class _Streams:
    """Stands in for ``ffmpeg.run``: answers ``-map 0:s:<n>`` like ffmpeg does, from a list of streams."""

    def __init__(self, streams: list[tuple[str, str] | None]) -> None:
        self.streams = streams
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> ffmpeg.RunResult:
        self.calls.append(argv)
        n = int(argv[argv.index('-map') + 1].rpartition(':')[2])
        if n >= len(self.streams):
            return ffmpeg.RunResult(234, NO_SUCH_STREAM.format(n=n), False, False)
        stream = self.streams[n]
        if stream is None:
            return ffmpeg.RunResult(
                1, 'Subtitle encoding currently only possible from text to text', False, False
            )
        language, text = stream
        outputs = [a for a in argv if a.endswith(('.vtt', '.meta'))]
        Path(outputs[0]).write_text(text)
        Path(outputs[1]).write_text(META.format(language=language))
        return ffmpeg.RunResult(0, '', False, False)


@pytest.fixture
def scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_STORAGE_SCRATCH_ROOT', str(tmp_path / 'scratch'))


def _gather(store: RootedStore, runner: Any, **ctx: Any) -> Gathered:
    store.local_path_for('source/photos/clip.mp4').write_bytes(b'x')
    gathered = Gathered()
    context = FakeJobContext(uuid.uuid4(), uuid.uuid4(), {}, **ctx)
    asyncio.run(
        captions_job.gather_embedded(cast('Any', context), store, EMBEDDED_VIDEO, gathered, runner)
    )
    return gathered


def _vtt(text: str) -> str:
    return f'WEBVTT\n\n00:01.000 --> 00:02.000\n{text}\n'


def test_the_extraction_argv_forces_the_demuxer_names_one_stream_twice_and_never_maps_it_optional() -> (
    None
):
    argv = captions_job.extract_argv(
        'mp4', Path('/data/clip.mp4'), Path('/s/0.vtt'), Path('/s/0.meta'), 2
    )
    assert argv.index('-protocol_whitelist') < argv.index('-f') < argv.index('-i')
    assert argv[argv.index('-f') + 1] == 'mov'
    assert argv.count('0:s:2') == 2
    assert not any(a.endswith('?') for a in argv), (
        'an optional map past the last stream picks the first one again'
    )
    assert argv[-4:] == ['-f', 'ffmetadata', '/s/0.meta'][-3:] or argv[-3:] == [
        '-f',
        'ffmetadata',
        '/s/0.meta',
    ]


def test_a_null_container_is_refused_before_an_argv_exists() -> None:
    with pytest.raises(ffmpeg.InputRefusedError):
        captions_job.extract_argv(
            None, Path('/data/clip.mp4'), Path('/s/0.vtt'), Path('/s/0.meta'), 0
        )


def test_the_language_is_read_from_the_stream_section_only() -> None:
    assert captions_job.stream_language(META.format(language='fra')) == 'fra'
    assert captions_job.stream_language(META.format(language='und')) is None
    assert (
        captions_job.stream_language(';FFMETADATA1\nlanguage=eng\n[CHAPTER]\nlanguage=fra\n')
        is None
    )


@pytest.mark.usefixtures('scratch')
def test_each_subtitle_stream_becomes_a_track_until_ffmpeg_says_there_is_no_more(
    store: RootedStore,
) -> None:
    runner = _Streams([('eng', _vtt('hello')), ('fra', _vtt('bonjour'))])
    found = _gather(store, runner)
    assert [(c.source, c.language, c.track.cues[0].text) for c in found.tracks] == [
        ('embedded', 'eng', 'hello'),
        ('embedded', 'fra', 'bonjour'),
    ]
    assert len(runner.calls) == 3, 'the third run is the one that finds no stream'


@pytest.mark.usefixtures('scratch')
def test_a_video_with_no_subtitle_stream_costs_one_failed_run_and_no_track(
    store: RootedStore,
) -> None:
    runner = _Streams([])
    found = _gather(store, runner)
    assert (found.tracks, found.refused) == ([], [])
    assert len(runner.calls) == 1


@pytest.mark.usefixtures('scratch')
def test_a_stream_ffmpeg_cannot_write_as_webvtt_is_named_and_the_next_is_tried(
    store: RootedStore,
) -> None:
    found = _gather(store, _Streams([None, ('eng', _vtt('ok'))]))
    assert [c.language for c in found.tracks] == ['eng']
    assert [(r['file'], r['reason']) for r in found.refused] == [
        ('subtitle stream 0', 'caption_unreadable')
    ]


@pytest.mark.usefixtures('scratch')
def test_two_streams_of_one_language_keep_the_first(store: RootedStore) -> None:
    found = _gather(store, _Streams([('eng', _vtt('a')), ('eng', _vtt('b'))]))
    assert [c.track.cues[0].text for c in found.tracks] == ['a']
    assert [r['reason'] for r in found.refused] == ['caption_duplicate']


@pytest.mark.usefixtures('scratch')
@pytest.mark.parametrize(
    ('result', 'code'),
    [
        (ffmpeg.RunResult(1, '', True, False), 'timeout'),
        (ffmpeg.RunResult(1, '', False, True), 'cancelled'),
        (ffmpeg.RunResult(1, 'No space left on device', False, False), 'out_of_space'),
    ],
)
def test_a_run_that_fails_for_itself_ends_the_job_with_its_closed_reason(
    store: RootedStore, result: ffmpeg.RunResult, code: str
) -> None:
    with pytest.raises(JobFailedError) as failed:
        _gather(store, lambda argv, **kw: result)
    assert failed.value.code == code


SET_V = Path(os.environ.get('VIDEO_SET_V_ROOT', '/nonexistent'))
"""Video set V (chapter 14's public clips), where the set's own script puts it; the test skips without it."""


def _set_v_clip(name: str) -> Path | None:
    path = SET_V / 'derived' / 'mov_text' / f'{name}.mp4'
    return path if path.is_file() and (SET_V / 'films' / 'sintel_fr.srt').is_file() else None


def _host_ffmpeg(argv: list[str], **_: Any) -> ffmpeg.RunResult:
    done = subprocess.run(  # the host's ffmpeg on a test file, argv built by the job
        [
            shutil.which('ffmpeg') or 'ffmpeg',
            '-nostdin',
            '-hide_banner',
            '-loglevel',
            'error',
            *argv,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return ffmpeg.RunResult(done.returncode, done.stderr, False, False)


@pytest.mark.skipif(
    shutil.which('ffmpeg') is None or _set_v_clip('sintel_00') is None,
    reason='needs ffmpeg and video set V',
)
@pytest.mark.usefixtures('scratch')
def test_an_embedded_track_of_the_video_set_equals_its_source_subtitle_file(
    tmp_path: Path, store: RootedStore
) -> None:
    clip = _set_v_clip('sintel_00')
    assert clip is not None
    shutil.copy(clip, store.local_path_for('source/photos/clip.mp4'))
    found = Gathered()
    context = FakeJobContext(uuid.uuid4(), uuid.uuid4(), {})
    asyncio.run(
        captions_job.gather_embedded(
            cast('Any', context), store, EMBEDDED_VIDEO, found, _host_ffmpeg
        )
    )
    film = normalise((SET_V / 'films' / 'sintel_fr.srt').read_bytes(), 'srt')
    [embedded] = found.tracks
    assert embedded.language == 'eng'
    by_text = {c.text: c for c in film.cues}
    # the clip is a window of the film: its cues are the film's, one constant offset earlier
    offsets = {by_text[c.text].start_ms - c.start_ms for c in embedded.track.cues}
    assert len(offsets) == 1
    assert {by_text[c.text].end_ms - c.end_ms for c in embedded.track.cues} == offsets
    assert len(embedded.track.cues) >= 3


# --- what is served: the detail's tracks, the route, and the queue after an analysis ---------------

PHOTO_KEY = 41


class _Session:
    """Stands for the async session factory: a context manager that is also what it yields."""

    def __call__(self) -> _Session:
        return self

    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """``tracks_of`` replaced by a recorder of the ``min_cues`` it was asked for; returns the recordings."""
    asked: list[int] = []
    rows = [
        TrackRow(1, 'sidecar', None, 'Subtitle file beside the video', 3, 'store/x/a.vtt'),
        TrackRow(2, 'speech', 'en', 'Speech', 0, 'store/x/b.vtt'),
    ]

    async def tracks_of(_s: Any, _p: Any, _k: int, *, min_cues: int) -> list[TrackRow]:
        asked.append(min_cues)
        return [r for r in rows if r.cue_count >= min_cues]

    async def video(_s: Any, _p: Any, _i: Any) -> dict[str, Any]:
        return {'photo_key': PHOTO_KEY}

    class _Tx:
        def __init__(self, *_: Any) -> None: ...

        async def __aenter__(self) -> None: ...

        async def __aexit__(self, *_: object) -> None: ...

    monkeypatch.setattr(captions.repo, 'tracks_of', tracks_of)
    monkeypatch.setattr(captions.reads, 'video_by_image_id', video)
    monkeypatch.setattr(captions, 'project_tx', _Tx)
    monkeypatch.setattr(captions, 'project_api_base', lambda: '/api/curation/projects/lib')
    return asked


def test_a_track_with_no_cue_is_never_offered_to_the_player_or_the_track_list(
    served: list[int],
) -> None:
    tracks = asyncio.run(
        captions.tracks_of_video(cast('Any', None), uuid.uuid4(), IMAGE, PHOTO_KEY)
    )
    assert served == [1], 'the list asks only for tracks that have a cue'
    assert [t.source for t in tracks] == ['sidecar']


def test_a_track_with_no_cue_has_no_file_route_either(served: list[int]) -> None:
    empty_id = captions.caption_wire_id(IMAGE, 'speech', 'en')
    got = asyncio.run(captions.caption_file(_Session(), uuid.uuid4(), IMAGE, empty_id))  # type: ignore[arg-type]
    assert got is None
    assert served == [1]


def test_a_served_track_carries_its_id_its_words_and_the_route_of_its_file(
    served: list[int],
) -> None:
    [track] = asyncio.run(
        captions.tracks_of_video(cast('Any', None), uuid.uuid4(), IMAGE, PHOTO_KEY)
    )
    caption_id = captions.caption_wire_id(IMAGE, 'sidecar', None)
    assert track.caption_id == str(caption_id)
    assert (
        track.url == f'/api/curation/projects/lib/library/videos/{IMAGE}/captions/{caption_id}.vtt'
    )
    assert (track.language, track.cue_count, track.speakers) == (None, 3, [])
    assert track.source_words == video_words.CAPTION_SOURCE_WORDS['sidecar']


def test_the_file_of_a_track_is_named_to_the_front_as_text_vtt(served: list[int]) -> None:
    caption_id = captions.caption_wire_id(IMAGE, 'sidecar', None)
    got = asyncio.run(captions.caption_file(_Session(), uuid.uuid4(), IMAGE, caption_id))  # type: ignore[arg-type]
    assert got is not None
    assert (got.key, got.media_type) == ('store/x/a.vtt', 'text/vtt')
    other = asyncio.run(captions.caption_file(_Session(), uuid.uuid4(), IMAGE, uuid.uuid4()))  # type: ignore[arg-type]
    assert other is None


@pytest.mark.asyncio
async def test_the_videos_detail_serves_its_caption_tracks_and_none_for_a_transcript_still_coming(
    monkeypatch: pytest.MonkeyPatch, bound_library: Any
) -> None:
    from _video_fakes import IMAGE_ID, World, install

    from src.services.library.video.detail import read_video_detail

    world = install(monkeypatch, World())
    world.captions = [
        TrackRow(1, 'embedded', 'eng', 'x', 12, 'store/a.vtt'),
        TrackRow(2, 'speech', 'en', 'y', 0, 'store/b.vtt'),
    ]
    got = await read_video_detail(cast('Any', None), uuid.uuid4(), IMAGE_ID, transcode_on=False)
    assert got is not None
    assert [(t.source, t.language, t.cue_count) for t in got.captions] == [('embedded', 'eng', 12)]
    assert got.captions[0].url.endswith(
        f'/videos/{IMAGE_ID}/captions/{captions.caption_wire_id(IMAGE_ID, "embedded", "eng")}.vtt'
    )


def test_the_route_is_one_get_that_answers_text_vtt() -> None:
    from src.routers.curation.library_video_analysis import router

    [route] = [
        r for r in router.routes if getattr(r, 'path', '').endswith('/captions/{caption_id}.vtt')
    ]
    assert route.methods == {'GET'}  # type: ignore[attr-defined]
    assert route.path == '/library/videos/{image_id}/captions/{caption_id}.vtt'  # type: ignore[attr-defined]


def test_a_finished_analysis_queues_the_captions_of_the_video() -> None:
    from src.services.library.video.analyse_ports import FOLLOW_UP_KINDS

    assert captions.KIND in FOLLOW_UP_KINDS
    assert captions.KIND in KINDS


# --- the job against PostgreSQL (pending the wave run) --------------------------------------------

PROJECT_KEY = 7


def _rows(pg: PgDatabase, sql: str, *args: Any) -> list[tuple[Any, ...]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(sql, args).fetchall()


@pytest.mark.db
@pytest.mark.usefixtures('scratch')
def test_the_job_stores_each_sidecar_as_a_track_with_its_file_and_cues_and_a_repeat_changes_nothing(
    pg_env, bound_async_engine, store: RootedStore
) -> None:
    project = _make_project(pg_env)
    video_key, image_id = seed_video(pg_env, project, path='source/photos/clip.mp4')
    [(photo_key,)] = _rows(
        pg_env, 'SELECT photo_key FROM library_videos WHERE video_key = %s', video_key
    )
    store.local_path_for('source/photos/clip.mp4').write_bytes(
        b'\x00'
    )  # the job opens the original
    sidecar = _sidecar(store, 'clip.srt', SRT)
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            "INSERT INTO photo_files (photo_key, role, storage_key, size_bytes, project_id) VALUES (%s, 'subtitle', %s, %s, %s)",
            (photo_key, sidecar, len(SRT), project),
        )
    ctx = FakeJobContext(project, uuid.uuid4(), {'image_id': str(image_id)})

    def run() -> Any:
        return asyncio.run(
            captions_job.execute(
                ctx, project=project, project_key=PROJECT_KEY, store=store, run_ffmpeg=_Streams([])
            )
        )

    assert run() == {'tracks': 1, 'refused': []}
    tracks = _rows(
        pg_env,
        'SELECT source, language, cue_count, vtt_key, label FROM video_captions WHERE photo_key = %s',
        photo_key,
    )
    [(source, language, cue_count, vtt_key, label)] = tracks
    assert (source, language, cue_count) == ('sidecar', None, 2)
    assert label == video_words.CAPTION_SOURCE_WORDS['sidecar']
    assert store.local_path_for(vtt_key).read_text().startswith('WEBVTT')
    cues = _rows(pg_env, 'SELECT seq, start_s, text FROM video_caption_text ORDER BY seq')
    assert cues == [(0, 1.0, 'hello'), (1, 3.0, 'there')]
    assert _rows(
        pg_env,
        "SELECT state FROM analysis_ledger WHERE photo_key = %s AND kind = 'video_captions'",
        photo_key,
    ) == [('done',)]

    assert run() == {'tracks': 1, 'refused': []}
    assert _rows(pg_env, 'SELECT count(*) FROM video_captions WHERE photo_key = %s', photo_key) == [
        (1,)
    ]

    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute('DELETE FROM photo_files WHERE photo_key = %s', (photo_key,))
    assert run() == {'tracks': 0, 'refused': []}
    assert _rows(pg_env, 'SELECT count(*) FROM video_captions WHERE photo_key = %s', photo_key) == [
        (0,)
    ]
    assert not store.local_path_for(vtt_key).exists(), 'a track no source holds leaves no file'


@pytest.mark.db
@pytest.mark.usefixtures('scratch')
def test_the_job_stores_an_embedded_stream_beside_the_sidecar_and_drops_it_when_the_stream_is_gone(
    pg_env, bound_async_engine, store: RootedStore
) -> None:
    project = _make_project(pg_env)
    _video_key, image_id = seed_video(
        pg_env, project, path='source/photos/clip.mp4', container='mp4'
    )
    store.local_path_for('source/photos/clip.mp4').write_bytes(b'x')
    ctx = FakeJobContext(project, uuid.uuid4(), {'image_id': str(image_id)})

    def run(runner: Any) -> Any:
        return asyncio.run(
            captions_job.execute(
                ctx, project=project, project_key=PROJECT_KEY, store=store, run_ffmpeg=runner
            )
        )

    assert run(_Streams([('eng', _vtt('hello')), ('fra', _vtt('bonjour'))])) == {
        'tracks': 2,
        'refused': [],
    }
    rows = _rows(
        pg_env, 'SELECT source, language, cue_count, vtt_key FROM video_captions ORDER BY language'
    )
    assert [r[:3] for r in rows] == [('embedded', 'eng', 1), ('embedded', 'fra', 1)]
    assert all(store.local_path_for(r[3]).is_file() for r in rows)

    assert run(_Streams([('eng', _vtt('hello'))])) == {'tracks': 1, 'refused': []}
    assert [r[1] for r in _rows(pg_env, 'SELECT source, language FROM video_captions')] == ['eng']
    assert not store.local_path_for(rows[1][3]).exists()


@pytest.fixture
def served_world(pg_env, monkeypatch, tmp_path, library_record):
    """The playback test app with the caption route added: a library project and one seeded video."""
    from _playback_app import build
    from fastapi import Response

    from src.routers.curation import library_video_analysis as routes

    world = build(pg_env, monkeypatch, tmp_path, library_record, path='source/photos/clip.mp4')
    app = world.client.app
    deps = next(
        r for r in app.routes if getattr(r, 'path', '') == '/videos/{image_id}/remux'
    ).dependencies
    app.add_api_route(
        '/videos/{image_id}/captions/{caption_id}.vtt',
        routes.get_caption_track,
        response_class=Response,
        dependencies=deps,
    )
    [(photo_key,)] = _rows(
        pg_env, 'SELECT photo_key FROM library_videos WHERE video_key = %s', world.video_key
    )
    world.photo_key = photo_key
    return world


def _track(world: Any, source: str, language: str | None, cues: int) -> uuid.UUID:
    key = f'store/projects/{PROJECT_KEY}/derived/video/{to_wire(world.image_id)}/captions/{source}.vtt'
    with psycopg.connect(world.pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO video_captions (project_id, photo_key, source, language, label, vtt_key, cue_count) '
            'VALUES (%s, %s, %s, %s, %s, %s, %s)',
            (world.project, world.photo_key, source, language, source, key, cues),
        )
    return captions.caption_wire_id(world.image_id, source, language)


def _url(world: Any, caption_id: Any) -> str:
    return f'/videos/{world.image_id}/captions/{caption_id}.vtt'


@pytest.mark.db
def test_the_route_names_the_stored_file_as_text_vtt_and_a_track_with_no_cue_is_not_found(
    served_world,
) -> None:
    world = served_world
    ready = _track(world, 'sidecar', None, 3)
    waiting = _track(world, 'speech', 'en', 0)
    got = world.client.get(_url(world, ready))
    assert got.status_code == 200
    assert got.headers['content-type'].startswith('text/vtt')
    assert got.headers['x-op-store-key'].endswith('/captions/sidecar.vtt')
    assert world.client.get(_url(world, waiting)).status_code == 404
    assert world.client.get(_url(world, uuid.uuid4())).status_code == 404
    assert world.client.get(_url(world, 'not-an-id')).status_code == 404


@pytest.mark.db
@pytest.mark.parametrize('hide', ['trashed_at = now()', 'locked = true, hidden = true'])
def test_a_trashed_or_locked_video_has_no_caption_route(served_world, hide: str) -> None:
    world = served_world
    ready = _track(world, 'sidecar', None, 3)
    assert world.client.get(_url(world, ready)).status_code == 200
    with psycopg.connect(world.pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            f'UPDATE photo_state SET {hide} WHERE photo_key = %s', (world.photo_key,)
        )  # fixed text of this test
    assert world.client.get(_url(world, ready)).status_code == 404


@pytest.mark.db
def test_the_detail_lists_the_tracks_that_have_cues_and_an_erased_video_leaves_no_row(
    served_world,
) -> None:
    from src.db.session import async_session_factory, project_tx

    world = served_world
    _track(world, 'sidecar', None, 3)
    _track(world, 'speech', 'en', 0)

    async def listed() -> list[str]:
        async with async_session_factory()() as session, project_tx(session, world.project):
            found = await captions.tracks_of_video(
                session, world.project, world.image_id, world.photo_key
            )
        return [t.source for t in found]

    assert asyncio.run(listed()) == ['sidecar']
    with psycopg.connect(world.pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('DELETE FROM photos WHERE photo_key = %s', (world.photo_key,))
    assert _rows(
        world.pg,
        'SELECT count(*) FROM video_captions WHERE photo_key = %s',
        world.photo_key,
    ) == [(0,)]
    assert _rows(
        world.pg,
        'SELECT count(*) FROM video_caption_text t JOIN video_captions c USING (caption_key) '
        'WHERE c.photo_key = %s',
        world.photo_key,
    ) == [(0,)]


@pytest.mark.db
def test_a_new_sidecar_queues_one_captions_job_per_video_and_a_live_one_is_left_alone(
    served_world,
) -> None:
    from src.db.session import async_session_factory

    world = served_world
    world.workers('media_remux')

    def queue(keys: list[int]) -> int:
        return asyncio.run(captions.queue_for_photos(async_session_factory(), world.project, keys))

    assert queue([]) == 0
    assert queue([world.photo_key, 987654321]) == 1, 'a key that is no video is passed over'
    assert queue([world.photo_key]) == 0, 'the live job of the video takes it'
    jobs = _rows(
        world.pg,
        "SELECT kind, params ->> 'image_id' FROM jobs WHERE kind = 'library_video_captions'",
    )
    assert jobs == [('library_video_captions', str(world.image_id))]


def _make_project(pg: PgDatabase) -> uuid.UUID:
    from fixtures.job_rows import make_project

    return make_project(pg)
