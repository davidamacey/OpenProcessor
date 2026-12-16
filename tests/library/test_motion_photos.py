"""The job ``library_motion_photos``: what a page of the front's answers writes."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, Literal, cast

import pytest

from src.clients import photo_path
from src.clients.photo_path import MotionAnswer
from src.clients.photo_path_errors import PhotoPathError
from src.core.exceptions import RequestRejectedError
from src.domain.gps_track import (
    TRACKS_READER_VERSION,
    AudioStreamFacts,
    FileTracks,
    StreamFacts,
    VideoStreamFacts,
)
from src.domain.video_codec import facts_of_streams
from src.domain.video_playback import Workers
from src.domain.video_words import MOTION_WORDS
from src.schemas.curation.library_video import PlaybackQuery, PlaybackRequest
from src.services.library.metadata import motion_photos
from src.services.library.video import lifecycle, motion_play, playback
from src.services.library.video.files import media_type_of
from tests._fake_args import fake_job_context, fake_sessionmaker


KEEP = 'store/projects/7/derived/thumbs/' + 'a' * 32 + '/motion.mp4'


class _Client:
    def __init__(self, answers: list[Any]) -> None:
        self.answers = answers
        self.asked: list[Any] = []
        self.tracked: list[tuple[str, int]] = []
        self.tracks_answer: Any = _tracks('hvc1', 'hvc1.2.4.L120.B0')

    async def tracks(self, key: str, size: int) -> Any:
        self.tracked.append((key, size))
        return self.tracks_answer

    async def motion_photos(self, project_key: int, items: Any, *, max_bytes: int) -> list[Any]:
        self.asked.append((project_key, [(i.key, i.image_id) for i in items], max_bytes))
        return self.answers


def _wire(monkeypatch: pytest.MonkeyPatch, answers: list[Any]) -> dict[str, Any]:
    wrote: dict[str, Any] = {}

    @asynccontextmanager
    async def tx(*_a: Any):
        yield

    class Factory:
        def __call__(self) -> Any:
            @asynccontextmanager
            async def session():
                yield object()

            return session()

    photos = [
        SimpleNamespace(photo_key=k, storage_key=f'source/a/{k}.jpg', image_id=f'{k:032x}')
        for k in (1, 2, 3, 4)
    ]

    async def needing(*_a: Any, **_k: Any) -> list[int]:
        return [1, 2, 3, 4]

    async def load(*_a: Any) -> list[Any]:
        return photos

    async def members(_s: Any, _p: Any, _k: Any, rows: Any) -> None:
        wrote['members'] = list(rows)

    async def ledger(_s: Any, _p: Any, rows: Any) -> None:
        wrote['ledger'] = list(rows)

    client = _Client(answers)
    monkeypatch.setattr(motion_photos, 'project_tx', tx)
    monkeypatch.setattr(motion_photos, 'async_session_factory', lambda: Factory())
    monkeypatch.setattr(motion_photos, 'photos_needing', needing)
    monkeypatch.setattr(motion_photos, 'load_photos', load)
    monkeypatch.setattr(motion_photos, 'record_motion_members', members)
    monkeypatch.setattr(motion_photos, 'record_ledger', ledger)
    monkeypatch.setattr(motion_photos.photo_path, 'get_photo_path_client', lambda: client)
    wrote['client'] = client
    return wrote


@pytest.mark.asyncio
async def test_a_kept_clip_is_the_photos_motion_file_and_every_answer_is_in_the_ledger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers = [
        MotionAnswer('k1', KEEP, 5000, None),
        MotionAnswer('k2', None, None, 'not_motion'),
        MotionAnswer('k3', None, None, 'no_ftyp'),
        PhotoPathError('k4', 'not_found', ''),
    ]
    wrote = _wire(monkeypatch, answers)
    done = await motion_photos.run_page(uuid.uuid4(), 7, 99, 0)
    assert done is not None
    last, tally = done
    assert last == 4
    assert tally.wire() == {'photos': 4, 'kept': 1, 'refused': 1, 'unreadable': 1}
    assert [(m.photo_key, m.storage_key, m.size_bytes) for m in wrote['members']] == [
        (1, KEEP, 5000)
    ]
    (member,) = wrote['members']
    assert (member.facts.codec, member.facts.codec_string, member.facts.size_bytes) == (
        'hvc1',
        'hvc1.2.4.L120.B0',
        5000,
    ), 'the clip is recorded with the facts its playback plan reads'
    assert member.tracks_reader == TRACKS_READER_VERSION
    assert wrote['client'].tracked == [(KEEP, 5000)], 'only a kept clip is read'
    assert [(e.photo_key, e.state, e.reason) for e in wrote['ledger']] == [
        (1, 'done', None),
        (2, 'done', 'not_motion'),
        (3, 'done', 'no_ftyp'),
        (4, 'failed', 'not_found'),
    ]
    assert wrote['client'].asked[0][0] == 7
    assert wrote['client'].asked[0][2] == 64 * 1024 * 1024


@pytest.mark.asyncio
async def test_a_kept_clip_whose_facts_do_not_read_is_not_recorded_and_is_asked_for_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers = [MotionAnswer(f'k{i}', KEEP, 5000, None) for i in range(4)]
    wrote = _wire(monkeypatch, answers)
    wrote['client'].tracks_answer = PhotoPathError('k', 'failed', 'exiftool')
    done = await motion_photos.run_page(uuid.uuid4(), 7, 99, 0)
    assert done is not None
    assert done[1].wire() == {'photos': 4, 'kept': 0, 'refused': 0, 'unreadable': 4}
    assert wrote['members'] == []
    assert {(e.state, e.reason) for e in wrote['ledger']} == {('failed', 'failed')}


@pytest.mark.asyncio
async def test_a_reason_the_build_does_not_know_is_a_failed_read_never_a_finding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers = [MotionAnswer(f'k{i}', None, None, 'made_up') for i in range(4)]
    wrote = _wire(monkeypatch, answers)
    done = await motion_photos.run_page(uuid.uuid4(), 7, 99, 0)
    assert done is not None
    assert {(e.state, e.reason) for e in wrote['ledger']} == {('failed', 'unknown_reason')}
    assert wrote['members'] == []


def test_the_job_kind_runs_one_at_a_time_on_the_library_queue_and_resumes() -> None:
    from src.config.job_kinds import KINDS
    from src.config.queue import TaskQueues
    from src.config.task_routes.library_metadata import ROUTES

    kind = KINDS[motion_photos.KIND]
    assert kind.exclusive_group == motion_photos.KIND
    assert kind.auto_resume
    assert kind.pausable
    assert ROUTES[kind.task_name] == TaskQueues.LIBRARY


@pytest.mark.asyncio
async def test_a_library_photo_run_starts_the_motion_job_with_the_run_as_its_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.library import stack_chain
    from src.services.library.metadata import chain as metadata_chain, face_regions
    from src.services.library.people import chain as people_chain
    from src.tasks import jobs_c

    async def nothing(*_a: Any) -> bool:
        return False

    started: list[tuple[uuid.UUID, uuid.UUID]] = []

    async def record(project: uuid.UUID, run: uuid.UUID) -> bool:
        started.append((project, run))
        return True

    for chain in (metadata_chain, people_chain, stack_chain, face_regions):
        monkeypatch.setattr(chain, 'start_after_run', nothing)
    monkeypatch.setattr(motion_photos, 'start_after_run', record)
    project, run = uuid.uuid4(), uuid.uuid4()
    await jobs_c._start_after_library_run(
        fake_job_context(SimpleNamespace(project_id=project, job_id=run))
    )
    assert started == [(project, run)]


# ---------------------------------------------------------------- the clip's playback plan


def _tracks(
    fourcc: str, codec_string: str, container: Literal['mp4', 'mov', '3gp'] = 'mov'
) -> FileTracks:
    return FileTracks(
        has_track=False,
        device=None,
        content_identifier='A-1',
        streams=StreamFacts(
            duration_s=2.5,
            width=1440,
            height=1080,
            frame_rate=30.0,
            rotation_deg=0,
            container=container,
            start_offset_s=None,
            video=VideoStreamFacts(fourcc, codec_string, 8, 'sdr'),
            audio=AudioStreamFacts('mp4a', 'mp4a.40.2'),
        ),
        segments=(),
    )


IMAGE_ID = '0123456789abcdef0123456789abcdef'
CLIP_KEY = 'source/trip/IMG_1.MOV'


class _NoFront:
    """The clip's facts are stored: the plan never asks the front, so any call is a failure."""

    def __getattr__(self, name: str) -> Any:
        msg = f'the front was asked for {name}'
        raise AssertionError(msg)


def _world(
    tracks: FileTracks | None,
    *,
    source_state: str = 'present',
    remux: bool = True,
    nvenc: bool = True,
    views: dict[str, Any] | None = None,
) -> playback._World:
    none = lifecycle.PlayableView('none')
    return playback._World(
        video={'photo_key': 55, 'source_state': source_state, 'path': CLIP_KEY},
        facts=(playback._NO_FACTS if tracks is None else facts_of_streams(tracks.streams, 900)),
        views={'remux': none, 'transcode': none, **(views or {})},
        workers=Workers(remux=remux, nvenc=nvenc),
        source='motion',
        readable=tracks is not None,
    )


class _Clip:
    """``clip(world, supported)`` installs the world the playback module reads and returns what ``plan`` answers."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._monkeypatch = monkeypatch

    def install(self, world: playback._World | None) -> None:
        async def read(*_a: Any, **_k: Any) -> playback._World | None:
            return world

        self._monkeypatch.setattr(playback, '_read', read)

    async def __call__(self, world: playback._World | None, supported: list[str]) -> Any:
        self.install(world)
        return await motion_play.plan(
            fake_sessionmaker(None),
            uuid.uuid4(),
            IMAGE_ID,
            PlaybackQuery(supported=supported),
            transcode_on=True,
        )


@pytest.fixture
def clip(monkeypatch: pytest.MonkeyPatch) -> _Clip:
    monkeypatch.setattr(photo_path, 'get_photo_path_client', lambda: _NoFront())
    monkeypatch.setattr(playback, 'project_api_base', lambda: '/curation/projects/demo')
    return _Clip(monkeypatch)


@pytest.mark.asyncio
async def test_an_h264_clip_a_browser_opens_plays_from_the_member_file_route(clip: _Clip) -> None:
    got = await clip(_world(_tracks('avc1', 'avc1.640028', 'mp4')), ['original'])

    assert (got.mode, got.state, got.media, got.image_id) == ('direct', 'ready', 'video', IMAGE_ID)
    assert got.url == f'/curation/projects/demo/library/photos/{IMAGE_ID}/files/motion'
    assert got.mime == media_type_of(CLIP_KEY)


@pytest.mark.asyncio
async def test_an_hevc_live_clip_is_a_remux_for_a_browser_that_plays_hevc_in_mp4(
    clip: _Clip,
) -> None:
    got = await clip(_world(_tracks('hvc1', 'hvc1.1.6.L120.90')), ['remux'])

    assert (got.mode, got.state, got.url) == ('remux', 'not_started', None)


@pytest.mark.asyncio
async def test_an_hevc_live_clip_is_a_transcode_for_a_browser_without_hevc(
    clip: _Clip,
) -> None:
    got = await clip(_world(_tracks('hvc1', 'hvc1.1.6.L120.90')), ['transcode'])

    assert (got.mode, got.state, got.url) == ('transcode', 'not_started', None)


@pytest.mark.asyncio
async def test_a_ready_copy_of_a_clip_is_the_url_of_the_video_route_of_the_still(
    clip: _Clip,
) -> None:
    ready = lifecycle.PlayableView('ready', playable_key=9, bytes=500)
    got = await clip(_world(_tracks('hvc1', 'hvc1.1.6.L120.90'), views={'remux': ready}), ['remux'])

    assert (got.mode, got.state) == ('remux', 'ready')
    assert got.url is not None
    assert got.url.endswith('/remux')
    assert got.url.startswith('/curation/projects/demo/library/videos/')


@pytest.mark.asyncio
async def test_a_clip_that_needs_a_transcode_with_no_encoder_is_unavailable_with_the_reason(
    clip: _Clip,
) -> None:
    got = await clip(_world(_tracks('hvc1', 'hvc1.1.6.L120.90'), nvenc=False), ['transcode'])

    assert (got.mode, got.state) == ('none', 'unavailable')
    assert 'no working video encoder' in got.note


@pytest.mark.asyncio
async def test_a_clip_the_front_cannot_read_is_unavailable_with_its_own_sentence(
    clip: _Clip,
) -> None:
    got = await clip(_world(None), ['original', 'transcode'])

    assert (got.mode, got.state, got.note) == ('none', 'unavailable', MOTION_WORDS['unreadable'])
    assert got.image_id == IMAGE_ID


@pytest.mark.asyncio
async def test_a_clip_that_is_gone_is_unavailable_as_a_missing_source(clip: _Clip) -> None:
    got = await clip(_world(_tracks('avc1', 'avc1.640028'), source_state='missing'), ['original'])

    assert (got.mode, got.state) == ('none', 'unavailable')
    assert got.note != MOTION_WORDS['unreadable']


@pytest.mark.asyncio
async def test_the_plan_serves_the_probes_the_browser_tests_for_this_clip(clip: _Clip) -> None:
    got = await clip(_world(_tracks('hvc1', 'hvc1.1.6.L120.90')), [])

    assert [p.key for p in got.probe_types] == ['original', 'remux', 'transcode']
    assert got.probe_types[0].video is not None
    assert got.probe_types[0].video.content_type.startswith('video/mp4; codecs="hvc1')


@pytest.mark.asyncio
async def test_a_clip_that_cannot_be_read_serves_no_probes(clip: _Clip) -> None:
    got = await clip(_world(None), [])

    assert got.probe_types == []


@pytest.mark.asyncio
async def test_a_photo_with_no_clip_is_a_404_on_get_and_post(clip: _Clip) -> None:
    clip.install(None)
    with pytest.raises(RequestRejectedError) as gone:
        await motion_play.plan(
            fake_sessionmaker(None),
            uuid.uuid4(),
            IMAGE_ID,
            PlaybackQuery(supported=['original']),
            transcode_on=True,
        )
    assert gone.value.status_code == 404
    with pytest.raises(RequestRejectedError) as posted:
        await motion_play.prepare(
            fake_sessionmaker(None),
            uuid.uuid4(),
            IMAGE_ID,
            PlaybackRequest(mode='remux'),
            transcode_on=True,
        )
    assert posted.value.status_code == 404


@pytest.mark.asyncio
async def test_a_post_starts_the_copy_of_the_stills_clip_under_the_stills_ids(
    clip: _Clip, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip.install(_world(_tracks('hvc1', 'hvc1.1.6.L120.90')))
    prepared: list[Any] = []
    preparing = lifecycle.PlayableView('preparing', playable_key=9)

    async def prepare(
        _factory: Any, _project: Any, source: Any, mode: str, kind: str, **_k: Any
    ) -> Any:
        prepared.append((source, mode, kind))
        return preparing

    async def played(*_a: Any) -> bool:
        return True

    @asynccontextmanager
    async def tx(*_a: Any) -> Any:
        yield

    class Factory:
        def __call__(self) -> Any:
            @asynccontextmanager
            async def session() -> Any:
                yield object()

            return session()

    monkeypatch.setattr(lifecycle, 'prepare', prepare)
    monkeypatch.setattr(lifecycle, 'record_play', played)
    monkeypatch.setattr(playback, 'project_tx', tx)
    monkeypatch.setattr(playback, 'build_rooted_store', lambda _paths: None)
    monkeypatch.setattr(playback, 'storage_root_paths', lambda: None)
    monkeypatch.setattr(playback, 'current_project_key', lambda: 7)
    still = uuid.UUID(IMAGE_ID)

    got = await motion_play.prepare(
        cast('Any', Factory()),
        uuid.uuid4(),
        IMAGE_ID,
        PlaybackRequest(mode='remux'),
        transcode_on=True,
    )

    ((source, mode, kind),) = prepared
    assert (source.photo_key, source.image_id, mode, kind) == (
        55,
        still,
        'remux',
        'library_video_remux',
    ), "the job params carry the still, its prepared folder is the still's"
    assert (got.mode, got.state, got.image_id) == ('remux', 'preparing', IMAGE_ID)


@pytest.mark.asyncio
async def test_a_clip_of_a_photo_in_the_shut_locked_folder_is_a_404_on_get_and_post(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The still is found first, through the check every file route passes, so a locked photo's clip and its
    prepared copy are as missing as the photo."""

    async def shut(*_a: Any) -> Any:
        raise RequestRejectedError(status_code=404, detail='image not found')

    @asynccontextmanager
    async def session() -> Any:
        yield object()

    monkeypatch.setattr(playback, 'find_photo', shut)
    with pytest.raises(RequestRejectedError) as got:
        await motion_play.plan(
            cast('Any', session),
            uuid.uuid4(),
            IMAGE_ID,
            PlaybackQuery(supported=['original']),
            transcode_on=True,
        )
    assert got.value.status_code == 404
    with pytest.raises(RequestRejectedError) as posted:
        await motion_play.prepare(
            cast('Any', session),
            uuid.uuid4(),
            IMAGE_ID,
            PlaybackRequest(mode='remux'),
            transcode_on=True,
        )
    assert posted.value.status_code == 404


def test_a_clip_refused_for_a_place_it_never_held_is_taken_out_again() -> None:
    """The front answered ``location_remains`` for a clip with no place to remove until ``d3d404402``; the ledger
    rows written by that build keep the version-2 analyser, so only a new version reopens them."""
    assert motion_photos.ANALYSER == ('motion_photo', '3')
