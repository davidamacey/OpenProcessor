"""Zips with a redaction (plan 15 sections 4.10 and 4.12): a zip never packs the unburned file of an item
that has a face or a plate to cover.

Offline. Three parts: what the zip job does with the sources it is given (the burned file replaces the original and its
name; a video follows the file rule; what could not be packed is left out and counted), what
:func:`~src.services.library.zip_redaction.slice_sources` decides from the copy state (the repository, the box reader and
the job start are stood in for), and the zip's start (409 ``zip_redaction_pending`` with ``Retry-After``, the burns
started once, the copy state read in slices of 500). The statements run in the DB tier (pending the wave run); the
whole path on real photos is checked in the end-to-end run.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos import library_zip as zip_repo
from src.db.repos.photo_reads import PhotoSource
from src.domain import export_words as words
from src.domain.outbound_keys import picture_key, video_key
from src.domain.redaction import PENDING_ANALYSIS, PENDING_RENDER
from src.domain.wire_ids import to_wire
from src.services.library import zip_job, zip_redaction
from src.services.privacy import outbound
from tests._fake_args import fake_job_context, fake_session
from tests.library._zip_world import (
    PROJECT_KEY,
    SOURCE_BYTES,
    Ctx,
    build_world,
    manifest_of,
    read_zip,
    res,
)


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from src.domain.redaction import Send

PROJECT = uuid.UUID(int=5)
BURNED = b'burned picture bytes'
VIDEO_ORIGINAL = b'the video as the phone made it'
VIDEO_COPY = b'the video with the faces covered'


# --- the job packs what it is given -----------------------------------------------------------------


class Job:
    """The zip job's world plus a video (photo key 4) and the sources a test hands to the job."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.world = build_world(
            tmp_path, monkeypatch, {1: 'IMG_1.jpg', 2: 'IMG_2.heic', 3: 'IMG_3.jpg'}
        )
        key = f'store/projects/{PROJECT_KEY}/originals/ab/{4:064x}'
        self.world.store.reserve_path(key).write_bytes(VIDEO_ORIGINAL)
        self.world.files[4] = zip_repo.PhotoFile(
            4, uuid.uuid4(), key, 'clip.mov', len(VIDEO_ORIGINAL), 'video'
        )
        self.order: tuple[int, ...] = (1, 2, 3)
        self.sources: dict[int, Any] = {}
        self.asked: list[tuple[Any, ...]] = []

        async def ordered(_ctx: Any, _project: Any) -> list[zip_repo.OrderedPhoto]:
            return [zip_repo.OrderedPhoto(k, self.world.files[k].size_bytes) for k in self.order]

        async def sources(
            _ctx: Any,
            _project: Any,
            project_key: int,
            files: Mapping[int, Any],
            sends: str,
            **kw: Any,
        ) -> dict[int, Any]:
            self.asked.append((project_key, sorted(files), sends, kw))
            return {k: v for k, v in self.sources.items() if k in files}

        monkeypatch.setattr(zip_job, '_ordered', ordered)
        monkeypatch.setattr(zip_redaction, 'slice_sources', sources)

    def burned_file(self, key: int, data: bytes, extension: str = '.jpg') -> zip_redaction.Burned:
        stored = f'store/projects/{PROJECT_KEY}/derived/exports/outbound/{key}/{key}/file'
        self.world.store.reserve_path(stored).write_bytes(data)
        return zip_redaction.Burned(stored, extension)

    async def run(self, location: str = 'keep') -> Any:
        return await zip_job.run_zip_job(
            fake_job_context(Ctx({'location': location, 'sidecars': False}))
        )


@pytest.fixture
def job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Job:
    return Job(tmp_path, monkeypatch)


@pytest.mark.asyncio
async def test_a_covered_photo_is_packed_as_its_burned_jpeg_and_never_as_its_original(
    job: Job,
) -> None:
    job.sources = {2: job.burned_file(2, BURNED)}
    done = await job.run('keep')
    archive = read_zip(job.world, done)
    assert archive.read('IMG_2.jpg') == BURNED  # the burned file, named as a JPEG
    assert 'IMG_2.heic' not in archive.namelist()
    everything = b' '.join(archive.read(n) for n in archive.namelist())
    assert SOURCE_BYTES[2] not in everything
    assert SOURCE_BYTES[1] in everything  # a photo with nothing to cover is packed as before
    entry = next(f for f in manifest_of(archive)['files'] if f['name'] == 'IMG_2.jpg')
    assert entry['redacted'] is True


@pytest.mark.asyncio
async def test_a_covered_photo_gets_no_rewritten_copy_under_strip_and_no_sidecar_whatever_the_choice(
    job: Job,
) -> None:
    job.order = (1, 2, 3, 4)
    job.sources = {2: job.burned_file(2, BURNED), 4: zip_redaction.OwnVideo()}
    done = await job.run('strip')
    assert {i.key for i in job.world.front.asked} == {
        job.world.files[1].storage_key,
        job.world.files[3].storage_key,
    }  # not the burned photo, not the video
    assert BURNED in read_zip(job.world, done).read('IMG_2.jpg')


@pytest.mark.asyncio
async def test_a_photo_that_could_not_be_burned_is_left_out_and_named_in_the_manifest(
    job: Job,
) -> None:
    job.sources = {1: zip_redaction.LeftOut(zip_redaction.PHOTO_PENDING)}
    done = await job.run('keep')
    archive = read_zip(job.world, done)
    assert 'IMG_1.jpg' not in archive.namelist()
    assert SOURCE_BYTES[1] not in b' '.join(archive.read(n) for n in archive.namelist())
    left = manifest_of(archive)['left_out']
    assert left == [
        {'image_id': to_wire(job.world.files[1].image_id), 'reason': 'photo_redaction_pending'}
    ]
    assert done.with_errors is True


@pytest.mark.asyncio
async def test_a_video_whose_copy_is_not_ready_is_left_out_and_counted(job: Job) -> None:
    job.order = (1, 2, 3, 4)
    job.sources = {4: zip_redaction.LeftOut(zip_redaction.VIDEO_PENDING)}
    done = await job.run('keep')
    archive = read_zip(job.world, done)
    assert 'clip.mov' not in archive.namelist()
    assert VIDEO_ORIGINAL not in b' '.join(archive.read(n) for n in archive.namelist())
    assert manifest_of(archive)['video_redaction_pending'] == 1
    assert res(done)['video_redaction_pending'] == 1


@pytest.mark.asyncio
async def test_a_video_with_its_own_file_allowed_is_packed_under_its_name(job: Job) -> None:
    job.order = (1, 2, 3, 4)
    job.sources = {4: zip_redaction.OwnVideo()}
    archive = read_zip(job.world, await job.run('keep'))
    assert archive.read('clip.mov') == VIDEO_ORIGINAL
    assert 'video_redaction_pending' not in manifest_of(archive)


@pytest.mark.asyncio
async def test_a_covered_video_is_packed_as_its_copy_with_an_mp4_name(job: Job) -> None:
    job.order = (1, 2, 3, 4)
    job.sources = {4: job.burned_file(4, VIDEO_COPY, '.mp4')}
    archive = read_zip(job.world, await job.run('drop'))
    assert archive.read('clip.mp4') == VIDEO_COPY
    assert VIDEO_ORIGINAL not in b' '.join(archive.read(n) for n in archive.namelist())


@pytest.mark.asyncio
async def test_a_video_the_sources_did_not_answer_for_is_never_packed(job: Job) -> None:
    job.order = (1, 2, 3, 4)
    job.sources = {}
    archive = read_zip(job.world, await job.run('keep'))
    assert 'clip.mov' not in archive.namelist()
    assert manifest_of(archive)['video_redaction_pending'] == 1


@pytest.mark.asyncio
async def test_the_library_zip_asks_the_export_styles_and_keeps_the_original_only_for_keep(
    job: Job,
) -> None:
    await job.run('keep')
    await job.run('coarse')
    assert [a[2] for a in job.asked] == ['export', 'export']
    assert [a[3]['original_video'] for a in job.asked] == [True, False]


# --- what is decided from the copy state ------------------------------------------------------------


def _file(key: int, kind: str = 'photo') -> zip_repo.PhotoFile:
    return zip_repo.PhotoFile(key, uuid.UUID(int=key), f'store/o/{key}', f'{key}.jpg', 10, kind)


def _source(key: int) -> PhotoSource:
    return PhotoSource(
        key, to_wire(uuid.UUID(int=key)), f'store/o/{key}', 10, 'h', 'c', 4, 4, 'video'
    )


class Decide:
    """The copy state, the picture job and the video send stood in for."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.states: list[outbound.PageState] = []
        self.made: list[list[int]] = []
        self.page_calls: list[dict[str, Any]] = []
        self.video_answers: dict[int, Any] = {}
        self.video_calls: list[tuple[list[int], str, bool]] = []
        self.outbox_sent = 0
        monkeypatch.setattr(outbound, 'page_state', self._page)
        monkeypatch.setattr(zip_redaction.redact_job, 'make_copies', self._make)
        monkeypatch.setattr(outbound, 'video_sends_for', self._videos)
        monkeypatch.setattr(zip_redaction.photo_reads, 'photo_sources_by_key', self._sources)

    async def _page(
        self, _s: Any, _p: Any, keys: Any, sends: str, *, create: bool
    ) -> outbound.PageState:
        self.page_calls.append({'keys': list(keys), 'sends': sends, 'create': create})
        return self.states.pop(0)

    async def _make(self, _ctx: Any, _p: Any, keys: Any) -> dict[int, str]:
        self.made.append(list(keys))
        return dict.fromkeys(keys, 'ready')

    async def _videos(
        self, _s: Any, _p: Any, videos: Any, sends: str, _o: Any, *, original_may_go: bool
    ) -> dict[int, Any]:
        self.video_calls.append(([v.photo_key for v in videos], sends, original_may_go))
        return {v.photo_key: self.video_answers.get(v.photo_key, outbound.ORIGINAL) for v in videos}

    async def _sources(self, _s: Any, _p: Any, keys: Any) -> dict[int, PhotoSource]:
        return {k: _source(k) for k in keys}


@pytest.fixture
def decide(monkeypatch: pytest.MonkeyPatch) -> Decide:
    return Decide(monkeypatch)


def _ctx() -> Any:
    return SimpleNamespace(session=_session)


@asynccontextmanager
async def _session() -> Any:
    yield object()


async def _slice(files: dict[int, zip_repo.PhotoFile], *, original_video: bool = False) -> Any:
    return await zip_redaction.slice_sources(
        _ctx(), PROJECT, PROJECT_KEY, files, 'export', original_video=original_video
    )


@pytest.mark.asyncio
async def test_a_missing_picture_copy_is_made_by_the_zip_job_itself_then_packed(
    decide: Decide,
) -> None:
    ready = uuid.UUID(int=99)
    decide.states = [
        outbound.PageState({1: outbound.Pending(PENDING_RENDER)}, {1: 11}, (11,)),
        outbound.PageState({1: outbound.Ready(ready)}, {}, ()),
    ]
    found = await _slice({1: _file(1), 2: _file(2)})
    assert decide.made == [[11]]  # the picture job's own function, no job waited for
    assert [c['create'] for c in decide.page_calls] == [True, False]
    assert found == {
        1: zip_redaction.Burned(
            picture_key(PROJECT_KEY, to_wire(uuid.UUID(int=1)), ready, 'full.jpg'), '.jpg'
        )
    }  # photo 2 needs no copy: not in the answer, packed as always


@pytest.mark.asyncio
async def test_a_photo_not_yet_analyzed_or_whose_copy_failed_is_left_out_never_packed(
    decide: Decide,
) -> None:
    decide.states = [
        outbound.PageState(
            {1: outbound.Pending(PENDING_ANALYSIS), 2: outbound.Failed('source_missing')}, {}, ()
        )
    ]
    found = await _slice({1: _file(1), 2: _file(2)})
    assert found == {
        1: zip_redaction.LeftOut('photo_redaction_pending'),
        2: zip_redaction.LeftOut('photo_redaction_failed'),
    }
    assert decide.made == []


@pytest.mark.asyncio
async def test_a_ready_picture_copy_is_packed_without_making_anything(decide: Decide) -> None:
    decide.states = [outbound.PageState({1: outbound.Ready(uuid.UUID(int=7))}, {}, ())]
    found = await _slice({1: _file(1)})
    assert isinstance(found[1], zip_redaction.Burned)
    assert decide.made == []
    assert len(decide.page_calls) == 1


@pytest.mark.asyncio
async def test_a_video_follows_the_file_rule_with_the_zips_styles(decide: Decide) -> None:
    decide.video_answers = {
        2: outbound.Ready(uuid.UUID(int=8)),
        3: outbound.Pending(PENDING_RENDER),
        4: outbound.Failed('timeout'),
        5: outbound.ORIGINAL,
    }
    files = {k: _file(k, 'video') for k in (2, 3, 4, 5)}
    found = await _slice(files, original_video=True)
    assert found == {
        2: zip_redaction.Burned(
            video_key(PROJECT_KEY, to_wire(uuid.UUID(int=2)), uuid.UUID(int=8)), '.mp4'
        ),
        3: zip_redaction.LeftOut('video_redaction_pending'),
        4: zip_redaction.LeftOut('video_redaction_failed'),
        5: zip_redaction.OwnVideo(),
    }
    assert decide.video_calls == [([2, 3, 4, 5], 'export', True)]  # one call for the slice


@pytest.mark.asyncio
async def test_when_every_style_is_show_and_the_choice_keeps_files_videos_are_their_own_files(
    decide: Decide,
) -> None:
    found = await _slice({2: _file(2, 'video'), 3: _file(3, 'video')}, original_video=True)
    assert found == {2: zip_redaction.OwnVideo(), 3: zip_redaction.OwnVideo()}
    assert decide.video_calls == [([2, 3], 'export', True)]


@pytest.mark.asyncio
async def test_a_missing_video_row_is_left_out(
    decide: Decide, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def none(_s: Any, _p: Any, _keys: Any) -> dict[int, PhotoSource]:
        return {}

    monkeypatch.setattr(zip_redaction.photo_reads, 'photo_sources_by_key', none)
    found = await _slice({2: _file(2, 'video')})
    assert found == {2: zip_redaction.LeftOut('video_redaction_pending')}


# --- the start ---------------------------------------------------------------------------------------


class Start:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, decide: Decide) -> None:
        self.decide = decide
        self.kinds: dict[int, str] = {}
        self.sent = 0

        @asynccontextmanager
        async def project_tx(_session: Any, _project: Any) -> Any:
            yield

        @asynccontextmanager
        async def one() -> Any:
            yield object()

        async def pin(_s: Any, keys: Any) -> dict[int, str]:
            return {k: self.kinds.get(k, 'photo') for k in keys}

        async def send(_outbox: Any, _s: Any, _p: Any) -> None:
            self.sent += 1

        monkeypatch.setattr(zip_redaction, 'project_tx', project_tx)
        monkeypatch.setattr(zip_redaction, 'async_session_factory', lambda: one)
        monkeypatch.setattr(zip_redaction.photo_reads, 'pin_media_kinds', pin)
        monkeypatch.setattr(zip_redaction.Outbox, 'send', send)


@pytest.fixture
def start(monkeypatch: pytest.MonkeyPatch, decide: Decide) -> Start:
    return Start(monkeypatch, decide)


async def _refuse(keys: list[int], *, original_video: bool = False) -> RequestRejectedError | None:
    try:
        await zip_redaction.refuse_while_pending(
            PROJECT, keys, 'export', original_video=original_video
        )
    except RequestRejectedError as refused:
        return refused
    return None


@pytest.mark.asyncio
async def test_a_video_whose_copy_is_not_ready_refuses_the_start_with_retry_after(
    decide: Decide, start: Start
) -> None:
    start.kinds = {5: 'video'}
    decide.states = [outbound.PageState({}, {}, ())]
    decide.video_answers = {5: outbound.Pending(PENDING_RENDER)}
    refused = await _refuse([1, 5])
    assert refused is not None
    assert refused.status_code == 409
    assert refused.detail['error'] == 'zip_redaction_pending'
    assert refused.detail['message'] == words.ZIP_REDACTION_PENDING_WORDS
    assert 'Try again in a few minutes' in refused.detail['message']
    assert refused.headers == {'Retry-After': str(words.ZIP_REDACTION_RETRY_AFTER_S)}
    assert start.sent == 1  # the burns the video asked for are sent once, after the commit
    assert decide.page_calls == [{'keys': [1], 'sends': 'export', 'create': False}]


@pytest.mark.asyncio
async def test_the_start_makes_no_picture_copy_and_does_not_refuse_for_one(
    decide: Decide, start: Start
) -> None:
    decide.states = [outbound.PageState({1: outbound.Pending(PENDING_RENDER)}, {1: 3}, ())]
    assert await _refuse([1]) is None  # the job makes the pictures
    assert decide.made == []


@pytest.mark.asyncio
async def test_a_photo_not_yet_analyzed_refuses_the_start_with_its_own_sentence(
    decide: Decide, start: Start
) -> None:
    decide.states = [outbound.PageState({1: outbound.Pending(PENDING_ANALYSIS)}, {}, ())]
    refused = await _refuse([1])
    assert refused is not None
    assert refused.detail['message'] == words.ZIP_ANALYSIS_PENDING_WORDS


@pytest.mark.asyncio
async def test_a_failed_video_copy_does_not_hold_the_start_back(
    decide: Decide, start: Start
) -> None:
    start.kinds = {5: 'video'}
    decide.states = [outbound.PageState({}, {}, ())]
    decide.video_answers = {5: outbound.Failed('timeout')}
    assert await _refuse([5]) is None


@pytest.mark.asyncio
async def test_the_copy_state_is_read_in_slices_of_five_hundred_photos(
    decide: Decide, start: Start
) -> None:
    decide.states = [outbound.PageState({}, {}, ()) for _ in range(3)]
    assert await _refuse(list(range(1, 1201))) is None
    assert [len(c['keys']) for c in decide.page_calls] == [500, 500, 200]


@pytest.mark.asyncio
async def test_a_zip_that_keeps_files_with_every_style_show_asks_nothing_per_video(
    decide: Decide, start: Start
) -> None:
    start.kinds = {5: 'video', 6: 'video'}
    decide.states = [outbound.PageState({}, {}, ())]
    assert await _refuse([5, 6], original_video=True) is None
    assert decide.video_calls == [([5, 6], 'export', True)]


# --- the library zip's start and the answer --------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_library_zip_start_refuses_before_a_job_exists_and_the_answer_carries_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.core.error_handlers import request_rejected_response
    from src.schemas.curation.library_organise import LibrarySelection
    from src.schemas.curation.library_tidy import ZipExportRequest
    from src.services.library import zip_export

    seen: list[Any] = []

    async def policy(*, fresh: bool = False) -> tuple[str, int]:
        return 'store', 1

    @asynccontextmanager
    async def tx(*_a: Any) -> Any:
        yield

    async def watermark(*_a: Any) -> int:
        return 9

    async def measured(*_a: Any, **_k: Any) -> zip_export.Measured:
        return zip_export.Measured(frozenset({3, 1, 2}), 3, 30, capped=False)

    async def refuse(project: Any, keys: Any, sends: str, *, original_video: bool) -> None:
        seen.append((project, list(keys), sends, original_video))
        raise RequestRejectedError(
            409,
            {'error': 'zip_redaction_pending'},
            headers={'Retry-After': str(words.ZIP_REDACTION_RETRY_AFTER_S)},
        )

    async def never(*_a: Any, **_k: Any) -> Any:
        raise AssertionError('no job may start')

    monkeypatch.setattr(zip_export, 'read_location_policy', policy)
    monkeypatch.setattr(zip_export, 'project_tx', tx)
    monkeypatch.setattr(zip_export.query, 'selection_watermark', watermark)
    monkeypatch.setattr(zip_export, 'measure', measured)
    monkeypatch.setattr(zip_export.zip_redaction, 'refuse_while_pending', refuse)
    monkeypatch.setattr(zip_export, 'start_job', never)
    body = ZipExportRequest(
        parts=[LibrarySelection(image_ids=[str(uuid.uuid4())])], location='keep'
    )
    with pytest.raises(RequestRejectedError) as refused:
        await zip_export.start_zip(fake_session(object()), PROJECT, body)
    assert seen == [(PROJECT, [1, 2, 3], 'export', True)]
    request: Any = SimpleNamespace(url=SimpleNamespace(path='/x'), headers={}, method='POST')
    answer = await request_rejected_response(request, refused.value)
    assert answer.status_code == 409
    assert answer.headers['retry-after'] == str(words.ZIP_REDACTION_RETRY_AFTER_S)


@pytest.mark.asyncio
@pytest.mark.parametrize('sends', ['export', 'share_file'])
async def test_with_covering_parked_a_zip_packs_the_plain_photo_and_makes_no_copy(
    monkeypatch: pytest.MonkeyPatch, sends: Send
) -> None:
    async def policy(_s: Any, _p: Any) -> Any:
        values = outbound.PrivacyValues(
            face_shares='blur', plate_shares='hide', face_exports='hide', plate_exports='blur'
        )
        return SimpleNamespace(actions=values, revision=2, plate_mode='raw')

    async def never(*_a: Any, **_k: Any) -> Any:
        raise AssertionError('no box is read and no copy is made while covering is parked')

    monkeypatch.setattr(outbound.privacy_policies, 'read_policy', policy)
    monkeypatch.setattr(outbound, 'redact_for_photos', never)
    monkeypatch.setattr(
        outbound, 'copies', SimpleNamespace(get_or_create=never, create_missing=never)
    )
    monkeypatch.setattr(zip_redaction.redact_job, 'make_copies', never)
    found = await zip_redaction.slice_sources(
        _ctx(),
        PROJECT,
        PROJECT_KEY,
        {1: _file(1)},
        sends,
        original_video=False,
    )
    assert found == {}  # packed as it always was
