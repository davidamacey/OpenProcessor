"""The job ``phone_upload_process`` with no database, no front and no engine: the repository, the ingest and the
front's ``tracks`` read are fakes at the seams the module names; the rule under test is what the drain does with the
rows it claims (plan ``docs/design/phone_async_ingest_plan.md`` sections 6.3 and 6.7).

The races (two drains, a member against its original's close, a crash between the groups and the close) are
``tests/phone/test_upload_process_db.py``, pending the wave run.
"""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from phone._upload_world import CLIP_TRACKS
from src.clients.engine_control import EngineControlError
from src.clients.photo_path_errors import PhotoPathError, PhotoPathUnavailableError
from src.config.engine_client import REFUSED_MESSAGE
from src.core.exceptions import EngineUnavailableError
from src.db.repos import phone_uploads as repo
from src.domain import phone_processing, phone_words
from src.domain.job_failure import JobFailedError
from src.services.curation.ingest_models import (
    TRANSIENT_ERROR_KINDS,
    BatchIngestResult,
    IngestResult,
    IngestSummary,
)
from src.services.models.model_wait import (
    ModelsState,
    ModelsStillLoadingError,
    ModelWaitCancelledError,
)
from src.services.phone import upload_outcome, upload_process, upload_tracks
from src.tasks.runtime.context import Paused, Yield
from tests._fake_args import fake_job_context


PROJECT = uuid.UUID('00000000-0000-0000-0000-0000000000aa')
JOB = uuid.UUID('00000000-0000-0000-0000-0000000000bb')
NOW = dt.datetime(2026, 12, 12, tzinfo=dt.UTC)
ORIGINAL_ID = uuid.UUID('00000000-0000-0000-0000-0000000000c1')


def row(key: int, role: str = 'original', **changed: Any) -> repo.UploadRow:
    values: dict[str, Any] = {
        'upload_key': key,
        'device_key': 5,
        'role': role,
        'content_sha256': bytes([key]) * 32,
        'imohash': f'{key:02x}' * 16,
        'size_bytes': 10,
        'kept_key': f'store/projects/12/originals/{key:02x}/{key:02x}',
        'extension': '',
        'image_id': uuid.uuid4() if role == 'original' else None,
        'of_image_id': None if role == 'original' else ORIGINAL_ID,
        'local_ref': f'ref{key}',
        'client_name': None,
        'state': 'processing',
        'due_at': NOW,
        'job_id': JOB,
        'crashes': 0,
        'last_error_code': None,
        'last_error_message': None,
        'created_at': NOW,
        'updated_at': NOW,
    }
    values.update(changed)
    return repo.UploadRow(**values)


class World:
    """Records every repository call and whether a session was open at each outside call."""

    def __init__(self) -> None:
        self.open_sessions = 0
        self.sessions_opened = 0
        self.calls: list[tuple[str, Any]] = []
        self.batches: list[list[repo.UploadRow]] = []
        self.limits: list[int] = []
        self.outside: list[tuple[str, int]] = []
        self.results: dict[str, IngestResult] = {}
        self.engine_error: Exception | None = None
        self.tracks: Any = CLIP_TRACKS
        self.photo_key: int | None = 99
        self.due_left = False
        self.fail_returns: list[uuid.UUID] = []
        self.finish_returns: list[uuid.UUID] = []
        self.reset = repo.Reset(0, ())
        self.recorded: list[tuple[str, Any]] = []
        self.followed_up: list[tuple[uuid.UUID, uuid.UUID]] = []


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    w = World()

    @asynccontextmanager
    async def session_factory_cm() -> Any:
        w.open_sessions += 1
        w.sessions_opened += 1
        try:
            yield SimpleNamespace()
        finally:
            w.open_sessions -= 1

    class Factory:
        def __call__(self) -> Any:
            return session_factory_cm()

    monkeypatch.setattr(upload_process, 'async_session_factory', lambda: Factory())

    @asynccontextmanager
    async def project_tx(_session: Any, _project: Any) -> Any:
        yield

    monkeypatch.setattr(upload_process, 'project_tx', project_tx)

    @asynccontextmanager
    async def bound(_ctx: Any) -> Any:
        yield PROJECT

    monkeypatch.setattr(upload_process, 'bound_job_project', bound)
    monkeypatch.setattr(upload_process, 'current_project_key', lambda: 12)

    async def claim_due(_s: Any, _p: Any, _job: Any, limit: int) -> list[repo.UploadRow]:
        w.limits.append(limit)
        return w.batches.pop(0) if w.batches else []

    async def live_count(_s: Any, _p: Any, _cap: int) -> int:
        return 7

    async def has_due(_s: Any, _p: Any) -> bool:
        return w.due_left

    async def reset_dead_claims(_s: Any, _p: Any) -> repo.Reset:
        w.calls.append(('reset', None))
        return w.reset

    async def finish_stored(_s: Any, _p: Any, job: Any, keys: Any) -> list[uuid.UUID]:
        w.calls.append(('finish_stored', (job, sorted(keys))))
        return w.finish_returns

    async def release_members(_s: Any, _p: Any, ids: Any) -> int:
        w.calls.append(('release_members', list(ids)))
        return len(ids)

    async def fail(_s: Any, _p: Any, job: Any, rows: Any) -> list[uuid.UUID]:
        w.calls.append(('fail', (job, list(rows))))
        return w.fail_returns

    async def fail_members_of(_s: Any, _p: Any, ids: Any, code: str, message: str) -> int:
        w.calls.append(('fail_members_of', (list(ids), code, message)))
        return 0

    async def defer(
        _s: Any, _p: Any, job: Any, keys: Any, pause: float, code: Any, msg: Any
    ) -> int:
        w.calls.append(('defer', (job, sorted(keys), pause, code, msg)))
        return len(keys)

    for name, fake in {
        'claim_due': claim_due,
        'live_count': live_count,
        'has_due': has_due,
        'reset_dead_claims': reset_dead_claims,
        'finish_stored': finish_stored,
        'release_members': release_members,
        'fail': fail,
        'fail_members_of': fail_members_of,
        'defer': defer,
    }.items():
        monkeypatch.setattr(upload_process.uploads, name, fake)

    async def ingest_kept_files(request: Any, kept: Any, **kw: Any) -> BatchIngestResult:
        w.outside.append(('ingest', w.open_sessions))
        if w.engine_error is not None:
            raise w.engine_error
        w.calls.append(
            ('ingest', ([p.sha256 for p in request.photos], list(kept), kw['client_metadata_of']))
        )
        results = [
            w.results.get(p.sha256, IngestResult(status='success', image_path=p.identifier))
            for p in request.photos
        ]
        return BatchIngestResult(
            status='success', summary=IngestSummary(successful=len(results)), results=results
        )

    async def start_follow_ups(project_id: uuid.UUID, run_id: uuid.UUID) -> None:
        w.followed_up.append((project_id, run_id))

    monkeypatch.setattr(upload_process.after_photo_run, 'start_follow_ups', start_follow_ups)
    monkeypatch.setattr(upload_process, 'ingest_kept_files', ingest_kept_files)
    monkeypatch.setattr(upload_process, 'get_class_registry', lambda: None)

    class Front:
        async def tracks(self, _key: str, _size: int) -> Any:
            w.outside.append(('tracks', w.open_sessions))
            if isinstance(w.tracks, Exception):
                raise w.tracks
            return w.tracks

    monkeypatch.setattr(upload_tracks.photo_path, 'get_photo_path_client', Front)

    async def photo_keys(_s: Any, _p: Any, _ids: Any) -> dict[str, int]:
        return {} if w.photo_key is None else {upload_process.to_wire(ORIGINAL_ID): w.photo_key}

    monkeypatch.setattr(upload_process, 'photo_keys_by_image_id', photo_keys)

    async def record_motion_members(_s: Any, _p: Any, _k: Any, members: Any) -> None:
        w.recorded.append(('motion', list(members)))

    async def record_photo_files(_s: Any, _p: Any, _k: Any, files: Any) -> None:
        w.recorded.append(('files', list(files)))

    monkeypatch.setattr(upload_process, 'record_motion_members', record_motion_members)
    monkeypatch.setattr(upload_process, 'record_photo_files', record_photo_files)
    return w


class Ctx:
    """The part of ``JobContext`` the drain reads."""

    def __init__(self, world: World, *, slice_due: bool = False) -> None:
        self.world = world
        self.job_id = JOB
        self._slice_due = slice_due
        self.cancel = False
        self.pause = False
        self.lease_lost = False
        self.progress_calls: list[tuple[int, int | None, str | None]] = []
        self.built = 0

    def cancelled(self) -> bool:
        return self.cancel

    def paused(self) -> bool:
        return self.pause

    def lost(self) -> bool:
        return self.lease_lost

    def slice_due(self) -> bool:
        return self._slice_due

    async def progress(
        self, done: int, total: int | None = None, stage: str | None = None, *a: Any, **k: Any
    ) -> None:
        self.progress_calls.append((done, total, stage))

    async def client(self, name: str) -> Any:
        assert name == upload_process.INGEST_CLIENT
        self.built += 1

        class Ingest:
            async def service(self) -> Any:
                return object()

        return Ingest()


def calls(w: World, name: str) -> list[Any]:
    return [payload for n, payload in w.calls if n == name]


# --- the close ---------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_stored_and_a_duplicate_photo_delete_their_rows_and_release_the_waiting_members_in_one_close(
    world: World,
) -> None:
    first, second = row(1), row(2)
    assert first.image_id is not None
    assert second.image_id is not None
    world.batches = [[first, second]]
    world.results[second.content_sha256.hex()] = IngestResult(status='duplicate')
    world.finish_returns = [first.image_id, second.image_id]
    result = await upload_process.run_job(fake_job_context(Ctx(world)))
    assert result == {'processed': 2}
    names = [n for n, _ in world.calls]
    assert names == [
        'reset',
        'ingest',
        'finish_stored',
        'release_members',
        'fail',
        'fail_members_of',
    ]
    assert calls(world, 'finish_stored') == [(JOB, [1, 2])]
    assert calls(world, 'release_members') == [[first.image_id, second.image_id]]


@pytest.mark.asyncio
async def test_the_close_is_one_transaction_after_the_ingest_and_the_ingest_runs_with_no_session_open(
    world: World,
) -> None:
    world.batches = [[row(1)]]
    await upload_process.run_job(fake_job_context(Ctx(world)))
    assert world.outside == [('ingest', 0)]
    # a session for the start of the delivery, one claim, one close; the ingest ran between claim and close
    assert world.sessions_opened == 4  # reset, claim (twice: the batch and the empty one), close


@pytest.mark.asyncio
async def test_no_session_is_open_while_a_clip_is_read_by_the_front(world: World) -> None:
    world.batches = [[row(1, 'motion')]]
    await upload_process.run_job(fake_job_context(Ctx(world)))
    assert world.outside == [('tracks', 0)]
    assert [kind for kind, _ in world.recorded] == ['motion']


@pytest.mark.asyncio
@pytest.mark.parametrize(('kind', 'pause'), [('engine_unavailable', 30.0), ('database_busy', 10.0)])
async def test_a_transient_failure_holds_the_row_with_its_note_and_spends_no_attempt(
    world: World, kind: str, pause: float
) -> None:
    first = row(1)
    world.batches = [[first]]
    world.results[first.content_sha256.hex()] = IngestResult(status='failed', error_kind=kind)
    await upload_process.run_job(fake_job_context(Ctx(world)))
    assert calls(world, 'defer') == [
        (JOB, [1], pause, kind, phone_processing.TRANSIENT_NOTES[kind])
    ]
    assert calls(world, 'fail') == [(JOB, [])]
    assert calls(world, 'finish_stored') == [(JOB, [])]


@pytest.mark.asyncio
async def test_the_engine_not_ready_after_the_model_wait_holds_every_row_of_the_call(
    world: World,
) -> None:
    world.batches = [[row(1), row(2)]]
    world.engine_error = EngineUnavailableError('down')
    await upload_process.run_job(fake_job_context(Ctx(world)))
    ((_, keys, pause, code, message),) = calls(world, 'defer')
    assert (keys, pause, code) == ([1, 2], 30.0, 'engine_unavailable')
    assert 'photo engine is not running' in message


@pytest.mark.asyncio
async def test_a_refused_sign_in_holds_the_rows_without_an_attempt_and_fails_the_job(
    world: World,
) -> None:
    """A wrong engine secret: the files are not at fault, and the rows are given back before the job ends, so
    that the next delivery does not count them as a crash."""
    world.batches = [[row(1), row(2)], [row(3)]]
    world.engine_error = EngineControlError(
        'engine ready pe: refused', status='StatusCode.UNAUTHENTICATED'
    )
    with pytest.raises(JobFailedError) as failed:
        await upload_process.run_job(fake_job_context(Ctx(world)))
    assert failed.value.code == 'engine_credentials_refused'
    assert calls(world, 'defer') == [(JOB, [1, 2], 30.0, 'engine_unavailable', REFUSED_MESSAGE)]
    assert calls(world, 'fail') == [(JOB, [])]
    assert [[r.upload_key for r in batch] for batch in world.batches] == [[3]]  # no more claimed


@pytest.mark.asyncio
@pytest.mark.parametrize('whole_call', [True, False])
async def test_an_engine_that_did_not_answer_in_time_is_called_slow_not_stopped(
    world: World, whole_call: bool
) -> None:
    first = row(1)
    world.batches = [[first]]
    spent = 'stage=engine cause=slab attempts=7 waited_s=30.1'
    if whole_call:
        world.engine_error = EngineUnavailableError('none', stage_timeout=spent)
    else:
        world.results[first.content_sha256.hex()] = IngestResult(
            status='failed', error_kind='engine_unavailable', stage_timeout=spent
        )
    await upload_process.run_job(fake_job_context(Ctx(world)))
    assert calls(world, 'defer') == [
        (JOB, [1], 30.0, 'engine_unavailable', phone_processing.ENGINE_SLOW_NOTE)
    ]
    assert 'not running' not in phone_processing.ENGINE_SLOW_NOTE


@pytest.mark.asyncio
async def test_models_that_still_load_when_the_wait_ends_are_said_to_be_starting(
    world: World,
) -> None:
    world.batches = [[row(1)]]
    world.engine_error = ModelsStillLoadingError(ModelsState(3), 600.0)
    await upload_process.run_job(fake_job_context(Ctx(world)))
    assert calls(world, 'defer') == [
        (JOB, [1], 30.0, 'engine_unavailable', phone_processing.ENGINE_STARTING_NOTE)
    ]


@pytest.mark.asyncio
async def test_a_wait_that_was_cancelled_gives_the_rows_back_at_once_with_no_note(
    world: World,
) -> None:
    world.batches = [[row(1)]]
    world.engine_error = ModelWaitCancelledError()
    await upload_process.run_job(fake_job_context(Ctx(world)))
    assert calls(world, 'defer') == [(JOB, [1], 0.0, None, None)]


@pytest.mark.asyncio
async def test_an_unreadable_photo_and_an_unreadable_video_are_refused_in_their_own_words(
    world: World,
) -> None:
    photo, video = row(1), row(2, extension='.mov')
    world.batches = [[photo, video]]
    for r in (photo, video):
        world.results[r.content_sha256.hex()] = IngestResult(
            status='failed', error_kind='decode_failed'
        )
    await upload_process.run_job(fake_job_context(Ctx(world)))
    ((_, refused),) = calls(world, 'fail')
    assert refused == [
        (1, 'format_undetected', phone_words.UPLOAD_UNREADABLE_WORDS),
        (2, 'format_undetected', phone_words.UPLOAD_UNREADABLE_VIDEO_WORDS),
    ]


@pytest.mark.asyncio
async def test_a_photo_above_the_engines_limit_names_the_limit_and_a_full_allowance_its_own_code(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(upload_outcome.frame_engine, 'max_message_mib', lambda: 64)
    big, full = row(1), row(2)
    world.batches = [[big, full]]
    world.results[big.content_sha256.hex()] = IngestResult(status='failed', error_kind='too_large')
    world.results[full.content_sha256.hex()] = IngestResult(
        status='failed', error_kind='quota_exceeded'
    )
    await upload_process.run_job(fake_job_context(Ctx(world)))
    ((_, refused),) = calls(world, 'fail')
    assert refused[0] == (1, 'photo_too_large', phone_words.photo_too_large_words(64))
    assert refused[1] == (2, 'quota_exceeded', phone_words.REFUSAL_WORDS['quota_exceeded'])


@pytest.mark.asyncio
async def test_the_members_of_a_refused_original_fail_with_it(world: World) -> None:
    refused = row(1)
    assert refused.image_id is not None
    world.batches = [[refused]]
    world.results[refused.content_sha256.hex()] = IngestResult(
        status='failed', error_kind='decode_failed'
    )
    world.fail_returns = [refused.image_id]
    await upload_process.run_job(fake_job_context(Ctx(world)))
    members = [c for c in calls(world, 'fail_members_of') if c[0]]
    assert members == [
        (
            [refused.image_id],
            'upload_original_not_stored',
            phone_processing.ORIGINAL_NOT_STORED_WORDS,
        )
    ]


@pytest.mark.asyncio
async def test_the_originals_of_a_batch_are_one_ingest_call_with_their_client_names(
    world: World,
) -> None:
    named = row(1, client_name='IMG_0001.HEIC')
    world.batches = [[named, row(2)]]
    await upload_process.run_job(fake_job_context(Ctx(world)))
    ((hashes, kept, metadata),) = calls(world, 'ingest')
    assert hashes == [named.content_sha256.hex(), bytes([2]).hex() * 32]
    assert [k.key for k in kept] == [named.kept_key, row(2).kept_key]
    assert metadata == [{'file_name': 'IMG_0001.HEIC'}, None]


@pytest.mark.asyncio
async def test_a_finished_run_starts_the_jobs_that_follow_every_photo_run_and_a_stopped_one_does_not(
    world: World,
) -> None:
    """The clip of a motion photo, its plates and the names in its file are read by the jobs that follow a run."""
    world.batches = [[row(1)]]
    await upload_process.run_job(fake_job_context(Ctx(world)))
    assert world.followed_up == [(PROJECT, JOB)]

    world.followed_up.clear()
    stopped = Ctx(world)
    stopped.cancel = True
    await upload_process.run_job(fake_job_context(stopped))
    assert world.followed_up == []


# --- members -----------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_edited_render_and_a_recipe_are_recorded_on_their_photo_and_close(
    world: World,
) -> None:
    world.batches = [[row(1, 'edited'), row(2, 'recipe')]]
    await upload_process.run_job(fake_job_context(Ctx(world)))
    ((kind, files), (_, recipe_files)) = world.recorded
    assert kind == 'files'
    assert (files[0].photo_key, files[0].role) == (99, 'edited')
    assert recipe_files[0].role == 'recipe'
    assert calls(world, 'finish_stored') == [(JOB, [1, 2])]


@pytest.mark.asyncio
async def test_a_clip_whose_tracks_stay_busy_past_the_wait_is_held_up_and_a_failed_read_is_refused(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(upload_tracks, 'TRACKS_WAIT_S', 0.05)
    monkeypatch.setattr(upload_tracks, 'TRACKS_RETRY_BASE_S', 0.01)
    monkeypatch.setattr(upload_tracks, 'TRACKS_RETRY_MAX_S', 0.01)
    world.batches = [[row(1, 'motion')]]
    world.tracks = PhotoPathError(key='k', kind='failed', detail='busy')
    await upload_process.run_job(fake_job_context(Ctx(world)))
    ((_, keys, pause, code, _note),) = calls(world, 'defer')
    assert (keys, pause, code) == ([1], 60.0, 'busy')
    assert world.recorded == []
    assert len([o for o in world.outside if o[0] == 'tracks']) > 1, 'it asked again while busy'

    world.calls.clear()
    world.batches = [[row(2, 'motion')]]
    world.tracks = PhotoPathError(key='k', kind='failed', detail='not a media file')
    await upload_process.run_job(fake_job_context(Ctx(world)))
    ((_, refused),) = calls(world, 'fail')
    assert refused == [(2, 'format_undetected', phone_words.UPLOAD_UNREADABLE_VIDEO_WORDS)]


@pytest.mark.asyncio
async def test_a_front_that_cannot_be_reached_holds_a_clip_up(world: World) -> None:
    world.batches = [[row(1, 'motion')]]
    world.tracks = PhotoPathUnavailableError('down')
    await upload_process.run_job(fake_job_context(Ctx(world)))
    assert [c[3] for c in calls(world, 'defer')] == ['busy']


@pytest.mark.asyncio
async def test_a_member_whose_photo_was_erased_meanwhile_is_refused_not_guessed(
    world: World,
) -> None:
    world.photo_key = None
    world.batches = [[row(1, 'edited')]]
    await upload_process.run_job(fake_job_context(Ctx(world)))
    ((_, refused),) = calls(world, 'fail')
    assert refused == [
        (1, 'upload_original_unknown', phone_words.REFUSAL_WORDS['upload_original_unknown'])
    ]
    assert world.recorded == []


# --- the drain ---------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_lost_lease_writes_nothing(world: World) -> None:
    ctx = Ctx(world)
    ctx.lease_lost = True
    world.batches = [[row(1)]]
    result = await upload_process.run_job(fake_job_context(ctx))
    assert result == {'processed': 0, 'stopped': True}
    assert [
        n for n, _ in world.calls if n in ('finish_stored', 'defer', 'fail', 'release_members')
    ] == []


@pytest.mark.asyncio
async def test_a_cancel_stops_before_claiming_and_a_pause_returns_paused(world: World) -> None:
    ctx = Ctx(world)
    ctx.cancel = True
    world.batches = [[row(1)]]
    assert await upload_process.run_job(fake_job_context(ctx)) == {'processed': 0, 'stopped': True}
    assert world.limits == []
    ctx = Ctx(world)
    ctx.pause = True
    assert isinstance(await upload_process.run_job(fake_job_context(ctx)), Paused)


@pytest.mark.asyncio
async def test_the_slice_ends_with_a_yield_when_rows_are_still_due(world: World) -> None:
    world.due_left = True
    world.batches = [[row(1)]]
    assert isinstance(
        await upload_process.run_job(fake_job_context(Ctx(world, slice_due=True))), Yield
    )
    assert world.limits == [], 'nothing was claimed after the slice'


@pytest.mark.asyncio
async def test_a_slice_with_nothing_left_ends_as_a_finished_drain(world: World) -> None:
    world.due_left = False
    assert await upload_process.run_job(fake_job_context(Ctx(world, slice_due=True))) == {
        'processed': 0
    }


@pytest.mark.asyncio
async def test_a_batch_is_bounded_by_the_ingests_own_concurrency(world: World) -> None:
    from src.services.curation.ingest_helpers import MAX_INGEST_CONCURRENCY

    world.batches = [[row(1)], [row(2)]]
    await upload_process.run_job(fake_job_context(Ctx(world)))
    assert set(world.limits) == {MAX_INGEST_CONCURRENCY}
    assert len(world.limits) == 3, 'two batches and the empty claim that ends the drain'


@pytest.mark.asyncio
async def test_progress_counts_done_and_what_is_left_and_the_client_is_built_once(
    world: World,
) -> None:
    ctx = Ctx(world)
    world.batches = [[row(1)], [row(2)]]
    await upload_process.run_job(fake_job_context(ctx))
    assert ctx.progress_calls == [(0, 7, 'processing'), (1, 8, 'processing')]
    assert ctx.built == 1


@pytest.mark.asyncio
async def test_a_drain_with_no_rows_builds_no_ingest_client(world: World) -> None:
    ctx = Ctx(world)
    assert await upload_process.run_job(fake_job_context(ctx)) == {'processed': 0}
    assert ctx.built == 0


@pytest.mark.asyncio
async def test_rows_a_dead_attempt_left_are_given_back_and_the_members_of_an_exhausted_original_fail(
    world: World,
) -> None:
    gone = uuid.uuid4()
    world.reset = repo.Reset(requeued=2, failed_originals=(gone,))
    await upload_process.run_job(fake_job_context(Ctx(world)))
    assert calls(world, 'fail_members_of') == [
        ([gone], 'upload_original_not_stored', phone_processing.ORIGINAL_NOT_STORED_WORDS)
    ]


# --- the fate of one result ---------------------------------------------------------------------------------------


def test_every_transient_kind_of_the_ingest_has_a_pause_and_a_note() -> None:
    for kind in sorted(TRANSIENT_ERROR_KINDS):
        held = upload_outcome.deferred(row(1), kind)
        assert held.pause_s > 0, kind
        assert held.message, kind
        assert held.message in phone_processing.TRANSIENT_NOTES.values(), kind


def test_a_kind_that_is_not_transient_is_never_held_up() -> None:
    with pytest.raises(ValueError, match='not a transient kind'):
        upload_outcome.deferred(row(1), 'decode_failed')


def test_a_photo_the_store_could_not_keep_is_held_up_as_busy() -> None:
    result = IngestResult(status='failed', error_kind='keep_failed')
    held = upload_outcome.of_result(row(1), result)
    assert (held.kind, held.code) == ('defer', 'busy')
