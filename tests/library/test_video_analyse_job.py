"""The video analysis job against a recorded-stream engine and an in-memory video database (no database, no
engine, no GPU): windows, resume, track numbers, kept stills, refusals, the retry rules and the boundaries.
The real statements and both encoders' vector spaces are in ``test_video_window_store_db.py`` (pending the
wave run)."""

from __future__ import annotations

import contextlib
import dataclasses
import re
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from _video_analyse_fakes import (
    IMAGE_ID,
    FakeCtx,
    FakeDb,
    FakeEngine,
    Script,
    World,
    analysis,
    end_event,
    ended,
    facts,
    still_event,
    unavailable,
)

from src.clients import task_queue, video_engine as client
from src.clients._video_engine_pb import video_engine_v1_pb2 as pb
from src.clients.engine_control import EngineControlError
from src.config.job_kinds import KINDS
from src.config.video_engine import video_object_model
from src.db.repos.video_frames import WindowWrite
from src.domain.job_failure import JobFailedError
from src.domain.video_analysis import window_wait_bound_s
from src.domain.wire_ids import to_wire
from src.services.jobs import service as jobs_service
from src.services.library.video import analyse_job, analyse_ports, dispatch, storyboard_job
from src.services.library.video.analyse_stills import StillFailure
from src.services.models import residency
from src.services.periodic import runner
from src.tasks.runtime.context import JobResult, Paused, Yield
from tests._fake_args import fake_job_context


FACE = (0.30, 0.30, 0.50, 0.55)
THREE_WINDOWS = [
    still_event(0.0),
    still_event(1.0),
    end_event(1, 0.0, 2.0),
    still_event(2.0),
    still_event(3.0),
    end_event(2, 2.0, 4.0),
    still_event(4.0),
    end_event(3, 4.0, 90.0, done=True),
]


def world(*scripts: Script, video: FakeDb | None = None, slots_free: int = 3) -> World:
    return World(FakeEngine(scripts, slots_free=slots_free), video or FakeDb())


async def run(
    w: World, ctx: FakeCtx | None = None, priority: str = 'backlog', *, copy_failed: bool = False
) -> object:
    return await analyse_job.analyse(
        ctx or FakeCtx(), w.ports(), priority=priority, copy_failed=copy_failed
    )


@pytest.mark.asyncio
async def test_a_three_window_stream_stores_every_frame_once_and_finishes_the_video() -> None:
    w = world(Script(THREE_WINDOWS))
    result = await run(w)
    assert isinstance(result, JobResult)
    assert sorted(w.db.frames) == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert w.db.windows == 3
    assert w.db.video.analysed_to_s == 90.0
    assert w.db.ledger == ('done', None)
    assert result.result is not None
    assert result.result['windows'] == 3
    assert w.follow_ups_made == 1


@pytest.mark.asyncio
async def test_the_first_request_names_the_video_the_path_and_the_registered_facts() -> None:
    w = world(Script(THREE_WINDOWS))
    await run(w, priority='fresh')
    (request,) = w.engine.requests
    assert (request.video_ref, request.path) == (
        analyse_job.to_wire(w.db.video.image_id),
        '/data/video_gpu.mp4',
    )
    assert (request.start_s, request.duration_s, request.frame_rate) == (0.0, 90.0, 30.0)
    assert request.priority == pb.PRIORITY_FRESH
    assert request.want_faces is True
    assert request.solo is False
    assert list(request.classes) == []


@pytest.mark.asyncio
async def test_the_engine_is_waited_on_for_the_window_bound_of_its_slots() -> None:
    w = world(Script(THREE_WINDOWS))
    await run(w)
    assert w.engine.event_waits == [window_wait_bound_s(16)]


@pytest.mark.asyncio
async def test_a_stream_cut_after_window_two_resumes_at_the_stored_point_with_no_duplicate_frame() -> (
    None
):
    cut = [*THREE_WINDOWS[:6]]
    resumed = [
        still_event(2.0),
        still_event(3.0),
        end_event(1, 2.0, 4.0),
        still_event(4.0),
        end_event(2, 4.0, 90.0, done=True),
    ]
    w = world(Script(cut, unavailable('the stream was lost')), Script(resumed))
    await run(w)
    assert [r.start_s for r in w.engine.requests] == [0.0, 4.0]
    assert sorted(w.db.frames) == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert w.db.ledger == ('done', None)
    assert w.sleeps[:1] == [1.0]  # the first wait is a minute, in one-second steps


@pytest.mark.asyncio
async def test_track_numbers_of_a_resume_start_above_every_number_the_video_has() -> None:
    db = FakeDb(facts(analysed_to_s=10.0))
    # a face track 7 and an object track 9 are stored already
    await db.write_window(
        7,
        analyse_job_window_with(face_track=7, object_track=9),
    )
    w = world(
        Script(
            [
                still_event(11.0, faces=[(1, FACE)]),
                end_event(1, 10.0, 90.0, done=True, tracks=[ended(1)]),
            ]
        ),
        video=db,
    )
    w.analyses[11.0] = analysis(11.0, faces=[FACE])
    await run(w)
    assert db.faces[-1][1].track_no == 10
    assert 10 in db.tracks
    assert db.tracks[10].class_name == 'Person'


def analyse_job_window_with(*, face_track: int, object_track: int) -> WindowWrite:
    from src.db.repos.video_frames import FaceWrite, FrameWrite, TrackWrite

    face = FaceWrite({'face_id': object(), 'bbox': [0, 0, 1, 1]}, face_track, [1.0])
    frame = FrameWrite(5.0, 0, 0.5, None, None, [1.0, 0.0], [face], [])
    track = TrackWrite(object_track, 'car', 0.0, 1.0, 0.5, [0, 0, 1, 1], 0.9, 2)
    return WindowWrite([frame], [track], 10.0)


@pytest.mark.asyncio
async def test_a_face_joins_the_track_of_the_engine_face_it_overlaps() -> None:
    w = world(Script([still_event(0.0, faces=[(4, FACE)]), end_event(1, 0.0, 90.0, done=True)]))
    w.analyses[0.0] = analysis(0.0, faces=[(0.31, 0.30, 0.50, 0.55)])
    await run(w)
    assert [f.track_no for _, f in w.db.faces] == [4]


@pytest.mark.asyncio
async def test_a_face_that_overlaps_no_engine_face_by_half_gets_no_track() -> None:
    far = (0.30, 0.30, 0.50, 0.30 + 0.25 / 0.4)  # IoU 0.4 with FACE: same width, taller
    w = world(Script([still_event(0.0, faces=[(4, FACE)]), end_event(1, 0.0, 90.0, done=True)]))
    w.analyses[0.0] = analysis(0.0, faces=[far])
    await run(w)
    assert [f.track_no for _, f in w.db.faces] == [None]


@pytest.mark.asyncio
async def test_a_person_box_never_takes_a_face() -> None:
    person = (1, 'person', FACE)
    w = world(Script([still_event(0.0, objects=[person]), end_event(1, 0.0, 90.0, done=True)]))
    w.analyses[0.0] = analysis(0.0, faces=[FACE])
    await run(w)
    assert [f.track_no for _, f in w.db.faces] == [None]


@pytest.mark.asyncio
async def test_only_kept_stills_reach_the_store_the_poster_candidate_and_the_stills_with_a_face() -> (
    None
):
    events = [
        still_event(0.0),  # quality 1: the first candidate
        still_event(10.0),  # quality 5: a better candidate, the first is deleted
        still_event(20.0),  # quality 2: not kept
        still_event(60.0, faces=[(1, FACE)]),  # past the first third but holds a face: kept
        end_event(1, 0.0, 90.0, done=True),
    ]
    w = world(Script(events))
    w.analyses[0.0] = analysis(0.0, quality=1.0)
    w.analyses[10.0] = analysis(10.0, quality=5.0)
    w.analyses[20.0] = analysis(20.0, quality=2.0)
    w.analyses[60.0] = analysis(60.0, quality=0.5, faces=[FACE])
    await run(w)
    kept = {t: f.still_key for t, f in w.db.frames.items()}
    assert kept == {
        0.0: 'stills/0000.0.jpg',
        10.0: 'stills/0010.0.jpg',
        20.0: None,
        60.0: 'stills/0060.0.jpg',
    }
    assert set(w.blobs.files) == {'stills/0010.0.jpg', 'stills/0060.0.jpg'}
    assert w.blobs.deleted == ['stills/0000.0.jpg']


@pytest.mark.asyncio
async def test_the_poster_is_the_best_still_of_the_first_third_and_its_vector_and_signals_are_the_videos() -> (
    None
):
    w = world(Script([still_event(0.0), still_event(10.0), end_event(1, 0.0, 90.0, done=True)]))
    w.analyses[0.0] = analysis(0.0, quality=1.0)
    w.analyses[10.0] = analysis(10.0, quality=5.0)
    await run(w)
    assert w.db.finished is not None
    poster_t_s, poster, route = w.db.finished
    assert (poster_t_s, route) == (10.0, 'video_gpu')
    assert poster is not None
    assert list(poster.vector) == [0.5, 0.5]


@pytest.mark.asyncio
async def test_a_still_the_photo_engine_failed_is_stored_without_analysis_and_counted() -> None:
    w = world(Script([still_event(0.0), still_event(1.0), end_event(1, 0.0, 90.0, done=True)]))
    w.analyses[1.0] = StillFailure('ImageRejectedError')
    result = await run(w)
    assert w.db.frames[1.0].vector is None
    assert w.db.frames[0.0].vector is not None
    assert isinstance(result, JobResult)
    assert result.with_errors is True
    assert result.result is not None
    assert result.result['failed_stills'] == 1


@pytest.mark.asyncio
async def test_a_window_the_photo_engine_failed_whole_is_not_stored_empty_but_retried() -> None:
    down = StillFailure('engine_unavailable: busy')
    w = world(
        Script([still_event(0.0), end_event(1, 0.0, 90.0, done=True)]),
        Script([still_event(0.0), end_event(1, 0.0, 90.0, done=True)]),
    )
    w.analyses[0.0] = down
    ctx = FakeCtx()
    ctx.slice_after = 0  # the wait before the retry ends the slice
    result = await run(w, ctx)
    assert isinstance(result, Yield)
    assert w.db.windows == 0
    assert ctx.checkpoints[-1]['transient_failures'] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('code', 'word'),
    [
        (pb.VIDEO_TOO_LONG, 'video_too_long'),
        (pb.VIDEO_TOO_LARGE, 'video_too_large'),
        (pb.VIDEO_CORRUPT, 'video_corrupt'),
    ],
)
async def test_a_refusal_is_final_it_stores_its_code_and_serves_its_words(
    code: pb.RefusalCode.ValueType, word: str
) -> None:
    w = world(Script([pb.AnalyseEvent(refusal=pb.Refusal(code=code, detail='x'))]))
    result = await run(w)
    assert w.db.ledger == ('failed', word)
    assert isinstance(result, JobResult)
    assert result.result is not None
    assert result.result['refused'] == word
    assert result.result['words'] == analyse_job.REFUSAL_WORDS[word]
    assert (w.follow_ups_made, w.refused_follow_ups_made) == (0, 1)


@pytest.mark.asyncio
async def test_the_stored_facts_refuse_a_long_video_without_calling_the_engine() -> None:
    w = world(video=FakeDb(facts(duration_s=7 * 3600.0)))
    result = await run(w)
    assert (w.db.ledger, w.engine.requests) == (('failed', 'video_too_long'), [])
    assert isinstance(result, JobResult)


@pytest.mark.asyncio
@pytest.mark.parametrize('duration', [0.0, None])
async def test_a_video_with_no_duration_is_refused_unreadable_without_calling_the_engine(
    duration: float | None,
) -> None:
    w = world(video=FakeDb(facts(duration_s=duration)))
    result = await run(w)
    assert (w.db.ledger, w.engine.requests) == (('failed', 'video_unreadable'), [])
    assert isinstance(result, JobResult)


@pytest.mark.asyncio
async def test_a_frame_larger_than_the_engine_takes_is_refused_from_the_facts() -> None:
    w = world(video=FakeDb(facts(width=9000)))
    await run(w)
    assert (w.db.ledger, w.engine.requests) == (('failed', 'video_too_large'), [])


@pytest.mark.asyncio
async def test_video_codec_asks_for_the_analysis_copy_and_reads_it_once_it_is_ready() -> None:
    codec = pb.AnalyseEvent(refusal=pb.Refusal(code=pb.VIDEO_CODEC, detail='prores'))
    db = FakeDb()
    db.copy_ready_after_request = True
    w = world(Script([codec]), Script(THREE_WINDOWS), video=db)
    await run(w)
    assert db.copy_requests == 1
    assert w.paths == ['video_gpu', 'video_prepared']
    assert db.finished is not None
    assert db.finished[2] == 'video_prepared'


@pytest.mark.asyncio
async def test_an_unreadable_original_is_read_from_the_analysis_copy_before_it_is_refused() -> None:
    """An action camera's HEVC with its data tracks was refused ``video_unreadable`` by the engine; the H.264
    copy of the same file is something it reads."""
    unreadable = pb.AnalyseEvent(refusal=pb.Refusal(code=pb.VIDEO_UNREADABLE, detail='source bin'))
    db = FakeDb()
    db.copy_ready_after_request = True
    w = world(Script([unreadable]), Script(THREE_WINDOWS), video=db)
    await run(w)
    assert db.copy_requests == 1
    assert w.paths == ['video_gpu', 'video_prepared']
    assert db.ledger == ('done', None)


@pytest.mark.asyncio
async def test_a_file_the_engine_cannot_read_even_as_a_copy_is_refused_unreadable() -> None:
    unreadable = pb.AnalyseEvent(refusal=pb.Refusal(code=pb.VIDEO_UNREADABLE, detail='no stream'))
    db = FakeDb()
    db.copy_ready = True
    w = world(Script([unreadable]), video=db)
    result = await run(w)
    assert w.paths == ['video_prepared']
    assert db.copy_requests == 0  # the copy is not made again for the recipe that made it
    assert db.ledger == ('failed', 'video_unreadable')
    assert isinstance(result, JobResult)


@pytest.mark.asyncio
async def test_video_codec_with_the_copy_still_preparing_waits_for_it_and_stays_pending() -> None:
    codec = pb.AnalyseEvent(refusal=pb.Refusal(code=pb.VIDEO_CODEC, detail='prores'))
    w = world(Script([codec]))
    result = await run(w)
    assert isinstance(result, JobResult)
    assert result.result == {'waiting': 'analysis_copy'}
    assert w.db.ledger == ('pending', 'analysis_copy')


@pytest.mark.asyncio
async def test_video_codec_with_a_failed_copy_refuses_the_video_instead_of_waiting_for_it() -> None:
    """A copy row that failed (and is not yet tried again) starts no job, so nothing would ever end the wait."""
    codec = pb.AnalyseEvent(refusal=pb.Refusal(code=pb.VIDEO_CODEC, detail='prores'))
    db = FakeDb()
    db.copy_failed = True
    w = world(Script([codec]), video=db)
    result = await run(w)
    assert isinstance(result, JobResult)
    assert (result.result or {}).get('refused') == 'video_codec'
    assert db.ledger == ('failed', 'video_codec')


@pytest.mark.parametrize(
    ('engine_code', 'word'),
    [(pb.VIDEO_UNREADABLE, 'video_unreadable'), (pb.VIDEO_CODEC, 'video_codec')],
)
@pytest.mark.asyncio
async def test_after_a_failed_copy_the_video_is_refused_by_the_engines_own_word(
    engine_code: Any, word: str
) -> None:
    """The copy job started this run because it could not make the copy; a damaged file the engine called
    unreadable is refused unreadable (not asked for a copy again, not called a codec matter)."""
    refusal = pb.AnalyseEvent(
        refusal=pb.Refusal(code=engine_code, detail='qtdemux: file is invalid')
    )
    db = FakeDb()
    w = world(Script([refusal]), video=db)
    result = await run(w, copy_failed=True)
    assert isinstance(result, JobResult)
    assert (result.result or {}).get('refused') == word
    assert db.copy_requests == 0
    assert db.ledger == ('failed', word)


@pytest.mark.asyncio
async def test_a_failed_copy_does_not_stop_a_video_the_engine_now_reads() -> None:
    w = world(Script(THREE_WINDOWS))
    await run(w, copy_failed=True)
    assert w.db.ledger == ('done', None)


@pytest.mark.asyncio
async def test_a_video_with_a_ready_copy_is_read_from_the_copy_at_once() -> None:
    db = FakeDb()
    db.copy_ready = True
    w = world(Script(THREE_WINDOWS), video=db)
    await run(w)
    assert w.paths == ['video_prepared']


@pytest.mark.asyncio
async def test_the_second_crash_sends_the_video_alone_and_the_third_refuses_it() -> None:
    crash = [still_event(0.0), end_event(1, 0.0, 2.0)]
    w = world(
        Script(crash, unavailable('stopped')),
        Script(crash, unavailable('stopped')),
        Script(crash, unavailable('stopped')),
    )
    result = await run(w)
    assert [r.solo for r in w.engine.requests] == [False, False, True]
    assert w.db.ledger == ('failed', 'video_engine_failed')
    assert isinstance(result, JobResult)


@pytest.mark.asyncio
async def test_an_engine_that_never_answers_is_retried_three_times_then_the_job_fails() -> None:
    w = world(*[Script((), unavailable('down')) for _ in range(5)])
    with pytest.raises(JobFailedError) as failed:
        await run(w)
    assert failed.value.code == 'video_engine_unavailable'
    assert (
        w.sleeps.count(1.0) >= 60 + 300 + 900 - 10
    )  # the waits are 1, 5 and 15 minutes in seconds


@pytest.mark.asyncio
async def test_a_window_past_its_bound_counts_as_a_failure_with_the_video_in_flight() -> None:
    w = world(
        Script([still_event(0.0)], client.VideoEngineTimeoutError('no window')),
        Script(THREE_WINDOWS),
    )
    await run(w)
    assert w.db.ledger == ('done', None)
    assert sorted(w.db.frames) == [0.0, 1.0, 2.0, 3.0, 4.0]


@pytest.mark.asyncio
async def test_a_draining_engine_is_waited_out_without_counting_a_failure() -> None:
    drain = unavailable('the engine is draining; resume at 2.0 s', resume_at_s=2.0)
    w = world(Script([still_event(0.0), end_event(1, 0.0, 2.0)], drain), Script(THREE_WINDOWS[3:]))
    await run(w)
    assert w.db.ledger == ('done', None)
    assert [r.start_s for r in w.engine.requests] == [0.0, 2.0]


@pytest.mark.asyncio
async def test_a_full_waiting_line_is_waited_for_not_counted() -> None:
    w = world(Script((), client.VideoEngineBusyError('full')), Script(THREE_WINDOWS))
    await run(w)
    assert w.db.ledger == ('done', None)
    assert w.sleeps[0] == 1.0
    assert sum(w.sleeps) == pytest.approx(30.0, abs=1.5)


@pytest.mark.asyncio
async def test_a_video_still_in_the_engine_from_an_earlier_call_is_cancelled_and_restarted() -> (
    None
):
    """The job holds the video's exclusive claim, so a call the engine still holds for it is a stale one (a
    worker that was restarted): cancel it and start again at once, with no failure counted."""
    w = world(
        Script((), client.VideoEngineAlreadyRunningError('video x is already in the engine')),
        Script(THREE_WINDOWS),
    )
    result = await run(w)
    assert w.db.ledger == ('done', None)
    assert isinstance(result, JobResult)
    assert w.engine.cancelled == [to_wire(IMAGE_ID)]
    assert len(w.engine.requests) == 2
    assert sum(w.sleeps) < 10.0


@pytest.mark.asyncio
async def test_a_stale_call_that_the_engine_never_lets_go_of_ends_in_the_failure_backoff() -> None:
    stale = client.VideoEngineAlreadyRunningError('video x is already in the engine')
    w = world(*[Script((), stale) for _ in range(40)])
    with pytest.raises(JobFailedError) as failed:
        await run(w)
    assert failed.value.code == 'video_engine_unavailable'
    assert 'already in the engine' in str(failed.value)
    assert len(w.engine.cancelled) == len(w.engine.requests)


@pytest.mark.asyncio
async def test_a_request_the_engine_rejects_fails_the_job_at_once() -> None:
    w = world(Script((), client.VideoEngineRejectedError('path is not under a media mount')))
    with pytest.raises(JobFailedError) as failed:
        await run(w)
    assert failed.value.code == 'video_engine_rejected'


@pytest.mark.asyncio
async def test_no_engine_ready_waits_with_the_backoff() -> None:
    w = world(Script(THREE_WINDOWS))
    w.engine.set_status(pb.EngineStatus(ready=False, not_ready_reason='building engines'))
    ctx = FakeCtx()
    ctx.slice_after = 0
    result = await run(w, ctx)
    assert isinstance(result, Yield)
    assert w.engine.requests == []


@pytest.mark.asyncio
async def test_a_pause_cancels_the_stream_after_the_window_and_the_next_delivery_resumes() -> None:
    w = world(Script(THREE_WINDOWS), Script([still_event(4.0), end_event(1, 4.0, 90.0, done=True)]))
    ctx = FakeCtx()
    ctx.pause_after = 2
    result = await run(w, ctx)
    assert isinstance(result, Paused)
    assert w.engine.cancelled == [analyse_job.to_wire(w.db.video.image_id)]
    assert w.db.video.analysed_to_s == 4.0
    again = await run(w, FakeCtx(ctx.checkpoints[-1]))
    assert isinstance(again, JobResult)
    assert [r.start_s for r in w.engine.requests] == [0.0, 4.0]
    assert w.db.ledger == ('done', None)


@pytest.mark.asyncio
async def test_the_end_of_the_slice_yields_at_a_window_boundary() -> None:
    w = world(Script(THREE_WINDOWS))
    ctx = FakeCtx()
    ctx.slice_after = 1
    assert isinstance(await run(w, ctx), Yield)
    assert w.db.windows == 1


@pytest.mark.asyncio
async def test_a_cancel_stops_at_the_boundary_and_leaves_the_ledger_alone() -> None:
    w = world(Script(THREE_WINDOWS))
    ctx = FakeCtx()
    ctx.cancel_after = 1
    result = await run(w, ctx)
    assert isinstance(result, JobResult)
    assert result.result == {'cancelled': True}
    assert w.db.ledger is None


@pytest.mark.asyncio
async def test_a_video_in_the_trash_is_skipped() -> None:
    w = world(video=FakeDb(facts(trashed=True)))
    result = await run(w)
    assert isinstance(result, JobResult)
    assert w.engine.requests == []


@pytest.mark.asyncio
async def test_the_ended_tracks_are_stored_with_the_registry_spelling_of_their_class() -> None:
    w = world(
        Script([still_event(0.0), end_event(1, 0.0, 90.0, done=True, tracks=[ended(1, 'car')])])
    )
    await run(w)
    assert w.db.tracks[1].class_name == 'Car'


def test_the_failure_counts_survive_in_the_checkpoint() -> None:
    state = analyse_job.State.load({'in_flight_failures': 2, 'route': 'video_prepared'})
    assert (state.in_flight_failures, state.route) == (2, 'video_prepared')
    assert analyse_job.State.load(state.wire()).wire() == state.wire()


@pytest.mark.asyncio
async def test_a_read_of_the_analysis_copy_asks_the_engine_for_no_rotation() -> None:
    db = FakeDb(facts(rotation_deg=90))
    db.copy_ready = True
    w = world(Script(THREE_WINDOWS), video=db)
    await run(w)
    assert [r.rotation_deg for r in w.engine.requests] == [0]
    w2 = world(Script(THREE_WINDOWS), video=FakeDb(facts(rotation_deg=90)))
    await run(w2)
    assert [r.rotation_deg for r in w2.engine.requests] == [90]


@pytest.mark.asyncio
async def test_the_result_names_the_media_seconds_the_jobs_page_rates_by() -> None:
    w = world(Script(THREE_WINDOWS))
    result = await run(w)
    assert isinstance(result, JobResult)
    assert result.result is not None
    assert result.result['media_s'] == 90.0


@pytest.fixture
def no_database(monkeypatch: pytest.MonkeyPatch) -> None:
    """The transaction the follow-ups are written in, for a test that fakes the start itself."""

    @contextlib.asynccontextmanager
    async def session() -> Any:
        yield object()

    @contextlib.asynccontextmanager
    async def tx(_session: Any, _project: uuid.UUID) -> Any:
        yield

    monkeypatch.setattr(analyse_ports, 'async_session_factory', lambda: session)
    monkeypatch.setattr(analyse_ports, 'project_tx', tx)


class _Starts:
    """Records what the follow-up start helper was asked, and answers busy for the kinds it is told."""

    def __init__(self, busy: frozenset[str] = frozenset()) -> None:
        self.busy = busy
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    async def __call__(self, project: uuid.UUID | None, kind: str, key: str, **fields: Any) -> bool:
        self.calls.append((kind, key, fields))
        return kind not in self.busy


PROJECT = uuid.UUID(int=1)
IMAGE = uuid.UUID(int=2)


@pytest.mark.asyncio
@pytest.mark.usefixtures('no_database')
async def test_a_second_run_of_one_video_at_one_version_queues_its_own_follow_ups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    starts = _Starts()
    monkeypatch.setattr(analyse_ports, 'start_job_or_busy', starts)
    first, second = uuid.UUID(int=10), uuid.UUID(int=11)
    await analyse_ports._follow_ups(PROJECT, IMAGE, first)
    await analyse_ports._follow_ups(PROJECT, IMAGE, second)
    keys = [key for _kind, key, _fields in starts.calls]
    assert len(keys) == len(set(keys))
    assert all(str(first) in k for k in keys[: len(keys) // 2])
    assert all(str(second) in k for k in keys[len(keys) // 2 :])


@pytest.mark.asyncio
@pytest.mark.usefixtures('no_database')
async def test_the_storyboard_follows_the_analysis_with_the_same_scope_as_the_daily_catch_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    starts = _Starts()
    monkeypatch.setattr(analyse_ports, 'start_job_or_busy', starts)
    answer = await analyse_ports._follow_ups(PROJECT, IMAGE, uuid.UUID(int=10))
    assert storyboard_job.KIND in answer['queued']
    by_kind = {kind: fields for kind, _key, fields in starts.calls}
    assert by_kind[storyboard_job.KIND]['params'] == {'image_id': to_wire(IMAGE)}
    assert KINDS[storyboard_job.KIND].exclusive_scope == 'image_id'
    assert by_kind[storyboard_job.KIND]['parent_job_id'] == uuid.UUID(int=10)


@pytest.mark.asyncio
@pytest.mark.usefixtures('no_database')
async def test_the_prompt_job_follows_the_analysis_only_when_the_choice_runs_prompts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plan 13 section 4.7 (card VC8): SAM 3 on a video's stills is a follow-up job, queued only for a choice with
    ``open_vocab``; a choice without it queues no job of the kind."""
    starts = _Starts()
    monkeypatch.setattr(analyse_ports, 'start_job_or_busy', starts)
    plain = await analyse_ports._follow_ups(PROJECT, IMAGE, uuid.UUID(int=10))
    assert analyse_ports.PROMPT_KIND not in plain['queued']
    assert analyse_ports.PROMPT_KIND not in [kind for kind, _key, _fields in starts.calls]
    asked = await analyse_ports._follow_ups(PROJECT, IMAGE, uuid.UUID(int=11), prompts=True)
    assert analyse_ports.PROMPT_KIND in asked['queued']
    by_kind = {kind: fields for kind, _key, fields in starts.calls}
    assert by_kind[analyse_ports.PROMPT_KIND]['params'] == {'image_id': to_wire(IMAGE)}
    assert KINDS[analyse_ports.PROMPT_KIND].exclusive_scope == 'image_id'
    assert KINDS[analyse_ports.PROMPT_KIND].queue == 'open_vocab'


@pytest.mark.asyncio
@pytest.mark.usefixtures('no_database')
async def test_a_refused_video_is_not_followed_by_the_prompt_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    starts = _Starts()
    monkeypatch.setattr(analyse_ports, 'start_job_or_busy', starts)
    answer = await analyse_ports._follow_ups(
        PROJECT, IMAGE, uuid.UUID(int=10), analysed=False, prompts=True
    )
    assert answer['queued'] == ['library_video_captions']


@pytest.mark.asyncio
@pytest.mark.usefixtures('no_database')
async def test_a_follow_up_met_by_a_live_job_is_named_busy_and_any_other_refusal_is_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    starts = _Starts(busy=frozenset({storyboard_job.KIND}))
    monkeypatch.setattr(analyse_ports, 'start_job_or_busy', starts)
    answer = await analyse_ports._follow_ups(PROJECT, IMAGE, uuid.UUID(int=10))
    assert answer['busy'] == [storyboard_job.KIND]
    assert storyboard_job.KIND not in answer['queued']

    async def refuse(*_a: object, **_k: object) -> bool:
        raise RuntimeError('rejected')

    monkeypatch.setattr(analyse_ports, 'start_job_or_busy', refuse)
    with pytest.raises(RuntimeError):
        await analyse_ports._follow_ups(PROJECT, IMAGE, uuid.UUID(int=10))


@pytest.mark.asyncio
@pytest.mark.usefixtures('no_database')
async def test_a_refused_video_is_followed_by_its_captions_job_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The embedded subtitle streams of a video the engine cannot read (the six Sintel ``mov_text`` clips of the
    ch14 gate, refused ``video_codec``) were never read: the captions job was queued only after a finished
    analysis. A refusal queues the job that reads the file, not the ones that read the analysis."""
    starts = _Starts()
    monkeypatch.setattr(analyse_ports, 'start_job_or_busy', starts)
    answer = await analyse_ports._follow_ups(PROJECT, IMAGE, uuid.UUID(int=10), analysed=False)
    assert answer['queued'] == ['library_video_captions']
    assert [kind for kind, _key, _fields in starts.calls] == ['library_video_captions']


class _Session:
    def __init__(self) -> None:
        self.ledger: list[Any] = []

    def session(self) -> Any:
        @contextlib.asynccontextmanager
        async def _open() -> Any:
            yield object()

        return _open()


async def _finish(monkeypatch: pytest.MonkeyPatch, *, faces: bool) -> list[Any]:
    ctx = _Session()

    async def analyser(_session: Any, *_a: Any) -> int:
        return 5

    async def no_finish(*_a: Any, **_k: Any) -> None:
        return None

    async def record(_session: Any, _project: Any, entries: Any) -> int:
        ctx.ledger = list(entries)
        return len(ctx.ledger)

    for name in (
        'renditions_analyser',
        'signals_analyser',
        'video_analyser',
        'face_grouping_analyser',
    ):
        monkeypatch.setattr(analyse_ports, name, analyser)
    monkeypatch.setattr(analyse_ports.repo, 'finish_video', no_finish)
    monkeypatch.setattr(analyse_ports, 'record_ledger', record)
    db = analyse_ports._Db(fake_job_context(ctx), PROJECT, IMAGE, 1, 1, object())
    await db.finish_video(42, None, None, 'gpu', faces=faces)
    return ctx.ledger


@pytest.mark.asyncio
async def test_a_finished_video_opens_its_grouping_row_when_its_faces_were_detected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = await _finish(monkeypatch, faces=True)
    states = {(e.kind, e.state) for e in ledger}
    assert ('face_detector', 'done') in states
    assert ('face_grouping', 'pending') in states


@pytest.mark.asyncio
async def test_a_finished_video_of_a_faceless_library_writes_no_grouping_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = await _finish(monkeypatch, faces=False)
    assert {(e.kind, e.state) for e in ledger} >= {('face_detector', 'skipped')}
    assert 'face_grouping' not in {e.kind for e in ledger}


TASKS_V2 = pb.EngineStatus(ready=True, slots_total=16, slots_free=3, tasks_version=2)


@pytest.mark.asyncio
async def test_a_version_2_engine_is_sent_the_default_tasks_stated_in_full() -> None:
    w = world(Script(THREE_WINDOWS))
    w.engine.set_status(TASKS_V2)
    await run(w)
    (request,) = w.engine.requests
    assert request.tasks_version == 2
    assert request.run_objects is True
    assert request.object_model == video_object_model()
    assert request.want_faces is True
    assert list(request.classes) == []


@pytest.mark.asyncio
async def test_an_engine_that_runs_a_fixed_set_is_sent_no_task_statement() -> None:
    w = world(Script(THREE_WINDOWS))  # the fake's status carries no tasks_version: version 0
    await run(w)
    (request,) = w.engine.requests
    assert (request.tasks_version, request.run_objects, request.object_model) == (0, False, '')
    assert request.want_faces is True


@pytest.mark.asyncio
async def test_a_detector_the_engine_does_not_list_ready_is_loaded_before_the_stream() -> None:
    w = world(Script(THREE_WINDOWS))
    w.engine.set_status(TASKS_V2)  # lists no model
    await run(w)
    assert w.engine.loaded == [video_object_model()]
    assert len(w.engine.requests) == 1


@pytest.mark.asyncio
async def test_a_detector_that_is_ready_is_not_loaded_again() -> None:
    w = world(Script(THREE_WINDOWS))
    w.engine.set_status(
        pb.EngineStatus(
            ready=True,
            slots_total=16,
            slots_free=3,
            tasks_version=2,
            models=[pb.ModelStatus(name=video_object_model(), engine_built=True)],
        )
    )
    await run(w)
    assert w.engine.loaded == []


@pytest.mark.asyncio
async def test_an_idle_unload_between_status_and_call_loads_the_model_and_asks_once_more() -> None:
    gone = client.VideoEngineModelNotLoadedError('model_not_loaded: yolo26_small_trt')
    w = world(Script((), gone), Script(THREE_WINDOWS))
    w.engine.set_status(TASKS_V2)
    result = await run(w)
    assert isinstance(result, JobResult)
    assert w.db.ledger == ('done', None)
    assert len(w.engine.requests) == 2
    assert (
        w.engine.loaded == [video_object_model()] * 2
    )  # before the first stream, and after the unload


@pytest.mark.asyncio
async def test_a_second_model_not_loaded_refuses_the_video_as_rejected_tasks() -> None:
    gone = client.VideoEngineModelNotLoadedError('model_not_loaded: yolo26_small_trt')
    w = world(Script((), gone), Script((), gone))
    w.engine.set_status(TASKS_V2)
    result = await run(w)
    assert w.db.ledger == ('failed', 'video_tasks_rejected')
    assert isinstance(result, JobResult)
    assert result.result is not None
    assert result.result['refused'] == 'video_tasks_rejected'
    assert w.refused_follow_ups_made == 0, 'a refusal of the tasks never read the file'
    assert w.db.windows == 0


@pytest.mark.asyncio
async def test_an_unloaded_face_model_is_loaded_and_the_video_finishes() -> None:
    """The engine names any model it holds unloaded, not only the detector."""
    gone = client.VideoEngineModelNotLoadedError('model_not_loaded: scrfd_10g_bnkps_uint8')
    w = world(Script((), gone), Script(THREE_WINDOWS))
    w.engine.set_status(TASKS_V2)
    await run(w)
    assert w.db.ledger == ('done', None)
    assert w.prepared == [[video_object_model()], ['scrfd_10g_bnkps_uint8']]
    assert w.engine.loaded == [video_object_model()], (
        'the detector load is the one before the stream'
    )


@pytest.mark.asyncio
async def test_each_unloaded_model_is_loaded_once_and_a_second_refusal_of_one_is_the_refusal() -> (
    None
):
    face = client.VideoEngineModelNotLoadedError('model_not_loaded: scrfd_10g_bnkps_uint8')
    detector = client.VideoEngineModelNotLoadedError('model_not_loaded: yolo26_small_trt')
    w = world(Script((), face), Script((), detector), Script((), face))
    w.engine.set_status(TASKS_V2)
    await run(w)
    assert w.db.ledger == ('failed', 'video_tasks_rejected')
    model = video_object_model()
    assert w.prepared == [[model], ['scrfd_10g_bnkps_uint8'], [model]], (
        'each detector load is made room for first'
    )
    assert w.engine.loaded == [video_object_model()] * 2


def _unloaded_engine(reason: str) -> pb.EngineStatus:
    return pb.EngineStatus(
        ready=False,
        not_ready_reason=reason,
        slots_total=16,
        slots_free=3,
        tasks_version=2,
        models=[
            pb.ModelStatus(name=video_object_model(), engine_built=True),
            pb.ModelStatus(name='scrfd_10g_bnkps_uint8', engine_built=False),
            pb.ModelStatus(name='pe_crop_encoder', engine_built=False),
        ],
    )


@pytest.mark.asyncio
async def test_an_engine_whose_models_were_unloaded_has_them_loaded_and_takes_the_video() -> None:
    w = world(Script(THREE_WINDOWS))
    w.engine.set_status(_unloaded_engine('model scrfd_10g_bnkps_uint8 is not loaded'))
    w.engine.ready_once_prepared = TASKS_V2
    ctx = FakeCtx()
    ctx.slice_after = 0
    await run(w, ctx)
    assert w.prepared[0] == ['scrfd_10g_bnkps_uint8', 'pe_crop_encoder']
    assert w.kept[0] == [video_object_model()], 'what the engine holds stays for this video'
    assert len(w.engine.requests) == 1


def test_an_engine_that_only_has_models_to_load_counts_as_room_for_videos() -> None:
    unloaded = client.ReplicaStatus('a', _unloaded_engine('model pe_crop_encoder is not loaded'))
    broken = client.ReplicaStatus('b', _unloaded_engine('model pe_crop_encoder did not load: no'))
    draining = client.ReplicaStatus('c', _unloaded_engine('the engine is draining'))
    assert dispatch.capacity([unloaded]) == 16 + dispatch.WAITING_ROOM
    assert dispatch.capacity([broken, draining]) == 0


@pytest.mark.asyncio
async def test_a_model_the_card_cannot_hold_now_is_the_engine_being_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def full(models: Any, *, keep: Any = ()) -> list[str]:
        raise EngineControlError('engine load: the card is full', status='RESOURCE_EXHAUSTED')

    monkeypatch.setattr(residency, 'prepare', full)
    with pytest.raises(client.VideoEngineUnavailableError, match='the card is full'):
        await analyse_ports.prepare_models(['scrfd_10g_bnkps_uint8'])


@pytest.mark.asyncio
async def test_a_refused_task_statement_is_a_refusal_not_a_failed_job() -> None:
    refused = client.VideoEngineTasksRejectedError(
        'too_many_detectors: yolo11_x would be detector 9'
    )
    w = world(Script((), refused))
    w.engine.set_status(TASKS_V2)
    await run(w)
    assert w.db.ledger == ('failed', 'video_tasks_rejected')


@pytest.mark.asyncio
async def test_any_other_refusal_of_the_request_still_fails_the_job() -> None:
    w = world(Script((), client.VideoEngineRejectedError('start_s is past the end')))
    with pytest.raises(JobFailedError):
        await run(w)


def test_the_default_object_model_is_the_one_the_rust_engine_defaults_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv('OP_VIDEO_OBJECT_MODEL', raising=False)
    settings = Path(__file__).parents[2] / 'engine/crates/frame_engine/src/video/settings.rs'
    found = re.search(r'const DEFAULT_OBJECT_MODEL: &str = "([^"]+)";', settings.read_text())
    assert found is not None
    assert video_object_model() == found.group(1)


def test_the_deployments_object_model_variable_names_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_VIDEO_OBJECT_MODEL', 'yolo11_other')
    assert video_object_model() == 'yolo11_other'


class _AwayBroker:
    """The jobs service over a fake transaction, with a message broker that refuses every message."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.inserted: list[tuple[str, int]] = []
        """``(kind, number of the transaction it was inserted in)``."""
        self.refused: list[tuple[str, bool]] = []
        """``(kind, whether a transaction was still open when the message was tried)``."""
        self.transactions = 0
        self.open = False

        @contextlib.asynccontextmanager
        async def session() -> Any:
            yield SimpleNamespace(run_sync=self._run_sync)

        @contextlib.asynccontextmanager
        async def tx(_session: Any, _project: uuid.UUID) -> Any:
            self.transactions += 1
            self.open = True
            try:
                yield
            finally:
                self.open = False

        async def insert(_session: Any, kind: str, _project: Any, **_fields: Any) -> Any:
            self.inserted.append((kind, self.transactions))
            job: Any = SimpleNamespace(id=uuid.uuid4(), kind=kind)
            return jobs_service.StartResult(job, True)

        def dispatch_message(kind: str, _job_id: uuid.UUID) -> None:
            self.refused.append((kind, self.open))
            raise task_queue.QueueUnavailableError('the broker does not answer')

        for module in (analyse_ports, runner):
            monkeypatch.setattr(module, 'async_session_factory', lambda: session)
        for module in (analyse_ports, jobs_service):
            monkeypatch.setattr(module, 'project_tx', tx, raising=False)
        monkeypatch.setattr(jobs_service, '_insert', insert)
        monkeypatch.setattr(jobs_service, 'wake', lambda _project: None)
        monkeypatch.setattr(jobs_service.dispatching, 'dispatch', dispatch_message)

    async def _run_sync(self, _fn: Any) -> None:
        return None


@pytest.mark.asyncio
async def test_a_broker_that_is_away_leaves_the_follow_up_jobs_queued_and_the_analysis_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = _AwayBroker(monkeypatch)
    w = world(Script(THREE_WINDOWS))
    ports = dataclasses.replace(
        w.ports(),
        follow_ups=lambda analysed: analyse_ports._follow_ups(
            PROJECT, IMAGE, uuid.UUID(int=10), analysed=analysed
        ),
    )

    result = await analyse_job.analyse(FakeCtx(), ports, priority='backlog', copy_failed=False)

    assert isinstance(result, JobResult)
    assert result.result is not None
    queued = result.result['follow_ups']['queued']
    assert {storyboard_job.KIND, 'library_video_captions'} <= set(queued)
    assert [kind for kind, _tx in broker.inserted] == queued
    assert len({tx for _kind, tx in broker.inserted}) == 1, 'all in one transaction'
    assert broker.refused == [(kind, False) for kind in queued], 'sent only after the commit'
