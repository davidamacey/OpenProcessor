"""The analysis job runs the choice of its video (plan 13, card VC6): the run's first window carries the reset and the
record, a refusal before it deletes nothing, classes reach the engine in the detector's own labels, an engine that
cannot run the tasks is a refusal, and a run with ``embed_frame`` off stores no frame vector. Fakes only (no
database, no engine, no GPU)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from _switch_sets import faces_switch
from _video_analyse_fakes import (
    FACTS,
    FakeCtx,
    FakeDb,
    FakeEngine,
    Script,
    World,
    analysis,
    end_event,
    facts,
    still_event,
    unavailable,
)

from src.clients import video_engine as client
from src.clients._video_engine_pb import video_engine_v1_pb2 as pb
from src.domain.job_failure import JobFailedError
from src.domain.video_choice import resolve_video_choice, stored_video_choice, stored_video_form
from src.services.library.video import analyse_job
from src.services.library.video.analyse_choice import (
    ChoiceInputs,
    Refusal,
    RunChoice,
    plan_for,
    resolve_run,
)
from src.tasks.runtime.context import JobResult


async def run(w: World, ctx: FakeCtx | None = None) -> object:
    return await analyse_job.analyse(ctx or FakeCtx(), w.ports(), priority='backlog')


def world(*scripts: Script) -> World:
    return World(FakeEngine(scripts), FakeDb())


ONE_WINDOW = [still_event(0.0), still_event(2.0), end_event(1, 0.0, 90.0, done=True)]
V2 = pb.EngineStatus(ready=True, slots_total=16, slots_free=3, tasks_version=2)
READY = pb.ModelStatus(name='yolo26_small_trt', engine_built=True)


def _library(**kw: Any) -> Any:
    return resolve_video_choice(allowed=faces_switch(True), facts=FACTS, **kw)


def _db(video: Any, library: Any = None) -> FakeDb:
    db = FakeDb(video)
    db.inputs = ChoiceInputs(
        library or stored_video_choice(None, allowed=faces_switch(True), on=faces_switch(True)),
        faces_switch(True),
        FACTS,
    )
    return db


def _flagged(**kw: Any) -> Any:
    """A video analysed once, flagged to start again."""
    return facts(
        analysed_to_s=90.0,
        analysed_at='then',
        reanalyse_from_zero=True,
        analysed_stages=['detect', 'faces', 'embed_frame', 'ocr'],
        **kw,
    )


def _old_frames(db: FakeDb) -> None:
    from src.db.repos.video_frames import FrameWrite

    for t in (0.0, 10.0):
        db.frames[t] = FrameWrite(t, 0, 1.0, None, f'stills/old_{t}.jpg', [1.0, 0.0], [], [])


@pytest.mark.asyncio
async def test_the_first_window_of_a_flagged_run_carries_the_reset_and_the_record() -> None:
    db = _db(_flagged())
    _old_frames(db)
    w = World(FakeEngine([Script(ONE_WINDOW)]), db)
    w.engine.set_status(V2)
    await run(w)
    (start,) = [s for s in db.starts if s is not None]
    assert start.reset is True
    assert start.choice['models'] == {'object': 'yolo26_small_trt'}
    assert start.stages == ['detect', 'embed_frame', 'faces', 'ocr']
    assert db.resets == 1
    assert db.resumes == [True]
    assert 'stills/old_10.0.jpg' in w.blobs.deleted, 'the dropped still files go after the commit'
    assert db.video.reanalyse_from_zero is False


@pytest.mark.asyncio
async def test_a_confirmed_loss_is_run_and_its_first_window_resets() -> None:
    """The request confirmed that the detector is replaced: the job runs, and its first window drops the old."""
    facts_with_plates = replace(FACTS, detectors={**FACTS.detectors, 'plate_det': ('plate',)})
    ask = resolve_video_choice(
        preset='full', detector='plate_det', allowed=faces_switch(True), facts=facts_with_plates
    )
    db = _db(_flagged(confirmed_losses=[['detector_replaced', 'detect']]), ask)
    db.inputs = ChoiceInputs(ask, faces_switch(True), facts_with_plates)
    _old_frames(db)
    w = World(FakeEngine([Script(ONE_WINDOW)]), db)
    w.engine.set_status(V2)
    result = await run(w)
    assert isinstance(result, JobResult)
    assert db.ledger == ('done', None)
    assert [s.reset for s in db.starts if s is not None] == [True]
    assert w.engine.requests[0].object_model == 'plate_det'


@pytest.mark.asyncio
async def test_a_flagged_run_starts_at_zero_with_what_survives_its_reset_not_with_the_old_numbers() -> (
    None
):
    db = _db(_flagged())
    w = World(FakeEngine([Script(ONE_WINDOW)]), db)
    w.engine.set_status(V2)
    await run(w)
    assert w.engine.requests[0].start_s == 0.0
    assert db.resumes == [True]


@pytest.mark.asyncio
async def test_a_run_already_started_resumes_and_resets_nothing() -> None:
    inputs = ChoiceInputs(
        stored_video_choice(None, allowed=faces_switch(True), on=faces_switch(True)),
        faces_switch(True),
        FACTS,
    )
    first = plan_for(inputs, facts())
    assert isinstance(first, RunChoice)
    midway = facts(
        analysed_to_s=60.0,
        analysed_stages=sorted(first.choice.stages),
        analysed_choice=first.record,
        sample_every_s=2.0,
    )
    db = _db(midway)
    w = World(FakeEngine([Script([still_event(60.0), end_event(1, 60.0, 90.0, done=True)])]), db)
    w.engine.set_status(V2)
    await run(w)
    assert w.engine.requests[0].start_s == 60.0
    assert db.starts == [None]
    assert db.resets == 0
    assert db.resumes == [False]


@pytest.mark.asyncio
async def test_a_refused_choice_deletes_nothing_and_queues_no_follow_up_job() -> None:
    gone = ChoiceInputs(
        stored_video_choice(None, allowed=faces_switch(True), on=faces_switch(True)),
        faces_switch(True),
        replace(FACTS, detectors={}),
    )
    db = _db(_flagged(), None)
    db.video = replace(
        db.video, analysed_stages=['embed_frame', 'ocr']
    )  # no detector stored: the ask needs one
    _old_frames(db)
    db.inputs = gone
    refusal = await resolve_run(db, db.video)
    assert refusal == Refusal('model_missing')
    result = await analyse_job.refuse_choice(db, db.video, refusal.code)
    assert isinstance(result, JobResult)
    assert db.ledger == ('failed', 'model_missing')
    assert sorted(db.frames) == [0.0, 10.0], 'nothing stored was touched'
    assert db.resets == 0


@pytest.mark.asyncio
async def test_a_stored_detector_that_is_gone_would_be_dropped_so_the_run_is_refused() -> None:
    gone = ChoiceInputs(
        stored_video_choice(None, allowed=faces_switch(True), on=faces_switch(True)),
        faces_switch(True),
        replace(FACTS, detectors={}),
    )
    db = _db(_flagged())
    db.inputs = gone
    assert await resolve_run(db, db.video) == Refusal('would_drop_outputs')


@pytest.mark.asyncio
async def test_a_refusal_of_the_engine_keeps_what_it_was_made_under() -> None:
    gone = client.VideoEngineModelNotLoadedError('model_not_loaded: yolo26_small_trt')
    db = _db(facts())
    w = World(FakeEngine([Script((), gone), Script((), gone)]), db)
    w.engine.set_status(V2)
    await run(w)
    assert db.ledger == ('failed', 'video_tasks_rejected')
    plan = w.run_plan()
    assert (
        db.refusal_basis == f'{plan.basis}:{client.engine_fingerprint(await w.engine.statuses())}'
    )


@pytest.mark.asyncio
async def test_a_model_the_engine_cannot_read_is_the_models_fault_not_the_tasks() -> None:
    unreadable = client.VideoEngineTasksRejectedError(
        'object_model_unreadable: yolo26_small_trt has no readable manifest'
    )
    db = _db(facts())
    w = World(FakeEngine([Script((), unreadable), Script((), unreadable)]), db)
    w.engine.set_status(V2)
    await run(w)
    assert db.ledger == ('failed', 'model_missing')


@pytest.mark.asyncio
async def test_a_crop_encoder_the_engine_cannot_read_is_the_models_fault_not_the_tasks() -> None:
    unreadable = client.VideoEngineTasksRejectedError(
        'crop_encoder_unreadable: crop_encoder `pe_crop_encoder`: no folder'
    )
    db = _db(facts())
    w = World(FakeEngine([Script((), unreadable), Script((), unreadable)]), db)
    w.engine.set_status(V2)
    await run(w)
    assert db.ledger == ('failed', 'model_missing')


@pytest.mark.asyncio
async def test_the_request_the_job_sends_names_the_ports_crop_encoder() -> None:
    w = World(FakeEngine([Script(ONE_WINDOW)]), _db(facts()), crop_encoder='pe_crop_encoder')
    w.engine.set_status(V2)
    await run(w)
    assert [r.crop_encoder for r in w.engine.requests] == ['pe_crop_encoder']


@pytest.mark.asyncio
async def test_a_crop_encoder_the_engine_does_not_hold_loaded_refuses_the_video_not_vector_less() -> (
    None
):
    gone = client.VideoEngineModelNotLoadedError('model_not_loaded: pe_crop_encoder')
    db = _db(facts())
    w = World(FakeEngine([Script((), gone), Script((), gone)]), db, crop_encoder='pe_crop_encoder')
    w.engine.set_status(V2)
    await run(w)
    assert db.ledger == ('failed', 'video_tasks_rejected')


@pytest.mark.asyncio
async def test_a_checkpoint_of_the_old_run_is_not_resumed_when_a_re_analysis_was_asked_meanwhile() -> (
    None
):
    db = _db(_flagged())
    w = World(FakeEngine([Script(ONE_WINDOW)]), db)
    w.engine.set_status(V2)
    old = {'poster': {'t_s': 1.0, 'quality': 99.0, 'key': 'stills/old_poster.jpg', 'face': False}}
    await run(w, FakeCtx(resume_from=old))
    assert db.resumes == [True]
    assert db.finished is not None
    assert db.finished[0] != 1.0  # the poster is a still of the new run, not the old run's carry


@pytest.mark.asyncio
async def test_an_engine_that_fails_before_the_first_window_leaves_the_stored_outputs_alone() -> (
    None
):
    db = _db(_flagged())
    _old_frames(db)
    w = World(FakeEngine([Script((), unavailable())] * 4), db)
    w.engine.set_status(V2)
    with pytest.raises(JobFailedError):
        await run(w, FakeCtx())
    assert sorted(db.frames) == [0.0, 10.0]
    assert db.resets == 0
    assert db.video.reanalyse_from_zero is True


@pytest.mark.asyncio
async def test_classes_go_to_the_engine_as_the_detectors_own_labels() -> None:
    db = _db(facts(), _library(preset='full', classes=['traffic_light']))
    w = World(FakeEngine([Script(ONE_WINDOW)]), db)
    w.engine.set_status(V2)
    await run(w)
    assert list(w.engine.requests[0].classes) == ['traffic light']


@pytest.mark.asyncio
async def test_a_choice_with_no_detector_is_stated_without_objects() -> None:
    db = _db(facts(), _library(preset='find_in_videos'))
    w = World(FakeEngine([Script(ONE_WINDOW)]), db)
    w.engine.set_status(V2)
    await run(w)
    request = w.engine.requests[0]
    assert (request.run_objects, request.object_model) == (False, '')


@pytest.mark.asyncio
async def test_only_a_version_zero_engine_ready_refuses_a_choice_it_cannot_run() -> None:
    db = _db(facts(), _library(preset='find_in_videos'))
    w = World(FakeEngine([]), db)  # the fake's status says tasks_version 0
    result = await run(w)
    assert db.ledger == ('failed', 'video_engine_lacks_tasks')
    assert isinstance(result, JobResult)
    assert w.refused_follow_ups_made == 0
    assert w.engine.requests == []


@pytest.mark.asyncio
async def test_a_version_zero_engine_runs_the_default_choice_as_before() -> None:
    w = world(Script(ONE_WINDOW))
    await run(w)
    assert w.db.ledger == ('done', None)


def test_a_replica_that_runs_a_fixed_set_is_picked_only_for_the_fixed_set() -> None:
    old = client.ReplicaStatus('a:1', pb.EngineStatus(ready=True, slots_free=5))
    new = client.ReplicaStatus('b:1', pb.EngineStatus(ready=True, slots_free=1, tasks_version=2))
    assert analyse_job.pick_replica([old, new], stated=False)[0] == 'a:1'
    assert analyse_job.pick_replica([old, new], stated=True)[0] == 'b:1'
    with pytest.raises(analyse_job.LacksTasksError):
        analyse_job.pick_replica([old], stated=True)
    with pytest.raises(client.VideoEngineUnavailableError):
        analyse_job.pick_replica([], stated=True)


@pytest.mark.asyncio
async def test_an_ocr_only_run_stores_no_frame_vector_and_finishes() -> None:
    db = _db(facts(), _library(stages=['ocr']))
    w = World(FakeEngine([Script(ONE_WINDOW)]), db)
    w.engine.set_status(V2)
    w.analyses = {t: analysis(t, no_vector=True) for t in (0.0, 2.0)}
    result = await run(w)
    assert isinstance(result, JobResult)
    assert db.ledger == ('done', None)
    assert all(frame.vector is None for frame in db.frames.values())
    assert db.faces_finished is False
    assert all(frame.motion is None for frame in db.frames.values())


@pytest.mark.asyncio
async def test_the_face_row_of_a_run_without_faces_is_stage_off() -> None:
    from src.services.library.video.analyse_ports import face_ledger_entry

    assert face_ledger_entry(1, 2, faces=False).reason == 'stage_off'
    assert face_ledger_entry(1, 2, faces=True).reason is None


@pytest.mark.asyncio
async def test_the_record_of_a_run_is_the_choice_as_a_library_stores_it() -> None:
    inputs = ChoiceInputs(_library(preset='full', classes=['person']), faces_switch(True), FACTS)
    plan = plan_for(inputs, facts())
    assert isinstance(plan, RunChoice)
    assert plan.record == {
        **stored_video_form(plan.choice),
        'models': {'object': 'yolo26_small_trt'},
    }
