"""The video engine client (``src/clients/video_engine.py``) against a fake engine on a Unix socket:
status, a recorded stream, cancel, the failure codes and the per-event wait bound."""

from __future__ import annotations

import asyncio
from contextlib import aclosing
from typing import TYPE_CHECKING

import pytest
from _video_engine_fake import Script, refusal, serving, still, window_end
from grpc import StatusCode

from src.clients import video_engine as client
from src.clients._video_engine_pb import video_engine_v1_pb2 as pb


if TYPE_CHECKING:
    from pathlib import Path

REQUEST = pb.AnalyseRequest(video_ref='abc', path='/media/a.mp4', duration_s=120.0)
WAIT_S = 2.0


async def _collect(
    engine: client.VideoEngineClient, url: str, wait_s: float = WAIT_S
) -> list[pb.AnalyseEvent]:
    async with aclosing(engine.analyse(url, REQUEST, event_wait_s=wait_s)) as events:
        return [event async for event in events]


@pytest.mark.asyncio
async def test_status_lists_every_engine_and_names_the_one_that_did_not_answer(
    socket_dir: Path,
) -> None:
    async with serving(Script(), socket_dir / 'a.sock') as up:
        engine = client.VideoEngineClient((up, f'unix:{socket_dir / "gone.sock"}'))
        try:
            first, second = await engine.statuses()
        finally:
            await engine.close()
    assert first.status is not None
    assert (first.url, first.usable, first.status.slots_free) == (up, True, 3)
    assert (second.status, second.usable, second.reason != '') == (None, False, True)


@pytest.mark.asyncio
async def test_a_recorded_stream_arrives_in_order_with_the_request_the_engine_saw(
    socket_dir: Path,
) -> None:
    script = Script(
        events=[
            still(0.0, b'one'),
            still(1.0, b'two'),
            window_end(1, 0.0, 2.0),
            window_end(2, 2.0, 120.0, done=True),
        ]
    )
    async with serving(script, socket_dir / 'a.sock') as url:
        engine = client.VideoEngineClient((url,))
        try:
            events = await _collect(engine, url)
        finally:
            await engine.close()
    assert [e.WhichOneof('event') for e in events] == ['still', 'still', 'window_end', 'window_end']
    assert [e.still.jpeg for e in events[:2]] == [b'one', b'two']
    assert events[-1].window_end.done is True
    assert [r.video_ref for r in script.requests] == ['abc']


@pytest.mark.asyncio
async def test_a_refusal_is_an_event_not_an_error(socket_dir: Path) -> None:
    script = Script(events=[refusal(pb.VIDEO_CODEC, 'no nvdec profile')])
    async with serving(script, socket_dir / 'a.sock') as url:
        engine = client.VideoEngineClient((url,))
        try:
            events = await _collect(engine, url)
        finally:
            await engine.close()
    assert events[0].refusal.code == pb.VIDEO_CODEC


@pytest.mark.asyncio
async def test_closing_the_stream_early_cancels_the_call_on_the_engine(socket_dir: Path) -> None:
    script = Script(events=[still(0.0), still(1.0)], stall_after=2)
    async with serving(script, socket_dir / 'a.sock') as url:
        engine = client.VideoEngineClient((url,))
        try:
            async with aclosing(engine.analyse(url, REQUEST, event_wait_s=WAIT_S)) as events:
                first = await anext(events)
                async with asyncio.timeout(5):
                    await script.stalled.wait()
            async with asyncio.timeout(5):
                await script.client_cancelled.wait()
        finally:
            await engine.close()
    assert first.still.t_s == 0.0


@pytest.mark.asyncio
async def test_cancel_names_the_video_and_an_unknown_one_is_not_an_error(socket_dir: Path) -> None:
    script = Script()
    async with serving(script, socket_dir / 'a.sock') as url:
        engine = client.VideoEngineClient((url,))
        try:
            await engine.cancel(url, 'abc')
            await engine.cancel(url, 'unknown')
        finally:
            await engine.close()
    assert script.cancel_calls == ['abc', 'unknown']


@pytest.mark.asyncio
async def test_a_draining_engine_says_where_to_resume(socket_dir: Path) -> None:
    script = Script(
        events=[still(0.0)],
        abort_after=1,
        abort_detail='the engine is draining; resume at 12.5 s',
    )
    async with serving(script, socket_dir / 'a.sock') as url:
        engine = client.VideoEngineClient((url,))
        try:
            with pytest.raises(client.VideoEngineUnavailableError) as raised:
                await _collect(engine, url)
        finally:
            await engine.close()
    assert raised.value.resume_at_s == 12.5
    assert raised.value.transient is True


@pytest.mark.parametrize(
    ('code', 'expected', 'transient'),
    [
        (StatusCode.RESOURCE_EXHAUSTED, client.VideoEngineBusyError, True),
        (StatusCode.ALREADY_EXISTS, client.VideoEngineAlreadyRunningError, True),
        (StatusCode.UNAVAILABLE, client.VideoEngineUnavailableError, True),
        (StatusCode.INVALID_ARGUMENT, client.VideoEngineRejectedError, False),
    ],
)
@pytest.mark.asyncio
async def test_each_failure_code_maps_to_its_error(
    socket_dir: Path, code: StatusCode, expected: type[client.VideoEngineError], transient: bool
) -> None:
    script = Script(abort_after=0, abort_code=code, abort_detail='nope')
    script.events = [still(0.0)]
    async with serving(script, socket_dir / 'a.sock') as url:
        engine = client.VideoEngineClient((url,))
        try:
            with pytest.raises(expected) as raised:
                await _collect(engine, url)
        finally:
            await engine.close()
    assert raised.value.transient is transient


@pytest.mark.asyncio
async def test_a_window_that_does_not_arrive_in_the_bound_ends_the_call(socket_dir: Path) -> None:
    script = Script(events=[still(0.0)], stall_after=1)
    async with serving(script, socket_dir / 'a.sock') as url:
        engine = client.VideoEngineClient((url,))
        try:
            with pytest.raises(client.VideoEngineTimeoutError):
                await _collect(engine, url, wait_s=0.3)
            async with asyncio.timeout(5):
                await script.client_cancelled.wait()
        finally:
            await engine.close()


@pytest.mark.asyncio
async def test_status_carries_the_task_statement_version_and_an_engine_that_did_not_answer_has_none(
    socket_dir: Path,
) -> None:
    script = Script(
        status=pb.EngineStatus(ready=True, slots_total=4, slots_free=4, tasks_version=2)
    )
    async with serving(script, socket_dir / 'a.sock') as up:
        engine = client.VideoEngineClient((up, f'unix:{socket_dir / "gone.sock"}'))
        try:
            answered, silent = await engine.statuses()
        finally:
            await engine.close()
    assert (answered.tasks_version, silent.tasks_version) == (2, 0)


@pytest.mark.parametrize('loaded', [True, False])
@pytest.mark.asyncio
async def test_load_model_names_the_model_and_says_whether_the_engine_loaded_it(
    socket_dir: Path, loaded: bool
) -> None:
    script = Script(load_reply=loaded)
    async with serving(script, socket_dir / 'a.sock') as url:
        engine = client.VideoEngineClient((url,))
        try:
            assert await engine.load_model(url, 'yolo11_extra') is loaded
        finally:
            await engine.close()
    assert script.load_requests == ['yolo11_extra']


def test_a_model_not_loaded_refusal_names_the_model() -> None:
    assert (
        client.VideoEngineModelNotLoadedError('model_not_loaded: yolo11_extra').model
        == 'yolo11_extra'
    )
    assert client.VideoEngineModelNotLoadedError('model_not_loaded').model is None


@pytest.mark.parametrize(
    ('code', 'detail', 'expected', 'transient'),
    [
        (
            StatusCode.FAILED_PRECONDITION,
            'model_not_loaded: yolo11_extra',
            client.VideoEngineModelNotLoadedError,
            True,
        ),
        (
            StatusCode.FAILED_PRECONDITION,
            'too_many_detectors: yolo11_extra would be detector 9',
            client.VideoEngineTasksRejectedError,
            False,
        ),
        (
            StatusCode.INVALID_ARGUMENT,
            'object_model_not_detect: seg is a segment model, not a detector',
            client.VideoEngineTasksRejectedError,
            False,
        ),
        (
            StatusCode.INVALID_ARGUMENT,
            'object_model_unreadable: yolo11_extra has no readable manifest',
            client.VideoEngineTasksRejectedError,
            False,
        ),
        (
            StatusCode.INVALID_ARGUMENT,
            'crop_encoder_unreadable: crop_encoder `pe_x`: no folder',
            client.VideoEngineTasksRejectedError,
            False,
        ),
        (
            StatusCode.INVALID_ARGUMENT,
            'crop_encoder_without_objects: a crop_encoder makes the vectors of object tracks',
            client.VideoEngineTasksRejectedError,
            False,
        ),
        (
            StatusCode.INVALID_ARGUMENT,
            'the request does not state its tasks: tasks_version must be 2',
            client.VideoEngineTasksRejectedError,
            False,
        ),
        (
            StatusCode.INVALID_ARGUMENT,
            'object_model_missing: run_objects needs an object_model',
            client.VideoEngineTasksRejectedError,
            False,
        ),
        (
            StatusCode.INVALID_ARGUMENT,
            'start_s is past the end of the video',
            client.VideoEngineRejectedError,
            False,
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_model_the_engine_does_not_hold_is_its_own_error_a_refused_task_statement_is_too_and_other_refusals_stay_final(
    socket_dir: Path,
    code: StatusCode,
    detail: str,
    expected: type[client.VideoEngineError],
    transient: bool,
) -> None:
    script = Script(abort_after=0, abort_code=code, abort_detail=detail)
    script.events = [still(0.0)]
    script.load_abort_code, script.load_abort_detail = code, detail
    async with serving(script, socket_dir / 'a.sock') as url:
        engine = client.VideoEngineClient((url,))
        try:
            with pytest.raises(expected) as raised:
                await _collect(engine, url)
            assert type(raised.value) is expected
            assert raised.value.transient is transient
            with pytest.raises(expected):
                await engine.load_model(url, 'yolo11_extra')
        finally:
            await engine.close()
