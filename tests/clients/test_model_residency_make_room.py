"""A load the card cannot hold: idle models are unloaded and the load is tried again.

The engine is the gRPC fake of ``tests/clients/_engine_server.py``; the policy
(``idle_unload.make_room``) is injected into the loaders as their callers inject it.
"""

from __future__ import annotations

import asyncio
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING

import grpc
import pytest
from clients._engine_server import CLIP_TEXT, DEVICE_FULL, PE_IMAGE, PE_TEXT, YOLO, Running
from prometheus_client import REGISTRY

from src.clients import model_residency
from src.clients.engine_control import EngineControl, EngineControlError, SyncEngineControl
from src.clients.model_client import ModelClient
from src.clients.model_client_manager import ModelClientManager
from src.services.models import idle_unload as rules, residency, server_status


if TYPE_CHECKING:
    from collections.abc import Collection

OCR_DET = 'paddleocr_det_trt_uint8'
OCR_REC = 'paddleocr_rec_trt_uint8'
DETECTOR = 'yolov11_small_trt_end2end'
FACE = 'scrfd_10g_bnkps_uint8'


def _resident(engine: Running, **used_s_ago: float | None) -> None:
    """Models READY on the fake card; ``used_s_ago`` sets each one's last call (None: never reported)."""
    for name, ago in used_s_ago.items():
        engine.engine.states[name] = 'READY'
        if ago is not None:
            engine.engine.last_inference[name] = int((time.time() - ago) * 1000)


def _calls(engine: Running, call: str) -> list[str]:
    return [name for made, name in engine.engine.calls if made == call]


async def _evict(wanted: str, keep: Collection[str]) -> list[str]:
    """The policy as every caller injects it, over every model that loads on demand."""
    return await residency.make_room(wanted, keep)


def _evictions(model: str) -> float:
    return REGISTRY.get_sample_value('op_model_evictions_total', {'model': model}) or 0.0


# ---------------------------------------------------------------- no make_room: as before


@pytest.mark.asyncio
async def test_a_load_that_fits_never_asks_for_room(engine: Running) -> None:
    async def no_room(wanted: str, keep: Collection[str]) -> list[str]:
        raise AssertionError('nothing was refused')

    assert await model_residency.ensure_loaded(YOLO, keep=[PE_IMAGE], make_room=no_room) is True
    assert await model_residency.load_unloaded([YOLO, CLIP_TEXT], make_room=no_room) == [CLIP_TEXT]


@pytest.mark.asyncio
async def test_make_room_chooses_nothing_by_default(engine: Running) -> None:
    assert await rules.make_room(EngineControl(), YOLO, (), (), now=time.time()) == []


def test_the_sync_control_reads_and_unloads_on_the_callers_client(engine: Running) -> None:
    engine.engine.states[YOLO] = 'READY'
    control = SyncEngineControl(ModelClientManager.get_sync_client(engine.url))

    rows = {r['name']: r['state'] for r in asyncio.run(control.index())}
    assert rows[YOLO] == 'READY'
    assert int(asyncio.run(control.statistics(YOLO))['model_stats'][0]['inference_count']) == 7
    asyncio.run(control.unload(YOLO))
    assert engine.engine.states[YOLO] == 'UNAVAILABLE'


def test_the_sync_control_names_the_engines_refusal(engine: Running) -> None:
    control = SyncEngineControl(ModelClientManager.get_sync_client(engine.url))
    with pytest.raises(EngineControlError, match='NOT_FOUND'):
        asyncio.run(control.unload('no_such_model'))


# ---------------------------------------------------------------- a full card


@pytest.mark.asyncio
async def test_a_refused_load_unloads_the_least_recently_used_idle_model_and_succeeds(
    engine: Running,
) -> None:
    _resident(engine, **{PE_IMAGE: 100.0, OCR_DET: 500.0})
    engine.engine.capacity = 2
    before = _evictions(OCR_DET)

    assert await model_residency.ensure_loaded(YOLO, make_room=_evict) is True

    assert _calls(engine, 'unload') == [OCR_DET]
    assert engine.engine.states[YOLO] == 'READY'
    assert engine.engine.states[PE_IMAGE] == 'READY'
    assert _evictions(OCR_DET) == before + 1


@pytest.mark.asyncio
async def test_models_are_unloaded_one_at_a_time_until_the_load_fits(engine: Running) -> None:
    _resident(engine, **{PE_IMAGE: 100.0, OCR_DET: 500.0, OCR_REC: 300.0})
    engine.engine.capacity = 2

    assert await model_residency.ensure_loaded(YOLO, make_room=_evict) is True

    assert _calls(engine, 'unload') == [OCR_DET, OCR_REC]
    assert len(_calls(engine, 'load')) == 3


@pytest.mark.asyncio
async def test_a_model_that_reports_no_last_use_is_a_candidate(engine: Running) -> None:
    """A model loaded by an engine that reports no last use must not be kept for ever."""
    _resident(engine, **{PE_IMAGE: None})
    engine.engine.capacity = 1
    assert await model_residency.ensure_loaded(YOLO, make_room=_evict) is True
    assert _calls(engine, 'unload') == [PE_IMAGE]


@pytest.mark.parametrize(
    ('used_s_ago', 'keep'),
    [(1000.0, (PE_IMAGE,)), (5.0, ()), (29.0, ())],
    ids=['in keep', 'busy', 'used under 30 s ago'],
)
@pytest.mark.asyncio
async def test_a_model_that_is_kept_or_not_yet_idle_is_never_unloaded(
    engine: Running, used_s_ago: float, keep: tuple[str, ...]
) -> None:
    _resident(engine, **{PE_IMAGE: used_s_ago})
    engine.engine.capacity = 1

    with pytest.raises(EngineControlError, match='unloaded: none; still short') as raised:
        await model_residency.ensure_loaded(YOLO, keep=keep, make_room=_evict)

    assert _calls(engine, 'unload') == []
    assert 'RESOURCE_EXHAUSTED' in raised.value.status
    assert (raised.value.needed_mib, raised.value.free_mib) == (1444, 1212)


@pytest.mark.asyncio
async def test_a_model_loaded_under_30_s_ago_is_never_unloaded(engine: Running) -> None:
    engine.engine.capacity = 1
    assert await model_residency.ensure_loaded(PE_IMAGE, make_room=_evict) is True

    with pytest.raises(EngineControlError, match='still short'):
        await model_residency.ensure_loaded(PE_TEXT, make_room=_evict)

    assert _calls(engine, 'unload') == []
    assert engine.engine.states[PE_IMAGE] == 'READY'


@pytest.mark.asyncio
async def test_a_model_outside_the_candidates_is_never_unloaded(engine: Running) -> None:
    _resident(engine, **{'a_promoted_project_model': 1000.0, OCR_DET: 500.0})

    freed = await rules.make_room(EngineControl(), YOLO, (), [OCR_DET], now=time.time())

    assert freed == [OCR_DET]  # the older one is not a candidate
    assert _calls(engine, 'unload') == [OCR_DET]


@pytest.mark.asyncio
async def test_the_refusal_names_what_was_unloaded(engine: Running) -> None:
    _resident(engine, **{PE_IMAGE: 100.0, OCR_DET: 500.0})
    engine.engine.capacity = 0

    with pytest.raises(EngineControlError) as raised:
        await model_residency.ensure_loaded(YOLO, make_room=_evict)

    assert DEVICE_FULL in str(raised.value)
    assert f'unloaded: {OCR_DET}, {PE_IMAGE}; still short' in str(raised.value)


@pytest.mark.asyncio
async def test_a_candidate_in_use_is_skipped_and_the_next_one_goes(engine: Running) -> None:
    _resident(engine, **{PE_IMAGE: 100.0, OCR_DET: 500.0})
    engine.engine.capacity = 2
    engine.engine.leased = {OCR_DET}

    assert await model_residency.ensure_loaded(YOLO, make_room=_evict) is True

    assert _calls(engine, 'unload') == [OCR_DET, PE_IMAGE]
    assert engine.engine.states[OCR_DET] == 'READY'


@pytest.mark.asyncio
async def test_an_unload_that_fails_for_another_reason_is_not_skipped(engine: Running) -> None:
    _resident(engine, **{PE_IMAGE: 100.0})
    engine.engine.capacity = 1
    engine.engine.unload_error[PE_IMAGE] = (grpc.StatusCode.INTERNAL, 'drain thread died')
    with pytest.raises(EngineControlError, match='drain thread died'):
        await model_residency.ensure_loaded(YOLO, make_room=_evict)


@pytest.mark.asyncio
async def test_a_failure_that_is_not_a_full_card_asks_for_no_room(engine: Running) -> None:
    _resident(engine, **{PE_IMAGE: 100.0})
    engine.engine.load_error[YOLO] = (grpc.StatusCode.INTERNAL, 'kernel area not built')
    with pytest.raises(EngineControlError, match='kernel area not built') as raised:
        await model_residency.ensure_loaded(YOLO, make_room=_evict)
    assert 'still short' not in str(raised.value)
    assert _calls(engine, 'unload') == []


@pytest.mark.asyncio
async def test_without_make_room_a_full_card_is_the_engines_refusal(engine: Running) -> None:
    _resident(engine, **{PE_IMAGE: 100.0})
    engine.engine.capacity = 1
    with pytest.raises(EngineControlError) as raised:
        await model_residency.ensure_loaded(YOLO)
    assert 'still short' not in str(raised.value)
    assert _calls(engine, 'unload') == []


@pytest.mark.parametrize('round_', range(5))
@pytest.mark.asyncio
async def test_two_callers_never_unload_each_others_fresh_load(
    engine: Running, round_: int
) -> None:
    del round_  # repeated: the two loads interleave differently
    _resident(engine, **{CLIP_TEXT: 1000.0})
    engine.engine.capacity = 1
    engine.engine.load_takes_s = 0.05

    answers = await asyncio.gather(
        model_residency.ensure_loaded(PE_IMAGE, make_room=_evict),
        model_residency.ensure_loaded(PE_TEXT, make_room=_evict),
        return_exceptions=True,
    )

    assert sorted(map(repr, _calls(engine, 'unload'))) == [repr(CLIP_TEXT)] * len(
        _calls(engine, 'unload')
    )
    loaded = [a for a in answers if a is True]
    refused = [a for a in answers if isinstance(a, EngineControlError)]
    assert (len(loaded), len(refused)) == (1, 1), answers
    assert 'RESOURCE_EXHAUSTED' in refused[0].status


@pytest.mark.asyncio
async def test_ingest_calls_that_keep_the_detector_never_unload_it_and_an_evicted_one_comes_back(
    engine: Running,
) -> None:
    _resident(engine, **{DETECTOR: 1000.0})
    engine.engine.states.update(dict.fromkeys((FACE, OCR_DET, OCR_REC), ''))
    engine.engine.capacity = 2

    # the detector stays the least recently used: only ``keep`` holds it on the card
    idle_again = int((time.time() - 100) * 1000)
    for wanted in (FACE, OCR_DET, OCR_REC, FACE, OCR_DET):
        assert await model_residency.ensure_loaded(wanted, keep=[DETECTOR], make_room=_evict)
        engine.engine.last_inference[wanted] = idle_again
    assert _calls(engine, 'unload') == [FACE, OCR_DET, OCR_REC, FACE]

    assert await model_residency.ensure_loaded(PE_IMAGE, make_room=_evict)
    assert engine.engine.states[DETECTOR] == 'UNAVAILABLE'
    engine.engine.last_inference[PE_IMAGE] = idle_again
    assert await model_residency.ensure_loaded(DETECTOR, make_room=_evict) is True
    assert engine.engine.states[DETECTOR] == 'READY'


@pytest.mark.asyncio
async def test_a_job_keeps_all_of_its_own_models(engine: Running) -> None:
    _resident(engine, **{PE_IMAGE: 1000.0})
    engine.engine.capacity = 1
    with pytest.raises(EngineControlError, match='still short'):
        await model_residency.load_unloaded([PE_IMAGE, PE_TEXT], make_room=_evict)
    assert _calls(engine, 'unload') == []


@pytest.mark.asyncio
async def test_a_call_that_reloads_makes_room_and_keeps_the_calls_models(engine: Running) -> None:
    _resident(engine, **{PE_IMAGE: 1000.0, OCR_DET: 500.0})
    engine.engine.capacity = 2
    answers = iter(['the model is gone', 'answer'])

    async def call() -> str:
        return next(answers)

    got = await model_residency.call_reloading(
        [PE_IMAGE, PE_TEXT],
        call,
        errors=(RuntimeError,),
        failed=lambda outcome: outcome == 'the model is gone',
        make_room=_evict,
    )

    assert got == 'answer'
    assert _calls(engine, 'unload') == [OCR_DET]


def test_the_sync_path_makes_room_the_same_way(engine: Running) -> None:
    _resident(engine, **{PE_IMAGE: 100.0, OCR_DET: 500.0})
    engine.engine.capacity = 2
    client = ModelClientManager.get_sync_client(engine.url)

    evict = residency.make_room_sync(engine.url)

    model_residency.ensure_loaded_sync(client, YOLO, make_room=evict)

    assert _calls(engine, 'unload') == [OCR_DET]
    assert engine.engine.states[YOLO] == 'READY'

    engine.engine.capacity = 0
    with pytest.raises(EngineControlError, match='still short') as raised:
        model_residency.ensure_loaded_sync(client, PE_TEXT, keep=[PE_IMAGE], make_room=evict)
    assert 'RESOURCE_EXHAUSTED' in raised.value.status
    assert PE_IMAGE not in _calls(engine, 'unload')


def test_the_sync_path_waits_for_a_model_another_caller_is_loading(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_residency, 'LOADING_POLL_S', 0.01)
    engine.engine.states[YOLO] = 'LOADING'
    engine.engine.ready_on_index[YOLO] = 3

    model_residency.ensure_loaded_sync(ModelClientManager.get_sync_client(engine.url), YOLO)

    assert _calls(engine, 'load') == [YOLO]
    assert len(_calls(engine, 'index')) == 3
    assert engine.engine.states[YOLO] == 'READY'


def test_the_core_client_hands_its_policy_to_the_load(engine: Running) -> None:
    engine.engine.capacity = 0
    asked: list[str] = []

    def nothing_to_unload(wanted: str, keep: Collection[str]) -> list[str]:
        asked.append(wanted)
        return []

    client = ModelClient(engine.url, make_room=nothing_to_unload)
    with pytest.raises(EngineControlError, match='unloaded: none; still short'):
        client._infer_with_retry(PE_TEXT, [], [])
    assert asked == [PE_TEXT]


def test_the_figures_are_read_from_both_refusals_the_governor_writes() -> None:
    """The formats are read from the Rust source, so a reworded refusal fails here."""
    source = (
        Path(__file__).resolve().parents[2] / 'engine/crates/gpu_runtime/src/governor.rs'
    ).read_text(encoding='utf-8')
    formats = [
        re.sub(r'\\\n\s*', '', text)
        for text in re.findall(r'#\[error\(\s*"(.*?)"\s*\)\]', source, re.DOTALL)
    ]
    figures = {
        'model': 'm',
        'kind': 'workspace',
        'requested': 3 * 1024 * 1024 + 1,
        'leased': 1024 * 1024,
        'usable': 3 * 1024 * 1024,
        'free': 9 * 1024 * 1024,
        'pending': 1024 * 1024,
        'keep_free': 3 * 1024 * 1024,
        'unfilled': 2 * 1024 * 1024,
    }
    (device,) = (f for f in formats if 'must stay free' in f)
    (budget,) = (f for f in formats if 'leased of a' in f)

    device_full = EngineControlError(device.format(**figures))
    over_budget = EngineControlError(budget.format(**figures))

    # what the load could have had: the free bytes less the pending leases and what must stay free
    assert (device_full.needed_mib, device_full.free_mib) == (4, 5)
    short = EngineControlError(device.format(**figures | {'free': 2 * 1024 * 1024}))
    assert short.free_mib == 0
    assert (over_budget.needed_mib, over_budget.free_mib) == (4, 2)
    other = EngineControlError('engine load m: StatusCode.RESOURCE_EXHAUSTED: over budget')
    assert (other.needed_mib, other.free_mib) == (None, None)


# ---------------------------------------------------------------- what a refusal names


@pytest.mark.asyncio
async def test_a_refusal_that_stands_says_what_holds_each_loaded_model(
    engine: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def metrics() -> server_status.EngineMemory:
        return server_status.EngineMemory(0, {OCR_DET: 300 * 1024 * 1024 + 1})

    monkeypatch.setattr(residency, 'read_engine_memory', metrics)
    _resident(engine, **{PE_IMAGE: 100.0, OCR_DET: 1.0, DETECTOR: 500.0})
    engine.engine.states[FACE] = ''
    engine.engine.capacity = 0

    with pytest.raises(EngineControlError, match='RESOURCE_EXHAUSTED') as refused:
        await model_residency.load_unloaded([FACE], keep=[DETECTOR], make_room=_evict)
    assert refused.value.keep == {DETECTOR, FACE}

    held = await residency.resident_models({DETECTOR, FACE, PE_IMAGE})

    assert [(m.name, m.mib, m.model_set, m.evictable, m.held_by) for m in held] == [
        (OCR_DET, 301, 'library_ingest', False, 'in_use'),
        (DETECTOR, None, 'detectors', False, 'in_callers_list'),
    ]
