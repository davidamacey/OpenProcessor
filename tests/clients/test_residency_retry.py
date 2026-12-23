"""An engine call that fails because the idle unload took its model is run once more after the model loads.

The model management guide (explicit mode) does not say what a request sees while its model is
unloaded, so the call site does not rely on it: ``model_residency.call_reloading`` checks the plan's
models after a failed call and, only when one was not READY and has been loaded, runs the call a second
time. The fake control below is the engine's repository side; nothing here needs a server.
"""

from __future__ import annotations

from typing import Any

import pytest

from src.clients import engine_control, frame_engine, model_residency as residency
from src.clients.model_pool import AsyncModelPool
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.services import engine_faces, engine_inference
from src.services.curation.raw_preview import DecodeInput
from src.services.models import card_claim
from tests._fake_args import fake_as


class _ModelServer:
    """The engine's repository: models in ``ready`` are READY; a load makes one READY. Installed in
    place of ``EngineControl`` by the autouse fixture below."""

    def __init__(self, ready: set[str] | None = None, *, fail_load: str | None = None) -> None:
        self.ready = set(ready or ())
        self.fail_load = fail_load
        self.loads: list[str] = []
        self.asked = 0

    async def is_ready(self, name: str) -> bool:
        self.asked += 1
        return name in self.ready

    async def load(self, name: str) -> None:
        self.loads.append(name)
        if self.fail_load == name:
            raise RuntimeError(f'failed to load {name}')
        self.ready.add(name)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> _ModelServer:
        monkeypatch.setattr(engine_control, 'EngineControl', lambda *_a, **_k: self)
        return self


class _Calls:
    """A call that fails for its first ``failures`` runs, then answers ``answer``."""

    def __init__(self, failures: list[Any], answer: Any = 'ok') -> None:
        self.failures = list(failures)
        self.answer = answer
        self.runs = 0

    async def __call__(self) -> Any:
        self.runs += 1
        if self.failures:
            outcome = self.failures.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        return self.answer


def _outage() -> frame_engine.EngineCallError:
    return frame_engine.EngineCallError(
        'model server unavailable', overloaded=False, code='UNAVAILABLE'
    )


def _never_ok(outcome: Any) -> bool:
    return isinstance(outcome, Exception) or outcome == 'failed'


async def _reload(calls: _Calls, models: tuple[str, ...] = ('arcface_w600k_r50_uint8',)) -> Any:
    return await residency.call_reloading(
        models,
        calls,
        errors=(frame_engine.EngineCallError,),
        failed=_never_ok,
    )


@pytest.mark.asyncio
async def test_an_engine_that_answers_unavailable_after_an_unload_loads_the_model_and_retries_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_server = _ModelServer().install(monkeypatch)
    calls = _Calls([_outage()], answer='photo analyzed')

    result = await _reload(calls)

    assert result == 'photo analyzed'
    assert model_server.loads == ['arcface_w600k_r50_uint8']
    assert calls.runs == 2


@pytest.mark.asyncio
async def test_a_second_failure_fails_the_call_and_there_is_no_third_try(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ModelServer().install(monkeypatch)
    calls = _Calls([_outage(), _outage(), _outage()])

    with pytest.raises(frame_engine.EngineCallError):
        await _reload(calls)

    assert calls.runs == 2


@pytest.mark.asyncio
async def test_a_failure_with_every_model_ready_is_not_an_unload_and_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_server = _ModelServer(ready={'arcface_w600k_r50_uint8'}).install(monkeypatch)
    calls = _Calls([_outage()])

    with pytest.raises(frame_engine.EngineCallError):
        await _reload(calls)

    assert calls.runs == 1
    assert model_server.loads == []


@pytest.mark.asyncio
async def test_a_failed_branch_after_an_unload_loads_the_model_and_retries_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ModelServer().install(monkeypatch)
    calls = _Calls(['failed'], answer='analysed')

    result = await _reload(calls)

    assert result == 'analysed'
    assert calls.runs == 2


@pytest.mark.asyncio
async def test_a_good_answer_asks_the_engine_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    model_server = _ModelServer().install(monkeypatch)
    calls = _Calls([], answer='analysed')

    await _reload(calls)

    assert model_server.asked == 0
    assert calls.runs == 1


@pytest.mark.asyncio
async def test_a_load_that_fails_raises_its_own_error_and_runs_the_call_no_more(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ModelServer(fail_load='arcface_w600k_r50_uint8').install(monkeypatch)
    calls = _Calls([_outage()])

    with pytest.raises(RuntimeError, match='failed to load arcface_w600k_r50_uint8'):
        await _reload(calls)

    assert calls.runs == 1


def _plan() -> wire.EnginePlan:
    return wire.EnginePlan(branches=('faces',), faces=engine_faces.face_spec(0.5), crops='none')


class _Answer:
    status = wire.STATUS_OK
    outputs = {engine_out.SIZE: [4, 3]}
    decode_route = 'cpu'

    def __init__(self, branches: dict[str, Any]) -> None:
        self.branches = branches


def _wire_the_call(monkeypatch: pytest.MonkeyPatch, outcomes: list[Any]) -> list[object]:
    pools: list[object] = []

    async def process(pool: object, *_a: Any, **_k: Any) -> Any:
        pools.append(pool)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(frame_engine, 'process', process)
    return pools


@pytest.mark.asyncio
async def test_the_engine_call_site_retries_a_failed_face_branch_once_after_the_models_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_server = _ModelServer().install(monkeypatch)
    good = _Answer({'faces': ('ok', '')})
    pools = _wire_the_call(monkeypatch, [_Answer({'faces': ('failed', 'no versions')}), good])
    engine_pool = fake_as(AsyncModelPool, object())

    answer: Any = await engine_inference.process_reloading(engine_pool, b'jpeg', _plan())

    assert answer is good
    assert pools == [engine_pool, engine_pool]
    assert sorted(model_server.loads) == ['arcface_w600k_r50_uint8', 'scrfd_10g_bnkps_uint8']


@pytest.mark.asyncio
async def test_an_overloaded_engine_is_not_taken_for_an_unload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_server = _ModelServer().install(monkeypatch)
    busy = frame_engine.EngineCallError(
        'overload', overloaded=True, code='RESOURCE_EXHAUSTED', budget_spent=True
    )
    pools = _wire_the_call(monkeypatch, [busy])

    with pytest.raises(frame_engine.EngineCallError):
        await engine_inference.process_reloading(
            fake_as(AsyncModelPool, object()), b'jpeg', _plan()
        )

    assert len(pools) == 1
    assert model_server.asked == 0


@pytest.mark.asyncio
async def test_run_loads_the_models_of_a_plan_through_the_repository_calls_not_the_photo_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The photo pool carries the photo call only; the plan's models are loaded by the repository
    calls of the engine."""
    model_server = _ModelServer().install(monkeypatch)
    engine_pool = _ModelServer()

    async def fit_batches(plan: Any) -> Any:
        return plan

    async def decode_input(photo: Any, _derived: Any = None) -> DecodeInput:
        return DecodeInput(photo)

    _wire_the_call(monkeypatch, [_Answer({'faces': ('ok', '')})])
    monkeypatch.setattr(engine_inference, 'fit_batches', fit_batches)
    monkeypatch.setattr(engine_inference, 'decode_input', decode_input)

    await engine_inference.run(b'jpeg', _plan(), pool=fake_as(AsyncModelPool, engine_pool))

    assert sorted(model_server.loads) == ['arcface_w600k_r50_uint8', 'scrfd_10g_bnkps_uint8']
    assert engine_pool.asked == 0


@pytest.mark.asyncio
async def test_the_engine_is_called_as_it_was_before_the_retry_existed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``derived`` is passed only when there is one: callers and fakes of ``frame_engine.process`` take the
    short form (pool, photo, plan, boxes) with the deadline as a keyword."""
    seen: list[tuple[Any, ...]] = []

    async def process(
        pool: Any, photo: Any, plan: Any, boxes: Any = None, *, deadline_s: Any = None
    ) -> Any:
        seen.append((pool, photo, plan, boxes, deadline_s))
        return _Answer({'faces': ('ok', '')})

    monkeypatch.setattr(frame_engine, 'process', process)
    plan = _plan()

    await engine_inference.process_reloading(
        fake_as(AsyncModelPool, 'pool'), b'jpeg', plan, None, deadline_s=5.0
    )

    assert seen == [('pool', b'jpeg', plan, None, 5.0)]


@pytest.mark.asyncio
async def test_an_engine_that_cannot_be_asked_leaves_the_calls_own_error_standing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every model loads on demand, so a down engine is also asked what it has loaded: that question
    failing is not what the caller's work reports."""

    class Down(_ModelServer):
        async def is_ready(self, name: str) -> bool:
            raise engine_control.EngineControlError(
                'engine ready: UNAVAILABLE', status='UNAVAILABLE'
            )

    Down().install(monkeypatch)
    calls = _Calls([_outage()])

    with pytest.raises(frame_engine.EngineCallError):
        await _reload(calls)

    assert calls.runs == 1


@pytest.mark.asyncio
async def test_a_photo_whose_model_was_taken_for_a_job_can_be_sent_again_and_is_not_failed_for_good(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The failed branch alone would read as a verdict on the photo."""
    model_server = _ModelServer().install(monkeypatch)

    async def held(wanted: str) -> None:
        raise engine_control.CardClaimedError(wanted)

    monkeypatch.setattr(card_claim, 'may_load', held)
    _wire_the_call(monkeypatch, [_Answer({'faces': ('failed', 'no versions')})])

    with pytest.raises(frame_engine.EngineCallError) as failed:
        await engine_inference.process_reloading(
            fake_as(AsyncModelPool, object()), b'jpeg', _plan()
        )

    assert not failed.value.refused
    assert model_server.loads == []
