"""A job that meets "the models are still loading" waits and goes on; a real fault still fails fast."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from starlette.requests import Request

from src.clients.engine_control import CardClaimedError
from src.core.error_handlers import engine_unavailable_response
from src.core.exceptions import EngineUnavailableError, ModelLoadFailure
from src.domain.job_failure import JobFailedError
from src.services.models import model_wait
from src.services.models.model_wait import (
    ModelsNotLoadableError,
    ModelsState,
    ModelsStillLoadingError,
    ModelWaitCancelledError,
    read_models_state,
    retry_while_models_load,
    wait_while_models_load,
    will_not_load,
)
from src.utils.upstream_errors import UpstreamError
from tests._fake_args import fake_as


def _loading(name: str = 'pe_image_encoder', state: str = 'LOADING', reason: str = '') -> dict:
    return {'name': name, 'state': state, 'reason': reason}


READY = ModelsState(7)
LOADING = ModelsState(7, (_loading(), _loading('pe_crop_encoder')))
MISSING = ModelsState(7, (_loading('yolo', 'MISSING', 'not in the model repository'),))


class Reporter:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.cancel = False

    def cancelled(self) -> bool:
        return self.cancel

    async def progress(self, done, total=None, stage=None, counters=None, *, force=False) -> None:
        self.calls.append((done, total, stage, dict(counters or {}), force))


class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


class States:
    """The answers of the repository index, one per ask; the last one repeats."""

    def __init__(self, *states: ModelsState) -> None:
        self.states = list(states)
        self.asked = 0

    async def __call__(self) -> ModelsState:
        self.asked += 1
        return self.states.pop(0) if len(self.states) > 1 else self.states[0]


class Work:
    """A unit of work that meets an engine that is not ready ``failures`` times."""

    def __init__(self, failures: int, result: Any = 'done') -> None:
        self.failures = failures
        self.calls = 0
        self.result = result

    async def __call__(self) -> Any:
        self.calls += 1
        if self.calls <= self.failures:
            raise EngineUnavailableError('the image engine is not ready; retry later')
        return self.result


async def run(work: Work, states: States, reporter: Reporter, clock: Clock, **kw: Any) -> Any:
    return await retry_while_models_load(
        work, reporter, read_state=states, sleep=clock.sleep, clock=clock, **kw
    )


@pytest.mark.asyncio
async def test_a_job_waits_while_the_models_load_then_succeeds() -> None:
    work, reporter, clock = Work(failures=3), Reporter(), Clock()
    states = States(LOADING, LOADING, LOADING)
    assert await run(work, states, reporter, clock, done=256, total=600) == 'done'
    assert work.calls == 4
    assert clock.slept == [2.0, 4.0, 8.0]  # bounded exponential backoff
    assert reporter.calls[0] == (
        256,
        600,
        'waiting_for_models',
        {'models_ready': 5, 'models_required': 7},
        True,
    )
    assert len(reporter.calls) == 3


@pytest.mark.asyncio
async def test_the_backoff_is_capped() -> None:
    work, clock = Work(failures=6), Clock()
    await run(work, States(LOADING), Reporter(), clock)
    assert clock.slept == [2.0, 4.0, 8.0, 15.0, 15.0, 15.0]


@pytest.mark.asyncio
async def test_work_that_succeeds_at_once_asks_nothing() -> None:
    work, reporter, clock = Work(failures=0), Reporter(), Clock()
    states = States(LOADING)
    assert await run(work, states, reporter, clock) == 'done'
    assert (states.asked, reporter.calls, clock.slept) == (0, [], [])


@pytest.mark.asyncio
async def test_an_engine_error_with_every_model_ready_is_a_fault_and_fails_fast() -> None:
    work, reporter, clock = Work(failures=5), Reporter(), Clock()
    with pytest.raises(EngineUnavailableError, match='not ready'):
        await run(work, States(READY), reporter, clock)
    assert (work.calls, reporter.calls, clock.slept) == (1, [], [])


@pytest.mark.asyncio
async def test_a_missing_model_fails_at_once_with_its_name_and_reason() -> None:
    work, reporter, clock = Work(failures=5), Reporter(), Clock()
    with pytest.raises(ModelsNotLoadableError) as failed:
        await run(work, States(MISSING), reporter, clock)
    assert failed.value.code == 'model_unavailable'
    assert 'yolo (MISSING): not in the model repository' in str(failed.value)
    # the same words the CLI's wait ends with (scripts/lib/api_ready.sh)
    assert str(failed.value).endswith('. Repair them with ./openprocessor models repair')
    assert (work.calls, clock.slept) == (1, [])


@pytest.mark.asyncio
async def test_a_load_that_failed_with_a_reason_is_not_waited_for() -> None:
    state = ModelsState(7, (_loading('m', 'UNAVAILABLE', 'failed to load: bad engine'),))
    with pytest.raises(ModelsNotLoadableError, match='bad engine'):
        await run(Work(failures=1), States(state), Reporter(), Clock())


@pytest.mark.asyncio
async def test_one_loading_model_beside_a_broken_one_is_still_waited_for() -> None:
    mixed = ModelsState(7, (_loading(), _loading('m', 'MISSING')))
    work = Work(failures=1)
    assert await run(work, States(mixed, READY), Reporter(), Clock()) == 'done'


@pytest.mark.asyncio
async def test_the_wait_is_bounded_and_fails_with_the_count() -> None:
    work, clock = Work(failures=10_000), Clock()
    with pytest.raises(ModelsStillLoadingError) as failed:
        await run(work, States(LOADING), Reporter(), clock)
    assert failed.value.code == 'models_not_ready'
    assert 'models still loading (5 of 7 READY)' in str(failed.value)
    assert isinstance(failed.value, JobFailedError)
    assert sum(clock.slept) <= model_wait.WAIT_BUDGET_S


@pytest.mark.asyncio
async def test_a_cancel_ends_the_wait() -> None:
    reporter, clock = Reporter(), Clock()
    reporter.cancel = True
    with pytest.raises(ModelWaitCancelledError):
        await run(Work(failures=5), States(LOADING), reporter, clock)
    assert clock.slept == []


@pytest.mark.asyncio
async def test_an_unreadable_model_server_is_waited_for_not_called_ready() -> None:
    down = ModelsState(7, unreadable='UpstreamError')
    work = Work(failures=1)
    assert await run(work, States(down, READY), Reporter(), Clock()) == 'done'


@pytest.mark.parametrize(
    ('state', 'reason', 'broken'),
    [
        ('MISSING', '', True),
        ('MISCONFIGURED', 'x', True),
        ('UNAVAILABLE', 'failed to load', True),
        ('UNAVAILABLE', 'unloaded', False),
        ('UNAVAILABLE', '', False),
        ('LOADING', '', False),
        ('UNLOADING', '', False),
    ],
)
def test_which_states_will_not_load_by_waiting(state: str, reason: str, broken: bool) -> None:
    assert will_not_load(state, reason) is broken


@pytest.mark.asyncio
async def test_a_worker_waits_while_loading_and_goes_on_when_ready() -> None:
    clock = Clock()
    state = await wait_while_models_load(
        lambda: False, sleep_s=3.0, read_state=States(LOADING, LOADING, READY), sleep=clock.sleep
    )
    assert state.all_ready
    assert clock.slept == [3.0, 3.0]


@pytest.mark.asyncio
async def test_a_worker_does_not_wait_for_a_model_that_will_not_load() -> None:
    clock = Clock()
    state = await wait_while_models_load(
        lambda: False, read_state=States(MISSING), sleep=clock.sleep
    )
    assert state.broken
    assert clock.slept == []


@pytest.mark.asyncio
async def test_a_stopped_worker_ends_the_wait() -> None:
    clock = Clock()
    await wait_while_models_load(lambda: True, read_state=States(LOADING), sleep=clock.sleep)
    assert clock.slept == []


class _Index:
    def __init__(self, entries: list[dict[str, str]] | None, error: Exception | None = None):
        self.entries, self.error = entries, error

    async def get_repository_index(self) -> list[dict[str, str]]:
        if self.error is not None:
            raise self.error
        assert self.entries is not None
        return self.entries


@pytest.mark.asyncio
async def test_the_state_comes_from_the_repository_index(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_wait, 'required_model_names', lambda: ['a', 'b', 'c'])
    index = [
        {'name': 'a', 'state': 'READY', 'reason': ''},
        {'name': 'b', 'state': 'LOADING', 'reason': ''},
    ]
    monkeypatch.setattr(model_wait, 'ModelControlService', lambda: _Index(index))
    state = await read_models_state()
    assert (state.ready, state.required) == (1, 3)
    assert [m['name'] for m in state.waiting] == ['b', 'c']
    assert state.waiting[1]['state'] == 'MISSING'
    assert state.summary() == 'models still loading (1 of 3 READY): b (LOADING), c (MISSING)'


@pytest.mark.asyncio
async def test_an_unreachable_index_is_not_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_wait, 'required_model_names', lambda: ['a'])
    down = _Index(None, UpstreamError('frame_engine', 'engine_unavailable'))
    monkeypatch.setattr(model_wait, 'ModelControlService', lambda: down)
    state = await read_models_state()
    assert not state.all_ready
    assert 'cannot be asked' in state.summary()


class _Request:
    """What the handler reads: the path, the app whose routes name the logged template, the scope."""

    url = SimpleNamespace(path='/curation/projects/p/ingest')
    app = SimpleNamespace(routes=[], state=SimpleNamespace())
    scope: dict[str, Any] = {}


@pytest.mark.asyncio
async def test_the_503_of_a_request_names_the_models_still_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def state(timeout_s: float = 0) -> ModelsState:
        return LOADING

    monkeypatch.setattr(model_wait, 'read_models_state', state)
    response = await engine_unavailable_response(
        fake_as(Request, _Request()), EngineUnavailableError('x')
    )
    body = bytes(response.body).decode()
    assert response.status_code == 503
    assert response.headers['retry-after'] == '5'
    assert 'models still loading (5 of 7 READY)' in body
    assert '"code":"engine_unavailable"' in body
    assert '"required":7' in body


@pytest.mark.asyncio
async def test_the_503_of_a_model_that_did_not_load_says_so_and_not_that_it_is_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def state(timeout_s: float = 0) -> ModelsState:
        return LOADING

    monkeypatch.setattr(model_wait, 'read_models_state', state)
    failure = ModelLoadFailure('my_det', 'too big', card_full=True, needed_mib=900, free_mib=100)
    response = await engine_unavailable_response(
        fake_as(Request, _Request()), EngineUnavailableError('x', load_failure=failure)
    )
    body = json.loads(bytes(response.body))
    assert (response.status_code, body['code']) == (503, 'engine_unavailable')
    assert body['load_failed'] == {'model': 'my_det', 'card_full': True}
    assert body['detail'] == (
        'The GPU has no room for the model my_det. It needs 900 MiB and 100 MiB are free.'
    )
    assert 'models' not in body


@pytest.mark.asyncio
async def test_the_503_stays_plain_when_the_models_are_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def state(timeout_s: float = 0) -> ModelsState:
        return READY

    monkeypatch.setattr(model_wait, 'read_models_state', state)
    response = await engine_unavailable_response(
        fake_as(Request, _Request()), EngineUnavailableError('x')
    )
    assert b'models' not in response.body
    assert b'temporarily unavailable' in response.body


# ---- on-demand models: an unloaded one is loaded, never waited for ----


class Loader:
    """Stands in for the model load: records the names it was asked for."""

    def __init__(self, error: Exception | None = None) -> None:
        self.loaded: list[tuple[str, ...]] = []
        self.error = error

    async def __call__(self, names: Any) -> None:
        self.loaded.append(tuple(names))
        if self.error is not None:
            raise self.error


UNLOADED = ModelsState(7, (), unloaded=('pe_crop_encoder',))


@pytest.mark.asyncio
async def test_an_unloaded_on_demand_model_is_loaded_not_waited_for() -> None:
    work, reporter, clock, loader = Work(failures=1), Reporter(), Clock(), Loader()
    states = States(UNLOADED)
    assert await run(work, states, reporter, clock, load=loader) == 'done'
    assert loader.loaded == [('pe_crop_encoder',)]
    assert (work.calls, clock.slept, reporter.calls) == (2, [], [])


@pytest.mark.asyncio
async def test_a_load_that_fails_fails_the_job_it_is_not_swallowed() -> None:
    loader = Loader(error=UpstreamError('frame_engine', 'engine_unavailable'))
    with pytest.raises(UpstreamError):
        await run(Work(failures=1), States(UNLOADED), Reporter(), Clock(), load=loader)


@pytest.mark.asyncio
async def test_a_fault_that_stays_after_the_load_is_raised_not_looped() -> None:
    work, loader = Work(failures=5), Loader()
    with pytest.raises(EngineUnavailableError):
        await run(work, States(UNLOADED, READY), Reporter(), Clock(), load=loader)
    assert (work.calls, len(loader.loaded)) == (2, 1)


@pytest.mark.asyncio
async def test_models_still_loading_are_waited_for_before_anything_is_loaded() -> None:
    both = ModelsState(7, (_loading(),), unloaded=('pe_crop_encoder',))
    work, clock, loader = Work(failures=1), Clock(), Loader()
    await run(work, States(both), Reporter(), clock, load=loader)
    assert (loader.loaded, clock.slept) == ([], [2.0])


@pytest.mark.asyncio
async def test_the_state_lists_the_on_demand_models_that_are_not_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_MODEL_PRELOAD', 'a')
    monkeypatch.setattr(model_wait, 'required_model_names', lambda: ['a', 'b', 'c'])
    index = [
        {'name': 'a', 'state': 'READY', 'reason': ''},
        {'name': 'b', 'version': '1', 'state': 'UNAVAILABLE', 'reason': 'unloaded'},
        {'name': 'c', 'version': '1', 'state': 'UNAVAILABLE', 'reason': 'failed to load: bad plan'},
    ]
    monkeypatch.setattr(model_wait, 'ModelControlService', lambda: _Index(index))
    state = await read_models_state()
    assert state.unloaded == ('b',)
    assert [m['name'] for m in state.waiting] == ['c']


@pytest.mark.asyncio
async def test_a_job_waits_as_long_as_another_job_holds_the_card() -> None:
    held_until = model_wait.WAIT_BUDGET_S * 3
    work, reporter, clock = Work(failures=10**6), Reporter(), Clock()

    async def load(_names: Any) -> None:
        if clock.now < held_until:
            raise CardClaimedError('pe_crop_encoder')
        work.failures = 0

    assert await run(work, States(UNLOADED), reporter, clock, load=load) == 'done'
    assert held_until <= clock.now <= held_until + model_wait.BACKOFF_CAP_S
    assert reporter.calls


@pytest.mark.asyncio
async def test_a_cancel_ends_the_wait_for_the_card() -> None:
    reporter = Reporter()
    reporter.cancel = True
    with pytest.raises(ModelWaitCancelledError):
        await run(
            Work(failures=9),
            States(UNLOADED),
            reporter,
            Clock(),
            load=Loader(error=CardClaimedError('pe_crop_encoder')),
        )
