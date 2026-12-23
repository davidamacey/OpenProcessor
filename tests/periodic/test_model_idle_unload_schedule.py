"""The idle-unload tick is scheduled every 60 s on every install."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import pytest
from clients._engine_server import Engine, Running

from src.clients import model_residency
from src.config.queue import TaskQueues
from src.config.task_routes import ROUTES
from src.services.models import model_switch, model_unload_guard
from src.services.models.idle_unload import ClaimActionError, PassReport
from src.tasks.beat_schedule import build_schedule
from tests._server_settings_fake import serve_models_off


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

TASK = 'op.periodic.model_idle_unload'


def test_it_runs_every_minute_when_models_load_on_demand(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_MODEL_IDLE_UNLOAD_S', '300')
    assert build_schedule()['model_idle_unload'] == {
        'task': TASK,
        'schedule': 60.0,
        'options': {'expires': 60},
    }


def test_it_runs_with_a_zero_limit_too_for_the_models_that_are_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_MODEL_IDLE_UNLOAD_S', '0')
    assert build_schedule()['model_idle_unload']['schedule'] == 60.0


def test_it_is_routed_to_the_periodic_queue() -> None:
    assert ROUTES[TASK] == TaskQueues.PERIODIC


def test_the_limit_is_read_as_a_whole_number_of_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_MODEL_IDLE_UNLOAD_S', raising=False)
    assert model_residency.idle_unload_s() == 0
    monkeypatch.setenv('OP_MODEL_IDLE_UNLOAD_S', '90')
    assert model_residency.idle_unload_s() == 90
    monkeypatch.setenv('OP_MODEL_IDLE_UNLOAD_S', '-1')
    with pytest.raises(ValueError, match='OP_MODEL_IDLE_UNLOAD_S'):
        model_residency.idle_unload_s()


@pytest.mark.asyncio
async def test_a_model_turned_off_is_not_put_back_after_a_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.periodic import model_idle_unload

    seen: list[list[str]] = []

    async def serve(_frame_engine: object, *, put_back: list[str]) -> dict[str, list[str]]:
        seen.append(put_back)
        return {}

    monkeypatch.setenv('OP_MODEL_IDLE_UNLOAD_S', '0')
    monkeypatch.setenv('OP_MODEL_PRELOAD', 'a_model,b_model')
    monkeypatch.setattr(model_idle_unload, 'sequencer_enabled', lambda: True)
    monkeypatch.setattr(model_idle_unload.home_sequencer, 'serve', serve)
    serve_models_off(monkeypatch, 'b_model')

    async def unload(names: list[str], *, idle_only: bool) -> list[str]:
        return []

    monkeypatch.setattr(model_switch, 'unload', unload)

    await model_idle_unload.tick()

    assert seen == [['pe_crop_encoder', 'a_model']]


@pytest.mark.asyncio
@pytest.mark.parametrize(('claims', 'idle_passes'), [(0, 1), (1, 0)])
async def test_a_model_that_does_not_load_again_fails_the_tick_after_the_idle_pass(
    monkeypatch: pytest.MonkeyPatch, claims: int, idle_passes: int
) -> None:
    """A put-back model that never loads must not keep the idle models on the card; with a claim there is none to do."""
    from src.services.periodic import model_idle_unload

    ran: list[int] = []

    async def serve(_frame_engine: object, *, put_back: list[str]) -> dict[str, object]:
        return {'claims': claims, 'failures': {'a_model': 'capture invalidated'}}

    async def idle_pass(_frame_engine: object, **_k: object) -> dict[str, list[str]]:
        ran.append(1)
        return {}

    async def unload(names: list[str], *, idle_only: bool) -> list[str]:
        return []

    monkeypatch.setenv('OP_MODEL_IDLE_UNLOAD_S', '300')
    monkeypatch.setenv('OP_MODEL_PRELOAD', 'a_model')
    monkeypatch.setattr(model_idle_unload, 'sequencer_enabled', lambda: True)
    monkeypatch.setattr(model_idle_unload.home_sequencer, 'serve', serve)
    monkeypatch.setattr(model_idle_unload, '_idle_pass', idle_pass)
    monkeypatch.setattr(model_switch, 'unload', unload)
    serve_models_off(monkeypatch)

    with pytest.raises(ClaimActionError, match='a_model: capture invalidated'):
        await model_idle_unload.tick()

    assert len(ran) == idle_passes


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> Iterator[Engine]:
    """An engine that loaded its whole start list again, after a restart, on a standard card."""
    engine = Engine({'a_model': 'READY', 'b_model': 'READY', 'c_model': ''})
    running = Running(engine)

    async def facts() -> model_unload_guard.ProfileFacts:
        return model_unload_guard.ProfileFacts({}, {})

    monkeypatch.setenv('OP_FRAME_ENGINE_URL', running.url)
    monkeypatch.setenv('OP_MODEL_IDLE_UNLOAD_S', '0')
    monkeypatch.setenv('OP_MODEL_PRELOAD', 'a_model,b_model')
    monkeypatch.setattr(model_unload_guard, 'read_profile_facts', facts)
    yield engine
    running.stop()


def _unloads(engine: Engine) -> list[str]:
    return [name for call, name in engine.calls if call == 'unload']


@pytest.mark.asyncio
async def test_a_start_list_model_that_is_off_is_unloaded_on_a_standard_card(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.periodic import model_idle_unload

    serve_models_off(monkeypatch, 'b_model', 'c_model')

    result = await model_idle_unload.tick()

    assert _unloads(engine) == ['b_model']
    assert result['turned_off'] == ['b_model']


@pytest.mark.asyncio
async def test_a_model_that_is_off_and_still_in_use_goes_on_a_later_pass(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.periodic import model_idle_unload

    serve_models_off(monkeypatch, 'b_model')
    engine.last_inference['b_model'] = int(time.time() * 1000)
    await model_idle_unload.tick()
    assert _unloads(engine) == []

    engine.last_inference['b_model'] -= 60_000
    await model_idle_unload.tick()
    assert _unloads(engine) == ['b_model']


@pytest.mark.asyncio
async def test_the_idle_pass_does_not_hold_a_start_list_model_that_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.periodic import model_idle_unload

    seen: list[frozenset[str]] = []

    async def run_pass(*_a: object, preloaded: frozenset[str], **_k: object) -> PassReport:
        seen.append(preloaded)
        return PassReport()

    async def profiles() -> dict[str, object]:
        return {}

    async def unload(names: list[str], *, idle_only: bool) -> list[str]:
        assert (names, idle_only) == (['b_model'], True)
        return []

    @asynccontextmanager
    async def lock(*_a: object) -> AsyncIterator[bool]:
        yield True

    monkeypatch.setenv('OP_MODEL_IDLE_UNLOAD_S', '300')
    monkeypatch.setenv('OP_MODEL_PRELOAD', 'a_model,b_model')
    monkeypatch.setattr(model_idle_unload.rules, 'run_pass', run_pass)
    monkeypatch.setattr(model_idle_unload, 'active_region_profiles', profiles)
    monkeypatch.setattr(model_idle_unload, 'tick_lock', lock)
    monkeypatch.setattr(model_switch, 'unload', unload)
    serve_models_off(monkeypatch, 'b_model')

    await model_idle_unload.tick()

    assert seen == [frozenset({'a_model'})]
