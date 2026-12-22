"""``op.periodic.model_idle_unload``: the tick on a real database, with a fake frame engine.

The marker is ``deployment_settings('model_residency')``; the GPU arbiter's document is never touched.
Pending wave run (needs the database fixture).
"""

from __future__ import annotations

from typing import Any

import pytest
from fixtures.job_rows import sql

from src.db.repos import model_residency as repo
from src.domain import gpu_arbiter_state as state
from src.services.models import idle_unload as rules
from src.services.periodic import model_idle_unload
from src.services.periodic.runner import run_periodic


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_env')]

OCR = 'paddleocr_rec_trt_uint8'
NOW = 2_000_000.0


class FakeModelServer:
    ready: set[str] = set()
    refuse: str | None = None
    unloaded: list[str] = []

    async def ready_models(self) -> frozenset[str]:
        return frozenset(FakeModelServer.ready)

    async def model_use(self, name: str) -> rules.ModelUse:
        return rules.ModelUse(0, 0)

    async def unload(self, name: str) -> None:
        if FakeModelServer.refuse == name:
            raise rules.ModelUnloadError('refused')
        FakeModelServer.ready.discard(name)
        FakeModelServer.unloaded.append(name)


@pytest.fixture
def world(pg, monkeypatch: pytest.MonkeyPatch):
    sql(pg, 'DELETE FROM deployment_settings WHERE key = %s', repo.KEY)
    monkeypatch.setenv('OP_MODEL_PRELOAD', 'yolov11_small_trt_end2end')
    monkeypatch.setenv('OP_MODEL_IDLE_UNLOAD_S', '300')
    monkeypatch.setattr(model_idle_unload, '_ModelServer', FakeModelServer)
    FakeModelServer.ready, FakeModelServer.refuse, FakeModelServer.unloaded = {OCR}, None, []
    clock = [NOW]
    monkeypatch.setattr(model_idle_unload.time, 'time', lambda: clock[0])
    return pg, clock


def document(pg, key: str = repo.KEY) -> dict[str, Any] | None:
    rows = sql(pg, 'SELECT value FROM deployment_settings WHERE key = %s', key)
    return rows[0][0] if rows else None


def tick() -> dict[str, Any]:
    ran = run_periodic('model_idle_unload', model_idle_unload.tick())
    assert ran is not None
    return ran


def test_the_first_pass_records_when_the_model_was_first_seen_and_unloads_nothing(world) -> None:
    pg, _ = world

    result = tick()

    assert result == {'unloaded': [], 'kept': [OCR]}
    stored = document(pg)
    assert stored is not None
    assert stored[OCR]['since'] == NOW


def test_a_model_idle_past_the_limit_is_unloaded_and_its_marker_removed(world) -> None:
    pg, clock = world
    tick()
    clock[0] = NOW + 301

    result = tick()

    assert result['unloaded'] == [OCR]
    assert FakeModelServer.unloaded == [OCR]
    assert document(pg) == {}


def test_the_arbiters_own_section_is_left_alone(world) -> None:
    pg, clock = world
    sql(
        pg,
        'INSERT INTO deployment_settings (key, value, updated_by) VALUES (%s, %s::jsonb, %s)',
        state.KEY,
        '{"arbiter": {"claims": ["j1"]}}',
        'test',
    )
    tick()
    clock[0] = NOW + 301
    tick()

    assert document(pg, state.KEY) == {'arbiter': {'claims': ['j1']}}


def test_an_unload_that_fails_fails_the_tick(world) -> None:
    _, clock = world
    tick()
    clock[0] = NOW + 301
    FakeModelServer.refuse = OCR

    with pytest.raises(rules.IdleUnloadError):
        tick()


def test_without_a_preload_list_the_stock_start_list_stays_loaded(
    world, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, clock = world
    monkeypatch.delenv('OP_MODEL_PRELOAD')
    FakeModelServer.ready = {OCR}
    tick()
    clock[0] = NOW + 301

    assert tick()['unloaded'] == []
