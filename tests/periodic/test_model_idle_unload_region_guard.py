"""A region profile that names the plate detector keeps it loaded (plate reading plan, section 2.8).

The detector is on the idle-unload allow-list, so a workspace whose active region profile runs it must not
lose it to the idle clock. The tick reads every project's active region profile (the guard of
``src/services/models/model_unload_guard.py``) and passes the detectors they name to the pass as protected.
No database and no frame engine: the periodic tick runs over fakes.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest

from src.config import DetectionProfile
from src.services.config_store.project_usage import UnreadableRegionProfileError
from src.services.models import idle_unload as rules
from src.services.periodic import model_idle_unload


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PLATES = 'plate_detector'
OCR = 'paddleocr_rec_trt_uint8'
NOW = 2_000_000.0


class FakeModelServer:
    ready: set[str] = set()
    unloaded: list[str] = []

    async def ready_models(self) -> frozenset[str]:
        return frozenset(FakeModelServer.ready)

    async def model_use(self, name: str) -> rules.ModelUse:
        return rules.ModelUse(0, 0)

    async def unload(self, name: str) -> None:
        FakeModelServer.ready.discard(name)
        FakeModelServer.unloaded.append(name)


class MemoryMarkers:
    stored: dict[str, rules.Marker] = {}

    async def read(self) -> dict[str, rules.Marker]:
        return dict(MemoryMarkers.stored)

    async def write(self, markers: dict[str, rules.Marker]) -> None:
        MemoryMarkers.stored = dict(markers)


@asynccontextmanager
async def _held(*_args: Any) -> AsyncIterator[bool]:
    yield True


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('OP_MODEL_ON_DEMAND', 'true')
    monkeypatch.setenv('OP_MODEL_PRELOAD', 'yolov11_small_trt_end2end')
    monkeypatch.setenv('OP_MODEL_IDLE_UNLOAD_S', '300')
    monkeypatch.setattr(model_idle_unload, '_ModelServer', FakeModelServer)
    monkeypatch.setattr(model_idle_unload, '_DatabaseMarkers', MemoryMarkers)
    monkeypatch.setattr(model_idle_unload, 'tick_lock', _held)
    FakeModelServer.ready, FakeModelServer.unloaded = {PLATES, OCR}, []
    MemoryMarkers.stored = {
        PLATES: rules.Marker(NOW - 99_999, 0),
        OCR: rules.Marker(NOW - 99_999, 0),
    }
    monkeypatch.setattr(model_idle_unload.time, 'time', lambda: NOW)
    return monkeypatch


def _profiles(monkeypatch: pytest.MonkeyPatch, **by_project: str) -> None:
    async def active() -> dict[str, DetectionProfile]:
        return {
            slug: DetectionProfile(name=slug, detector_model=model)
            for slug, model in by_project.items()
        }

    monkeypatch.setattr(model_idle_unload, 'active_region_profiles', active)


def test_the_plate_detector_and_the_line_reader_are_on_the_allow_list() -> None:
    assert {PLATES, 'plate_reader'} <= rules.BASE_MODELS


@pytest.mark.asyncio
async def test_a_profile_that_names_the_detector_keeps_it_loaded(world) -> None:
    _profiles(world, vehicles=PLATES)

    result = await model_idle_unload.tick()

    assert FakeModelServer.unloaded == [OCR]
    assert result['unloaded'] == [OCR]
    assert PLATES in FakeModelServer.ready


@pytest.mark.asyncio
async def test_a_detector_no_profile_names_is_unloaded_when_idle(world) -> None:
    _profiles(world, vehicles='some_other_detector')

    await model_idle_unload.tick()

    assert sorted(FakeModelServer.unloaded) == sorted([PLATES, OCR])


@pytest.mark.asyncio
async def test_an_unreadable_profile_stops_the_pass_and_unloads_nothing(world) -> None:
    async def unreadable() -> dict[str, DetectionProfile]:
        raise UnreadableRegionProfileError('vehicles', 'plates', 'retired field')

    world.setattr(model_idle_unload, 'active_region_profiles', unreadable)

    result = await model_idle_unload.tick()

    assert 'vehicles' in result['skipped']
    assert FakeModelServer.unloaded == []
