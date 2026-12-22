"""Idle unload (``OP_MODEL_IDLE_UNLOAD_S``): which models a pass unloads, with a fake frame engine.

Rules under test: only the explicit allow-list of base models is ever unloaded; a preloaded model and a
promoted project model are kept; a model that was never called is kept until the limit has passed since it
was first seen READY ("loaded since"); a model that served a call since the last pass is kept; an unload
that fails surfaces.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from src.config.settings import ServedModels
from src.services.models import idle_unload as rules
from src.services.models.idle_unload import (
    BASE_MODELS,
    IdleUnloadError,
    Marker,
    ModelUnloadError,
    ModelUse,
    run_pass,
)


IDLE_S = 300.0
NOW = 1_000_000.0
DETECTOR = 'yolov11_small_trt_end2end'
FACES = 'arcface_w600k_r50'
OCR = 'paddleocr_rec_trt_uint8'
PROMOTED = 'cropwright_vehicles_v3'


class FakeModelServer:
    def __init__(self, ready: set[str], uses: dict[str, ModelUse] | None = None) -> None:
        self.ready = set(ready)
        self.uses = uses or {}
        self.unloaded: list[str] = []
        self.refuse: dict[str, str] = {}

    async def ready_models(self) -> frozenset[str]:
        return frozenset(self.ready)

    async def model_use(self, name: str) -> ModelUse:
        return self.uses.get(name, ModelUse(0, 0))

    async def unload(self, name: str) -> None:
        if name in self.refuse:
            raise ModelUnloadError(self.refuse[name])
        self.ready.discard(name)
        self.unloaded.append(name)


class Store:
    def __init__(self, markers: dict[str, Marker] | None = None) -> None:
        self.markers = dict(markers or {})
        self.writes = 0

    async def read(self) -> dict[str, Marker]:
        return dict(self.markers)

    async def write(self, markers: dict[str, Marker]) -> None:
        self.writes += 1
        self.markers = dict(markers)


async def _pass(
    frame_engine: FakeModelServer,
    store: Store,
    *,
    preloaded: set[str] | None = None,
    now: float = NOW,
):
    return await run_pass(frame_engine, store, preloaded=preloaded or set(), idle_s=IDLE_S, now=now)


@pytest.mark.asyncio
async def test_a_model_idle_past_the_limit_since_its_last_call_is_unloaded() -> None:
    last_call_ms = int((NOW - IDLE_S - 1) * 1000)
    frame_engine = FakeModelServer({FACES}, {FACES: ModelUse(7, last_call_ms)})
    store = Store({FACES: Marker(NOW - 10_000, 7)})

    report = await _pass(frame_engine, store)

    assert frame_engine.unloaded == [FACES]
    assert report.unloaded == [FACES]
    assert FACES not in store.markers


@pytest.mark.asyncio
async def test_a_model_called_inside_the_limit_is_kept() -> None:
    last_call_ms = int((NOW - 10) * 1000)
    frame_engine = FakeModelServer({FACES}, {FACES: ModelUse(7, last_call_ms)})
    store = Store({FACES: Marker(NOW - 10_000, 7)})

    await _pass(frame_engine, store)

    assert frame_engine.unloaded == []


@pytest.mark.asyncio
async def test_a_preloaded_model_is_never_unloaded() -> None:
    frame_engine = FakeModelServer({DETECTOR, FACES})
    store = Store({DETECTOR: Marker(NOW - 10_000, 0), FACES: Marker(NOW - 10_000, 0)})

    await _pass(frame_engine, store, preloaded={DETECTOR})

    assert frame_engine.unloaded == [FACES]
    assert DETECTOR not in store.markers


@pytest.mark.asyncio
async def test_a_promoted_project_model_is_kept_whatever_its_state() -> None:
    """It is not on the allow-list: a person's trained model is served by a name a project owns."""
    frame_engine = FakeModelServer({PROMOTED, OCR}, {PROMOTED: ModelUse(0, 0)})
    store = Store({PROMOTED: Marker(NOW - 99_999, 0), OCR: Marker(NOW - 99_999, 0)})

    await _pass(frame_engine, store)

    assert frame_engine.unloaded == [OCR]
    assert PROMOTED not in store.markers


@pytest.mark.asyncio
async def test_a_model_never_used_is_kept_until_the_limit_has_passed_since_it_was_first_seen() -> (
    None
):
    frame_engine = FakeModelServer({OCR})
    store = Store()

    await _pass(frame_engine, store, now=NOW)
    assert store.markers[OCR] == Marker(NOW, 0)
    assert frame_engine.unloaded == []

    await _pass(frame_engine, store, now=NOW + IDLE_S - 1)
    assert frame_engine.unloaded == []

    await _pass(frame_engine, store, now=NOW + IDLE_S)
    assert frame_engine.unloaded == [OCR]
    assert store.markers == {}


@pytest.mark.asyncio
async def test_a_model_that_served_a_call_since_the_last_pass_is_kept() -> None:
    """The quiet check: the count moved, whatever the clocks say."""
    old_call_ms = int((NOW - 10_000) * 1000)
    frame_engine = FakeModelServer({FACES}, {FACES: ModelUse(9, old_call_ms)})
    store = Store({FACES: Marker(NOW - 10_000, 7)})

    await _pass(frame_engine, store)

    assert frame_engine.unloaded == []
    assert store.markers[FACES] == Marker(NOW - 10_000, 9)


@pytest.mark.asyncio
async def test_a_model_that_is_no_longer_ready_loses_its_marker_and_starts_over_when_loaded_again() -> (
    None
):
    frame_engine = FakeModelServer(set())
    store = Store({OCR: Marker(NOW - 10_000, 0)})

    await _pass(frame_engine, store)
    assert store.markers == {}

    frame_engine.ready.add(OCR)
    await _pass(frame_engine, store)
    assert frame_engine.unloaded == []
    assert store.markers[OCR] == Marker(NOW, 0)


@pytest.mark.asyncio
async def test_the_marker_is_written_only_when_an_entry_is_new_removed_or_changed() -> None:
    frame_engine = FakeModelServer({OCR})
    store = Store()

    await _pass(frame_engine, store, now=NOW)
    await _pass(frame_engine, store, now=NOW + 60)
    await _pass(frame_engine, store, now=NOW + 120)

    assert store.writes == 1


@pytest.mark.asyncio
async def test_an_unload_that_fails_surfaces_after_the_other_models_were_done() -> None:
    frame_engine = FakeModelServer({OCR, FACES})
    frame_engine.refuse[FACES] = 'Unload failed: model is in use'
    store = Store({OCR: Marker(NOW - 10_000, 0), FACES: Marker(NOW - 10_000, 0)})

    with pytest.raises(IdleUnloadError, match='model is in use') as caught:
        await _pass(frame_engine, store)

    assert list(caught.value.failures) == [FACES]
    assert frame_engine.unloaded == [OCR]
    assert FACES in store.markers
    assert OCR not in store.markers


@pytest.mark.asyncio
async def test_a_model_outside_the_allow_list_is_never_asked_about() -> None:
    frame_engine = FakeModelServer({'some_other_model'})
    store = Store({'some_other_model': Marker(0, 0)})

    await _pass(frame_engine, store)

    assert frame_engine.unloaded == []
    assert store.markers == {}


def test_statistics_are_summed_over_versions_and_read_as_numbers_or_strings() -> None:
    payload = {
        'model_stats': [
            {'inference_count': '5', 'last_inference': '1700000000000'},
            {'inference_count': 2, 'last_inference': 1700000500000},
        ]
    }
    assert rules.use_from_statistics(payload) == ModelUse(7, 1700000500000)
    assert rules.use_from_statistics({'model_stats': [{}]}) == ModelUse(0, 0)


def test_a_marker_that_does_not_parse_is_dropped_not_trusted() -> None:
    raw = {'a': {'since': 5.0, 'count': 1}, 'b': {'since': 'x'}, 'c': 3}
    assert rules.markers_from_json(raw) == {'a': Marker(5.0, 1)}
    assert rules.markers_from_json(None) == {}


def test_the_allow_list_is_the_installers_base_models() -> None:
    """``scripts/lib/model_groups.sh`` lists what each export group loads; the opt-in groups are not base, except the two plate groups, which the plate reading plan lists, and the pose group."""
    root = Path(__file__).resolve().parents[2]
    groups = ('yolo', 'mobileclip', 'faces', 'ocr', 'pe', 'plate_reader', 'plate_detector', 'pose')
    script = (
        f'source scripts/lib/model_groups.sh; for g in {" ".join(groups)}; '
        'do model_setup_group_models "$g"; done'
    )
    out = subprocess.run(
        ['bash', '-c', script], cwd=root, capture_output=True, text=True, check=True, timeout=30
    ).stdout
    # a model a frame-engine service loads itself (the video service's detector) is installed but is not
    # the idle unload's to take: the service does not load it again
    self_loaded = subprocess.run(
        ['bash', '-c', 'source scripts/lib/model_groups.sh; model_setup_service_loaded_models'],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    ).stdout
    # the FP32 face pair is built but loaded only on demand (``make load-face-models``): idle unload still lets it go
    on_demand = {ServedModels.FACE_DETECT_MODEL, ServedModels.ARCFACE_MODEL}
    assert (set(out.split()) - set(self_loaded.split())) | on_demand == set(BASE_MODELS)
