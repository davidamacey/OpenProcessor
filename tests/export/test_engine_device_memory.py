"""The device memory an export job records for a model: the frame engine's own per-model gauge for a
native family, Triton's growth of used memory for every other model."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from src.clients import model_server


EXPORT_DIR = Path(__file__).resolve().parents[2] / 'export'
if str(EXPORT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPORT_DIR))

import engine_facts
import export_tasks


METRICS = """\
# HELP op_frame_engine_model_device_bytes Device bytes the model holds.
# TYPE op_frame_engine_model_device_bytes gauge
op_frame_engine_model_device_bytes{model="yolo26_small_trt"} 1572864000
op_frame_engine_model_device_bytes{model="pe_image_encoder"} 0
op_frame_engine_model_device_bytes{model="mobileclip2_s2_text_encoder"} 220200960
# HELP nv_gpu_memory_used_bytes not the engine's
# TYPE nv_gpu_memory_used_bytes gauge
nv_gpu_memory_used_bytes{gpu_uuid="a"} 999
"""


def test_the_gauge_of_one_model_is_read_in_mib() -> None:
    assert engine_facts.model_device_mib(METRICS, 'yolo26_small_trt') == 1500
    assert engine_facts.model_device_mib(METRICS, 'mobileclip2_s2_text_encoder') == 210


def test_a_model_the_engine_holds_nothing_for_has_no_measure() -> None:
    assert (
        engine_facts.model_device_mib(METRICS, 'pe_image_encoder') is None
    )  # a gauge of 0: not loaded
    assert engine_facts.model_device_mib(METRICS, 'unknown') is None
    assert engine_facts.model_device_mib('', 'yolo26_small_trt') is None


class _Control:
    def __init__(self, *, loads: bool = True) -> None:
        self.calls: list[tuple[str, str]] = []
        self.loads = loads

    async def load_model(self, name: str) -> tuple[bool, str]:
        self.calls.append(('load', name))
        return (True, 'ok') if self.loads else (False, 'over budget')

    async def unload_model(self, name: str) -> tuple[bool, str]:
        self.calls.append(('unload', name))
        return True, 'ok'


@pytest.fixture
def engine_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Control:
    folder = tmp_path / 'yolo26_small_trt' / '1'
    folder.mkdir(parents=True)
    (folder / 'model.json').write_text('{"architecture": "yolo26"}', encoding='utf-8')
    monkeypatch.setenv('OP_TRITON_MODEL_REPO', str(tmp_path))
    monkeypatch.setenv(model_server.NATIVE_FAMILIES_ENV, 'yolo')
    model_server._family_cache.clear()
    control = _Control()
    monkeypatch.setattr(export_tasks, 'TritonControlService', lambda: control)

    async def gauge(name: str) -> int | None:
        return engine_facts.model_device_mib(METRICS, name)

    monkeypatch.setattr(export_tasks, '_engine_model_mib', gauge)

    async def triton_memory(_host: str) -> float:
        pytest.fail('Triton metrics were read for a native model')

    monkeypatch.setattr(export_tasks, '_triton_memory_mib', triton_memory)
    return control


@pytest.mark.asyncio
async def test_a_native_model_is_measured_by_the_engines_gauge_and_unloaded_unless_kept(
    engine_model: _Control,
) -> None:
    assert await export_tasks._load_and_measure('yolo26_small_trt', keep=False) == (True, 1500)
    assert engine_model.calls == [('load', 'yolo26_small_trt'), ('unload', 'yolo26_small_trt')]
    engine_model.calls.clear()
    assert await export_tasks._load_and_measure('yolo26_small_trt', keep=True) == (True, 1500)
    assert engine_model.calls == [('load', 'yolo26_small_trt')]


@pytest.mark.asyncio
async def test_a_native_load_the_engine_refuses_is_not_measured(engine_model: _Control) -> None:
    engine_model.loads = False
    assert await export_tasks._load_and_measure('yolo26_small_trt', keep=True) == (False, None)


@pytest.mark.asyncio
async def test_a_model_whose_manifest_cannot_be_read_is_not_loaded(
    engine_model: _Control, tmp_path: Path
) -> None:
    (tmp_path / 'yolo26_small_trt' / '1' / 'model.json').write_text('{', encoding='utf-8')
    assert await export_tasks._load_and_measure('yolo26_small_trt', keep=True) == (False, None)
    assert engine_model.calls == []


@pytest.mark.asyncio
async def test_a_model_of_another_family_is_measured_on_triton(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv('OP_TRITON_MODEL_REPO', str(tmp_path))
    monkeypatch.setenv(model_server.NATIVE_FAMILIES_ENV, 'clip')
    model_server._family_cache.clear()
    control = _Control()
    monkeypatch.setattr(export_tasks, 'TritonControlService', lambda: control)
    used = iter([1000.0, 1300.0])

    async def triton_memory(_host: str) -> float:
        return next(used)

    monkeypatch.setattr(export_tasks, '_triton_memory_mib', triton_memory)

    async def engine_gauge(_name: str) -> Any:
        pytest.fail('the engine was asked about a Triton model')

    monkeypatch.setattr(export_tasks, '_engine_model_mib', engine_gauge)
    assert await export_tasks._load_and_measure('yolo26_small_trt', keep=True) == (True, 300)
