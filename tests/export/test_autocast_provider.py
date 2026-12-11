"""export/trt/backend.py: AutoCast's FP32 reference run uses the build card's CUDA provider, never a silent CPU run.

ModelOpt and ONNX Runtime are replaced by small fakes; a real run is the equivalence check on a card.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'export'))

from trt import backend as bk, engine_key as ek


def _fake_ort(
    monkeypatch: pytest.MonkeyPatch, *, available: list[str], used: list[str]
) -> list[Any]:
    sessions: list[Any] = []

    class Session:
        def __init__(self, payload: bytes, providers: list[Any]) -> None:
            sessions.append(providers)

        def get_providers(self) -> list[str]:
            return used

    fake = types.SimpleNamespace(
        get_available_providers=lambda: available, InferenceSession=Session
    )
    monkeypatch.setitem(sys.modules, 'onnxruntime', fake)
    return sessions


def test_the_reference_provider_is_the_build_cards_cuda_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sessions = _fake_ort(
        monkeypatch,
        available=['CUDAExecutionProvider', 'CPUExecutionProvider'],
        used=['CUDAExecutionProvider', 'CPUExecutionProvider'],
    )
    assert bk.reference_providers(0) == ['cuda:0']
    assert sessions == [[('CUDAExecutionProvider', {'device_id': 0, 'use_tf32': 0})]]
    assert bk.os.environ['NVIDIA_TF32_OVERRIDE'] == '0'


def test_no_cuda_provider_is_refused_not_run_on_the_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_ort(monkeypatch, available=['CPUExecutionProvider'], used=['CPUExecutionProvider'])
    with pytest.raises(bk.BuildError, match='CUDA provider'):
        bk.reference_providers(0)


def test_a_cuda_provider_that_falls_back_to_the_cpu_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_ort(
        monkeypatch,
        available=['CUDAExecutionProvider', 'CPUExecutionProvider'],
        used=['CPUExecutionProvider'],
    )
    with pytest.raises(bk.BuildError, match='did not load'):
        bk.reference_providers(0)


def test_bake_fp16_hands_autocast_the_cuda_provider(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_ort(
        monkeypatch,
        available=['CUDAExecutionProvider'],
        used=['CUDAExecutionProvider'],
    )
    seen: dict[str, Any] = {}

    def convert(path: str, **kwargs: Any) -> onnx.ModelProto:
        seen.update(kwargs)
        return onnx.ModelProto()

    autocast_mod = types.SimpleNamespace(convert_to_mixed_precision=convert)
    monkeypatch.setitem(sys.modules, 'modelopt', types.ModuleType('modelopt'))
    monkeypatch.setitem(sys.modules, 'modelopt.onnx', types.SimpleNamespace(autocast=autocast_mod))
    monkeypatch.setitem(sys.modules, 'modelopt.onnx.autocast', autocast_mod)
    bk.TensorRtBackend().bake_fp16(
        tmp_path / 'in.onnx',
        tmp_path / 'out.onnx',
        {'x': np.zeros(1, np.float32)},
        ek.Autocast(data_max=512, init_max=65504, nodes_to_exclude=[], reason='default'),
    )
    assert seen['providers'] == ['cuda:0']
