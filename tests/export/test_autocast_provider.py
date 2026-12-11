"""export/trt/backend.py: AutoCast's FP32 reference run uses the build card's CUDA provider, never a silent CPU run.

ModelOpt and ONNX Runtime are replaced by small fakes; a real run is the equivalence check on a card.
"""

from __future__ import annotations

import contextlib
import sys
import types
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'export'))

from trt import backend as bk, engine_key as ek, streaming_reference as sr


if TYPE_CHECKING:
    from collections.abc import Iterator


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


def test_the_reference_run_leaves_no_tf32_variable_for_the_tensorrt_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # TensorRT records NVIDIA_TF32_OVERRIDE in the engine and refuses to load it where the value differs.
    monkeypatch.delenv('NVIDIA_TF32_OVERRIDE', raising=False)
    _fake_ort(
        monkeypatch,
        available=['CUDAExecutionProvider'],
        used=['CUDAExecutionProvider'],
    )
    bk.reference_providers(0)
    assert 'NVIDIA_TF32_OVERRIDE' not in bk.os.environ


def test_the_reference_sessions_run_without_tf32_through_the_provider_option() -> None:
    assert sr.without_tf32(['CUDAExecutionProvider']) == [
        ('CUDAExecutionProvider', {'use_tf32': 0})
    ]
    assert sr.without_tf32(
        [('CUDAExecutionProvider', {'device_id': 1}), 'CPUExecutionProvider']
    ) == [
        ('CUDAExecutionProvider', {'device_id': 1, 'use_tf32': 0}),
        'CPUExecutionProvider',
    ]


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
    entered: list[bool] = []

    @contextlib.contextmanager
    def streaming() -> Iterator[None]:
        entered.append(True)
        yield

    monkeypatch.setattr(bk, 'streaming_reference', streaming)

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
    assert entered == [True]


def test_running_stats_equal_the_all_at_once_aggregate() -> None:
    rng = np.random.default_rng(3)
    batches = [
        {
            'x': rng.normal(0, s, (1, 4, 3)).astype(np.float32),
            'y': rng.normal(5, s, (1, 6)).astype(np.float32),
        }
        for s in (1.0, 40.0, 3.0)
    ]
    stats = sr.RunningStats()
    for batch in batches:
        stats.add(batch)
    got = dict(stats.items())
    for name in ('x', 'y'):
        every = np.concatenate([b[name].ravel() for b in batches])
        peak, low, high, shape = got[name]
        assert (peak, low, high) == (
            float(np.max(np.abs(every))),
            float(np.min(every)),
            float(np.max(every)),
        )
        assert shape == batches[0][name].shape


def test_running_stats_hold_one_entry_per_tensor_not_per_batch() -> None:
    stats = sr.RunningStats()
    for _ in range(50):
        stats.add({'x': np.ones((1, 8), np.float32)})
    assert len(list(stats.items())) == 1


def test_streaming_reference_swaps_the_runner_and_restores_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = object()
    convert = types.SimpleNamespace(ReferenceRunner=original)
    monkeypatch.setitem(sys.modules, 'modelopt.onnx.autocast.convert', convert)
    monkeypatch.setitem(sys.modules, 'modelopt', types.ModuleType('modelopt'))
    streaming = type('Streaming', (), {})
    monkeypatch.setattr(sr, 'streaming_runner_class', lambda: streaming)
    with sr.streaming_reference():
        assert convert.ReferenceRunner is streaming
    assert convert.ReferenceRunner is original
