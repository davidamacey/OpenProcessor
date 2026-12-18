"""export/trt/backend.py: an engine of many optimisation profiles shares one set of weights.

TensorRT may give every profile after the first its own weight memory unless the profile's ``extra_memory_target``
says otherwise (TensorRT 11.5 Python API, ``IOptimizationProfile.extra_memory_target``: "1.0" is the unconstrained
default, "0.0" asks for "no additional weight memory"). On the RTX 3080 Ti (RR2, 17 Dec 2026) the OCR detector's 15
profiles came out at 2.9 GB of weights in FP16 and 6.1 GB in FP32, 98 % zeros, against 54 MB and 119 MB for the same
recipe on an A6000; loading it asked a 12 GB card for 5.9 GB in one block and the engine could not start.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'export'))

from trt import backend as bk, engine_key as ek


class _Profile:
    extra_memory_target: float  # set by the build, never by the fake

    def __init__(self) -> None:
        self.shapes: list[Any] = []

    def set_shape(self, *args: Any) -> None:
        self.shapes.append(args)


class _Config:
    def __init__(self) -> None:
        self.profiles: list[_Profile] = []
        self.builder_optimization_level = 0

    def set_memory_pool_limit(self, *_: Any) -> None:
        pass

    def clear_flag(self, *_: Any) -> None:
        pass

    def add_optimization_profile(self, profile: _Profile) -> None:
        self.profiles.append(profile)

    def create_timing_cache(self, _: bytes) -> object:
        return object()

    def set_timing_cache(self, *_: Any) -> None:
        pass


def _fake_tensorrt(config: _Config) -> types.ModuleType:
    network = types.SimpleNamespace(get_input=lambda _: types.SimpleNamespace(name='images'))

    class Builder:
        def __init__(self, _: Any) -> None:
            pass

        def create_network(self, _: int) -> Any:
            return network

        def create_builder_config(self) -> _Config:
            return config

        def create_optimization_profile(self) -> _Profile:
            return _Profile()

        def build_serialized_network(self, *_: Any) -> None:
            return None  # stops the build once the profiles are set: nothing below needs a card

    class OnnxParser:
        def __init__(self, *_: Any) -> None:
            pass

        def parse_from_file(self, _: str) -> bool:
            return True

    class Logger:
        INFO = 0

        def __init__(self, _: int) -> None:
            pass

    trt = types.ModuleType('tensorrt')
    for name, value in {
        'Logger': Logger,
        'Builder': Builder,
        'OnnxParser': OnnxParser,
        'MemoryPoolType': types.SimpleNamespace(WORKSPACE=0),
        'BuilderFlag': types.SimpleNamespace(TF32=0),
    }.items():
        setattr(trt, name, value)
    return trt


def test_every_profile_after_the_first_asks_for_no_weight_memory_of_its_own(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = _Config()
    monkeypatch.setitem(sys.modules, 'tensorrt', _fake_tensorrt(config))
    monkeypatch.delenv(bk.TF32_VARIABLE, raising=False)
    shapes = [(736, 992), (992, 736), (1440, 1920), (1920, 1440)]
    profiles = [
        bk.Profile(shapes=ek.ShapeRange.fixed(s), min_batch=1, opt_batch=1, max_batch=1)
        for s in shapes
    ]
    with pytest.raises(bk.BuildError, match='returned no plan'):
        bk.TensorRtBackend().build(
            tmp_path / 'model.onnx',
            profiles,
            tf32=True,
            optimization_level=3,
            timing_cache=tmp_path / 'timing',
        )
    assert [p.shapes[0][2][2:] for p in config.profiles] == shapes
    # TensorRT ignores the target on the first profile; it owns the one set of weights the others share.
    assert not hasattr(config.profiles[0], 'extra_memory_target')
    assert [p.extra_memory_target for p in config.profiles[1:]] == [0.0] * (len(shapes) - 1)
