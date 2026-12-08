"""The one-shot plan builder of the export image: Polygraphy's Python API with the profile and
workspace the installer used to pass to ``trtexec``.

``tensorrt`` and ``polygraphy`` are faked (recording every call), so no GPU or wheel is needed.
Polygraphy 0.53.6 API read: ``Profile.add``, ``CreateConfig(profiles, memory_pool_limits, tf32)``,
``NetworkFromOnnxPath``, ``EngineBytesFromNetwork`` (a loader is called to build).
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from typing import Any

import pytest


EXPORT_DIR = Path(__file__).resolve().parents[2] / 'export'
GB = 1 << 30


class _Recorder:
    def __init__(self, engine_bytes: bytes) -> None:
        self.calls: dict[str, Any] = {}
        self.engine_bytes = engine_bytes


def _install_fakes(monkeypatch: pytest.MonkeyPatch, engine_bytes: bytes = b'PLAN') -> _Recorder:
    rec = _Recorder(engine_bytes)

    class Profile(dict):
        def add(self, name: str, min: tuple, opt: tuple, max: tuple) -> Profile:
            self[name] = (min, opt, max)
            return self

    def create_config(**kwargs: Any) -> dict[str, Any]:
        rec.calls['config'] = kwargs
        return kwargs

    def network_from_onnx_path(path: str, **kwargs: Any) -> tuple[str, dict]:
        rec.calls['onnx'] = (path, kwargs)
        return ('network', kwargs)

    class EngineBytesFromNetwork:
        def __init__(self, network: Any, config: Any = None) -> None:
            rec.calls['network'] = network
            rec.calls['engine_config'] = config

        def __call__(self) -> bytes:
            rec.calls['built'] = True
            return rec.engine_bytes

    poly = types.ModuleType('polygraphy.backend.trt')
    for attr, value in (
        ('Profile', Profile),
        ('CreateConfig', create_config),
        ('NetworkFromOnnxPath', network_from_onnx_path),
        ('EngineBytesFromNetwork', EngineBytesFromNetwork),
    ):
        setattr(poly, attr, value)
    trt = types.SimpleNamespace(MemoryPoolType=types.SimpleNamespace(WORKSPACE='WORKSPACE'))
    for name, module in (
        ('polygraphy', types.ModuleType('polygraphy')),
        ('polygraphy.backend', types.ModuleType('polygraphy.backend')),
        ('polygraphy.backend.trt', poly),
        ('tensorrt', trt),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return rec


class _HostMemory:
    """A TensorRT ``IHostMemory`` stand-in: a buffer with ``nbytes`` and no ``len()``."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self.nbytes = len(data)

    def __buffer__(self, flags: int) -> memoryview:
        return memoryview(self._data)


@pytest.fixture
def builder(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(EXPORT_DIR))
    monkeypatch.delitem(sys.modules, 'build_pe_engine', raising=False)
    monkeypatch.delitem(sys.modules, 'trt_utils', raising=False)
    return importlib.import_module('build_pe_engine')


def test_the_profile_and_workspace_are_what_the_old_trtexec_flags_set(
    builder, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rec = _install_fakes(monkeypatch)
    plan = tmp_path / 'm' / '1' / 'model.plan'
    written: list[tuple[bytes, Path]] = []
    monkeypatch.setattr(
        builder.trt_utils,
        'atomic_write_plan',
        lambda data, path: written.append((data, Path(path))),
    )

    rc = builder.main(
        [
            '--onnx', str(tmp_path / 'pe.u8.onnx'),
            '--plan', str(plan),
            '--min-shapes', 'images:1x3x336x336',
            '--opt-shapes', 'images:8x3x336x336',
            '--max-shapes', 'images:32x3x336x336',
            '--workspace-gb', '8',
        ]
    )  # fmt: skip

    assert rc == 0
    assert rec.calls['onnx'][0] == str(tmp_path / 'pe.u8.onnx')
    config = rec.calls['config']
    assert config['profiles'] == [
        {'images': ((1, 3, 336, 336), (8, 3, 336, 336), (32, 3, 336, 336))}
    ]
    assert config['memory_pool_limits'] == {'WORKSPACE': 8 * GB}
    assert config['tf32'] is True  # trtexec leaves TF32 on; Polygraphy clears it unless asked
    assert rec.calls['built'] is True
    assert written == [(b'PLAN', plan)]


def test_a_build_without_a_workspace_flag_takes_trt_build_settings_for_its_model(
    builder, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The bench stand-in tool names no workspace: the one helper decides (default 4 GB, the env override)."""
    rec = _install_fakes(monkeypatch)
    monkeypatch.setattr(builder.trt_utils, 'atomic_write_plan', lambda data, path: None)
    monkeypatch.delenv('OP_TRT_BUILD_TARGET', raising=False)
    monkeypatch.delenv('GPU_PROFILE', raising=False)
    argv = [
        '--onnx', 'x.onnx', '--plan', str(tmp_path / 'null_detector_640' / '1' / 'model.plan'),
        '--min-shapes', 'x:1x3x4x4', '--opt-shapes', 'x:2x3x4x4', '--max-shapes', 'x:4x3x4x4',
    ]  # fmt: skip
    monkeypatch.delenv('OP_TRT_WORKSPACE_GB', raising=False)
    assert builder.main(argv) == 0
    assert rec.calls['config']['memory_pool_limits'] == {'WORKSPACE': 4 * GB}
    monkeypatch.setenv('OP_TRT_WORKSPACE_GB', '3')
    assert builder.main(argv) == 0
    assert rec.calls['config']['memory_pool_limits'] == {'WORKSPACE': 3 * GB}


def test_a_failed_build_installs_nothing_and_exits_nonzero(
    builder, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fakes(monkeypatch, engine_bytes=b'')
    written: list[Any] = []
    monkeypatch.setattr(builder.trt_utils, 'atomic_write_plan', lambda *a: written.append(a))

    rc = builder.main(
        [
            '--onnx', 'x.onnx', '--plan', str(tmp_path / 'model.plan'),
            '--min-shapes', 'x:1x3x4x4', '--opt-shapes', 'x:2x3x4x4', '--max-shapes', 'x:4x3x4x4',
            '--workspace-gb', '1',
        ]
    )  # fmt: skip

    assert rc == 1
    assert written == []


@pytest.mark.parametrize(
    'spec',
    ['images', 'images:', 'images:1x-3', 'images:1xax3', ':1x3x4x4', 'images:0x3x4x4'],
)
def test_a_malformed_shape_is_refused_by_name(builder, spec: str) -> None:
    with pytest.raises(ValueError, match='shape'):
        builder.parse_shapes(spec)


def test_the_three_shapes_must_name_one_input_and_be_ordered(builder) -> None:
    with pytest.raises(ValueError, match='input'):
        builder.profile_from_shapes('a:1x3x4x4', 'b:2x3x4x4', 'a:4x3x4x4')
    with pytest.raises(ValueError, match='min <= opt <= max'):
        builder.profile_from_shapes('a:4x3x4x4', 'a:2x3x4x4', 'a:8x3x4x4')


def test_the_workspace_must_be_a_whole_number_of_gb(builder) -> None:
    with pytest.raises(SystemExit):
        builder.main(
            [
                '--onnx', 'x.onnx', '--plan', 'p', '--min-shapes', 'x:1x1', '--opt-shapes', 'x:1x1',
                '--max-shapes', 'x:1x1', '--workspace-gb', '0',
            ]
        )  # fmt: skip


def test_a_host_memory_plan_is_written_and_reported_without_len(
    builder, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Polygraphy returns TensorRT's ``IHostMemory``, which has the buffer protocol and ``nbytes``
    but no ``len()`` (TensorRT Python ``IHostMemory``): the build must not exit 1 after writing."""
    rec = _install_fakes(monkeypatch)
    rec.engine_bytes = _HostMemory(b'PLAN')  # type: ignore[assignment]
    written: list[tuple[bytes, Path]] = []
    monkeypatch.setattr(
        builder.trt_utils,
        'atomic_write_plan',
        lambda data, path: written.append((data, Path(path))),
    )
    plan = tmp_path / 'm' / '1' / 'model.plan'

    rc = builder.main(
        [
            '--onnx', str(tmp_path / 'pe.onnx'),
            '--plan', str(plan),
            '--min-shapes', 'images:1x3x336x336',
            '--opt-shapes', 'images:8x3x336x336',
            '--max-shapes', 'images:32x3x336x336',
            '--workspace-gb', '8',
        ]
    )  # fmt: skip

    assert rc == 0
    assert written == [(b'PLAN', plan)]
    assert '4 bytes' in capsys.readouterr().out
