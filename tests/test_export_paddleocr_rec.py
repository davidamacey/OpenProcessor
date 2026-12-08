"""Tests for the self-contained TensorRT build in
``export/export_paddleocr_rec.py``.

this script runs inside
``api``, which has no docker CLI or docker.sock, and the old
``convert_to_tensorrt_via_trtexec`` shelled out to
``docker exec <TRITON_CONTAINER> trtexec ...`` -- always failing with
"triton-server container is not running" (the container is renamed
``${COMPOSE_PROJECT_NAME}-triton`` post-G-01, and api can't run
docker commands regardless). ``convert_to_tensorrt_via_python_api``
replaces it with the TensorRT Python API directly (same dependency
``export/ultralytics_export.py`` already uses in-process), so these tests
fake ``tensorrt`` itself -- no GPU, no real engine build, no docker.

Further regressions (TRT 11 flag removal, destructive rebuild):
(a) the fake ``tensorrt`` used here originally always exposed
``NetworkDefinitionCreationFlag.EXPLICIT_BATCH``, matching TRT <= 10 and
masking that the real image's TRT 11.1 has no such attribute --
``TestExplicitBatchAcrossTrtVersions`` covers both shapes. (b) the old
code unlinked ``plan_path`` before attempting a rebuild, so a failed
rebuild destroyed a working install; the tests below assert the
opposite of what they used to: a stale plan MUST survive a failed
build.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import MagicMock


if TYPE_CHECKING:
    import pytest

EXPORT_DIR = Path(__file__).resolve().parents[1] / 'export'
if str(EXPORT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPORT_DIR))

import export_paddleocr_rec as rec_export
import ocr_graph
import uint8_input


class _FakeParser:
    def __init__(self, ok: bool = True) -> None:
        self.ok = ok
        self.num_errors = 0 if ok else 1
        self.parsed_bytes: bytes | None = None

    def parse(self, data: bytes) -> bool:
        self.parsed_bytes = data
        return self.ok

    def get_error(self, _i: int) -> str:
        return 'fake parse error'


class _FakeEngine:
    """Stands in for a deserialized ``ICudaEngine`` -- truthy, no I/O."""


def _install_fake_tensorrt(
    monkeypatch: pytest.MonkeyPatch,
    *,
    parse_ok: bool,
    engine: bytes | None,
    explicit_batch_flag_exists: bool = True,
    deserializes_ok: bool = True,
):
    """Inject a minimal fake ``tensorrt`` module into sys.modules covering
    exactly the surface convert_to_tensorrt_via_python_api /
    trt_utils.atomic_write_plan touch.

    ``explicit_batch_flag_exists=False`` simulates TRT 11, which removed
    ``NetworkDefinitionCreationFlag.EXPLICIT_BATCH`` entirely (the
    old code did a bare attribute lookup and crashed).
    ``trt_utils`` is force-reimported so it re-binds to *this* fake module
    instead of a previous test's (trt_utils imports tensorrt lazily,
    per-call, precisely to avoid stale bindings across fakes).
    """
    fake_parser = _FakeParser(ok=parse_ok)

    fake_builder = MagicMock()
    fake_builder.create_builder_config.return_value = MagicMock()
    fake_builder.create_network.return_value = MagicMock()
    fake_builder.create_optimization_profile.return_value = MagicMock()
    fake_builder.build_serialized_network.return_value = engine

    fake_runtime = MagicMock()
    fake_runtime.deserialize_cuda_engine.return_value = _FakeEngine() if deserializes_ok else None

    ns_kwargs = {}
    if explicit_batch_flag_exists:
        ns_kwargs['EXPLICIT_BATCH'] = 0

    fake_trt = types.SimpleNamespace(
        Logger=lambda _level=None: MagicMock(),
        init_libnvinfer_plugins=lambda _logger, _ns: None,
        Builder=lambda _logger: fake_builder,
        Runtime=lambda _logger: fake_runtime,
        MemoryPoolType=types.SimpleNamespace(WORKSPACE=0),
        NetworkDefinitionCreationFlag=types.SimpleNamespace(**ns_kwargs),
        OnnxParser=lambda _network, _logger: fake_parser,
    )
    fake_trt.Logger.INFO = 0
    fake_trt.Logger.ERROR = 0
    monkeypatch.setitem(sys.modules, 'tensorrt', fake_trt)
    monkeypatch.delitem(sys.modules, 'trt_utils', raising=False)
    # Never make a real network call in a unit test.
    monkeypatch.setattr(rec_export, 'unload_models_for_memory', lambda: None)

    # The graph rewrites need a real ONNX file; the files here are stand-in bytes.
    def copy_graph(src: Path, dst: Path, **_kw: object) -> Path:
        Path(dst).write_bytes(Path(src).read_bytes())
        return Path(dst)

    monkeypatch.setattr(uint8_input, 'add_uint8_input', copy_graph)
    monkeypatch.setattr(ocr_graph, 'add_argmax_outputs', copy_graph)
    return fake_builder, fake_parser


class TestExplicitBatchAcrossTrtVersions:
    """Regression coverage for the crash: a bare
    ``trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH`` lookup raises
    ``AttributeError`` on TRT 11, where the flag was removed entirely."""

    def test_builds_when_explicit_batch_flag_is_absent_trt11(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        onnx_path = tmp_path / 'ppocrv6_rec_medium.onnx'
        onnx_path.write_bytes(b'fake-onnx-bytes')
        plan_path = tmp_path / 'models' / 'paddleocr_rec_trt_uint8' / '1' / 'model.plan'
        _install_fake_tensorrt(
            monkeypatch, parse_ok=True, engine=b'fake-engine', explicit_batch_flag_exists=False
        )

        result = rec_export.convert_to_tensorrt_via_python_api(onnx_path, plan_path)

        assert result == plan_path
        assert plan_path.read_bytes() == b'fake-engine'

    def test_builds_when_explicit_batch_flag_is_present_trt10(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        onnx_path = tmp_path / 'ppocrv6_rec_medium.onnx'
        onnx_path.write_bytes(b'fake-onnx-bytes')
        plan_path = tmp_path / 'models' / 'paddleocr_rec_trt_uint8' / '1' / 'model.plan'
        _install_fake_tensorrt(
            monkeypatch, parse_ok=True, engine=b'fake-engine', explicit_batch_flag_exists=True
        )

        result = rec_export.convert_to_tensorrt_via_python_api(onnx_path, plan_path)

        assert result == plan_path
        assert plan_path.read_bytes() == b'fake-engine'


class TestConvertToTensorrtViaPythonApi:
    def test_builds_the_engine_with_no_docker_dependency(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        onnx_path = tmp_path / 'ppocrv6_rec_medium.onnx'
        onnx_path.write_bytes(b'fake-onnx-bytes')
        plan_path = tmp_path / 'models' / 'paddleocr_rec_trt_uint8' / '1' / 'model.plan'

        builder, parser = _install_fake_tensorrt(monkeypatch, parse_ok=True, engine=b'fake-engine')

        result = rec_export.convert_to_tensorrt_via_python_api(onnx_path, plan_path)

        assert result == plan_path
        assert plan_path.read_bytes() == b'fake-engine'
        assert parser.parsed_bytes == b'fake-onnx-bytes'
        # The dynamic shape profile must cover the full advertised range.
        (call,) = builder.create_optimization_profile.return_value.set_shape.call_args_list
        _, kwargs = call
        assert kwargs['min'] == (
            rec_export.MIN_BATCH,
            3,
            rec_export.REC_HEIGHT,
            rec_export.MIN_WIDTH,
        )
        assert kwargs['max'] == (
            rec_export.UINT8_MAX_BATCH,
            3,
            rec_export.REC_HEIGHT,
            rec_export.MAX_WIDTH,
        )

    def test_the_engine_is_built_from_the_uint8_graph_with_the_argmax(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        onnx_path = tmp_path / 'ppocrv6_rec_medium.onnx'
        onnx_path.write_bytes(b'fake-onnx-bytes')
        _, parser = _install_fake_tensorrt(monkeypatch, parse_ok=True, engine=b'fake-engine')
        steps: list[str] = []

        def add_uint8(src: Path, dst: Path, **kw: object) -> Path:
            steps.append('uint8')
            assert kw == {
                'mean': rec_export.UINT8_MEAN,
                'std': rec_export.UINT8_STD,
                'input_name': None,
            }
            dst.write_bytes(b'uint8-graph')
            return dst

        def add_argmax(src: Path, dst: Path, **_kw: object) -> Path:
            steps.append('argmax')
            assert src.read_bytes() == b'uint8-graph'
            dst.write_bytes(b'argmax-graph')
            return dst

        monkeypatch.setattr(uint8_input, 'add_uint8_input', add_uint8)
        monkeypatch.setattr(ocr_graph, 'add_argmax_outputs', add_argmax)

        plan = tmp_path / 'models' / 'paddleocr_rec_trt_uint8' / '1' / 'model.plan'
        assert rec_export.convert_to_tensorrt_via_python_api(onnx_path, plan) == plan
        assert steps == ['uint8', 'argmax']
        assert parser.parsed_bytes == b'argmax-graph'

    def test_onnx_parse_failure_returns_none_not_an_exception(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        onnx_path = tmp_path / 'bad.onnx'
        onnx_path.write_bytes(b'not-a-real-onnx-graph')
        plan_path = tmp_path / 'model.plan'
        _install_fake_tensorrt(monkeypatch, parse_ok=False, engine=b'unused')

        result = rec_export.convert_to_tensorrt_via_python_api(onnx_path, plan_path)

        assert result is None
        assert not plan_path.exists()

    def test_engine_build_failure_returns_none(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        onnx_path = tmp_path / 'ok.onnx'
        onnx_path.write_bytes(b'fake-onnx-bytes')
        plan_path = tmp_path / 'model.plan'
        _install_fake_tensorrt(monkeypatch, parse_ok=True, engine=None)

        result = rec_export.convert_to_tensorrt_via_python_api(onnx_path, plan_path)

        assert result is None

    def test_stale_plan_survives_a_failed_rebuild(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A leftover, WORKING plan from a previous run
        must survive a failed rebuild -- the old code unlinked it before
        even attempting the build, so a bad rerun destroyed a good
        install."""
        plan_path = tmp_path / 'model.plan'
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_bytes(b'working-engine-from-a-previous-run')
        onnx_path = tmp_path / 'ok.onnx'
        onnx_path.write_bytes(b'fake-onnx-bytes')
        _install_fake_tensorrt(monkeypatch, parse_ok=True, engine=None)

        result = rec_export.convert_to_tensorrt_via_python_api(onnx_path, plan_path)

        assert result is None
        assert plan_path.exists()
        assert plan_path.read_bytes() == b'working-engine-from-a-previous-run'

    def test_stale_plan_survives_an_engine_that_fails_validation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``build_serialized_network`` can return non-None bytes that
        still don't deserialize into a usable engine; that must not
        clobber a working plan either."""
        plan_path = tmp_path / 'model.plan'
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_bytes(b'working-engine-from-a-previous-run')
        onnx_path = tmp_path / 'ok.onnx'
        onnx_path.write_bytes(b'fake-onnx-bytes')
        _install_fake_tensorrt(
            monkeypatch, parse_ok=True, engine=b'garbage-engine-bytes', deserializes_ok=False
        )

        result = rec_export.convert_to_tensorrt_via_python_api(onnx_path, plan_path)

        assert result is None
        assert plan_path.read_bytes() == b'working-engine-from-a-previous-run'

    def test_successful_rebuild_replaces_a_stale_plan(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        plan_path = tmp_path / 'model.plan'
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan_path.write_bytes(b'old-engine')
        onnx_path = tmp_path / 'ok.onnx'
        onnx_path.write_bytes(b'fake-onnx-bytes')
        _install_fake_tensorrt(monkeypatch, parse_ok=True, engine=b'new-engine')

        result = rec_export.convert_to_tensorrt_via_python_api(onnx_path, plan_path)

        assert result == plan_path
        assert plan_path.read_bytes() == b'new-engine'

    def test_no_leftover_temp_file_after_a_successful_build(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        plan_path = tmp_path / 'models' / 'paddleocr_rec_trt_uint8' / '1' / 'model.plan'
        onnx_path = tmp_path / 'ok.onnx'
        onnx_path.write_bytes(b'fake-onnx-bytes')
        _install_fake_tensorrt(monkeypatch, parse_ok=True, engine=b'fake-engine')

        rec_export.convert_to_tensorrt_via_python_api(onnx_path, plan_path)

        assert sorted(p.name for p in plan_path.parent.iterdir()) == ['model.plan']


def test_main_fails_loudly_when_tensorrt_conversion_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fail-open half: main() used to always return 0, even when
    the whole point of the run (an installed model.plan) never happened."""
    monkeypatch.setattr(rec_export, 'check_onnx_exists', lambda: True)
    monkeypatch.setattr(rec_export, 'dictionary_problem', lambda *_a: None)
    monkeypatch.setattr(rec_export, 'ONNX_PATH', tmp_path / 'ppocrv6_rec_medium.onnx')
    rec_export.ONNX_PATH.write_bytes(b'fake-onnx-bytes')
    monkeypatch.setattr(rec_export, 'verify_onnx_model', lambda _p: {'ok': True})
    monkeypatch.setattr(rec_export, 'test_onnx_inference', lambda _p: True)
    monkeypatch.setattr(rec_export, 'convert_to_tensorrt_via_python_api', lambda *_a, **_k: None)
    monkeypatch.setattr(sys, 'argv', ['export_paddleocr_rec.py'])

    assert rec_export.main() == 1


def _model_yml(tmp_path: Path, chars: list[str]) -> Path:
    path = tmp_path / 'inference.yml'
    path.write_text(json.dumps({'PostProcess': {'character_dict': chars}}), encoding='utf-8')
    return path


def _dict_file(tmp_path: Path, chars: list[str]) -> Path:
    path = tmp_path / 'dict.txt'
    path.write_text('\n'.join(chars) + '\n', encoding='utf-8')
    return path


def test_the_committed_dictionary_is_what_the_model_repo_lists(tmp_path: Path) -> None:
    chars = ['a', 'b', '"', '#']
    problem = rec_export.dictionary_problem(
        _model_yml(tmp_path, chars), _dict_file(tmp_path, chars)
    )
    assert problem is None


def test_a_dictionary_that_differs_from_the_model_repo_refuses_the_build(tmp_path: Path) -> None:
    yml = _model_yml(tmp_path, ['a', 'b', 'c'])
    assert rec_export.dictionary_problem(yml, _dict_file(tmp_path, ['a', 'c', 'b'])) is not None
    assert rec_export.dictionary_problem(yml, _dict_file(tmp_path, ['a', 'b'])) is not None


def test_a_missing_model_yml_refuses_the_build(tmp_path: Path) -> None:
    problem = rec_export.dictionary_problem(tmp_path / 'none.yml', _dict_file(tmp_path, ['a']))
    assert problem is not None


def test_main_refuses_a_build_when_the_dictionary_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rec_export, 'check_onnx_exists', lambda: True)
    monkeypatch.setattr(rec_export, 'dictionary_problem', lambda *_a: 'different')
    monkeypatch.setattr(sys, 'argv', ['export_paddleocr_rec.py'])
    assert rec_export.main() == 1


def test_the_committed_dictionary_is_the_pinned_yml_of_the_real_model_repo() -> None:
    """JSON is YAML: the real file is checked in the download test; here only the committed side parses."""
    lines = rec_export.DICT_PATH.read_text(encoding='utf-8').split('\n')
    assert len(lines) - 1 + 2 == rec_export.NUM_CHARS
