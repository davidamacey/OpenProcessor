"""The checked-in gRPC stubs of the video engine: current with the proto, and generated for a
protobuf and grpc runtime no newer than the one installed (the generated code's own version check
would refuse to import otherwise)."""

from __future__ import annotations

import importlib.util
import re
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import google.protobuf
import grpc
from packaging.version import Version

from src.clients._video_engine_pb import (
    video_engine_v1_pb2 as pb2,
    video_engine_v1_pb2_grpc as pb2_grpc,
)


if TYPE_CHECKING:
    from types import ModuleType

    import pytest

REPO = Path(__file__).resolve().parents[2]


def _generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        'video_engine_stubs', REPO / 'scripts/codegen/video_engine_stubs.py'
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_the_checked_in_stubs_match_the_proto() -> None:
    assert _generator().main(['--check']) == 0


def test_a_stub_that_differs_from_the_proto_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    generator = _generator()
    copy = tmp_path / '_video_engine_pb'
    shutil.copytree(generator.PACKAGE_DIR, copy)
    stale = copy / 'video_engine_v1_pb2.pyi'
    stale.write_text(stale.read_text(encoding='utf-8') + '\nstale: int\n', encoding='utf-8')
    monkeypatch.setattr(generator, 'PACKAGE_DIR', copy)
    assert generator.main(['--check']) == 1


def test_the_stubs_were_generated_for_no_newer_runtime_than_is_installed() -> None:
    text = (REPO / 'src/clients/_video_engine_pb/video_engine_v1_pb2.py').read_text(
        encoding='utf-8'
    )
    match = re.search(r'Protobuf Python Version: ([0-9.]+)', text)
    assert match is not None
    assert Version(match[1]) <= Version(google.protobuf.__version__)
    assert Version(pb2_grpc.GRPC_GENERATED_VERSION) <= Version(grpc.__version__)
    assert pb2.DESCRIPTOR.package == 'op.video_engine.v1'
