"""The package's floors are what its generated code needs, and the generator says what it misses."""

from __future__ import annotations

import importlib.util
import re
import tomllib
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any

from packaging.requirements import Requirement


if TYPE_CHECKING:
    import pytest


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'clients' / 'python'
STUBS = PACKAGE / 'src' / 'openprocessor_vision' / '_pb'
PROJECT = tomllib.loads((PACKAGE / 'pyproject.toml').read_text(encoding='utf-8'))['project']
DEPENDENCIES = {
    requirement.name: requirement
    for requirement in map(
        Requirement,
        [*PROJECT['dependencies'], *chain.from_iterable(PROJECT['optional-dependencies'].values())],
    )
}


def _floor(name: str) -> str:
    return next(s.version for s in DEPENDENCIES[name].specifier if s.operator == '>=')


def test_the_floors_are_the_versions_the_stubs_were_made_for() -> None:
    message = (STUBS / 'vision_pb2.py').read_text(encoding='utf-8')
    service = (STUBS / 'vision_pb2_grpc.py').read_text(encoding='utf-8')
    protobuf = re.search(r'# Protobuf Python Version: (\S+)', message)
    grpcio = re.search(r"GRPC_GENERATED_VERSION = '([^']+)'", service)
    assert protobuf is not None
    assert grpcio is not None
    assert _floor('protobuf') == protobuf[1]
    assert _floor('grpcio') == grpcio[1]


def test_the_products_own_pins_satisfy_the_package() -> None:
    """One environment can hold both: the tests here run in it."""
    pins: dict[str, str] = {}
    for name in ('requirements.txt', 'requirements-test.txt'):
        text = (ROOT / 'requirements' / name).read_text(encoding='utf-8')
        pins |= {m[1].lower(): m[2] for m in re.finditer(r'^([\w.-]+)==([\w.]+)', text, re.M)}
    for name, requirement in DEPENDENCIES.items():
        assert pins.get(name) is not None, f'{name} is pinned nowhere'
        assert requirement.specifier.contains(pins[name]), f'{requirement} excludes {pins[name]}'


def _generator() -> Any:
    spec = importlib.util.spec_from_file_location(
        'vision_client_stubs', ROOT / 'scripts' / 'codegen' / 'vision_client_stubs.py'
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_generator_says_when_the_contract_file_is_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / 'vision.proto'
    before = sorted((p.name, p.stat().st_mtime_ns) for p in STUBS.glob('*'))
    assert _generator().main(['--proto', str(missing)]) == 1
    assert f'the contract file is missing: {missing}' in capsys.readouterr().err
    assert sorted((p.name, p.stat().st_mtime_ns) for p in STUBS.glob('*')) == before


def test_the_product_images_do_not_take_the_client() -> None:
    ignored = (ROOT / '.dockerignore').read_text(encoding='utf-8').splitlines()
    assert 'clients/' in ignored
