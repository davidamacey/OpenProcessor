#!/usr/bin/env python3
"""Generate (or ``--check``) the Python stubs of the video engine's gRPC contract.

Source: ``native/video_engine/proto/video_engine_v1.proto`` (the engine owns it). Output:
``src/clients/_video_engine_pb/`` with ``video_engine_v1_pb2.py`` and ``video_engine_v1_pb2_grpc.py``
from ``grpc_tools.protoc`` (gRPC Python's quick start, https://grpc.io/docs/languages/python/basics/)
and the typed ``.pyi`` beside each from mypy-protobuf's ``--mypy_out`` and ``--mypy_grpc_out``
(https://github.com/nipunn1313/mypy-protobuf#readme).

protoc writes the import of the generated ``_pb2`` module from the proto's path under the include
folder, so the proto is staged under the package's own path in a temporary include folder and the
``_grpc`` file imports ``src.clients._video_engine_pb.video_engine_v1_pb2``; no generated line is
edited by hand. Needs ``grpcio-tools`` and ``mypy-protobuf`` (``requirements-test.txt``).

Usage:

    python3 scripts/codegen/video_engine_stubs.py [--check]
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
PROTO = REPO_ROOT / 'native' / 'video_engine' / 'proto' / 'video_engine_v1.proto'
PACKAGE_REL = Path('src') / 'clients' / '_video_engine_pb'
PACKAGE_DIR = REPO_ROOT / PACKAGE_REL
INIT_TEXT = (
    '"""Generated gRPC stubs of the video engine (``scripts/codegen/video_engine_stubs.py``)."""\n'
)
_BIN = Path(sys.executable).parent


def _protoc(include: Path, out: Path) -> None:
    from grpc_tools import protoc

    staged = include / PACKAGE_REL / PROTO.name
    staged.parent.mkdir(parents=True)
    shutil.copyfile(PROTO, staged)
    (out / PACKAGE_REL).mkdir(parents=True)
    argv = [
        'protoc',
        f'-I{include}',
        f'--plugin=protoc-gen-mypy={_BIN / "protoc-gen-mypy"}',
        f'--plugin=protoc-gen-mypy_grpc={_BIN / "protoc-gen-mypy_grpc"}',
        f'--python_out={out}',
        f'--grpc_python_out={out}',
        f'--mypy_out={out}',
        f'--mypy_grpc_out={out}',
        str(staged),
    ]
    if protoc.main(argv) != 0:
        raise RuntimeError('protoc failed on the video engine proto')
    (out / PACKAGE_REL / '__init__.py').write_text(INIT_TEXT, encoding='utf-8')


def render() -> dict[str, str]:
    """File name -> text of every generated file."""
    with tempfile.TemporaryDirectory(prefix='video-engine-stubs-') as tmp:
        include, out = Path(tmp, 'include'), Path(tmp, 'out')
        include.mkdir()
        out.mkdir()
        _protoc(include, out)
        return {
            p.name: p.read_text(encoding='utf-8') for p in sorted((out / PACKAGE_REL).iterdir())
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Do not write; exit 1 on drift.')
    args = parser.parse_args(argv)
    files = render()
    current = {p.name: p.read_text(encoding='utf-8') for p in PACKAGE_DIR.glob('*') if p.is_file()}
    if args.check:
        drift = sorted(
            name for name in files.keys() | current.keys() if files.get(name) != current.get(name)
        )
        if drift:
            sys.stderr.write(
                f'video engine stubs out of date: {", ".join(drift)}; run this script\n'
            )
            return 1
        return 0
    PACKAGE_DIR.mkdir(parents=True, exist_ok=True)
    for name in current.keys() - files.keys():
        (PACKAGE_DIR / name).unlink()
    for name, text in files.items():
        (PACKAGE_DIR / name).write_text(text, encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
