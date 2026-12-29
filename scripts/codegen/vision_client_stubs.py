#!/usr/bin/env python3
"""Generate (or ``--check``) the stubs of the shared engine's gRPC contract for the Python client.

Source: ``engine/crates/op_vision_proto/proto/op/vision/v1beta1/vision.proto`` (the contract crate owns
it; ``--proto`` names another copy). Output: ``clients/python/src/openprocessor_vision/_pb/`` with
``vision_pb2.py`` and ``vision_pb2_grpc.py`` from ``grpc_tools.protoc``
(https://grpc.io/docs/languages/python/basics/) and the typed ``.pyi`` beside each from mypy-protobuf
(https://github.com/nipunn1313/mypy-protobuf#readme).

The oldest runtimes the stubs load on are those of the generator: a runtime must never be older than the
code made for it (https://protobuf.dev/support/cross-version-runtime-guarantee/), and the generated
``_grpc`` file refuses an older ``grpcio``. ``grpcio-tools`` is pinned in ``requirements-test.txt``; the
floors in ``clients/python/pyproject.toml`` follow it (``tests/vision_client/test_packaging.py``).

protoc writes the import of the generated ``_pb2`` module from the proto's path under the include
folder, so the proto is staged under the package's own path in a temporary include folder; no
generated line is edited by hand.

Usage:

    python3 scripts/codegen/vision_client_stubs.py [--check] [--proto PATH]
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
PROTO = REPO_ROOT / 'engine/crates/op_vision_proto/proto/op/vision/v1beta1/vision.proto'
PACKAGE_REL = Path('openprocessor_vision') / '_pb'
PACKAGE_DIR = REPO_ROOT / 'clients' / 'python' / 'src' / PACKAGE_REL
INIT_TEXT = (
    '"""Generated stubs of ``op.vision.v1beta1`` (``scripts/codegen/vision_client_stubs.py``)."""\n'
)
_BIN = Path(sys.executable).parent


def _protoc(proto: Path, include: Path, out: Path) -> None:
    import grpc_tools
    from grpc_tools import protoc

    staged = include / PACKAGE_REL / proto.name
    staged.parent.mkdir(parents=True)
    shutil.copyfile(proto, staged)
    out.mkdir()
    argv = [
        'protoc',
        f'-I{include}',
        # google/protobuf/duration.proto, shipped with the generator
        f'-I{Path(grpc_tools.__file__).parent / "_proto"}',
        f'--plugin=protoc-gen-mypy={_BIN / "protoc-gen-mypy"}',
        f'--plugin=protoc-gen-mypy_grpc={_BIN / "protoc-gen-mypy_grpc"}',
        f'--python_out={out}',
        f'--grpc_python_out={out}',
        f'--mypy_out={out}',
        f'--mypy_grpc_out={out}',
        str(staged),
    ]
    if protoc.main(argv) != 0:
        raise RuntimeError(f'protoc failed on {proto}')
    (out / PACKAGE_REL / '__init__.py').write_text(INIT_TEXT, encoding='utf-8')


def render(proto: Path) -> dict[str, str]:
    """File name -> text of every generated file."""
    with tempfile.TemporaryDirectory(prefix='vision-client-stubs-') as tmp:
        include, out = Path(tmp, 'include'), Path(tmp, 'out')
        _protoc(proto, include, out)
        return {
            p.name: p.read_text(encoding='utf-8') for p in sorted((out / PACKAGE_REL).iterdir())
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Do not write; exit 1 on drift.')
    parser.add_argument(
        '--proto', type=Path, default=PROTO, help='The contract file (default: the contract crate).'
    )
    args = parser.parse_args(argv)
    if not args.proto.is_file():
        sys.stderr.write(
            f'vision client stubs: the contract file is missing: {args.proto}\n'
            'It belongs to the crate engine/crates/op_vision_proto; pass --proto PATH for another copy.\n'
        )
        return 1
    files = render(args.proto)
    current = {p.name: p.read_text(encoding='utf-8') for p in PACKAGE_DIR.glob('*') if p.is_file()}
    if args.check:
        drift = sorted(
            name for name in files.keys() | current.keys() if files.get(name) != current.get(name)
        )
        if drift:
            sys.stderr.write(
                f'vision client stubs out of date: {", ".join(drift)}; run this script\n'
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
