"""Reuse an ONNX file that an earlier install already wrote into the shared model cache.

``--model-cache DIR`` lets several installs share ``DIR/pytorch_models``. A script that rewrote the
ONNX intermediates beside the weights (the torch export, the batch patch) for every install would do
wasted work and touch files another install may be reading; the installer's rule is that a second
install against a full cache changes nothing in it.

A file is reused only while its sidecar ``<file>.stamp`` holds the key of what would be built now and
the file still has the size recorded beside it. The key is the sha256 of the input files, the
parameters, the text of every ``export/*.py`` and the versions of the libraries that write ONNX; so a changed weight file, parameter, recipe or library rebuilds the
file. The stamp is written last (atomically) and removed before a rebuild starts, so an interrupted
write is never taken for a good file.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import sys
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.atomic_write import atomic_write_json
from src.utils.http_download import sha256_file


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

STAMP_SUFFIX = '.stamp'
# The libraries whose version changes what an export writes.
_WRITER_LIBRARIES = ('onnx', 'torch', 'numpy')


def stamp_path(output: Path) -> Path:
    return output.with_name(output.name + STAMP_SUFFIX)


def library_version(name: str) -> str:
    """The installed version of the distribution ``name``, or ``absent``."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return 'absent'


@lru_cache(maxsize=1)
def _recipe_digest() -> str:
    """The text of the build scripts and the versions of the writing libraries."""
    digest = hashlib.sha256()
    sources = sorted(Path(__file__).resolve().parent.glob('*.py'))
    for source in sources:
        if source.is_file():
            digest.update(source.name.encode())
            digest.update(source.read_bytes())
    for library in _WRITER_LIBRARIES:
        digest.update(f'{library}=={library_version(library)}'.encode())
    return digest.hexdigest()


def build_key(inputs: Iterable[Path], params: str) -> str:
    digest = hashlib.sha256()
    digest.update(_recipe_digest().encode())
    digest.update(params.encode())
    for path in inputs:
        digest.update(sha256_file(Path(path)).encode())
    return digest.hexdigest()


def is_current(output: Path, key: str) -> bool:
    """Whether ``output`` is present, unchanged in size and stamped with ``key``."""
    import json

    stamp = stamp_path(output)
    if not output.is_file() or not stamp.is_file():
        return False
    try:
        recorded = json.loads(stamp.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    return (
        isinstance(recorded, dict)
        and recorded.get('key') == key
        and recorded.get('size') == output.stat().st_size
    )


def reuse_or_build(
    output: Path,
    build: Callable[[], object],
    *,
    inputs: Sequence[Path] = (),
    params: str = '',
) -> Path:
    """``output`` as it stands when it is current for ``inputs`` and ``params``, else the result of
    ``build()`` (which must write ``output``), stamped once it has succeeded."""
    output = Path(output)
    key = build_key(inputs, params)
    if is_current(output, key):
        print(  # stderr: build_engines.py writes JSON lines on stdout
            f'  reusing {output} (built from the same inputs and recipe)',
            file=sys.stderr,
            flush=True,
        )
        return output
    stamp_path(output).unlink(missing_ok=True)
    build()
    atomic_write_json(stamp_path(output), {'key': key, 'size': output.stat().st_size})
    return output
