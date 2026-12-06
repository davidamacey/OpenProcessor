"""A SHA256SUMS checksum list and the staging folder of a set of files.

``publish_onnx_assets`` and ``publish_points_asset`` both write a set of files with a ``SHA256SUMS``
list (the ``sha256sum`` format: ``<hex>  <name>``) into a new or empty folder, remove a folder they
created when staging fails, and verify a staged set against its list.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from src.utils.http_download import sha256_file


if TYPE_CHECKING:
    from pathlib import Path


SUMS_NAME = 'SHA256SUMS'


@contextmanager
def staging(out: Path) -> Iterator[Path]:
    """Create ``out`` if needed; if the body fails, remove it again when this call created it."""
    created = not out.exists()
    out.mkdir(parents=True, exist_ok=True)
    try:
        yield out
    except BaseException:
        if created:
            shutil.rmtree(out, ignore_errors=True)
        raise


def write_sums(out: Path) -> None:
    """Write ``SHA256SUMS`` for every file now in ``out``, sorted by name."""
    sums = [f'{sha256_file(p)}  {p.name}' for p in sorted(out.iterdir())]
    (out / SUMS_NAME).write_text('\n'.join(sums) + '\n', encoding='utf-8')


def sums_problems(folder: Path) -> tuple[dict[str, str], list[str]]:
    """The names ``SHA256SUMS`` records (name to digest) and what is wrong against it: a listed file
    that is missing or differs, and a file in the folder the list does not name."""
    recorded: dict[str, str] = {}
    for line in (folder / SUMS_NAME).read_text(encoding='utf-8').splitlines():
        digest, _, name = line.partition('  ')
        recorded[name] = digest
    problems: list[str] = []
    for name, digest in recorded.items():
        path = folder / name
        if not path.is_file():
            problems.append(f'{name}: listed in {SUMS_NAME} but missing')
        elif sha256_file(path) != digest:
            problems.append(f'{name}: SHA-256 differs from {SUMS_NAME}')
    problems += [
        f'{p.name}: not listed in {SUMS_NAME}'
        for p in sorted(folder.iterdir())
        if p.name != SUMS_NAME and p.name not in recorded
    ]
    return recorded, problems
