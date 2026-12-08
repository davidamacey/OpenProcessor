"""Shared helpers for the public sample-dataset fetchers (G-05).

Both ``fetch_coco_subset.py`` and ``fetch_openimages_plates.py`` need the
same primitives: a resumable/verified HTTP download, SHA-256 checking, a
deterministic (seeded) per-class sample, and CSV/JSON manifest writers.
Kept here so neither fetcher duplicates network or hashing code.
"""

from __future__ import annotations

import csv
import json
import random
from typing import TYPE_CHECKING, Any, Literal

from src.utils.http_download import (
    USER_AGENT,
    DownloadTooLargeError,
    FetchError,
    MissingUpstreamError,
    download,
    md5_file,
    parse_retry_after,
    sha256_file,
)


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

__all__ = [
    'USER_AGENT',
    'DownloadTooLargeError',
    'FetchError',
    'MissingUpstreamError',
    'download',
    'load_pinned_manifest',
    'md5_file',
    'parse_retry_after',
    'require_basename',
    'seeded_sample',
    'sha256_file',
    'write_csv',
    'write_json',
]


def require_basename(file_name: str) -> str:
    """``file_name`` when it is a plain file name; a dataset-supplied name is
    joined under an output directory, so any path component is refused."""
    if not file_name or file_name in {'.', '..'} or '/' in file_name or '\\' in file_name:
        msg = f'refusing the non-basename image file_name {file_name!r}'
        raise FetchError(msg)
    return file_name


def seeded_sample(pool: Sequence[Any], n: int, seed: int) -> list[Any]:
    """A deterministic sample of up to ``n`` items from ``pool``.

    ``pool`` must already be in a stable order (callers sort by id first) --
    ``random.Random(seed).sample`` is order-sensitive, so the same pool
    order + seed always yields the same subset, but a differently-ordered
    equal pool would not. Returns the whole pool (in its given order) when
    it has fewer than ``n`` items.
    """
    if len(pool) <= n:
        return list(pool)
    return random.Random(seed).sample(list(pool), n)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def write_csv(
    path: Path,
    rows: Iterable[dict[str, Any]],
    fieldnames: Sequence[str],
    extrasaction: Literal['raise', 'ignore'] = 'raise',
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction=extrasaction)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_pinned_manifest(path: Path) -> list[dict[str, Any]] | None:
    """The committed manifest at ``path``, or ``None`` if it doesn't exist
    yet (first run: the caller computes selection and writes it as the
    new pin)."""
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, list):
        raise FetchError(f'{path}: expected a JSON list of manifest entries')
    return data
