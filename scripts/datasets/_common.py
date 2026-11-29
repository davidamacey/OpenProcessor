"""Shared helpers for the public sample-dataset fetchers (G-05).

Both ``fetch_coco_subset.py`` and ``fetch_openimages_plates.py`` need the
same primitives: a resumable/verified HTTP download, SHA-256 checking, a
deterministic (seeded) per-class sample, and CSV/JSON manifest writers.
Kept here so neither fetcher duplicates network or hashing code.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import logging
import random
import time
import urllib.error
import urllib.request
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Any, Literal


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from pathlib import Path

logger = logging.getLogger('datasets.fetch')

USER_AGENT = 'OpenProcessor-sample-fetcher/1 (+https://github.com/davidamacey/OpenProcessor)'


class FetchError(RuntimeError):
    """Raised for anything that should abort the fetch with a clear message."""


class DownloadTooLargeError(FetchError):
    """A body larger than the cap its caller gave: refused as soon as the size is known, and never retried."""


class MissingUpstreamError(FetchError):
    """The server no longer has the file (HTTP 404 or 410, RFC 9110 section 15.5): a retry cannot
    bring it back, so ``download`` gives up at once and the caller decides what a gap costs."""


def require_basename(file_name: str) -> str:
    """``file_name`` when it is a plain file name; a dataset-supplied name is
    joined under an output directory, so any path component is refused."""
    if not file_name or file_name in {'.', '..'} or '/' in file_name or '\\' in file_name:
        msg = f'refusing the non-basename image file_name {file_name!r}'
        raise FetchError(msg)
    return file_name


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _retry_after(value: str) -> float | None:
    """``Retry-After`` is delay-seconds or an HTTP-date (RFC 9110 section 10.2.3)."""
    try:
        return float(value)
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=dt.UTC)
    return max(0.0, (when - dt.datetime.now(dt.UTC)).total_seconds())


def _retry_delay(exc: Exception, attempt: int) -> float:
    """Seconds to wait before a retry: the server's ``Retry-After`` on 429/503 (RFC 6585
    section 4), else backoff."""
    if isinstance(exc, urllib.error.HTTPError) and exc.code in {429, 503}:
        asked = _retry_after(exc.headers.get('Retry-After') or '')
        return min(asked if asked is not None else 15.0 * attempt, 300.0)
    return float(min(2**attempt, 10))


def _refuse_above(url: str, max_bytes: int | None, declared: str | None, seen: int) -> None:
    """Raise :class:`DownloadTooLargeError` when the declared length or the bytes read passed ``max_bytes``."""
    if max_bytes is None:
        return
    size = int(declared) if declared and declared.isdigit() else seen
    if size > max_bytes:
        raise DownloadTooLargeError(f'{url}: more than {max_bytes} bytes')


def download(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    retries: int = 3,
    on_length: Callable[[int | None], None] | None = None,
    max_bytes: int | None = None,
) -> Path:
    """Download ``url`` to ``dest`` (atomically, via a ``.part`` temp file).

    Idempotent: if ``dest`` already exists and (when given) matches
    ``expected_sha256``, the download is skipped entirely -- repeated runs
    of the fetchers don't re-pull hundreds of images that are already on
    disk. A checksum mismatch on an existing file re-downloads once rather
    than trusting a partial/corrupt local copy. ``on_length`` is called once the server has answered,
    with its ``Content-Length`` (``None`` when it sent none). With ``max_bytes`` a body larger than it is
    refused with :class:`DownloadTooLargeError`: at once when the server says so, else as soon as the stream
    passes the cap; the partial file is removed and the download is not retried.
    """
    if dest.is_file() and dest.stat().st_size > 0:
        if expected_sha256 is None or sha256_file(dest) == expected_sha256:
            return dest
        logger.warning('sha256 mismatch for existing %s; re-downloading', dest.name)
        dest.unlink()

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + '.part')
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp, part.open('wb') as out:  # nosec B310  operator-supplied https dataset URL
                if on_length is not None:
                    sent = resp.headers.get('Content-Length')
                    on_length(int(sent) if sent and sent.isdigit() else None)
                _refuse_above(url, max_bytes, resp.headers.get('Content-Length'), 0)
                size = 0
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    size += len(chunk)
                    _refuse_above(url, max_bytes, None, size)
                    out.write(chunk)
            if expected_sha256 is not None:
                got = sha256_file(part)
                if got != expected_sha256:
                    raise FetchError(
                        f'{url}: sha256 mismatch (expected {expected_sha256}, got {got})'
                    )
            part.replace(dest)
            return dest
        except (urllib.error.URLError, OSError, FetchError) as exc:
            last_exc = exc
            part.unlink(missing_ok=True)
            if isinstance(exc, DownloadTooLargeError):
                raise
            if isinstance(exc, urllib.error.HTTPError) and exc.code in {404, 410}:
                raise MissingUpstreamError(
                    f'{url}: HTTP {exc.code}, the server no longer has it'
                ) from exc
            if attempt < retries:
                logger.warning('download failed (%s/%s) for %s: %s', attempt, retries, url, exc)
                time.sleep(_retry_delay(exc, attempt))
    raise FetchError(f'failed to download {url} after {retries} attempts') from last_exc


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
