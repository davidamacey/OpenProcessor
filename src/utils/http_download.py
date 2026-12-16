"""A verified HTTP download with a byte cap, retries and a SHA-256 check.

The primitive the dataset fetchers (``scripts/datasets/_common.py``) and the points-of-interest job
(``src/services/points_fetch.py``) share, so neither carries its own network or hashing code.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import logging
import re
import time
import urllib.error
import urllib.request
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import BinaryIO

logger = logging.getLogger('datasets.fetch')

USER_AGENT = 'OpenProcessor-sample-fetcher/1 (+https://github.com/davidamacey/OpenProcessor)'


class FetchError(RuntimeError):
    """Raised for anything that should abort the fetch with a clear message."""


class DownloadTooLargeError(FetchError):
    """A body larger than the cap its caller gave: refused as soon as the size is known, and never retried."""


class MissingUpstreamError(FetchError):
    """The server no longer has the file (HTTP 404 or 410, RFC 9110 section 15.5): a retry cannot
    bring it back, so ``download`` gives up at once and the caller decides what a gap costs."""


def sha256_stream(handle: BinaryIO) -> str:
    """The SHA-256 of what a binary stream yields until it ends (a body that has ``read`` but no ``readinto``)."""
    digest = hashlib.sha256()
    while chunk := handle.read(1024 * 1024):
        digest.update(chunk)
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    """The SHA-256 of a file, streamed (https://docs.python.org/3/library/hashlib.html#hashlib.file_digest)."""
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def md5_file(path: Path) -> str:
    """The MD5 of a file, for a checksum a publisher gives only as MD5 (never a security check)."""
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()


_DELAY = re.compile(r'\d+(?:\.\d+)?')


def parse_retry_after(value: str | None, *, http_date: bool = True) -> float | None:
    """The seconds a ``Retry-After`` header asks for, or ``None`` when it is missing or not usable.

    RFC 9110 section 10.2.3: delay-seconds or an HTTP-date (a fraction is accepted too, the API writes
    one). A caller that does not wait for a date passes ``http_date=False``; a caller keeps its own cap and
    default for ``None``.
    """
    text = (value or '').strip()
    if _DELAY.fullmatch(text):
        return float(text)
    if not http_date:
        return None
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=dt.UTC)
    return max(0.0, (when - dt.datetime.now(dt.UTC)).total_seconds())


def _retry_delay(exc: Exception, attempt: int) -> float:
    """Seconds to wait before a retry: the server's ``Retry-After`` on 429/503 (RFC 6585
    section 4), else backoff."""
    if isinstance(exc, urllib.error.HTTPError) and exc.code in {429, 503}:
        asked = parse_retry_after(exc.headers.get('Retry-After'))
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
