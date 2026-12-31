"""Download a publisher's file, pinned by SHA-256: resumable, checked, never kept when wrong.

A v0.8 install republishes no weights. Every default model is the publisher's own checkpoint, fetched from
the publisher's URL (a Hugging Face commit, a GitHub release asset) and converted on the machine
(``install_weights.py``). Each file is named by its SHA-256, so a mirror, a moved branch or a truncated
transfer can never change what the converter reads.

A folder that takes no file (the read-only model store, ``model_store.py``) is read and nothing else: a file it
lacks is refused by name, with no download.

A transfer that stops leaves ``<file>.part``; the next call asks the server for the rest (an HTTP ``Range``
request, RFC 9110 section 14) and checks the whole file at the end. A server that ignores the range sends the
file again from the start. Only ``https`` URLs are fetched.

Docs read: requests 2.34 (``Session.get(stream=True, timeout=...)``, ``Response.iter_content``);
Hugging Face Hub file URLs (``resolve/<commit>/<file>``, https://huggingface.co/docs/hub/models-downloading).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import urlparse

import model_store
import requests

from src.utils.http_download import sha256_file


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from hub_pins import HubFilePin

BLOCK = 1 << 20
CONNECT_TIMEOUT_S = 30
READ_TIMEOUT_S = 120
HTTP_PARTIAL = 206
HTTP_RANGE_NOT_SATISFIABLE = 416


class SourceError(RuntimeError):
    """The publisher's file cannot be fetched or is not the pinned file."""


@dataclass(frozen=True)
class SourceFile:
    """One file of a publisher: ``name`` is how it is kept beside the others, ``urls`` are tried in order
    (mirrors of the same bytes), ``sha256`` and ``size_bytes`` are what the file must be."""

    name: str
    urls: tuple[str, ...]
    sha256: str
    size_bytes: int | None = None

    @classmethod
    def from_pins(cls, name: str, *pins: HubFilePin) -> SourceFile:
        """A file named by Hub pins that all hold the same bytes (the first pin's digest and size)."""
        first = pins[0]
        if first.sha256 is None:
            raise ValueError(f'{first.repo_id}:{first.filename} has no checksum on record')
        if any(p.sha256 != first.sha256 for p in pins):
            raise ValueError(f'{name}: the pins do not name the same file')
        return cls(name, tuple(p.url for p in pins), first.sha256, first.size_bytes)


def _stream(url: str, start: int) -> tuple[int, Iterator[bytes]]:
    """``(status, blocks)`` of ``url`` from byte ``start``; the one place that touches the network."""
    headers = {'Range': f'bytes={start}-'} if start else {}
    response = requests.get(
        url, headers=headers, stream=True, timeout=(CONNECT_TIMEOUT_S, READ_TIMEOUT_S)
    )
    if response.status_code == HTTP_RANGE_NOT_SATISFIABLE:
        response.close()
        return response.status_code, iter(())
    response.raise_for_status()
    return response.status_code, response.iter_content(BLOCK)


def _download(url: str, partial: Path) -> None:
    if urlparse(url).scheme != 'https':
        raise SourceError(f'{url}: only https downloads are allowed')
    start = partial.stat().st_size if partial.exists() else 0
    status, blocks = _stream(url, start)
    if status == HTTP_RANGE_NOT_SATISFIABLE:
        # Everything asked for is already here (a complete .part that was never checked), or the
        # leftover is longer than the file: the check at the end decides, never a guess.
        return
    mode = 'ab' if status == HTTP_PARTIAL and start else 'wb'
    with partial.open(mode) as out:
        for block in blocks:
            out.write(block)


def fetch(source: SourceFile, folder: Path) -> Path:
    """The pinned file at ``folder / source.name``; a file already there with the pinned digest is kept.

    A file there with another digest (an older download, a hand-copied file) is removed and fetched again.

    Raises:
        SourceError: no URL gave the pinned file, naming each URL's own failure. Nothing is kept then.
            Or the folder is read-only and does not hold it.
    """
    dest = folder / source.name
    if dest.is_file() and sha256_file(dest) == source.sha256:
        return dest
    if model_store.read_only(folder):
        state = 'is not the pinned file' if dest.is_file() else 'is not there'
        raise SourceError(
            f'{source.name}: {model_store.shown(dest)} {state} (sha256 {source.sha256}), and the folder is '
            'read-only: nothing is downloaded elsewhere; put the pinned file there'
        )
    dest.unlink(missing_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + '.part')
    failures: list[str] = []
    for url in source.urls:
        try:
            _download(url, partial)
        except (requests.RequestException, OSError, SourceError) as exc:
            failures.append(f'{url}: {type(exc).__name__}: {exc}')
            continue
        got = sha256_file(partial)
        if got == source.sha256:
            partial.replace(dest)
            return dest
        partial.unlink(missing_ok=True)
        failures.append(f'{url}: SHA-256 {got} is not the pinned {source.sha256}')
    raise SourceError(f'{source.name}: not fetched; ' + '; '.join(failures))
