"""Uploads of the scripted phone: tus 1.0 through ``tuspy`` and the IETF draft through ``httpx`` (lane EK16).

* tus 1.0: ``tuspy`` 1.1.0 (MIT; https://github.com/tus/tus-py-client). A cut is ``Uploader.upload(stop_at=offset)``;
  the resume is a new ``Uploader`` on the same URL, which asks the server for its offset with a ``HEAD`` itself.
  Never a hand-written tus client.
* The IETF resumable-upload draft (https://datatracker.ietf.org/doc/draft-ietf-httpbis-resumable-upload/): the
  requests are the draft's creation ``POST``, offset ``HEAD`` and appending ``PATCH``, sent with ``httpx``; the
  differences between interop versions 3 to 6 are the ones tusd 2.10.4 implements
  (https://github.com/tus/tusd/blob/v2.10.4/pkg/handler/unrouted_handler.go): version 3 says
  ``Upload-Incomplete: ?0|?1``, versions 4 to 6 say ``Upload-Complete: ?1|?0``, and every request carries
  ``Upload-Draft-Interop-Version``. ``httpx`` (through httpcore 1.0.9) skips every 1xx response but 101, so the
  ``104`` that announces the upload URL cannot be seen; the URL is read from the creation's final response (tusd
  sets ``Location`` there too) and the 104 itself is checked in tusd's log (:func:`creation_logged`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import httpx


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from pathlib import Path

TUS_VERSION = '1.0.0'
INTEROP_VERSIONS = (3, 4, 5, 6)
INTEROP_HEADER = 'Upload-Draft-Interop-Version'
PARTIAL = 'application/partial-upload'
BLOCK = 1 << 20
TUS_CHUNK = 8 * BLOCK
TIMEOUT_SECONDS = 600.0
TRIES_PER_CUT = 3  # appends tried per cut before an upload is given up as never finished


class CutError(Exception):
    """The scripted network drops the connection after the bytes already sent."""


@dataclass
class Outcome:
    """How one upload ended: the status of the last answer, the headers the hook set, and what was cut."""

    status: int
    url: str | None = None
    image_id: str | None = None
    result: str | None = None
    body: str = ''
    cuts: int = 0
    protocol: str = 'tus'
    answer_seconds: float | None = None  # the last request: its bytes and the server's answer to it
    log: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300


def tus_metadata(headers: Mapping[str, str]) -> dict[str, str]:
    """The ``OP-*`` values as tus ``Upload-Metadata`` (INTERFACE section 7 item 2); never the credential, which
    tusd would write into the upload's ``.info`` file."""
    return {k: v for k, v in headers.items() if k.lower() != 'authorization'}


def default_tus_client(url: str, headers: Mapping[str, str]) -> Any:
    """``tuspy``'s client, imported late: the package is a test dependency the offline suite does not need."""
    from tusclient.client import TusClient

    return TusClient(url, headers=dict(headers))


def default_tus_error() -> type[Exception]:
    """``tuspy``'s communication error (its upload errors subclass it), imported late like the client."""
    from tusclient.exceptions import TusCommunicationError

    return TusCommunicationError


def tus_upload(
    url: str,
    path: Path,
    headers: Mapping[str, str],
    cuts: Sequence[int],
    *,
    client_factory: Callable[..., Any] | None = None,
    error: type[Exception] | None = None,
) -> Outcome:
    """Upload ``path`` over tus 1.0, stopping and resuming at every offset of ``cuts`` (ascending, inside the file)."""
    client = (client_factory or default_tus_client)(url, headers)
    caught = error or default_tus_error()
    metadata = tus_metadata(headers)
    outcome = Outcome(status=0, protocol='tus')
    uploader = client.uploader(str(path), chunk_size=TUS_CHUNK, metadata=metadata)
    try:
        for offset in cuts:
            uploader.upload(stop_at=offset)
            outcome.cuts += 1
            uploader = client.uploader(
                str(path), chunk_size=TUS_CHUNK, metadata=metadata, url=uploader.url
            )
        started = time.monotonic()
        uploader.upload()
        outcome.answer_seconds = time.monotonic() - started
    except caught as exc:
        outcome.status = int(getattr(exc, 'status_code', None) or 0)
        outcome.body = str(getattr(exc, 'response_content', None) or exc)
        return outcome
    answer = uploader.request.response_headers if uploader.request else {}
    lowered = {k.lower(): v for k, v in answer.items()}
    outcome.status = int(uploader.request.status_code) if uploader.request else 200
    outcome.url = uploader.url
    outcome.image_id = lowered.get('op-image-id')
    outcome.result = lowered.get('op-result')
    return outcome


def complete_header(version: int, complete: bool) -> dict[str, str]:
    """The completeness header of an interop version (3 asks ``Upload-Incomplete``, 4 to 6 ``Upload-Complete``)."""
    if version == 3:
        return {'Upload-Incomplete': '?0' if complete else '?1'}
    return {'Upload-Complete': '?1' if complete else '?0'}


def read_range(path: Path, start: int, end: int, abort_after: int | None = None) -> Iterator[bytes]:
    """The bytes ``[start, end)`` of the file in blocks; with ``abort_after`` the connection drops after that many."""
    sent = 0
    with path.open('rb') as handle:
        handle.seek(start)
        remaining = end - start
        while remaining > 0:
            if abort_after is not None and sent >= abort_after:
                raise CutError
            want = min(
                BLOCK, remaining, (abort_after - sent) if abort_after is not None else remaining
            )
            block = handle.read(want)
            if not block:
                return
            sent += len(block)
            remaining -= len(block)
            yield block


def draft_headers(version: int, extra: Mapping[str, str]) -> dict[str, str]:
    return {INTEROP_HEADER: str(version), **extra}


def head_offset(client: httpx.Client, url: str, version: int, extra: Mapping[str, str]) -> int:
    answer = client.head(url, headers=draft_headers(version, extra))
    answer.raise_for_status()
    return int(answer.headers['Upload-Offset'])


def ietf_upload(
    client: httpx.Client,
    base_url: str,
    path: Path,
    version: int,
    headers: Mapping[str, str],
    cuts: Sequence[int],
) -> Outcome:
    """Upload ``path`` over interop ``version`` of the draft, cut at every offset of ``cuts``.

    The creation request carries the first piece as an incomplete upload and returns the URL in its final answer.
    Each later piece is a ``PATCH`` from the offset the server reports on ``HEAD``; the pieces alternate between a
    request that ends cleanly and one whose connection drops part-way (the server keeps what arrived).
    """
    size = path.stat().st_size
    stops = list(cuts)
    first = stops.pop(0) if stops else size
    outcome = Outcome(status=0, protocol=f'ietf-{version}')
    started = time.monotonic()
    created = client.post(
        base_url,
        headers={
            **draft_headers(version, headers), **complete_header(version, first == size),
            'Upload-Length': str(size), 'Content-Type': PARTIAL,
        },
        content=read_range(path, 0, first),
    )  # fmt: skip
    outcome.status, outcome.body = created.status_code, created.text
    if not created.is_success:
        return outcome
    if first == size:
        outcome.answer_seconds = time.monotonic() - started
    url = str(httpx.URL(base_url).join(created.headers['Location']))
    outcome.url = url
    lowered = {k.lower(): v for k, v in created.headers.items()}
    outcome.image_id, outcome.result = lowered.get('op-image-id'), lowered.get('op-result')
    offset = size if first == size else head_offset(client, url, version, headers)
    outcome.cuts += int(first < size)
    drop_next = True
    for _ in range(TRIES_PER_CUT * (len(cuts) + 1)):
        if offset >= size:
            break
        stop = next((s for s in stops if s > offset), size)
        final = stop == size
        drop = (stop - offset) // 2 if drop_next and not final else None
        drop_next = not drop_next
        started = time.monotonic()
        try:
            answer = client.patch(
                url,
                headers={
                    **draft_headers(version, headers), **complete_header(version, final),
                    'Upload-Offset': str(offset), 'Content-Type': PARTIAL,
                },
                content=read_range(path, offset, stop, abort_after=drop),
            )  # fmt: skip
        except (CutError, httpx.TransportError):
            outcome.cuts += 1
            offset = head_offset(client, url, version, headers)
            continue
        outcome.status, outcome.body = answer.status_code, answer.text
        if not answer.is_success:
            return outcome
        if final:
            outcome.answer_seconds = time.monotonic() - started
        offset = size if final else head_offset(client, url, version, headers)
        outcome.cuts += int(not final)
        lowered = {k.lower(): v for k, v in answer.headers.items()}
        outcome.image_id = lowered.get('op-image-id', outcome.image_id)
        outcome.result = lowered.get('op-result', outcome.result)
    if offset < size:
        outcome.status = 0  # never finished within the bound: the row counts it as a failed resume
    return outcome


def creation_refused(
    client: httpx.Client, base_url: str, headers: Mapping[str, str], length: int
) -> httpx.Response:
    """A tus 1.0 creation request that declares ``length`` bytes and sends none: what the hook refuses at creation."""
    return client.post(
        base_url, headers={'Tus-Resumable': TUS_VERSION, 'Upload-Length': str(length), **headers}
    )


def creation_logged(log: str, upload_url: str) -> bool:
    """Whether tusd's log names the creation of this upload (its ``UploadCreated`` line carries the ``url``).

    This is the stand-in for the ``104``: tusd writes the line in the same function that writes the interim
    response, after it (``unrouted_handler.go`` ``PostFileV2``), so the line proves the creation path ran as a draft
    creation, and the 104's own bytes are what RN16's probe and Apple's client see.
    """
    return any('UploadCreated' in line and upload_url in line for line in log.splitlines())
