"""What every library import script shares: ingesting files through the product, sending batches, the report.

An import script runs outside the product (the formats it reads change). It never writes to the library
itself: the files go in through ``POST /ingest/upload`` (the product's own route, the bytes in batches that
respect the limits ``GET /ingest/config`` serves; a file the library holds answers ``duplicate`` with the same
id, so a second run ingests nothing twice, and it works from any machine), then what the source knows about the
photos goes to ``POST {L}/imports/{kind}/batch``, 500 items at a time. Albums are sent before the photos that
name them.

The calls use :class:`scripts.bench._eval_api.HttpApi`: a timeout on every call, a wait-and-retry on the
engine's ``503 Retry-After``, and a raised error on any other failed status (httpx timeouts,
https://www.python-httpx.org/advanced/timeouts/).
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Protocol

import httpx

from scripts.bench._eval_api import Api, HttpApi
from scripts.lib import api_auth
from scripts.lib.engine_answer import load_failure_words
from src.services.curation.ingest_models import TRANSIENT_ERROR_KINDS
from src.utils.http_download import sha256_file


if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable, Iterable, Iterator, Sequence
    from pathlib import Path


def http_api_factory(
    args: argparse.Namespace, transport: httpx.BaseTransport | None = None
) -> Callable[[str, str, float], HttpApi]:
    """The default `(base, project, timeout)` factory of an import script: an `HttpApi` that sends the
    person's API key (`--api-key` or `OP_API_KEY`); the key is read when the API is made, so a dry run needs none."""

    def make(base: str, project: str, timeout: float) -> HttpApi:
        headers = api_auth.headers_for(base, args)
        return HttpApi(
            base,
            project,
            timeout,
            transport=transport,
            headers=headers,
            busy_wait_s=BUSY_WAIT_S,
        )

    return make


BUSY_WAIT_S = 3600.0
"""How long one call waits, in all, for a server that answers 503 with ``Retry-After`` (its models are loading, or a
job holds the GPU) before the import stops: the bound ``./openprocessor start`` waits by."""
BATCH_MAX = 500
"""The most items one batch route call takes (``MAX_IMPORT_ITEMS`` of the wire)."""
EXIT_FAILED = 1
EXIT_BAD_OPTION = 2
EXIT_PRECONDITION = 3
"""The exit codes of every import script: something failed (the report says what), a bad option, a missing
precondition."""
REFUSALS_SHOWN = 20
MAX_RESENDS = 4
RESEND_PAUSE_S = 5.0
"""How often, and after what first pause (doubled each time), a photo the server could not take now is sent again."""


@dataclass
class Report:
    """The counts and the lists a person reads after a run; written as JSON with ``--report``."""

    counts: dict[str, int] = field(default_factory=dict)
    lists: dict[str, list[str]] = field(default_factory=dict)

    def count(self, name: str, n: int = 1) -> None:
        self.counts[name] = self.counts.get(name, 0) + n

    def note(self, name: str, line: str) -> None:
        self.lists.setdefault(name, []).append(line)

    def render(self, shown: int = REFUSALS_SHOWN) -> str:
        lines = [f'{name}: {n}' for name, n in sorted(self.counts.items())]
        for name, found in sorted(self.lists.items()):
            lines.append(f'{name} ({len(found)}):')
            lines += [f'  {line}' for line in found[:shown]]
            if len(found) > shown:
                lines.append(f'  ... {len(found) - shown} more (see the report file)')
        return '\n'.join(lines)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1, sort_keys=True), encoding='utf-8')


def chunks[T](items: Sequence[T], size: int = BATCH_MAX) -> Iterator[Sequence[T]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


class ImportApi(Api, Protocol):
    """The product's routes an import script calls: JSON ones and the multipart upload."""

    def post_form(
        self, path: str, data: dict[str, str], files: list[tuple[str, tuple[str, bytes]]]
    ) -> Any: ...


class UploadError(RuntimeError):
    """The product does not take uploads now (switched off, or its limits are unreadable)."""


@dataclass(frozen=True)
class UploadLimits:
    """What one ``POST /ingest/upload`` may carry (``GET /ingest/config``, ``upload``)."""

    max_images: int
    max_bytes: int


Outcome = tuple[str | None, str | None]
"""``(image_id, None)`` for a photo the library holds, ``(None, why)`` for one it could not take."""


def upload_limits(api: ImportApi) -> UploadLimits:
    served = (api.get('/ingest/config') or {}).get('upload') or {}
    try:
        limits = UploadLimits(
            int(served['max_images_per_request']), int(served['max_bytes_per_request'])
        )
    except (KeyError, TypeError, ValueError) as exc:
        msg = 'the product did not serve its upload limits'
        raise UploadError(msg) from exc
    if served.get('enabled') is False or limits.max_images < 1 or limits.max_bytes < 1:
        msg = 'the product has uploads switched off'
        raise UploadError(msg)
    return limits


def _batches(
    files: Sequence[tuple[str, Path]], limits: UploadLimits, outcomes: dict[str, Outcome]
) -> Iterator[list[tuple[str, Path]]]:
    """Groups of files that fit one upload call; a file over the byte limit alone is answered here."""
    batch: list[tuple[str, Path]] = []
    held = 0
    for ident, path in files:
        try:
            size = path.stat().st_size
        except OSError as exc:
            outcomes[ident] = (None, f'unreadable: {exc.strerror}')
            continue
        if size > limits.max_bytes:
            outcomes[ident] = (
                None,
                f'{size:,} bytes, over the upload limit of {limits.max_bytes:,}',
            )
            continue
        if batch and (len(batch) == limits.max_images or held + size > limits.max_bytes):
            yield batch
            batch, held = [], 0
        batch.append((ident, path))
        held += size
    if batch:
        yield batch


def _why(exc: httpx.HTTPStatusError | httpx.TransportError) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        words = load_failure_words(exc.response)
        return f'HTTP {exc.response.status_code}' + (f': {words}' if words else '')
    return type(exc).__name__


def _upload(
    api: ImportApi, batch: list[tuple[str, Path]], source: str, resends: int = 0
) -> dict[str, Outcome]:
    out: dict[str, Outcome] = {}
    sent: list[str] = []
    files: list[tuple[str, tuple[str, bytes]]] = []
    for ident, path in batch:
        try:
            data = path.read_bytes()
        except OSError as exc:
            out[ident] = (None, f'unreadable: {exc.strerror}')
            continue
        files.append(('images', (PurePosixPath(ident).name or 'image', data)))
        sent.append(ident)
    if not files:
        return out
    try:
        body = api.post_form(
            '/ingest/upload', {'image_paths': json.dumps(sent), 'source': source}, files
        )
    except (httpx.HTTPStatusError, httpx.TransportError) as exc:
        return {**out, **dict.fromkeys(sent, (None, _why(exc)))}
    by_identifier = {r.get('source_identifier'): r for r in body.get('results', [])}
    held = [
        i for i in sent if (by_identifier.get(i) or {}).get('error_kind') in TRANSIENT_ERROR_KINDS
    ]
    # The engine or the database was busy: nothing is wrong with these files.
    if held and resends < MAX_RESENDS:
        time.sleep(RESEND_PAUSE_S * 2**resends)
        again = [entry for entry in batch if entry[0] in held]
        out |= _upload(api, again, source, resends + 1)
        sent = [i for i in sent if i not in held]
    for ident in sent:
        found = by_identifier.get(ident)
        if found is None:
            out[ident] = (None, 'the product gave no result for this file')
        elif found.get('status') in ('success', 'duplicate') and found.get('image_id'):
            out[ident] = (str(found['image_id']), None)
        else:
            out[ident] = (
                None,
                str(found.get('error') or found.get('error_kind') or found.get('status')),
            )
    return out


def ingest_files(
    api: ImportApi, files: Sequence[tuple[str, Path]], source: str
) -> dict[str, Outcome]:
    """Put files in through ``POST /ingest/upload``, in batches of the size the product allows.

    ``files`` are ``(identifier, path)``; the identifier is the client's own name for the photo (the product
    records it as ``source_identifier`` and answers by it). Files with equal bytes are sent once and share the
    answer. Raises :class:`UploadError` when the product takes no uploads."""
    limits = upload_limits(api)
    outcomes: dict[str, Outcome] = {}
    group: dict[str, list[str]] = {}
    first: list[tuple[str, Path]] = []
    for ident, path in files:
        try:
            digest = sha256_file(path)
        except OSError as exc:
            outcomes[ident] = (None, f'unreadable: {exc.strerror}')
            continue
        if digest not in group:
            first.append((ident, path))
        group.setdefault(digest, []).append(ident)
    answers: dict[str, Outcome] = {}
    for batch in _batches(first, limits, answers):
        answers.update(_upload(api, batch, source))
    for idents in group.values():
        for ident in idents:
            outcomes[ident] = answers.get(idents[0], (None, 'not sent'))
    return outcomes


def send_batches(api: Api, kind: str, items: Iterable[dict[str, Any]], report: Report) -> bool:
    """Send ``items`` in batches of at most :data:`BATCH_MAX`; fold each answer into ``report``.

    ``False`` when a batch call failed (the rest is not sent: the run says where it stopped, and running
    it again resumes, because what is in stays in)."""
    everything = list(items)
    for batch in chunks(everything):
        try:
            answer = api.post(f'/library/imports/{kind}/batch', {'items': list(batch)})
        except (httpx.HTTPStatusError, httpx.TransportError) as exc:
            report.note('batches failed', f'{type(exc).__name__}: {exc}')
            return False
        report.count('sent', len(batch))
        for name, key in (
            ('written', 'written'),
            ('already up to date', 'unchanged'),
            ('kept your change', 'kept_person_change'),
            ('refused', 'refused'),
            ('times with no time zone', 'no_zone'),
        ):
            report.count(name, int(answer.get(key, 0)))
        for line in answer.get('refusals', []):
            report.note('refused by the library', line)
    return True


def fail(message: str, code: int = EXIT_PRECONDITION) -> int:
    print(message, file=sys.stderr)
    return code
