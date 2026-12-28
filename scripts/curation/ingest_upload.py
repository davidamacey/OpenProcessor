#!/usr/bin/env python3
"""Byte-upload bulk ingest: read images locally, upload them to the API.

The path-based bulk ingest (``bulk_ingest.py``) sends file *paths*, so the
API container must already have the same storage mounted at the same
location. This driver is for everything else — a laptop, a remote or
unmountable share, a high-latency NAS: it reads the files itself and
uploads the bytes to ``POST {api_base}/ingest/upload``.

Pipeline::

    directory walk (parallel os.scandir)
          |  paths, streamed — never materialized as one list
          v
    optional POST /ingest/path_lookup   (skip identifiers already indexed)
          |
          v
    reader thread pool  --bytes-->  bounded asyncio.Queue of batches
                                              |
                                              v
                              N concurrent multipart POST /ingest/upload

The queue is bounded, so when the API is the bottleneck the readers stall
instead of buffering the whole tree in memory; with a slow disk, the
reader pool keeps ``--reader-threads`` reads in flight to hide latency.

Direct upload: when the server serves it (``GET /ingest/config`` ``upload.direct``: the store is
a bucket and ``OP_UPLOAD_DIRECT`` is on) the bytes do not pass through the API. Each batch asks
``POST /uploads/direct`` for presigned requests, sends every file to the bucket (one POST form, or
one ``PUT`` per part of a multipart upload) and calls ``.../finish``, which ingests the files. The
photos keep the identifier the other path would send (``--path-map`` applies), ``--source`` is
sent with the finish, and the ``/ingest/path_lookup`` pre-filter applies. Against any other server
the tool uses ``/ingest/upload`` as before.

Per-file task sets: ``--file-stages FILE`` names a JSON Lines file, one object per file that should run
fewer tasks than the rest: ``{"path": "/media/archive/scans/a.tif", "stages": {"faces": false}}`` for a photo,
``{"path": "/media/archive/clips/a.mov", "video": {"preset": "find_in_videos"}}`` for a video. The path is
the local path the walk finds; ``stages`` has only the stages that photo skips (``false`` each), narrowing
``--skip``, which narrows the project's choice; ``video`` is a video choice (the body of ``PUT
.../processing/video``) that narrows the library's, never widens it. Files of one batch may differ (the upload
form's ``stages_by_file``); a file that is not listed runs the run's set. Direct upload keeps the run's set, so
``--file-stages`` and a direct-upload server together are refused.

Resume: re-run the same command. Two mechanisms, cheapest first:

1. ``/ingest/path_lookup`` drops identifiers the images index already
   has before a single byte is read (skip with ``--force-rehash`` when
   files may have changed in place).
2. The server fingerprints every uploaded image (SHA-256) and returns
   ``duplicate`` without inference for content it has already ingested —
   so even with a different identifier, or after a crash mid-batch,
   nothing is ingested twice.

Identifiers: each image's ``image_path`` on the server is its local path,
optionally rewritten with ``--path-map LOCAL_PREFIX=ID_PREFIX`` so the
same corpus uploaded from different machines gets the same identifiers.

Usage::

    python3 scripts/curation/ingest_upload.py --root /media/archive \\
        --api-base http://api-host:4603/curation --source archive_2024

    # Stable identifiers independent of where the drive is mounted
    python3 scripts/curation/ingest_upload.py --root /media/usb0/archive \\
        --path-map /media/usb0/archive=archive:// --source archive_2024
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import itertools
import json
import logging
import mimetypes
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from src.config.curation import CURATION_PREFIX


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.lib import api_auth
from scripts.lib.engine_answer import load_failure_words, model_is_broken
from scripts.lib.skip_stages import add_skip_argument, skipped_stages
from src.config.engine_client import refused_words
from src.domain.processing_choice import STAGES
from src.services.curation.bulk_ingest.limits import DEFAULT_EXTENSIONS
from src.services.curation.bulk_ingest.walk import iter_image_paths
from src.services.curation.ingest_models import TRANSIENT_ERROR_KINDS
from src.services.projects.script_binding import add_project_argument, bind_script_project
from src.utils.http_download import parse_retry_after


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator


logger = logging.getLogger('ingest_upload')

PATH_LOOKUP_CHUNK = 2000
MAX_BATCH = 128  # the server's upload_max_images_per_request default


BUSY_PAUSE_MAX_S = 60.0


def busy_pause(resp: httpx.Response, waits: int) -> float | None:
    """The seconds to wait before sending again after a 503 that names a ``Retry-After``, doubled for each of the
    ``waits`` before it (every try sends the photos again); ``None`` for any other answer, one about a model that
    does not load included: that is a failure, not a wait."""
    if resp.status_code != 503 or model_is_broken(resp):
        return None
    asked = parse_retry_after(resp.headers.get('Retry-After'), http_date=False)
    return None if asked is None else min(asked * 2**waits, BUSY_PAUSE_MAX_S)


TRANSIENT_RESENDS = 6
TRANSIENT_PAUSE_S = 5.0


def _held_up(result: dict[str, Any] | None) -> set[str]:
    """The identifiers of the photos that failed for a reason that passes by itself."""
    rows = (result or {}).get('results') or []
    return {
        r['source_identifier']
        for r in rows
        if r.get('status') == 'failed'
        and r.get('error_kind') in TRANSIENT_ERROR_KINDS
        and r.get('source_identifier')
    }


def _merged(result: dict[str, Any], more: dict[str, Any], held: set[str]) -> dict[str, Any]:
    """One answer of a batch and of the second send of its ``held`` photos: their later results count."""
    kept = [r for r in result.get('results') or [] if r.get('source_identifier') not in held]
    dropped = len(result.get('results') or []) - len(kept)
    before, after = result.get('summary') or {}, more.get('summary') or {}
    summary = {k: int(before.get(k, 0)) + int(after.get(k, 0)) for k in {**before, **after}}
    summary['failed'] = summary.get('failed', 0) - dropped
    return {**result, 'summary': summary, 'results': kept + (more.get('results') or [])}


@dataclass
class UploadConfig:
    api_base: str
    source: str = 'upload'
    batch_size: int = 32
    reader_threads: int = 16
    submit_concurrency: int = 4
    queue_size: int = 16
    path_lookup: bool = True
    path_map: tuple[str, str] | None = None
    retries: int = 3
    retry_backoff_s: float = 2.0
    busy_wait_s: float = 3600.0
    request_timeout_s: float = 300.0
    progress_file: Path | None = None
    failed_log: Path | None = None
    limit: int | None = None
    # Set from the server's served settings (:func:`direct_upload_served`), never by a flag.
    direct: bool = False
    # The person's key header: sent to the API only, never to a signed store URL (a different host).
    api_headers: dict[str, str] = field(default_factory=dict, repr=False)
    # The stages this run skips (`false` each); sent with every upload.
    stages: dict[str, bool] = field(default_factory=dict)
    # What single files ask for on top of that, by the identifier the file is uploaded under: the form's
    # `stages_by_file` entry of the file (`stages` for a photo, `video` for a video).
    file_choices: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class Counters:
    walked: int = 0
    skipped_known: int = 0
    read_failed: int = 0
    uploaded: int = 0
    successful: int = 0
    duplicates: int = 0
    failed: int = 0
    crops_indexed: int = 0
    n_embedded: int = 0
    n_not_embedded: int = 0
    n_filtered: int = 0
    #: The server's sentence once it said an engine refuses it: nothing more is sent.
    engine_refused: str = ''
    started: float = field(default_factory=time.monotonic)

    def as_dict(self) -> dict[str, Any]:
        elapsed = max(1e-6, time.monotonic() - self.started)
        out = {k: v for k, v in self.__dict__.items() if k != 'started'}
        out['elapsed_s'] = round(elapsed, 1)
        out['upload_rate_img_s'] = round(self.uploaded / elapsed, 2)
        return out


def map_identifier(path: Path, path_map: tuple[str, str] | None) -> str:
    """Local path -> the ``image_path`` identifier stored server-side."""
    text = str(path)
    if path_map is None:
        return text
    local, remote = path_map
    if text != local and not text.startswith(local.rstrip('/') + '/'):
        return text
    rel = text[len(local) :].lstrip('/')
    if not rel:
        return remote
    return f'{remote}{rel}' if remote.endswith('/') else f'{remote}/{rel}'


async def direct_upload_served(
    client: httpx.AsyncClient, api_base: str, headers: dict[str, str] | None = None
) -> bool:
    """Whether the server signs direct uploads (``upload.direct`` of ``GET /ingest/config``).

    Raises :class:`httpx.HTTPError` when the settings cannot be read.
    """
    resp = await client.get(f'{api_base}/ingest/config', headers=headers, timeout=60.0)
    resp.raise_for_status()
    return bool((resp.json().get('upload') or {}).get('direct'))


def _content_type(name: str) -> str:
    """The MIME type the store pins for a file: the registry's, else ``image/<extension>``."""
    guessed, _ = mimetypes.guess_type(name)
    return guessed or f'image/{Path(name).suffix.lstrip(".").lower() or "jpeg"}'


def _refusal_words(resp: httpx.Response) -> str:
    """The server's sentence when this 503 says an engine refuses it; empty for any other answer."""
    if resp.status_code != 503:
        return ''
    try:
        return refused_words(resp.json())
    except ValueError:
        return ''


def _file_name(identifier: str) -> str:
    return identifier.rsplit('/', 1)[-1] or 'image'


def _snippet(exc: httpx.HTTPStatusError, secret_url: bool) -> str:
    """The start of a refusal's body, unless the request went to a signed URL."""
    return '' if secret_url else exc.response.text[:300]


def _finish_entry(
    index: int,
    name: str,
    identifier: str,
    multipart_id: str | None,
    parts: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    return {
        'index': index,
        'name': name,
        'identifier': identifier,
        'multipart_id': multipart_id,
        'parts': parts,
    }


def _failed(identifier: str | None, error: str) -> dict[str, Any]:
    return {'status': 'failed', 'image_path': identifier, 'error': error}


def _direct_result(finish: dict[str, Any] | None, lost: list[dict[str, Any]]) -> dict[str, Any]:
    """The finish answer in the shape of the ``/ingest/upload`` one, plus the files that never
    reached the store (``lost``) and those the finish rejected, as failed results."""
    ingest = (finish or {}).get('ingest') or {}
    failures = [
        *lost,
        *(_failed(r.get('name'), r.get('error')) for r in (finish or {}).get('rejected') or []),
    ]
    summary = dict(ingest.get('summary') or {})
    summary['failed'] = int(summary.get('failed', 0)) + len(failures)
    return {'summary': summary, 'results': [*(ingest.get('results') or []), *failures]}


def parse_path_map(spec: str) -> tuple[str, str]:
    local, sep, remote = spec.partition('=')
    if not sep or not local or not remote:
        raise argparse.ArgumentTypeError(f'--path-map expects LOCAL=REMOTE, got {spec!r}')
    return local.rstrip('/') or '/', remote


def load_file_stages(manifest: Path, path_map: tuple[str, str] | None) -> dict[str, dict[str, Any]]:
    """The per-file choices of a JSON Lines file (``{"path": ..., "stages": {stage: false}}`` for a photo,
    ``{"path": ..., "video": {...}}`` for a video, per line), as the form's ``stages_by_file`` entry of each path,
    by the identifier each path is uploaded under. Blank lines are skipped.

    Raises:
        ValueError: a line that is not an object with a ``path`` and a ``stages`` object of known
            stages set to ``false`` or a ``video`` object (not both), or a path listed twice; the message
            names the line. What a ``video`` object may hold is the server's to judge.
    """
    known = set(STAGES)
    out: dict[str, dict[str, Any]] = {}
    with manifest.open(encoding='utf-8') as fh:
        for number, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except ValueError as exc:
                msg = f'{manifest}:{number}: not JSON ({exc})'
                raise ValueError(msg) from None
            entry = entry if isinstance(entry, dict) else {}
            path, stages, video = entry.get('path'), entry.get('stages'), entry.get('video')
            if (
                not isinstance(path, str)
                or not path
                or (isinstance(stages, dict) == isinstance(video, dict))
                or (stages is not None and not isinstance(stages, dict))
                or (video is not None and not isinstance(video, dict))
            ):
                msg = (
                    f'{manifest}:{number}: a line needs a "path" and one "stages" or "video" object'
                )
                raise ValueError(msg)
            if stages is not None:
                unknown = sorted(set(stages) - known)
                if unknown or any(wanted is not False for wanted in stages.values()):
                    msg = f'{manifest}:{number}: "stages" holds only known stages set to false (got {stages})'
                    raise ValueError(msg)
            identifier = map_identifier(Path(path), path_map)
            if identifier in out:
                msg = f'{manifest}:{number}: {path} is listed twice'
                raise ValueError(msg)
            out[identifier] = {'stages': dict(stages)} if stages is not None else {'video': video}
    return out


def stages_by_file(
    batch_identifiers: Iterable[str], file_choices: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """The form's ``stages_by_file`` of one batch: each listed file's entry under its send index."""
    return {
        str(index): file_choices[identifier]
        for index, identifier in enumerate(batch_identifiers)
        if identifier in file_choices
    }


def _take(paths: Iterator[Path], n: int) -> list[Path]:
    return list(itertools.islice(paths, n))


def _read(path: Path) -> tuple[Path, bytes | None, str | None]:
    try:
        return path, path.read_bytes(), None
    except OSError as exc:
        return path, None, str(exc)


def _append_jsonl(path: Path | None, rows: Iterable[dict[str, Any]]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as fh:
        for row in rows:
            fh.write(json.dumps(row) + '\n')


class UploadRunner:
    """Walk -> (path_lookup) -> threaded reads -> bounded queue -> concurrent uploads."""

    def __init__(self, cfg: UploadConfig, client: httpx.AsyncClient) -> None:
        self.cfg = cfg
        self.client = client
        self.counts = Counters()
        self._last_progress = 0.0
        if cfg.direct:
            # httpx logs every request URL at INFO, and a presigned URL is a credential.
            logging.getLogger('httpx').setLevel(logging.WARNING)

    # -------------------------------------------------------------- server

    async def _known_identifiers(self, ids: list[str]) -> set[str]:
        if not self.cfg.path_lookup or not ids:
            return set()
        try:
            resp = await self.client.post(
                f'{self.cfg.api_base}/ingest/path_lookup',
                json={'image_paths': ids},
                headers=self.cfg.api_headers,
                timeout=60.0,
            )
            resp.raise_for_status()
            return set((resp.json().get('known_paths') or {}).keys())
        except httpx.HTTPError as exc:
            # Safe to degrade: server-side content dedup still catches
            # anything already ingested, just after the read + upload.
            logger.warning('path_lookup failed (%s); relying on server content dedup', exc)
            return set()

    async def _send(
        self,
        what: str,
        request: Callable[[], Awaitable[httpx.Response]],
        *,
        secret_url: bool = False,
    ) -> httpx.Response | None:
        """Send ``request`` with bounded retries: a 5xx or a transport error is retried with a growing
        pause, a 4xx is not (the same payload would fail again). ``None`` when it was refused or the
        retries ran out. ``secret_url`` is set for a request to the store: its URL is a credential,
        so only the status and the error type are logged.

        A 503 with ``Retry-After`` from the API is not a failure: its models are loading or a job holds the GPU, and
        nothing was stored. The request waits as asked (longer each time) and is sent again, using no retry, until
        ``busy_wait_s`` of waiting is spent.

        A 503 that says an engine refuses the server is neither: it stops the whole upload (``None``)."""
        attempt = 1
        busy = 0
        waited = 0.0
        while attempt <= self.cfg.retries:
            try:
                resp = await request()
                if resp.status_code < 500:
                    resp.raise_for_status()
                    return resp
                if not secret_url and (words := _refusal_words(resp)):
                    logger.error('%s: %s; the upload stops here', what, words)
                    self.counts.engine_refused = words
                    return None
                pause = None if secret_url else busy_pause(resp, busy)
                if pause is not None and waited + pause <= self.cfg.busy_wait_s:
                    why = load_failure_words(resp) or 'the server is not ready'
                    logger.info('%s: %s; trying again in %.0f s', what, why, pause)
                    await asyncio.sleep(pause)
                    waited += pause
                    busy += 1
                    continue
                why = '' if secret_url else load_failure_words(resp)
                logger.warning('%s HTTP %d (attempt %d) %s', what, resp.status_code, attempt, why)
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                logger.error('%s rejected: HTTP %d %s', what, status, _snippet(exc, secret_url))
                return None
            except httpx.HTTPError as exc:
                logger.warning(
                    '%s error (attempt %d): %s',
                    what,
                    attempt,
                    type(exc).__name__ if secret_url else exc,
                )
            if attempt < self.cfg.retries:
                await asyncio.sleep(self.cfg.retry_backoff_s * attempt)
            attempt += 1
        return None

    async def _post_settled(self, batch: list[tuple[str, bytes]]) -> dict[str, Any] | None:
        """:meth:`_post_batch`, with the photos the server could not take now (its engine or database was busy:
        nothing wrong with the file) sent again after a pause, at most ``TRANSIENT_RESENDS`` times."""
        result = await self._post_batch(batch)
        for waits in range(TRANSIENT_RESENDS):
            held = _held_up(result)
            again = [entry for entry in batch if entry[0] in held]
            if result is None or not again:
                break
            pause = min(TRANSIENT_PAUSE_S * 2**waits, BUSY_PAUSE_MAX_S)
            logger.info(
                '%d photos were not taken yet, trying them again in %.0f s', len(again), pause
            )
            await asyncio.sleep(pause)
            more = await self._post_batch(again)
            if more is None:
                break
            result = _merged(result, more, held)
        return result

    async def _post_batch(self, batch: list[tuple[str, bytes]]) -> dict[str, Any] | None:
        if self.cfg.direct:
            return await self._direct_batch(batch)
        files = [('images', (_file_name(ident), data)) for ident, data in batch]
        form = {'image_paths': json.dumps([ident for ident, _ in batch]), 'source': self.cfg.source}
        if self.cfg.stages:
            form['stages'] = json.dumps(self.cfg.stages)
        by_file = stages_by_file((ident for ident, _ in batch), self.cfg.file_choices)
        if by_file:
            form['stages_by_file'] = json.dumps(by_file)
        resp = await self._send(
            'upload',
            functools.partial(
                self.client.post,
                f'{self.cfg.api_base}/ingest/upload',
                files=files,
                data=form,
                headers=self.cfg.api_headers,
                timeout=self.cfg.request_timeout_s,
            ),
        )
        result: dict[str, Any] | None = None if resp is None else resp.json()
        return result

    async def _direct_batch(self, batch: list[tuple[str, bytes]]) -> dict[str, Any] | None:
        """Sign the batch, send each file to the bucket, finish. The answer has the shape of the
        ``/ingest/upload`` one; a file the store refused or the finish rejected counts as failed."""
        names = [_file_name(ident) for ident, _ in batch]
        wanted = [
            {'name': name, 'size': len(data), 'content_type': _content_type(name)}
            for name, (_, data) in zip(names, batch, strict=True)
        ]
        sign = await self._send(
            'sign',
            functools.partial(
                self.client.post,
                f'{self.cfg.api_base}/uploads/direct',
                json={'files': wanted},
                headers=self.cfg.api_headers,
                timeout=self.cfg.request_timeout_s,
            ),
        )
        if sign is None:
            return None
        signed = sign.json()
        sent: list[dict[str, Any]] = []
        lost: list[dict[str, Any]] = []
        for entry, name, (ident, data) in zip(signed['files'], names, batch, strict=True):
            done = await self._send_to_store(entry, name, ident, data)
            if done is None:
                lost.append(_failed(ident, 'upload to the store failed'))
            else:
                sent.append(done)
        if not sent:
            return _direct_result(None, lost)
        finish = await self._send(
            'finish',
            functools.partial(
                self.client.post,
                f'{self.cfg.api_base}/uploads/direct/{signed["upload_id"]}/finish',
                json={
                    'files': sent,
                    'source': self.cfg.source,
                    **({'stages': self.cfg.stages} if self.cfg.stages else {}),
                },
                headers=self.cfg.api_headers,
                timeout=self.cfg.request_timeout_s,
            ),
        )
        return None if finish is None else _direct_result(finish.json(), lost)

    async def _send_to_store(
        self, entry: dict[str, Any], name: str, identifier: str, data: bytes
    ) -> dict[str, Any] | None:
        """One signed file: a POST form, or a ``PUT`` per part. The finish entry of it (naming the
        photo by ``identifier``), or ``None`` when the store refused it."""
        timeout = self.cfg.request_timeout_s
        if 'post' in entry:
            post = entry['post']
            sent = await self._send(
                'store post',
                functools.partial(
                    self.client.post,
                    post['url'],
                    data=post['fields'],
                    files={'file': (name, data, _content_type(name))},
                    timeout=timeout,
                ),
                secret_url=True,
            )
            return (
                None
                if sent is None
                else _finish_entry(entry['index'], name, identifier, None, None)
            )
        size = entry['part_size']
        parts: list[dict[str, Any]] = []
        for part in entry['parts']:
            start = (part['number'] - 1) * size
            sent = await self._send(
                'store part',
                functools.partial(
                    self.client.put,
                    part['url'],
                    content=data[start : start + size],
                    timeout=timeout,
                ),
                secret_url=True,
            )
            etag = None if sent is None else sent.headers.get('ETag')
            if not etag:
                logger.error('store part %d of %s: no ETag came back', part['number'], name)
                return None
            parts.append({'number': part['number'], 'etag': etag})
        return _finish_entry(entry['index'], name, identifier, entry['multipart_id'], parts)

    # ------------------------------------------------------------ pipeline

    async def _submitter(self, queue: asyncio.Queue[list[tuple[str, bytes]] | None]) -> None:
        while True:
            batch = await queue.get()
            try:
                if batch is None:
                    return
                if self.counts.engine_refused:
                    continue  # taken off the queue so the reader never blocks; not sent
                try:
                    result = await self._post_settled(batch)
                except Exception as exc:
                    # Anything unexpected (e.g. a non-JSON 2xx body) must not
                    # kill this task: the bounded queue would then fill and
                    # deadlock the reader. Counted + logged as a failed batch.
                    logger.error('upload batch crashed: %r', exc)
                    result = None
                if result is None and self.counts.engine_refused:
                    continue  # the server judged no photo
                self.counts.uploaded += len(batch)
                if result is None:
                    self.counts.failed += len(batch)
                    _append_jsonl(
                        self.cfg.failed_log,
                        ({'image_path': ident, 'error': 'upload failed'} for ident, _ in batch),
                    )
                else:
                    summary = result.get('summary') or {}
                    self.counts.successful += int(summary.get('successful', 0))
                    self.counts.duplicates += int(summary.get('duplicates', 0))
                    self.counts.failed += int(summary.get('failed', 0))
                    self.counts.crops_indexed += int(summary.get('crops_indexed', 0))
                    self.counts.n_embedded += int(summary.get('n_embedded', 0))
                    self.counts.n_not_embedded += int(summary.get('n_not_embedded', 0))
                    self.counts.n_filtered += int(summary.get('n_filtered', 0))
                    _append_jsonl(
                        self.cfg.failed_log,
                        (
                            {'image_path': r.get('image_path'), 'error': r.get('error')}
                            for r in result.get('results') or []
                            if r.get('status') == 'failed'
                        ),
                    )
                self._maybe_write_progress()
            finally:
                queue.task_done()

    async def _walk_chunks(self, paths: Iterator[Path]) -> AsyncIterator[list[Path]]:
        """Pull the (blocking) walker in chunks off the event loop."""
        loop = asyncio.get_running_loop()
        remaining = self.cfg.limit
        while (remaining is None or remaining > 0) and not self.counts.engine_refused:
            n = PATH_LOOKUP_CHUNK if remaining is None else min(PATH_LOOKUP_CHUNK, remaining)
            chunk: list[Path] = await loop.run_in_executor(None, _take, paths, n)
            if not chunk:
                return
            if remaining is not None:
                remaining -= len(chunk)
            yield chunk

    async def _reader(
        self,
        paths: Iterator[Path],
        pool: ThreadPoolExecutor,
        queue: asyncio.Queue[list[tuple[str, bytes]] | None],
    ) -> None:
        loop = asyncio.get_running_loop()
        inflight: set[asyncio.Future[tuple[Path, bytes | None, str | None]]] = set()
        batch: list[tuple[str, bytes]] = []
        max_inflight = max(1, self.cfg.reader_threads * 2)

        async def _collect(
            done: set[asyncio.Future[tuple[Path, bytes | None, str | None]]],
        ) -> None:
            nonlocal batch
            for fut in done:
                path, data, err = fut.result()
                if data is None:
                    self.counts.read_failed += 1
                    logger.warning('read failed %s: %s', path, err)
                    _append_jsonl(self.cfg.failed_log, [{'image_path': str(path), 'error': err}])
                    continue
                batch.append((map_identifier(path, self.cfg.path_map), data))
                if len(batch) >= self.cfg.batch_size:
                    # Blocks when the queue is full: backpressure on reads.
                    await queue.put(batch)
                    batch = []

        async for chunk in self._walk_chunks(paths):
            self.counts.walked += len(chunk)
            known = await self._known_identifiers(
                [map_identifier(p, self.cfg.path_map) for p in chunk]
            )
            for path in chunk:
                if self.counts.engine_refused:
                    break
                if map_identifier(path, self.cfg.path_map) in known:
                    self.counts.skipped_known += 1
                    continue
                while len(inflight) >= max_inflight:
                    done, inflight = await asyncio.wait(
                        inflight, return_when=asyncio.FIRST_COMPLETED
                    )
                    await _collect(done)
                inflight.add(loop.run_in_executor(pool, _read, path))
        while inflight:
            done, inflight = await asyncio.wait(inflight, return_when=asyncio.FIRST_COMPLETED)
            await _collect(done)
        if batch:
            await queue.put(batch)

    async def run(self, paths: Iterable[Path]) -> Counters:
        queue: asyncio.Queue[list[tuple[str, bytes]] | None] = asyncio.Queue(
            maxsize=max(1, self.cfg.queue_size)
        )
        submitters = [
            asyncio.create_task(self._submitter(queue))
            for _ in range(max(1, self.cfg.submit_concurrency))
        ]
        try:
            with ThreadPoolExecutor(max_workers=max(1, self.cfg.reader_threads)) as pool:
                await self._reader(iter(paths), pool, queue)
        finally:
            for _ in submitters:
                await queue.put(None)
            await asyncio.gather(*submitters)
        self._write_progress(final=True)
        return self.counts

    # ------------------------------------------------------------ progress

    def _maybe_write_progress(self) -> None:
        now = time.monotonic()
        if now - self._last_progress >= 10.0:
            self._last_progress = now
            logger.info('progress %s', self.counts.as_dict())
            self._write_progress(final=False)

    def _write_progress(self, *, final: bool) -> None:
        if self.cfg.progress_file is None:
            return
        self.cfg.progress_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'updated_at': datetime.now(UTC).isoformat(),
            'final': final,
            'source': self.cfg.source,
            'counts': self.counts.as_dict(),
        }
        tmp = self.cfg.progress_file.with_suffix(self.cfg.progress_file.suffix + '.tmp')
        tmp.write_text(json.dumps(payload, indent=2), encoding='utf-8')
        tmp.replace(self.cfg.progress_file)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument('--root', required=True, type=Path, help='Directory to walk')
    p.add_argument(
        '--api-base',
        default=f'http://localhost:4603{CURATION_PREFIX}',
        help='Curation API mount including the api prefix (no trailing slash); '
        'requests go to <api-base>/projects/<--project>/...',
    )
    api_auth.add_api_key_argument(p)
    p.add_argument('--source', default='upload', help='Provenance tag for every image')
    p.add_argument('--batch-size', type=int, default=32, help=f'Images per upload (<= {MAX_BATCH})')
    p.add_argument('--reader-threads', type=int, default=16)
    p.add_argument('--submit-concurrency', type=int, default=4)
    p.add_argument(
        '--queue-size', type=int, default=16, help='Max read-ahead batches held in memory'
    )
    p.add_argument('--walk-workers', type=int, default=8)
    p.add_argument(
        '--extensions',
        default=','.join(sorted(DEFAULT_EXTENSIONS)),
        help='Comma-separated, case-insensitive extensions',
    )
    p.add_argument(
        '--path-map',
        type=parse_path_map,
        default=None,
        metavar='LOCAL=ID_PREFIX',
        help='Rewrite a local path prefix into the stored identifier',
    )
    p.add_argument(
        '--force-rehash',
        action='store_true',
        help='Skip the /ingest/path_lookup pre-filter; read and upload everything',
    )
    p.add_argument('--retries', type=int, default=3)
    p.add_argument('--progress-file', type=Path, default=None, help='JSON progress snapshot')
    p.add_argument('--failed-log', type=Path, default=None, help='JSONL of failed images')
    p.add_argument('--limit', type=int, default=None, help='Stop after N walked files')
    add_skip_argument(p)
    p.add_argument(
        '--file-stages',
        type=Path,
        default=None,
        metavar='JSONL',
        help='JSON Lines of per-file task sets: {"path": ..., "stages": {"faces": false}} per photo '
        'that skips more than the run (see the module help). Not with a direct-upload server.',
    )
    add_project_argument(p)
    return p


async def _async_main(args: argparse.Namespace) -> int:
    if not args.root.is_dir():
        logger.error('root is not a directory: %s', args.root)
        return 1
    batch_size = min(max(1, args.batch_size), MAX_BATCH)
    if batch_size != args.batch_size:
        logger.warning('batch size clamped to %d', batch_size)
    extensions = frozenset(f'.{e.strip().lstrip(".").lower()}' for e in args.extensions.split(','))
    cfg = UploadConfig(
        api_base=f'{args.api_base.rstrip("/")}/projects/{args.project}',
        source=args.source,
        batch_size=batch_size,
        reader_threads=args.reader_threads,
        submit_concurrency=args.submit_concurrency,
        queue_size=args.queue_size,
        path_lookup=not args.force_rehash,
        path_map=args.path_map,
        retries=max(1, args.retries),
        progress_file=args.progress_file,
        failed_log=args.failed_log,
        limit=args.limit,
        api_headers=api_auth.headers_for(args.api_base, args),
        stages=skipped_stages(args),
    )
    if args.file_stages is not None:
        try:
            cfg.file_choices = load_file_stages(args.file_stages, args.path_map)
        except (OSError, ValueError) as exc:
            logger.error('cannot read --file-stages: %s', exc)
            return 1
    paths = iter_image_paths(args.root, extensions, workers=args.walk_workers)
    async with httpx.AsyncClient() as client:
        try:
            cfg.direct = await direct_upload_served(client, cfg.api_base, cfg.api_headers)
        except httpx.HTTPError as exc:
            logger.error('cannot read the server upload settings: %s', type(exc).__name__)
            return 1
        if cfg.direct and cfg.file_choices:
            logger.error(
                'the server takes direct uploads, which keep the run set for every file: '
                'drop --file-stages or upload to a server without direct upload'
            )
            return 1
        if cfg.direct:
            logger.info('direct upload: files go straight to the bucket')
        counts = await UploadRunner(cfg, client).run(paths)
    logger.info('done %s', counts.as_dict())
    if counts.engine_refused:
        logger.error('not finished: %s Run it again once that is fixed.', counts.engine_refused)
        return 2
    return 0 if counts.failed == 0 and counts.read_failed == 0 else 2


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    args = build_parser().parse_args(argv)
    bind_script_project(args.project)
    return asyncio.run(_async_main(args))


if __name__ == '__main__':
    sys.exit(main())
