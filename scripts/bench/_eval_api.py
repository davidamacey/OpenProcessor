"""The project's routes over HTTP and the bar verdicts shared by the library evaluation scripts (one copy)."""

from __future__ import annotations

import itertools
import json
import sys
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NoReturn, Protocol

import httpx

from scripts.bench._eval_stats import rate
from scripts.lib.engine_answer import model_is_broken
from src.config.curation import CURATION_PREFIX
from src.utils.http_download import parse_retry_after


if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from pathlib import Path


API_PREFIX = CURATION_PREFIX
EXIT_BARS_MISSED = 1
EXIT_TOO_FEW = 3
EXIT_PRECONDITION = (
    8  # a state the test needs is missing: distinct from every bar and route exit of the tools
)
JOB_POLL_SECONDS = 2.0
HTTP_CONFLICT = 409
BUSY_RETRY_SECONDS = 5.0
MAX_PAGES = 500  # a list longer than this many pages stops the run
HTTP_UNAVAILABLE = 503
RETRIES_503 = 5  # sends again after a 503 with Retry-After
RETRY_WAIT_MAX_SECONDS = 30  # one wait
RETRY_TOTAL_SECONDS = 120  # all waits of one call
INGEST_FAILURES_SHOWN = 10
TERMINAL = {'completed', 'completed_with_errors', 'failed', 'cancelled', 'interrupted'}


@dataclass(frozen=True)
class Bar:
    """One registered bar: a rate on at least ``min_photos`` photos over at least ``min_identities``."""

    name: str
    point: float
    bound: float
    side: str  # 'lower': rate >= point and lower95 >= bound; 'upper': rate <= point and upper95 <= bound
    min_photos: int
    min_identities: int = 0


class Reader(Protocol):
    def get(self, path: str, **params: Any) -> Any: ...


class Api(Reader, Protocol):
    def post(self, path: str, body: dict[str, Any]) -> Any: ...


class PatchApi(Api, Protocol):
    def patch(self, path: str, body: dict[str, Any]) -> Any: ...


class HttpApi:
    """The project's routes over HTTP; every call has a timeout and a failed status raises.

    A ``503`` that names a ``Retry-After`` in seconds (the engine's or the pool's "busy, try again") is
    sent again after that wait, at most ``RETRIES_503`` times and ``RETRY_TOTAL_SECONDS`` of waiting in all.
    ``busy_wait_s`` replaces both bounds for a caller that must not lose a photo to a server whose models are
    loading: it sends again until that much waiting is spent. A model that does not load is not waited for so
    long: ``RETRIES_503`` stands for it.
    """

    def __init__(
        self,
        base_url: str,
        project: str,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
        headers: dict[str, str] | None = None,
        busy_wait_s: float | None = None,
    ) -> None:
        self._retries = RETRIES_503 if busy_wait_s is None else None
        self._wait_total = RETRY_TOTAL_SECONDS if busy_wait_s is None else busy_wait_s
        self._client = httpx.Client(
            base_url=base_url, timeout=timeout, transport=transport, headers=headers
        )
        self._prefix = f'{API_PREFIX}/projects/{project}'

    def _send(self, method: str, path: str, **kwargs: Any) -> Any:
        waited = 0.0
        for attempt in itertools.count():
            r = self._client.request(method, self._prefix + path, **kwargs)
            wait = retry_after(r)
            retries = RETRIES_503 if model_is_broken(r) else self._retries
            spent = retries is not None and attempt >= retries
            if wait is None or spent or waited + wait > self._wait_total:
                r.raise_for_status()
                return r.json() if r.content else None  # a 204 has no body
            time.sleep(wait)
            waited += wait
        raise AssertionError('unreachable: the last attempt returns or raises')

    def get(self, path: str, **params: Any) -> Any:
        return self._send('GET', path, params=params or None)

    def post(self, path: str, body: dict[str, Any]) -> Any:
        return self._send('POST', path, json=body)

    def post_form(
        self, path: str, data: dict[str, str], files: list[tuple[str, tuple[str, bytes]]]
    ) -> Any:
        """A multipart form: ``data`` fields and ``files`` as ``(field, (file name, bytes))``."""
        return self._send('POST', path, data=data, files=files)

    def put(self, path: str, body: dict[str, Any]) -> Any:
        return self._send('PUT', path, json=body)

    def patch(self, path: str, body: dict[str, Any]) -> Any:
        return self._send('PATCH', path, json=body)


def retry_after(response: httpx.Response) -> float | None:
    """Seconds to wait before sending again (capped at ``RETRY_WAIT_MAX_SECONDS``), or ``None``.

    Only a ``503`` with a ``Retry-After`` of whole seconds asks for a retry; the HTTP-date form and any
    other status are answers to report, not to wait for.
    """
    if response.status_code != HTTP_UNAVAILABLE:
        return None
    wait = parse_retry_after(response.headers.get('Retry-After'), http_date=False)
    return None if wait is None else min(wait, RETRY_WAIT_MAX_SECONDS)


def judge(bar: Bar, k: int, n: int, identities: int) -> dict[str, Any]:
    """The rate of ``k`` in ``n`` against ``bar``: ``verdict`` is pass, fail or too_few."""
    row = rate(k, n)
    row['bar'] = bar.name
    row['identities'] = identities
    if n < bar.min_photos or identities < bar.min_identities:
        row['verdict'] = 'too_few'
    elif bar.side == 'lower':
        ok = row['rate'] >= bar.point and row['lower95'] >= bar.bound
        row['verdict'] = 'pass' if ok else 'fail'
    else:
        ok = row['rate'] <= bar.point and row['upper95'] <= bar.bound
        row['verdict'] = 'pass' if ok else 'fail'
    return row


def exit_code(rows: list[dict[str, Any]]) -> int:
    verdicts = {r['verdict'] for r in rows}
    if 'fail' in verdicts:
        return EXIT_BARS_MISSED
    return EXIT_TOO_FEW if 'too_few' in verdicts else 0


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    """One JSON object a line; the folder is made when it is missing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


def write_exif_time(path: Path, taken: str) -> None:
    """Write ``EXIF:DateTimeOriginal`` (``YYYY:MM:DD HH:MM:SS``) into the file at ``path`` (PyExifTool ``set_tags``).

    A file whose EXIF ExifTool refuses (a corrupt IFD0) has its metadata rebuilt the documented way,
    https://exiftool.org/faq.html#Q20, and the time is written again with ``-m`` (ignore minor errors,
    https://exiftool.org/exiftool_pod.html#m--ignoreMinorErrors: a maker-note entry of a bad format is a
    minor error that otherwise stops both the rebuild and the write); a file that still fails raises
    ``RuntimeError`` naming it (a photo is never skipped, which would change the test set).
    """
    from exiftool import ExifToolHelper
    from exiftool.exceptions import ExifToolExecuteError

    tags = {'EXIF:DateTimeOriginal': taken}
    params = ['-overwrite_original', '-n']
    with ExifToolHelper() as et:
        try:
            et.set_tags(str(path), tags, params=params)
            return
        except ExifToolExecuteError:
            pass
        try:
            # FAQ 20: exiftool -all= -tagsfromfile @ -all:all -unsafe -icc_profile bad.jpg
            et.execute(
                '-m', '-all=', '-tagsfromfile', '@', '-all:all', '-unsafe', '-icc_profile',
                '-overwrite_original', str(path),
            )  # fmt: skip
            et.set_tags(str(path), tags, params=['-m', *params])
        except ExifToolExecuteError as exc:
            raise RuntimeError(
                f'cannot write a capture time into {path}: ExifTool fails even after the '
                f'metadata rebuild: {exc.stderr.strip()}'
            ) from exc


def ingest(api: Api, photos: list[dict[str, Any]], root: str, source: str) -> list[dict[str, str]]:
    """Ingest every photo with no ``image_id`` from ``root`` (a path the API can read); sets ``image_id``.

    A ``duplicate`` answer that names a stored photo counts as stored (its id is taken). A photo the
    API refuses or cannot be reached for does not stop the run: it gets ``ingest_error`` and
    is returned as ``{'file', 'reason'}``; the caller reports the count (``ingest_failure_lines``). A later
    call retries only the photos that still have no ``image_id``.
    """
    failed: list[dict[str, str]] = []
    for p in photos:
        if p.get('image_id'):
            continue
        try:
            body = api.post('/ingest/image', {'path': f'{root}/{p["file"]}', 'source': source})
        except httpx.HTTPStatusError as exc:
            reason = f'HTTP {exc.response.status_code}'
        except httpx.TransportError as exc:
            reason = f'{type(exc).__name__}: {exc}'
        else:
            # a duplicate names the photo the library already holds (a re-run on a kept library)
            if body.get('status') == 'success' or (
                body.get('status') == 'duplicate' and body.get('image_id')
            ):
                p['image_id'] = body['image_id']
                p.pop('ingest_error', None)
                continue
            reason = f'status {body.get("status")}'
        p['ingest_error'] = reason
        failed.append({'file': str(p['file']), 'reason': reason})
    return failed


def ingest_failure_lines(failed: list[dict[str, str]], total: int) -> list[str]:
    """The report lines for photos ``ingest`` could not store: the count, the first reasons; none when all went in."""
    if not failed:
        return []
    lines = [f'ingest failed: {len(failed)} of {total} photos']
    lines += [f'  {f["file"]}: {f["reason"]}' for f in failed[:INGEST_FAILURES_SHOWN]]
    if len(failed) > INGEST_FAILURES_SHOWN:
        lines.append(f'  ... {len(failed) - INGEST_FAILURES_SHOWN} more')
    return lines


def report_ingest_failures(failed: list[dict[str, str]], total: int) -> int:
    """Print ``ingest_failure_lines``; the exit code: ``EXIT_TOO_FEW`` when any photo failed, else 0."""
    for line in ingest_failure_lines(failed, total):
        print(line)
    return EXIT_TOO_FEW if failed else 0


def wait_job(api: Api, job_id: str, timeout: float) -> str:
    """Poll ``/jobs/{job_id}`` until it is terminal; a job that outlives ``timeout`` stops the run."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = api.get(f'/jobs/{job_id}')['status']
        if status in TERMINAL:
            return str(status)
        time.sleep(JOB_POLL_SECONDS)
    raise SystemExit(f'job did not finish within {timeout:.0f} s')


def refuse(message: str) -> NoReturn:
    """Stop the run: the missing precondition in one sentence on stderr, exit ``EXIT_PRECONDITION``."""
    print(message, file=sys.stderr)
    raise SystemExit(EXIT_PRECONDITION)


def post_when_free(api: Api, path: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    """POST a job route, waiting out ``409 job_busy`` while a job of the same kind runs.

    The product starts some jobs by itself (an events rebuild after a photo run, a grouping run after a
    bulk ingest), so a tool's own request can meet one in flight; it is retried every
    ``BUSY_RETRY_SECONDS`` until ``timeout``. A job still busy at the deadline stops the run
    (``refuse``, naming the route); any other answer raises."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            return dict(api.post(path, body))
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != HTTP_CONFLICT or 'job_busy' not in exc.response.text:
                raise
            if time.monotonic() >= deadline:
                refuse(
                    f'POST {path} stayed busy (409 job_busy) for {timeout:.0f} s: no job started'
                )
            time.sleep(BUSY_RETRY_SECONDS)


def run_job(api: Api, path: str, body: dict[str, Any], timeout: float) -> str:
    """Start the job route ``path`` (waiting out a busy job) and wait for the job; its terminal status.

    ``timeout`` bounds the wait to start and the wait for the job together."""
    deadline = time.monotonic() + timeout
    ref = post_when_free(api, path, body, timeout)
    return wait_job(api, ref['id'], max(deadline - time.monotonic(), JOB_POLL_SECONDS))


def register_folder_source(api: Api, name: str, folder: str) -> dict[str, Any]:
    """The folder source over ``folder`` (a path the API reads), made as ``name`` when none watches it yet."""
    listed = api.get('/ingest/sources')['items']
    source = next((s for s in listed if s.get('folder') == folder), None)
    if source is None:
        source = api.post('/ingest/sources', {'name': name, 'backend': 'folder', 'folder': folder})
    return dict(source)


def set_library_setting(api: PatchApi, name: str, value: Any) -> None:
    """Set one library setting through its route (``PATCH /library/settings`` needs the revision just read)."""
    revision = api.get('/library/settings')['revision']
    api.patch('/library/settings', {name: value, 'expected_revision': revision})


def scan_folder_source(api: Api, name: str, folder: str, timeout: float) -> dict[str, Any]:
    """Register the folder source ``name`` over ``folder`` (a path the API reads; found again by its folder),
    run it and wait for its bulk run to end; the run's answer (``status``, ``progress``).

    ``timeout`` bounds the wait; a run still live at the deadline stops the run (``refuse``)."""
    source = register_folder_source(api, name, folder)
    started = api.post(f'/ingest/sources/{source["source_id"]}/run', {})
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run: dict[str, Any] = api.get(f'/ingest/bulk/{started["run_id"]}')
        if run['status'] in TERMINAL:
            return run
        time.sleep(JOB_POLL_SECONDS)
    refuse(f'the scan of {folder} did not end within {timeout:.0f} s')


def group_people(api: Api, timeout: float) -> None:
    """Run a full people-grouping run of the library and wait for it (``POST {L}/people/grouping/runs``).

    The product groups faces into people by itself only after a bulk photo run or once 2,000 faces wait
    (``src/services/library/people/chain.py``); a test that looks a person up straight after ingesting
    one photo at a time must group first. A ``409 job_busy`` (a grouping or assignment job runs) is
    waited out, then the run is started; the whole wait is bounded by ``timeout``.
    """
    deadline = time.monotonic() + timeout
    ref = post_when_free(api, '/library/people/grouping/runs', {'mode': 'full'}, timeout)
    status = wait_job(api, ref['id'], max(deadline - time.monotonic(), JOB_POLL_SECONDS))
    if status != 'completed':
        refuse(f'the full people-grouping run ended {status}: no person can be looked up')


def paged(
    api: Reader,
    path: str,
    key: str,
    *,
    limit: int = 100,
    max_pages: int = MAX_PAGES,
    **params: Any,
) -> Iterator[dict[str, Any]]:
    """The rows under ``key`` of every page of a cursor list; the first request carries no cursor. The next page is
    asked with ``cursor``."""
    cursor: str | None = None
    for _ in range(max_pages):
        extra = {'cursor': cursor} if cursor else {}
        body = api.get(path, limit=limit, **params, **extra)
        yield from body[key]
        cursor = body.get('next_cursor')
        if not cursor:
            return
    raise SystemExit(f'{path} has more than {max_pages} pages')
