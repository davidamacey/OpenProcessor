"""The project's routes over HTTP and the bar verdicts shared by the library evaluation scripts (one copy)."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import httpx

from scripts.bench._eval_stats import rate


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


API_PREFIX = os.environ.get('OP_API_PREFIX', '/curation')
EXIT_BARS_MISSED = 1
EXIT_TOO_FEW = 3
JOB_POLL_SECONDS = 2.0
MAX_PAGES = 500  # a list longer than this many pages stops the run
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


class HttpApi:
    """The project's routes over HTTP; every call has a timeout and a failed status raises."""

    def __init__(self, base_url: str, project: str, timeout: float = 60.0) -> None:
        self._client = httpx.Client(base_url=base_url, timeout=timeout)
        self._prefix = f'{API_PREFIX}/projects/{project}'

    def get(self, path: str, **params: Any) -> Any:
        r = self._client.get(self._prefix + path, params=params or None)
        r.raise_for_status()
        return r.json()

    def post(self, path: str, body: dict[str, Any]) -> Any:
        r = self._client.post(self._prefix + path, json=body)
        r.raise_for_status()
        return r.json()

    def put(self, path: str, body: dict[str, Any]) -> Any:
        r = self._client.put(self._prefix + path, json=body)
        r.raise_for_status()
        return r.json()

    def patch(self, path: str, body: dict[str, Any]) -> Any:
        r = self._client.patch(self._prefix + path, json=body)
        r.raise_for_status()
        return r.json()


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


def write_exif_time(path: Path, taken: str) -> None:
    """Write ``EXIF:DateTimeOriginal`` (``YYYY:MM:DD HH:MM:SS``) into the file at ``path`` (PyExifTool ``set_tags``).

    A file whose EXIF ExifTool refuses (a corrupt IFD0) has its metadata rebuilt the documented way,
    https://exiftool.org/faq.html#Q20, and the time is written again; a file that still fails raises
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
                '-all=', '-tagsfromfile', '@', '-all:all', '-unsafe', '-icc_profile',
                '-overwrite_original', str(path),
            )  # fmt: skip
            et.set_tags(str(path), tags, params=params)
        except ExifToolExecuteError as exc:
            raise RuntimeError(
                f'cannot write a capture time into {path}: ExifTool fails even after the '
                f'metadata rebuild: {exc.stderr.strip()}'
            ) from exc


def ingest(api: Api, photos: list[dict[str, Any]], root: str, source: str) -> None:
    """Ingest every photo with no ``image_id`` from ``root`` (a path the API can read); sets ``image_id``."""
    for p in photos:
        if not p.get('image_id'):
            body = api.post('/ingest/image', {'path': f'{root}/{p["file"]}', 'source': source})
            if body.get('status') != 'success':
                raise SystemExit(f'ingest of a photo failed: status {body.get("status")}')
            p['image_id'] = body['image_id']


def wait_job(api: Api, job_id: str, timeout: float) -> str:
    """Poll ``/jobs/{job_id}`` until it is terminal; a job that outlives ``timeout`` stops the run."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = api.get(f'/jobs/{job_id}')['status']
        if status in TERMINAL:
            return str(status)
        time.sleep(JOB_POLL_SECONDS)
    raise SystemExit(f'job did not finish within {timeout:.0f} s')


def paged(
    api: Reader, path: str, key: str, *, limit: int = 100, max_pages: int = MAX_PAGES, **params: Any
) -> Iterator[dict[str, Any]]:
    """The rows under ``key`` of every page of a cursor list; the first request carries no ``cursor``."""
    cursor: str | None = None
    for _ in range(max_pages):
        extra = {'cursor': cursor} if cursor else {}
        body = api.get(path, limit=limit, **params, **extra)
        yield from body[key]
        cursor = body.get('next_cursor')
        if not cursor:
            return
    raise SystemExit(f'{path} has more than {max_pages} pages')
