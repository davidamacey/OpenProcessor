"""The scripted phone's calls to the server and its sync loop (lane EK16).

Routes and bodies are those of ``chapters/16_lanes/INTERFACE.md`` sections 5, 9 and 10 (the first wave run compares
these names with ``contracts/openapi/curation.json``). The
server's own list routes (timeline, albums, album photos) are read as the person sees them, with the phone's
credential. Every call has a timeout; a refusal is returned to the row, never raised, unless noted.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import httpx

from scripts.bench._eval_api import API_PREFIX, paged
from scripts.bench._phone_store import (
    COMPLETE_LINE,
    KINDS,
    RESET_LINE,
    Diff,
    PageResult,
    PhoneStore,
    diff_members,
    diff_views,
    parse_ack,
)


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

TIMEOUT_SECONDS = 120.0
PAGE_LINES = 500  # lines the phone stores before it posts an ack
MAX_RESETS = 1  # a second reset in one sync is the loop the feed must never make
PLATFORM = 'ios'
OS_VERSION = '26.0'
APP_VERSION = '0.0.0-ek16'
TIMELINE_LIMIT = 200
UNDATED = 'undated'
FAVOURITES_KIND = 'favourites'  # the served Favourites album is not an `album.v1` row
PHOTO_COLUMNS = ('aspect', 'thumbhash', 'taken_local', 'favourite', 'badges', 'alt')


class FeedError(RuntimeError):
    """The feed answered something a phone cannot continue from (a status, or a second reset)."""


def error_code(response: httpx.Response) -> str | None:
    """The ``error`` code of the app's structured refusal ``{"detail": {"error": ...}}``, if the body has one."""
    try:
        detail = response.json().get('detail')
    except (ValueError, AttributeError):
        return None
    return str(detail.get('error')) if isinstance(detail, dict) and detail.get('error') else None


class PhoneHttp:
    """One library, one credential: the phone's calls over HTTP (``transport`` lets a test answer them)."""

    def __init__(
        self,
        base_url: str,
        project: str,
        key: str | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        timeout: float = TIMEOUT_SECONDS,
    ) -> None:
        headers = {'Authorization': f'Bearer {key}'} if key else {}
        self.client = httpx.Client(
            base_url=base_url, headers=headers, transport=transport, timeout=timeout
        )
        self.project = project
        self.library = f'{API_PREFIX}/projects/{project}/library'

    def close(self) -> None:
        self.client.close()

    def send(self, method: str, path: str, **kw: Any) -> httpx.Response:
        """``path`` is under the library (``/phone/...``); the answer is returned whatever its status."""
        return self.client.request(method, self.library + path, **kw)

    def get(self, path: str, **params: Any) -> Any:
        """Library GET with a failed status raising, in the shape ``scripts.bench._eval_api.paged`` reads."""
        r = self.send('GET', path, params=params or None)
        r.raise_for_status()
        return r.json()

    def lines(self, body: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
        """The feed's JSON lines; a non-200 raises :class:`FeedError` naming the status and code."""
        with self.client.stream(
            'POST', self.library + '/phone/sync/stream', json=dict(body)
        ) as response:
            if response.status_code != httpx.codes.OK:
                response.read()
                raise FeedError(f'{response.status_code} {error_code(response)}')
            for raw in response.iter_lines():
                if raw.strip():
                    yield json.loads(raw)

    def post_acks(self, device_id: str, acks: Sequence[str]) -> httpx.Response:
        return self.send(
            'POST', '/phone/sync/ack', json={'device_id': device_id, 'acks': list(acks)}
        )

    def drop_acks(self, device_id: str, kinds: Sequence[str]) -> httpx.Response:
        return self.send(
            'DELETE', '/phone/sync/ack', json={'device_id': device_id, 'kinds': list(kinds)}
        )

    def register(self, device_id: str, name: str = 'EK16 scripted phone') -> httpx.Response:
        report = {
            'name': name,
            'platform': PLATFORM,
            'os_version': OS_VERSION,
            'app_version': APP_VERSION,
            'backed_up': 0,
            'waiting': 0,
            'failed': 0,
            'last_error': None,
            'settings': {},
        }
        return self.send('PUT', f'/phone/devices/{device_id}', json=report)


@dataclass
class SyncRun:
    """What one :func:`sync_once` did: lines read, pages stored, acks posted and the lines that came again."""

    lines_read: int = 0
    pages: int = 0
    posted: list[str] = field(default_factory=list)
    resets: int = 0
    complete: bool = False
    cut: bool = False
    repeats_after_ack: int = 0
    ignored: int = 0
    deleted: set[str] = field(default_factory=set)
    first_type: str | None = None
    ack_refusals: list[int] = field(default_factory=list)


def new_device_id() -> str:
    return str(uuid.uuid4())


def request_body(
    device_id: str, kinds: Sequence[str] = KINDS, *, reset: bool = False
) -> dict[str, Any]:
    return {'device_id': device_id, 'kinds': list(kinds), 'reset': reset}


def is_repeat(store: PhoneStore, line: Mapping[str, Any]) -> bool:
    """A data line whose ack is at or below what this phone already told the server (the server must not resend it)."""
    if line['type'] in (RESET_LINE, COMPLETE_LINE) or not line.get('ack'):
        return False
    ack = parse_ack(line['ack'])
    posted = store.book.posted.get(ack.kind)
    return posted is not None and ack.order <= posted.order


def flush(
    http: PhoneHttp, store: PhoneStore, device_id: str, buffer: list[dict[str, Any]], run: SyncRun
) -> PageResult:
    """Store one page, then post its acks (an ack is never posted before its page is stored)."""
    result = store.apply_page(buffer)
    run.pages += 1
    run.ignored += result.ignored
    buffer.clear()
    if result.acks:
        answer = http.post_acks(device_id, result.acks)
        if answer.status_code >= httpx.codes.BAD_REQUEST:
            run.ack_refusals.append(answer.status_code)
        else:
            store.book.mark_posted(result.acks)
            run.posted += result.acks
    return result


def sync_once(
    http: PhoneHttp,
    store: PhoneStore,
    device_id: str,
    *,
    kinds: Sequence[str] = KINDS,
    page_lines: int = PAGE_LINES,
    cut_after: int | None = None,
    force_reset: bool = False,
) -> SyncRun:
    """Read the feed into ``store``; stop after ``cut_after`` lines (the connection drops, the unstored tail is lost).

    A ``sync.reset.v1`` first line clears the store, drops the checkpoints on the server and reads again from
    the start; a second reset in one call raises :class:`FeedError`.
    """
    run = SyncRun()
    reset = force_reset
    while True:
        buffer: list[dict[str, Any]] = []
        restarted = False
        for line in http.lines(request_body(device_id, kinds, reset=reset)):
            run.lines_read += 1
            if run.first_type is None:
                run.first_type = line['type']
            if line['type'] == RESET_LINE:
                run.resets += 1
                if run.resets > MAX_RESETS:
                    raise FeedError('the feed answered a second reset in one sync')
                store.apply_page([line])
                http.drop_acks(device_id, kinds)
                restarted = True
                break
            if line['type'] == 'photo.delete.v2':
                run.deleted.add(line['data']['image_id'])
            if is_repeat(store, line):
                run.repeats_after_ack += 1
            buffer.append(line)
            if line['type'] == COMPLETE_LINE:
                run.complete = True
            if len(buffer) >= page_lines or line['type'] == COMPLETE_LINE:
                flush(http, store, device_id, buffer, run)
            if cut_after is not None and run.lines_read >= cut_after:
                run.cut = True
                return run
        if restarted:
            reset = False
            continue
        if buffer:
            flush(http, store, device_id, buffer, run)
        return run


def timeline_view(http: PhoneHttp) -> dict[str, dict[str, Any]]:
    """Every photo of the library's timeline, by image id, through its own list route."""
    buckets = http.get('/timeline/buckets')
    keys = [b['key'] for b in buckets['buckets']]
    if buckets.get('undated_count') and UNDATED not in keys:
        keys.append(UNDATED)
    out: dict[str, dict[str, Any]] = {}
    for key in keys:
        for tile in paged(http, '/timeline/photos', 'photos', limit=TIMELINE_LIMIT, bucket=key):
            out[tile['image_id']] = tile
    return out


def under_a_top(
    held: dict[str, dict[str, Any]], timeline: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """``held`` without the members of a stack that the timeline shows once: a member the timeline lacks is
    left out only when another member of its stack is on the timeline (a whole stack missing is a loss)."""
    shown = {r.get('stack_id') for i, r in held.items() if i in timeline and r.get('stack_id')}
    return {
        i: r
        for i, r in held.items()
        if i in timeline or not r.get('stack_id') or r['stack_id'] not in shown
    }


def albums_view(http: PhoneHttp) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    """The served albums (not Favourites) by id, and each album's photo ids, through the album routes."""
    albums = {
        a['album_id']: a
        for a in paged(http, '/albums', 'albums', limit=TIMELINE_LIMIT)
        if a.get('kind') != FAVOURITES_KIND
    }
    members = {
        album_id: [
            t['image_id']
            for t in paged(http, f'/albums/{album_id}/photos', 'photos', limit=TIMELINE_LIMIT)
        ]
        for album_id in albums
    }
    return albums, members


ALBUM_COLUMNS = (('name', 'title'), ('count', 'member_count'), ('sort', 'sort'))


@dataclass(frozen=True)
class Comparison:
    """The phone's store against the server's view: differences per kind and how many rows were compared."""

    photos: Diff
    albums: Diff
    members: Diff
    compared: int

    @property
    def differences(self) -> int:
        return self.photos.differences + self.albums.differences + self.members.differences


def compare_store(http: PhoneHttp, store: PhoneStore) -> Comparison:
    """Compare the store with the timeline, album list and album photo routes (the person's own view).

    A photo the feed carries with ``in_timeline`` false (archived) is not on the timeline and must not be
    counted extra; one that claims ``in_timeline`` must be on it, except a member of a stack of near copies
    that is under its top: the timeline shows a stack once (``collapse_stacks``, the default of
    ``with_defaults`` in ``src/services/library/timeline.py``) while the feed carries every member with its
    ``stack_id`` (``chapters/16_lanes/INTERFACE.md`` section 6 sets the view by visibility, not by stack).
    """
    timeline = timeline_view(http)
    held_photos = under_a_top(
        {i: r for i, r in store.photos().items() if r.get('in_timeline', True)}, timeline
    )
    photos = diff_views(held_photos, timeline, PHOTO_COLUMNS)
    served_albums, served_members = albums_view(http)
    renamed = {
        i: {mine: a[theirs] for mine, theirs in ALBUM_COLUMNS if theirs in a}
        for i, a in served_albums.items()
    }
    albums = diff_views(store.albums(), renamed, [mine for mine, _ in ALBUM_COLUMNS])
    members = diff_members(store.members(), served_members)
    compared = (
        len(held_photos.keys() | timeline.keys())
        + len(served_albums)
        + sum(map(len, served_members.values()))
    )
    return Comparison(photos, albums, members, compared)
