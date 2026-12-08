"""Stub data for the Things screen and "Things in this photo", shaped like the wire models'
examples (`contracts/ts/libraryWire.ts`: `MeaningItem`, `MeaningPage`, `MeaningStatus`,
`PhotoMeanings`, `TimelinePhotos`, `LibraryOpResponse`). No sentence here says the internal word
for a thing: the screens must not either.

`serve_things(stub)` serves a library project, its timeline reads, the things routes and the write
that takes a match away; it returns the `Things` a test reads and changes. `serve_photo_things`
serves only the photo's own routes (the viewer stub calls it so every viewer test finds them).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qs, urlparse

from stub_data import LIBRARY_PREFIX, serve_library, serve_writes, tile


OFF_REASON = 'Things need the photo vectors of this library, which are not built yet.'
ON_REASON = 'Things are measured for this library.'
GROUPS = [
    {'group': 'setting', 'label': 'Places and scenes'},
    {'group': 'theme', 'label': 'Themes'},
]
CAP = 10_000


def item(
    meaning_id: str, label: str, group: str, count: int, *, capped: bool = False
) -> dict[str, Any]:
    return {
        'meaning_id': meaning_id,
        'name': label.lower().replace(' ', '_'),
        'label': label,
        'kind': group,
        'group': group,
        'count': count,
        'count_capped': capped,
        'threshold': 'measured',
        'cover_url': f'{LIBRARY_PREFIX}/library/photos/cover-{meaning_id}/thumbnail',
    }


def photo_match(item_row: dict[str, Any], score: float) -> dict[str, Any]:
    return {
        'meaning_id': item_row['meaning_id'],
        'name': item_row['name'],
        'label': item_row['label'],
        'kind': item_row['kind'],
        'score': score,
    }


def default_items() -> list[dict[str, Any]]:
    return [
        item('m-city', 'City', 'setting', 640),
        item('m-beach', 'Beach', 'theme', 420),
        item('m-nature', 'Nature', 'setting', 310),
        item('m-snow', 'Snow', 'theme', 12),
        item('m-dogs', 'Dogs', 'theme', CAP, capped=True),
    ]


@dataclass
class Things:
    items: list[dict[str, Any]] = field(default_factory=default_items)
    groups: list[dict[str, Any]] = field(default_factory=lambda: [*GROUPS])
    state: str = 'on'
    reason: str = ON_REASON
    # What each photo was recognised as, by photo id; a photo not listed has two matches
    # (none when `recognised` is false).
    matches: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    removed: list[tuple[str, str]] = field(default_factory=list)
    ops: dict[str, tuple[str, str]] = field(default_factory=dict)
    page_size: int | None = None
    # False: a photo not listed in `matches` was recognised as nothing.
    recognised: bool = True
    next_op: int = 1

    def row(self, meaning_id: str) -> dict[str, Any]:
        return next(i for i in self.items if i['meaning_id'] == meaning_id)

    def of_photo(self, photo_id: str) -> list[dict[str, Any]]:
        if photo_id not in self.matches:
            self.matches[photo_id] = (
                [photo_match(self.row('m-beach'), 0.31), photo_match(self.row('m-dogs'), 0.27)]
                if self.recognised
                else []
            )
        return self.matches[photo_id]


def _query(request: Any) -> dict[str, list[str]]:
    return parse_qs(urlparse(request.url).query)


def serve_photo_things(stub: Any, t: Things) -> None:
    """The routes of one photo's things: the read, "not this", and the undo of that."""

    def read(_request: Any, match: Any) -> Any:
        return {'meanings': list(t.of_photo(match.group(1)))}

    def remove(_request: Any, match: Any) -> Any:
        thing_id, photo_id = match.group(1), match.group(2)
        before = t.of_photo(photo_id)
        t.matches[photo_id] = [m for m in before if m['meaning_id'] != thing_id]
        t.removed.append((thing_id, photo_id))
        op = f'op-thing-{t.next_op}'
        t.next_op += 1
        t.ops[op] = (thing_id, photo_id)
        return {'dry_run': False, 'n_photos': 1, 'changes': {}, 'op_id': op, 'job_id': None}

    def undo(_request: Any, match: Any) -> Any:
        thing_id, photo_id = t.ops.pop(match.group(1))
        t.matches[photo_id] = [*t.matches[photo_id], photo_match(t.row(thing_id), 0.3)]
        return {'dry_run': False, 'n_media': 1, 'samples': [], 'op_id': None, 'job_id': None}

    stub.on('GET', r'/library/photos/([^/]+)/meanings$', read)
    stub.on('DELETE', r'/library/meanings/([^/]+)/photos/([^/]+)$', remove)
    stub.on('POST', r'/library/operations/(op-thing-[^/]+)/undo$', undo)


def serve_things(stub: Any, t: Things | None = None, total: int = 1204) -> Things:
    """Serve a library project and the things routes; returns what is served."""
    t = t if t is not None else Things()
    lib = serve_library(stub, total=total)
    serve_writes(stub, lib)

    def status(_request: Any, _m: Any) -> Any:
        off = t.state == 'off'
        return {
            'state': t.state,
            'reason': t.reason,
            'model': None if off else 'pe_core_l14_336@1',
            'n_meanings': len(t.items),
            'n_not_measured': 0,
            'last_run_at': None if off else '2026-11-24T01:30:00Z',
        }

    def listing(request: Any, _m: Any) -> Any:
        q = _query(request)
        start = int(q.get('cursor', ['0'])[0])
        size = t.page_size or int(q.get('limit', ['100'])[0])
        chunk = t.items[start : start + size]
        end = start + len(chunk)
        return {
            'items': chunk,
            'groups': t.groups,
            'next_cursor': str(end) if end < len(t.items) else None,
        }

    def photos(request: Any, match: Any) -> Any:
        row = t.row(match.group(1))
        q = _query(request)
        start = int(q.get('cursor', ['0'])[0])
        limit = int(q.get('limit', ['100'])[0])
        total = row['count']
        end = min(total, start + limit)
        return {
            'next_cursor': str(end) if end < total else None,
            'total': total,
            'total_capped': row['count_capped'],
            'total_unknown': False,
            'bucket': '',
            'photos': [tile('2024-06', i, 'June 2024') for i in range(start, end)],
        }

    stub.on('GET', r'/library/meanings$', listing)
    stub.on('GET', r'/library/meanings/status$', status)

    def one(_request: Any, match: Any) -> Any:
        return t.row(match.group(1))

    stub.on('GET', r'/library/meanings/([^/]+)/photos$', photos)
    stub.on('GET', r'/library/meanings/(?!status$)([^/]+)$', one)
    serve_photo_things(stub, t)
    return t
