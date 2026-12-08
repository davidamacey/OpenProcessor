"""Stub data for the chapter 9 browse screens (lane F9a): the folder tree, the rule presets,
"Save this search", the colours of the colour filter and the clips of hover play, shaped like the
wire models' examples (`contracts/ts/libraryWire.ts`: `Folders`, `RulePresets`, `SmartAlbum`,
`ColourChoices`). It builds on `stub_data.py` (the library, its timeline) and
`stub_places_search.py` (search, facets, suggestions).

The four filter fields whose backend lanes have not merged (`folder`, `rule`, the file size and
`colour`) are answered like the server answers them until then: 400 naming the family
(`PENDING`, `src/db/queries/library_filter/__init__.py`). `serve_browse(stub, compiled=())` lists
the fields whose family is already compiled; the others answer 400.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


sys.path.insert(0, str(Path(__file__).resolve().parent))

from bundles_stub import motion_clip
from collections_stub import serve_collections, smart_album
from fixtures.wire import library_model as model
from motion_plan_stub import serve_motion_plan
from stub_data import LIBRARY_PREFIX, Library, photo_id, tile
from stub_places_search import serve_search


# the five pending filter fields, with the plain word the refusal names them by
FAMILY_OF = {
    'folder': 'folder',
    'rule': 'rule',
    'size_min_bytes': 'file size',
    'size_max_bytes': 'file size',
    'colour': 'colour',
}
NOT_YET = 'This filter is not available yet: the {family} filter has not been turned on.'


def node(name: str, path: str, count: int, **over: Any) -> dict[str, Any]:
    return model(
        'FolderNode',
        **{
            'name': name,
            'path': path,
            'count': count,
            'count_capped': False,
            'count_unknown': False,
            'has_children': False,
            **over,
        },
    )


TREE: dict[str, list[dict[str, Any]]] = {
    '': [
        node('Uploads', 'uploads', 312),
        node('nas', 'source/nas', 12040, has_children=True),
        node('camera-card', 'source/camera-card', 10000, count_capped=True, has_children=True),
        node('scans', 'source/scans', 0, count_unknown=True),
    ],
    'source/nas': [
        node('Trips', 'source/nas/Trips', 800, has_children=True),
        node('Family', 'source/nas/Family', 4200),
    ],
    'source/nas/Trips': [
        node('2019', 'source/nas/Trips/2019', 500),
        node('2020', 'source/nas/Trips/2020', 300),
    ],
}
# The server's one sentence for every level (`src/services/library/folders.py` VIDEOS_SENTENCE): it holds no count.
SENTENCE = 'Counts are photos; videos in the same folders are on the videos page.'
TIMELINE_NOTE = 'Videos in these folders are not counted here: they are on the videos page.'


def folders_page(
    tree: dict[str, list[dict[str, Any]]], path: str, cursor: int, page_size: int
) -> dict[str, Any]:
    rows = tree.get(path, [])
    end = min(len(rows), cursor + page_size)
    return model(
        'Folders',
        next_cursor=str(end) if end < len(rows) else None,
        total=len(rows),
        total_capped=False,
        total_unknown=False,
        path=path,
        folders=rows[cursor:end],
        sentence=SENTENCE,
        count_in_timeline=sum(r['count'] for r in rows) if path else None,
        count_in_timeline_capped=False,
        timeline_note=TIMELINE_NOTE if path else None,
    )


COLOURS = [
    ('red', 'Red', '#d32f2f'),
    ('green', 'Green', '#388e3c'),
    ('blue', 'Blue', '#1976d2'),
    ('white', 'White', '#f5f5f5'),
]
COLOUR_SENTENCE = '1,200 photos have no colors yet; ingest them again to give them some.'

PRESETS = [
    (
        'recent_favourites',
        'Favorites I have not archived',
        'Photos you marked as favorites that are not archived.',
    ),
    ('big_files', 'Large files', 'Photos of 20 MB or more.'),
]


def preset(preset_id: str, title: str, help_: str) -> dict[str, Any]:
    rule = {'match': 'all', 'rules': [{'field': 'favourite', 'op': 'is', 'value': True}]}
    return model('RulePreset', preset_id=preset_id, title=title, help=help_, rule=rule)


class Browse:
    """What `serve_browse` serves; tests read it to know what the screens asked and wrote."""

    def __init__(self, collections: Any, pending: tuple[str, ...]) -> None:
        self.collections = collections
        self.lib = collections.lib
        self.pending = pending
        self.folder_reads: list[dict[str, list[str]]] = []
        self.saved: list[dict[str, Any]] = []
        self.refuse_save: str | None = None
        self.timeline_reads: list[dict[str, list[str]]] = []
        self.locates: list[dict[str, list[str]]] = []


def _refuse_pending(query: dict[str, list[str]], pending: tuple[str, ...]) -> Any:
    for field, family in FAMILY_OF.items():
        if field in pending and query.get(field):
            return (400, {'detail': NOT_YET.format(family=family)})
    return None


def serve_browse(
    stub: Any,
    *,
    page_size: int = 200,
    compiled: tuple[str, ...] = (),
    tree: dict[str, list[dict[str, Any]]] | None = None,
    **library: Any,
) -> Browse:
    """Serve the library with its collections (smart albums and their rule builder), search, the
    folder tree, the presets, the colours and "Save this search". `compiled` names the filter fields
    whose family is already compiled (their lists answer); every other new field answers the 400 of
    a pending family."""
    collections = serve_collections(stub, **library)
    lib = collections.lib
    serve_search(stub)
    live = Browse(collections, tuple(f for f in FAMILY_OF if f not in compiled))

    def folders(request: Any, _match: Any) -> Any:
        query = parse_qs(urlparse(request.url).query)
        live.folder_reads.append(query)
        return folders_page(
            TREE if tree is None else tree,
            query.get('path', [''])[0],
            int(query.get('cursor', ['0'])[0]),
            page_size,
        )

    stub.on('GET', r'/library/folders$', folders)
    stub.on(
        'GET',
        r'/library/rules/presets$',
        model('RulePresets', presets=[preset(*p) for p in PRESETS]),
    )
    stub.on(
        'GET',
        r'/library/colours$',
        model(
            'ColourChoices',
            colours=[
                model('ColourChoice', name=n, label=label, swatch=s) for n, label, s in COLOURS
            ],
            without_colours=1200,
            without_colours_capped=False,
            sentence=COLOUR_SENTENCE,
        ),
    )

    def save(request: Any, _match: Any) -> Any:
        body = request.post_data_json
        live.saved.append(body)
        if live.refuse_save:
            return (422, {'detail': live.refuse_save})
        made = smart_album('saved-1', body['title'], 52, kind='saved_search')
        collections.smart_albums.append(made)
        return 201, made

    stub.on('POST', r'/library/search/save$', save)

    serve_zoom(stub, lib, live)
    serve_clips(stub)
    for pattern in (
        r'/library/timeline/buckets$',
        r'/library/timeline/photos$',
        r'/library/search$',
        r'/library/facets$',
    ):
        _refusing(stub, pattern, live)
    return live


def _wrap(stub: Any, pattern: str, fn: Any) -> None:
    """Replaces the GET handler of `pattern` by `fn(request, match, previous)`; `previous` is the
    handler that served it until now (a function or a fixed body)."""
    previous = next(
        h for m, rx, h in reversed(stub._handlers) if m == 'GET' and rx.pattern == pattern
    )

    def call(request: Any, match: Any) -> Any:
        return fn(request, match, previous)

    stub.on('GET', pattern, call)


def _refusing(stub: Any, pattern: str, live: Browse) -> None:
    """Puts the 400 of a pending family in front of the handler already serving `pattern`."""

    def refuse(request: Any, match: Any, previous: Any) -> Any:
        query = parse_qs(urlparse(request.url).query)
        live.timeline_reads.append(query)
        refused = _refuse_pending(query, live.pending)
        if refused is not None:
            return refused
        return previous(request, match) if callable(previous) else previous

    _wrap(stub, pattern, refuse)


# ---------------------------------------------------------------- the timeline at three zooms

DAYS_PER_MONTH = 3
PHOTOS_PER_DAY = 12


def _years(lib: Library) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for m in lib.months:
        counts[m.key[:4]] = counts.get(m.key[:4], 0) + m.count
    return [
        {
            'key': y,
            'label': y,
            'short_label': y,
            'noun': 'photo',
            'count': n,
            'first_taken_local': f'{y}-01-01T08:00:00',
            'last_taken_local': f'{y}-12-28T20:00:00',
        }
        for y, n in counts.items()
    ]


def _days(lib: Library) -> list[dict[str, Any]]:
    out = []
    for m in lib.months[:2]:
        for day in range(28, 28 - DAYS_PER_MONTH, -1):
            key = f'{m.key}-{day:02d}'
            out.append(
                {
                    'key': key,
                    'label': f'{m.label.split()[0]} {day}, {m.key[:4]}',
                    'short_label': f'{m.label.split()[0][:3]} {day}',
                    'noun': 'photo',
                    'count': PHOTOS_PER_DAY,
                    'first_taken_local': f'{key}T08:00:00',
                    'last_taken_local': f'{key}T20:00:00',
                }
            )
    return out


def zoom_tile(key: str, i: int) -> dict[str, Any]:
    """A photo of a year or a day bucket (`stub_data.tile` is for a month's key)."""
    base = tile(key[:7] if len(key) > 7 else f'{key}-06', i, key)
    return {**base, 'image_id': photo_id(key, i)}


def serve_zoom(stub: Any, lib: Library, live: Browse) -> None:
    """The timeline's buckets and photos at the year and day levels, and where a photo is."""
    from stub_data import buckets as month_buckets

    def buckets(request: Any, match: Any, previous: Any) -> Any:
        query = parse_qs(urlparse(request.url).query)
        level = query.get('granularity', ['month'])[0]
        if level == 'month':
            return previous(request, match) if callable(previous) else previous
        rows = _years(lib) if level == 'year' else _days(lib)
        return {
            **month_buckets(lib),
            'granularity': level,
            'buckets': rows,
            'total': sum(r['count'] for r in rows),
        }

    def photos(request: Any, match: Any, previous: Any) -> Any:
        query = parse_qs(urlparse(request.url).query)
        key = query['bucket'][0]
        if len(key) == 7 or key == 'undated':
            return previous(request, match) if callable(previous) else previous
        rows = {r['key']: r for r in (_years(lib) if len(key) == 4 else _days(lib))}
        count = rows[key]['count']
        start = int(query.get('cursor', ['0'])[0])
        end = min(count, start + int(query.get('limit', ['500'])[0]))
        return {
            'next_cursor': str(end) if end < count else None,
            'total': count,
            'total_capped': False,
            'total_unknown': False,
            'bucket': key,
            'photos': [zoom_tile(key, i) for i in range(start, end)],
        }

    _wrap(stub, r'/library/timeline/buckets$', buckets)
    _wrap(stub, r'/library/timeline/photos$', photos)

    def locate(request: Any, _match: Any) -> Any:
        query = parse_qs(urlparse(request.url).query)
        live.locates.append(query)
        digits = query['image_id'][0][1:].split('-')[0]
        size = {'year': 4, 'month': 6, 'day': 8}[query.get('granularity', ['month'])[0]]
        raw = digits[:size]
        key = '-'.join(p for p in (raw[:4], raw[4:6], raw[6:8]) if p)
        return {'bucket': key, 'index': 0}

    stub.on('GET', r'/library/timeline/locate$', locate)


# ---------------------------------------------------------------- the clip of a live photo


def serve_clips(stub: Any) -> None:
    """Gives the first photo of every bucket a clip (`motion_url`), as a live photo has one, and
    serves the clip itself."""

    def with_clips(request: Any, match: Any, previous: Any) -> Any:
        page = previous(request, match) if callable(previous) else previous
        if not isinstance(page, dict) or 'photos' not in page:
            return page
        photos = []
        for p in page['photos']:
            clip = p['image_id'].endswith('-00000')
            url = f'{LIBRARY_PREFIX}/library/files/{p["image_id"]}/motion' if clip else None
            photos.append({**p, 'motion_url': url, 'panorama': None})
        return {**page, 'photos': photos}

    _wrap(stub, r'/library/timeline/photos$', with_clips)
    stub.on('GET', r'/library/files/[^/]+/motion$', (200, motion_clip(), 'video/webm'))
    serve_motion_plan(stub)
