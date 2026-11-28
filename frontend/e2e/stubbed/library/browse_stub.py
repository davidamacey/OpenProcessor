"""Stub data for the chapter 9 browse screens (lane F9a): the folder tree, the rule presets,
"Save this search", the colours of the colour filter and the clips of hover play, shaped like the
wire models' examples (`contracts/ts/libraryWire.ts`: `Folders`, `RulePresets`, `SmartAlbum`,
`ColourChoices`). It builds on `stub_data.py` (the library, its timeline) and
`stub_places_search.py` (search, facets, suggestions).

The four filter fields whose backend lanes have not merged (`folder`, `rule`, the file size and
`colour`) are answered like the server answers them until then: 400 naming the family
(`PENDING`, `src/db/queries/library_filter/__init__.py`). `serve_browse(stub, pending=())` lists
the fields that are already compiled; the others answer 400.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixtures.wire import library_model as model
from stub_data import Library, serve_library
from stub_places_search import serve_search


# the families of the five pending filter fields, as `refuse_pending` names them
FAMILY_OF = {
    'folder': 'folders',
    'rule': 'rule_groups',
    'size_min_bytes': 'size',
    'size_max_bytes': 'size',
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
SENTENCE = '4 folders. Photos are counted in the folder and in the folders inside it.'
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
        sentence=SENTENCE if path == '' else f'{len(rows)} folders in {path}.',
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
COLOUR_SENTENCE = '1,200 photos have no colours yet; ingest them again to give them some.'

PRESETS = [
    (
        'recent_favourites',
        'Favourites I have not archived',
        'Photos you marked as favourites that are not archived.',
    ),
    ('big_files', 'Large files', 'Photos of 20 MB or more.'),
]


def preset(preset_id: str, title: str, help_: str) -> dict[str, Any]:
    rule = {'match': 'all', 'rules': [{'field': 'favourite', 'op': 'is', 'value': True}]}
    return model('RulePreset', preset_id=preset_id, title=title, help=help_, rule=rule)


class Browse:
    """What `serve_browse` serves; tests read it to know what the screens asked and wrote."""

    def __init__(self, lib: Library, pending: tuple[str, ...]) -> None:
        self.lib = lib
        self.pending = pending
        self.folder_reads: list[dict[str, list[str]]] = []
        self.saved: list[dict[str, Any]] = []
        self.timeline_reads: list[dict[str, list[str]]] = []


def _refuse_pending(query: dict[str, list[str]], pending: tuple[str, ...]) -> Any:
    for field, family in FAMILY_OF.items():
        if field in pending and query.get(field):
            return (400, {'detail': NOT_YET.format(family=family)})
    return None


def serve_browse(
    stub: Any,
    *,
    page_size: int = 200,
    pending: tuple[str, ...] = (),
    tree: dict[str, list[dict[str, Any]]] | None = None,
    **library: Any,
) -> Browse:
    """Serve the library, search, the folder tree, the presets, the colours and "Save this search".
    `pending` names the filter fields whose family is already compiled (their lists answer);
    every other new field answers the 400 of a pending family."""
    lib = serve_library(stub, **library)
    serve_search(stub)
    live = Browse(lib, tuple(f for f in FAMILY_OF if f not in pending))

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
        return (
            201,
            model(
                'SmartAlbum',
                smart_album_id='saved-1',
                title=body['title'],
                kind='saved_search',
            ),
        )

    stub.on('POST', r'/library/search/save$', save)

    for pattern in (
        r'/library/timeline/buckets$',
        r'/library/timeline/photos$',
        r'/library/search$',
        r'/library/facets$',
    ):
        _refusing(stub, pattern, live)
    return live


def _refusing(stub: Any, pattern: str, live: Browse) -> None:
    """Puts the 400 of a pending family in front of the handler already serving `pattern`."""
    handler = next(
        h for m, rx, h in reversed(stub._handlers) if m == 'GET' and rx.pattern == pattern
    )

    def wrapped(request: Any, match: Any) -> Any:
        query = parse_qs(urlparse(request.url).query)
        live.timeline_reads.append(query)
        refused = _refuse_pending(query, live.pending)
        if refused is not None:
            return refused
        return handler(request, match) if callable(handler) else handler

    stub.on('GET', pattern, wrapped)
