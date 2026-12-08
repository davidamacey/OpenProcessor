"""Stub data for the places, tracks and search screens, shaped like the wire models' examples
(`contracts/ts/libraryWire.ts`: `Places`, `Tracks`, `Track`, `LibrarySearch`, `SearchSuggest`,
`Facets`) and the project map (`MapMeta`, `MapCellCollection`).

It builds on `stub_data.py` (the library project, its summary and its photo tiles). The
basemap is answered from a made-up host by the browser's own routing, so no map tile is ever
requested from a public server.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixtures.contract import fill
from fixtures.wire import library_model
from harness.constants import TRANSPARENT_GIF
from stub_data import LIBRARY_PREFIX, serve_library, tile


# What `LibraryFilter` holds with nothing narrowed (the wire's own defaults).
NO_FILTER: dict[str, Any] = {
    'taken_from': None,
    'taken_to': None,
    'on_this_day': None,
    'class_name': None,
    'place': None,
    'geo_bbox': None,
    'camera_model': None,
    'lens_model': None,
    'keyword': None,
    'favourite': None,
    'pick': None,
    'album': None,
    'not_in_album': None,
    'has_location': None,
    'text': None,
    'smart_album': None,
    'person': None,
    'person_any': None,
    'visibility': 'default',
    'collapse_stacks': None,
    'quality': None,
    'event': None,
    'trip': None,
}
FILTER_PARAMS = (
    'taken_from',
    'taken_to',
    'class_name',
    'place',
    'geo_bbox',
    'camera_model',
    'lens_model',
    'keyword',
    'text',
    'album',
    'person',
)
SERVER_FAILURE = {'detail': 'The library could not be read. Try again in a moment.'}


def thumbnail(image_id: str) -> str:
    return f'{LIBRARY_PREFIX}/library/photos/{image_id}/thumbnail'


def _query(request: Any) -> dict[str, list[str]]:
    return parse_qs(urlparse(request.url).query)


def _page(items: list, query: dict[str, list[str]], size: int | None) -> tuple[list, str | None]:
    """The `limit` items from the offset `cursor`, and the cursor of the page after."""
    start = int(query.get('cursor', ['0'])[0])
    limit = size or int(query.get('limit', ['200'])[0])
    end = min(len(items), start + limit)
    return items[start:end], str(end) if end < len(items) else None


def _counted(items: list, next_cursor: str | None, total: int | None = None, **rest: Any) -> dict:
    return {
        'next_cursor': next_cursor,
        'total': len(items) if total is None else total,
        'total_capped': False,
        'total_unknown': False,
        **rest,
    }


# ---------------------------------------------------------------- places

COUNTRIES = (
    ('country:PT', 'Portugal', 1200),
    ('country:ES', 'Spain', 640),
    ('country:FR', 'France', 88),
)
REGIONS = {
    'country:PT': (
        ('admin1:PT.14', 'Lisbon', 800),
        ('admin1:PT.17', 'Porto', 300),
        ('admin1:PT.08', 'Faro', 100),
    ),
    'country:ES': (('admin1:ES.29', 'Madrid', 640),),
}
TOWNS = {
    'admin1:PT.14': (
        ('locality:2267057', 'Lisbon', 500),
        ('locality:2263762', 'Sintra', 200),
        ('locality:2267094', 'Cascais', 100),
    ),
}
# Landmarks sit beside the towns: a list of `point` is asked with a country or a region as its
# parent, or with none. Their keys are opaque, as the server serves them.
BELEM = ('point:08f2a1c9-4d3b-4e7a-9c11-5b6e0d3f7a01', 'Belem Tower', 40)
JERONIMOS = ('point:08f2a1c9-4d3b-4e7a-9c11-5b6e0d3f7a02', 'Jeronimos Monastery', 25)
LANDMARKS = {
    None: (BELEM, JERONIMOS),
    'country:PT': (BELEM, JERONIMOS),
    'admin1:PT.14': (BELEM, JERONIMOS),
}


def place(key: str, name: str, count: int, cover: bool = True) -> dict[str, Any]:
    return {
        'key': key,
        'name': name,
        'photo_count': count,
        'cover_url': thumbnail(f'cover-{key.replace(":", "-")}') if cover else None,
    }


COVER_TONES = ('#4b6f8a', '#7a5d6e', '#5f7f63', '#8a7a52', '#5d5f8a')


def cover_picture(url_path: str) -> bytes:
    """A plain stand-in picture for a place's cover, a tone picked by its address."""
    tone = COVER_TONES[sum(url_path.encode()) % len(COVER_TONES)]
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300">'
        f'<rect width="400" height="300" fill="{tone}"/>'
        '<circle cx="290" cy="90" r="46" fill="#ffffff" fill-opacity="0.25"/>'
        '<path d="M0 300 L120 160 L210 250 L290 190 L400 300 Z" fill="#000000" fill-opacity="0.25"/>'
        '</svg>'
    ).encode()


def serve_places(stub: Any, *, page_size: int | None = None, countries: int | None = None) -> list:
    """`GET {L}/places` for the three levels and the landmarks. `page_size` forces small pages; `countries`
    serves that many countries instead of the three (a long list)."""
    seen: list[dict[str, list[str]]] = []
    top = list(COUNTRIES)
    if countries is not None:
        top = [(f'country:X{i}', f'Country {i}', 100 + i) for i in range(countries)]

    def places(request: Any, _m: Any) -> dict[str, Any]:
        query = _query(request)
        seen.append(query)
        level = query['level'][0]
        parent = query.get('parent', [None])[0]
        rows = {
            'country': top,
            'admin1': REGIONS.get(parent, ()),
            'locality': TOWNS.get(parent, ()),
            'point': LANDMARKS.get(parent, ()),
        }[level]
        # The first town has no cover, as a place whose photos have none does not.
        items, nxt = _page(
            [place(*r, cover=r[0] != 'locality:2267094') for r in rows], query, page_size
        )
        return _counted(items, nxt, total=len(rows), level=level, places=items)

    stub.on('GET', r'/library/places$', places)
    stub.on(
        'GET',
        r'/library/photos/cover-[^/]+/thumbnail$',
        lambda request, _m: (200, cover_picture(urlparse(request.url).path), 'image/svg+xml'),
    )
    return seen


# ---------------------------------------------------------------- tracks

TRACK_ID = 'trk-1'
START = '2019-06-14T08:00:00Z'
END = '2019-06-14T10:00:00Z'
POINT_TIMES = ('08:00', '08:24', '08:48', '09:12', '09:36', '10:00')


def point(i: int) -> dict[str, Any]:
    return {
        't_utc': f'2019-06-14T{POINT_TIMES[i]}:00Z',
        'lat': round(38.70 + 0.01 * i, 2),
        'lon': round(-9.14 + 0.01 * i, 2),
        'alt_m': 20.0 + i,
        'speed_mps': 1.4 + i,
    }


def track_card(track_id: str, name: str, device: str | None, n_points: int = 6) -> dict[str, Any]:
    return {
        'track_id': track_id,
        'title': 'GPS track of June 14, 2019',
        'source_kind': 'gpx',
        'source_label': 'GPX file',
        'device': device,
        'file_name': name,
        'start_utc': START,
        'end_utc': END,
        'n_points': n_points,
        'bbox': [-9.14, 38.70, -9.09, 38.75],
        'image_id': None,
    }


TRACK_CARDS = [
    track_card(TRACK_ID, 'lisbon.gpx', 'Garmin'),
    track_card('trk-2', 'sintra-hike.gpx', None, 2400),
    {
        **track_card('trk-3', 'drone-flight.mp4', 'Mavic 3', 180),
        'title': 'Track from a video of June 14, 2019',
        'source_kind': 'video',
        'source_label': 'Video',
        'image_id': 'vid-1',
    },
]


def track_detail(*, photos: bool = True, points: bool = True) -> dict[str, Any]:
    """The served `Track` with every point on one page: its line, its points, the photos along."""
    every = [point(i) for i in range(len(POINT_TIMES))] if points else []
    along = (
        [
            {
                'image_id': f'along-{i}',
                'thumbnail_url': thumbnail(f'along-{i}'),
                'taken_utc': every[i]['t_utc'],
                'lat': every[i]['lat'],
                'lon': every[i]['lon'],
            }
            for i in (1, 3, 4)
        ]
        if photos and points
        else []
    )
    return {
        **TRACK_CARDS[0],
        'line': {'type': 'LineString', 'coordinates': [[p['lon'], p['lat']] for p in every]},
        'points': every,
        'next_points_cursor': None,
        'photos_along': along,
    }


def serve_tracks(
    stub: Any, *, points_per_page: int = 3, photos: bool = True, points: bool = True
) -> list:
    """`GET {L}/tracks` and `GET {L}/tracks/{id}`; returns the point-cursor of each read."""
    cursors: list[str | None] = []

    def tracks(request: Any, _m: Any) -> dict[str, Any]:
        items, nxt = _page(TRACK_CARDS, _query(request), None)
        return _counted(items, nxt, total=len(TRACK_CARDS), tracks=items)

    def one(request: Any, match: Any) -> dict[str, Any]:
        query = _query(request)
        cursor = query.get('points_cursor', [None])[0]
        cursors.append(cursor)
        full = track_detail(photos=photos, points=points)
        every = full.pop('points')
        start = int(cursor or 0)
        end = min(len(every), start + points_per_page)
        return {
            **full,
            'track_id': match.group(1),
            'points': every[start:end],
            'next_points_cursor': str(end) if end < len(every) else None,
        }

    # The track page of a GPX track also asks for the videos recorded along it (none here).
    stub.on('GET', r'/library/tracks/([^/]+)/videos$', _counted([], None, videos=[]))
    stub.on(
        'GET',
        r'/library/photos/along-[^/]+/thumbnail$',
        lambda request, _m: (200, cover_picture(urlparse(request.url).path), 'image/svg+xml'),
    )
    stub.on('GET', r'/library/tracks$', tracks)
    stub.on('GET', r'/library/tracks/([^/]+)$', one)
    return cursors


# ---------------------------------------------------------------- the map

TILE_HOST = 'http://tiles.invalid/__tiles/{z}/{x}/{y}.gif'
PIN_AT = (-9.14, 38.72)


def serve_map(
    stub: Any, *, located: int = 1920, available: bool = True, policy: str = 'store'
) -> list:
    """The project map the Places map view draws: its meta, and one cell plus one photo pin."""
    seen: list[str] = []
    meta = fill(
        'MapMeta',
        available=available,
        location_policy=policy,
        n_located=located,
        n_without_location=88,
        n_tracks=1,
        bounds=fill('GeoBox', west=-9.5, south=38.5, east=-8.9, north=39.0),
        tile_url=TILE_HOST,
        tile_attribution='e2e tiles',
        max_zoom=12,
    )
    box = fill('GeoBox', west=-9.2, south=38.6, east=-9.0, north=38.8)

    def cells(request: Any, _m: Any) -> tuple[int, Any, str]:
        seen.append(request.url)
        cell = fill(
            'MapCellFeature',
            geometry=fill('MapCellGeometry', coordinates=[-9.2, 38.75]),
            properties=fill(
                'MapCellProperties',
                count=14,
                tile='12/1/1',
                bounds=box,
                image_id=None,
                thumbnail_url=None,
            ),
        )
        pin = fill(
            'MapCellFeature',
            geometry=fill('MapCellGeometry', coordinates=[-9.0, 38.9]),
            properties=fill(
                'MapCellProperties',
                count=1,
                tile='12/2/2',
                bounds=box,
                image_id='pin-1',
                thumbnail_url=thumbnail('pin-1'),
            ),
        )
        body = fill(
            'MapCellCollection',
            features=[cell, pin],
            precision=12,
            n_located_matching=located,
            n_unlocated_matching=88,
        )
        return 200, body, 'application/geo+json'

    def routes(request: Any, _m: Any) -> tuple[int, Any, str]:
        seen.append(request.url)
        line = fill('MapRouteLine', coordinates=[[-9.3, 38.6], [-9.2, 38.75], [-9.0, 38.8]])
        props = {
            'track_id': 'tr-1',
            'title': 'Track from a video of June 14, 2019',
            'start_utc': '2019-06-14T08:00:00Z',
            'end_utc': '2019-06-14T08:05:00Z',
            'image_id': 'video-1',
        }
        body = fill(
            'MapRouteCollection',
            features=[
                fill(
                    'MapRouteFeature',
                    geometry=line,
                    properties=fill('MapRouteProperties', kind='track', **props),
                ),
                fill(
                    'MapRouteFeature',
                    geometry=fill('MapRoutePoint', coordinates=[-9.3, 38.6]),
                    properties=fill('MapRouteProperties', kind='video', **props),
                ),
            ],
            truncated=False,
        )
        return 200, body, 'application/geo+json'

    stub.on('GET', r'/library/map$', (200, meta))
    stub.on('GET', r'/library/map/cells(\?|$)', cells)
    stub.on('GET', r'/library/map/routes(\?|$)', routes)
    stub.page.route(
        '**/__tiles/**',
        lambda route, _r: route.fulfill(status=200, content_type='image/gif', body=TRANSPARENT_GIF),
    )
    return seen


# ---------------------------------------------------------------- search

CAMERAS = ('Canon EOS R5', 'iPhone 15 Pro')
RESULTS = 250
FACETS = {
    'year': [('2019', '2019', 140), ('2020', '2020', 70), ('2021', '2021', 40)],
    'class_name': [('car', 'car', 340), ('dog', 'dog', 25)],
    'place_country': [('country:PT', 'Portugal', 180), ('country:ES', 'Spain', 70)],
    'camera_model': [(c, c, 120) for c in CAMERAS],
    'lens_model': [('RF 24-70mm', 'RF 24-70mm', 90)],
    'keyword': [('holiday', 'holiday', 200), ('portrait', 'portrait', 30)],
}


def search_tile(i: int) -> dict[str, Any]:
    return {**tile('2019-06', i, 'June 2019'), 'score': round(1 - i / RESULTS, 3)}


def suggestions(q: str) -> list[dict[str, Any]]:
    if q.lower().startswith('por'):
        return [
            {
                'kind': 'place',
                'label': 'Portugal',
                'filter': {**NO_FILTER, 'place': ['country:PT']},
            },
            {
                'kind': 'keyword',
                'label': 'portrait',
                'filter': {**NO_FILTER, 'keyword': ['portrait']},
            },
            {
                'kind': 'class',
                'label': 'portrait frame',
                'filter': {**NO_FILTER, 'class_name': ['portrait frame']},
            },
        ]
    return []


MANY_KEYWORDS = [(f'word-{i:02d}', f'word {i:02d}', 100 - i) for i in range(12)]
MANY_KEYWORDS_TOTAL = 36


def serve_search(
    stub: Any,
    *,
    total: int = RESULTS,
    page_size: int = 100,
    capped: bool = False,
    many_keywords: bool = False,
) -> dict[str, list]:
    """The search, its suggestions and its facets; returns every request made, by route. `capped`
    serves the total as the server's cap ("10,000+") with more pages after it; `many_keywords` serves
    the 12 most common of 36 keywords."""
    seen: dict[str, list] = {'search': [], 'suggest': [], 'facets': []}
    served = {**FACETS, 'keyword': MANY_KEYWORDS} if many_keywords else FACETS

    def search(request: Any, _m: Any) -> dict[str, Any]:
        query = _query(request)
        seen['search'].append(query)
        q = query.get('q', [''])[0]
        if q == 'nomatch':
            return {**_counted([], None, total=0), 'photos': [], 'query_echo': q}
        narrowed = sum(1 for p in FILTER_PARAMS if p in query)
        count = 10_000 if capped else max(1, total // (1 + narrowed))
        start = int(query.get('cursor', ['0'])[0])
        end = min(count, start + page_size)
        photos = [search_tile(i) for i in range(start, end)]
        return {
            **_counted(photos, str(end) if end < count else None, total=count),
            'total_capped': capped,
            'photos': photos,
            'query_echo': q,  # the server's echo of a filter-only search is empty
        }

    def suggest(request: Any, _m: Any) -> dict[str, Any]:
        query = _query(request)
        seen['suggest'].append(query)
        return {'items': suggestions(query['q'][0])}

    def facets(request: Any, _m: Any) -> dict[str, Any]:
        seen['facets'].append(_query(request))
        return {
            'fields': {
                field: [{'value': v, 'label': label, 'count': n} for v, label, n in rows]
                for field, rows in served.items()
            },
            'values_total': {
                field: MANY_KEYWORDS_TOTAL if rows is MANY_KEYWORDS else len(rows)
                for field, rows in served.items()
            },
        }

    stub.on('GET', r'/library/search$', search)
    stub.on('GET', r'/library/search/suggest$', suggest)
    stub.on('GET', r'/library/facets$', facets)
    # The search screen also reads the colours of its colour filter.
    stub.on('GET', r'/library/colours$', library_model('ColourChoices'))
    return seen


def serve_all(stub: Any) -> None:
    """A library with places, a map, tracks and search, for the audit and the axe checks."""
    serve_library(stub)
    serve_places(stub)
    serve_map(stub)
    serve_tracks(stub)
    serve_search(stub)


def hold(stub: Any, path_regex: str, *, fail: bool) -> None:
    """API reads whose path matches `path_regex` wait forever (`loading`) or answer a served 500
    (`failed`); every other read goes on to the stub. Only API requests are routed, never the
    page's own address."""
    pattern = re.compile(path_regex)

    def handle(route: Any) -> None:
        if not pattern.search(urlparse(route.request.url).path):
            route.fallback()
        elif fail:
            route.fulfill(
                status=500, content_type='application/json', body=json.dumps(SERVER_FAILURE)
            )

    stub.page.route(f'**{stub.api_prefix}/**', handle)
