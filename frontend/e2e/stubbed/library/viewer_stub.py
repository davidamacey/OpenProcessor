"""Stub data for the photo viewer, the info panel and the dialogs, on top of `stub_data.py`'s
library: one photo's served detail, its neighbours in the timeline order, the annotation writes
that change it, and pictures to look at. Shaped like the wire models of
`contracts/ts/libraryWire.ts`; a test overrides any route with a later `stub.on(...)`.
"""

from __future__ import annotations

import calendar
import copy
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


# The UX audit loads this module as `library.viewer_stub`; its sibling is imported by plain name,
# as pytest does for the tests of this folder.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures.wire import library_model, project, projects_response
from harness.constants import API_PREFIX
from stub_data import (
    LIBRARY_PREFIX,
    LIBRARY_SLUG,
    PLACES,
    Library,
    library_project,
    selected_photos,
    serve_library,
    serve_writes,
    tile,
)
from things_stub import Things, serve_photo_things


# A drawing in place of a photo, so a screenshot has something to look at.
_PALETTE = ('#355c7d', '#6c5b7b', '#c06c84', '#2a9d8f', '#e9c46a', '#8d99ae', '#588157')


def picture(image_id: str, width: int = 1500, height: int = 1000) -> bytes:
    seed = sum(map(ord, image_id))
    a, b = _PALETTE[seed % len(_PALETTE)], _PALETTE[(seed // 7 + 3) % len(_PALETTE)]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0" stop-color="{a}"/><stop offset="1" stop-color="{b}"/></linearGradient>'
        f'</defs><rect width="{width}" height="{height}" fill="url(#g)"/>'
        f'<circle cx="{width * 0.7}" cy="{height * 0.35}" r="{height * 0.14}" fill="#ffffff" '
        f'fill-opacity="0.35"/><path d="M0 {height} L{width * 0.35} {height * 0.55} '
        f'L{width * 0.6} {height * 0.8} L{width * 0.8} {height * 0.62} L{width} {height} Z" '
        f'fill="#000000" fill-opacity="0.28"/></svg>'
    ).encode()


MAX_REACH = 25  # the neighbours route's `reach` maximum

_ID = re.compile(r'^p(\d{4})(\d{2})-(\d{5})$')


def split_id(image_id: str) -> tuple[str, int]:
    """`p202412-00003` is photo 3 of month `2024-12` (the id `stub_data.photo_id` makes)."""
    m = _ID.match(image_id)
    assert m, image_id
    return f'{m[1]}-{m[2]}', int(m[3])


def in_timeline(image_id: str) -> bool:
    """False for a photo reached from outside the timeline, such as one along a GPS track."""
    return _ID.match(image_id) is not None


def _slot(lib: Library, image_id: str) -> tuple[str, int]:
    """The month and number a photo's served detail is drawn from; a photo outside the timeline
    is read as the newest month's photo of the number in its id."""
    if in_timeline(image_id):
        return split_id(image_id)
    digits = re.search(r'\d+$', image_id)
    return lib.months[0].key, int(digits[0]) if digits else 0


def _offsets(lib: Library) -> dict[str, int]:
    out, at = {}, 0
    for m in lib.months:
        out[m.key] = at
        at += m.count
    return out


def photo_at(lib: Library, index: int) -> str | None:
    """The id of the `index`th photo of the timeline order (months newest first)."""
    from stub_data import photo_id

    for key, start in _offsets(lib).items():
        count = lib.month(key).count
        if start <= index < start + count:
            return photo_id(key, index - start)
    return None


def position_of(lib: Library, image_id: str) -> int:
    key, i = split_id(image_id)
    return _offsets(lib)[key] + i


@dataclass
class Viewer:
    """What `serve_viewer` serves and changes; tests read it to know what was written."""

    lib: Library
    favourite: set[str] = field(default_factory=set)
    pick: dict[str, str] = field(default_factory=dict)
    trashed: set[str] = field(default_factory=set)
    faces: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    tracks: list[dict[str, Any]] = field(default_factory=lambda: [dict(TRACK)])
    overrides: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    # What the metadata edits changed, per photo, and the recorded operations to undo them.
    edits: dict[str, dict[str, Any]] = field(default_factory=dict)
    ops: dict[str, tuple[list[str], dict[str, dict[str, Any]]]] = field(default_factory=dict)
    # The photos of a list other than the timeline, in the order its screen shows them, by
    # `list_key` (`search:<words>`, `album:<id>`, `track:<id>`); the neighbours of a photo asked
    # in such a context are read from it, as the server reads the same list.
    lists: dict[str, list[str]] = field(default_factory=dict)
    # Every query the neighbours route was asked, to check which list the viewer asked for.
    neighbour_queries: list[dict[str, list[str]]] = field(default_factory=list)
    # The landmark a photo was taken near, by image id: the served `PlaceRef` (opaque key, name).
    landmarks: dict[str, dict[str, str]] = field(default_factory=dict)
    # What the plate reading made of a photo, by image id (`PhotoPlateText`); a photo not listed
    # is in a library whose plate reading is off.
    plate_text: dict[str, dict[str, Any]] = field(default_factory=dict)
    # The model's caption of a photo, by image id: (text, model label). A photo not listed has none
    # served (not made yet, or the library's `machine_captions` switch is off).
    machine_captions: dict[str, tuple[str, str]] = field(default_factory=dict)

    def _base(self, image_id: str) -> dict[str, Any]:
        key, i = _slot(self.lib, image_id)
        # A search result or a track photo may be from a month the timeline library lacks.
        month = next((m for m in self.lib.months if m.key == key), None)
        label = month.label if month else f'{calendar.month_name[int(key[5:])]} {key[:4]}'
        t = tile(key, i, label)
        place = PLACES[i % len(PLACES)]
        faces = self.faces.get(image_id, [])
        return {
            'image_id': image_id,
            'file_name': f'IMG_{i:04d}.JPG',
            'file_size_bytes': 4_200_000,
            'file_format': 'JPEG',
            'folder': f'Trips/{key[:4]}',
            'source_state': 'present',
            'width': 3000,
            'height': 2000,
            'capture': {
                'exif_status': 'ok',
                'parser': 'capture@2',
                'taken_local': t['taken_local'],
                'taken_utc': t['taken_local'],
                'offset_minutes': 0,
                'time_source': 'exif_original',
                'offset_source': 'exif_offset',
                'time_precision': 'second',
                'camera_make': 'Fujifilm',
                'camera_model': 'X-T3',
                'lens_model': 'XF35mmF2',
                'focal_length_mm': 35.0,
                'focal_length_35mm': 52.0,
                'orientation': 1,
                'location': {
                    'latitude': 38.7223,
                    'longitude': -9.1393,
                    'altitude_m': 12.0,
                    'accuracy_m': 5.0,
                    'heading_deg': None,
                    'precision': 'exact',
                    'speed_mps': None,
                    'direction_ref': None,
                    'datum': 'WGS-84',
                },
                'has_location': True,
                'serial_suffix': '4821',
                'software': 'X-T3 Ver.5.10',
                'title': None,
                'caption': None,
                'keywords_read': ['lisbon'],
            },
            'place': {
                'country': {'key': 'pt', 'name': 'Portugal'},
                'admin1': {'key': 'pt-11', 'name': 'Lisbon District'},
                'locality': {'key': f'pt-{place.lower()}', 'name': place},
                'point': self.landmarks.get(image_id),
                'label': (
                    f'Near {self.landmarks[image_id]["name"]}, {place}, Portugal'
                    if image_id in self.landmarks
                    else f'{place}, Portugal'
                ),
            },
            'objects': [{'class_name': 'bicycle', 'count': 2}, {'class_name': 'dog', 'count': 1}],
            'text': {'ocr': 'Rua Augusta 24', 'available': True},
            'plate_text': self.plate_text.get(
                image_id, {'state': 'off', 'count': 0, 'to_check': 0}
            ),
            'title': None,
            'caption': None,
            'keywords': ['Travel/Portugal'],
            'albums': [{'album_id': 'a-portugal', 'title': 'Summer in Portugal'}],
            'annotations': {
                'favourite': image_id in self.favourite,
                'pick': self.pick.get(image_id, 'none'),
                'archived': False,
                'hidden': False,
                'trashed_at': None,
            },
            'signals': {},
            'track_id': None,
            'near_dup_group_id': None,
            'preview_url': f'{LIBRARY_PREFIX}/library/photos/{image_id}/preview',
            'levels': [
                {
                    'url': f'{LIBRARY_PREFIX}/library/photos/{image_id}/preview',
                    'width': 1600,
                    'height': 1067,
                }
            ],
            'focus': [],
            'file_url': f'{LIBRARY_PREFIX}/images/{image_id}/file',
            'people': [{'person_id': 'person-000', 'name': 'Ana'}] if faces else [],
            'files': [],
            'faces': faces,
            'excluded_by': [],
            'hdr_kind': None,
            'hdr_label': None,
            'phone_hints': [],
            'has_text_lines': False,
            'panorama': None,
            'media_kind': 'photo',
            'motion': None,
            'redact': [],
            'redact_pending': False,
            'faces_hidden': False,
            'quality_facts': [],
            'machine_caption': self.machine_captions.get(image_id, (None, None))[0],
            'machine_caption_model': self.machine_captions.get(image_id, (None, None))[1],
        }

    def detail(self, image_id: str) -> dict[str, Any]:
        """The served detail with the metadata edits written so far applied."""
        d = self._base(image_id)
        edit = self.edits.get(image_id, {})
        cap = d['capture']
        if 'taken_local' in edit:
            cap['taken_local'] = edit['taken_local']
            cap['time_source'] = 'user'
        if 'offset_minutes' in edit:
            cap['offset_minutes'] = edit['offset_minutes']
        if 'location' in edit:
            cap['location'] = {**cap['location'], **edit['location']}
        if 'title' in edit:
            d['title'] = edit['title'] or None
        if 'caption' in edit:
            d['caption'] = edit['caption'] or None
        if 'geotag' in edit:
            cap['location'] = {**cap['location'], **edit['geotag']['location']}
            d['track_id'] = edit['geotag']['track_id']
        d['keywords'] = [
            k
            for k in [*d['keywords'], *edit.get('add_keywords', [])]
            if k not in edit.get('remove_keywords', [])
        ]
        return d

    def read_detail(self, image_id: str) -> dict[str, Any]:
        return self._base(image_id)

    def metadata(self, image_id: str) -> dict[str, Any]:
        d = self.detail(image_id)
        edit = self.edits.get(image_id, {})
        overrides = [
            {'field': name, 'value': 'edited', 'op_id': 'op-edit'}
            for name in ('taken_local', 'offset_minutes', 'location', 'title', 'caption')
            if name in edit
        ]
        return {
            'media_id': image_id,
            'read': self.read_detail(image_id)['capture'],
            'effective': d['capture'],
            'overrides': [*self.overrides.get(image_id, []), *overrides],
            'title': d['title'],
            'caption': d['caption'],
            'keywords': [
                {
                    'keyword_id': f'kw-{i}',
                    'path': path,
                    'source': 'user' if path in edit.get('add_keywords', []) else 'file',
                }
                for i, path in enumerate(d['keywords'])
            ],
            'track_id': d['track_id'],
        }

    def edit(self, kind: str, body: dict[str, Any]) -> dict[str, Any]:
        """Answer one metadata edit: a dry run changes nothing; a real one is recorded to undo."""
        ids = body['selection']['media_ids']
        before: dict[str, dict[str, Any]] = {}
        samples = []
        for image_id in ids:
            current = self.detail(image_id)
            old = copy.deepcopy(self.edits.get(image_id, {}))
            new = copy.deepcopy(old)
            sample_before, sample_after = _change(kind, body, current, new)
            before[image_id] = old
            if len(samples) < 3:
                samples.append(
                    {'media_id': image_id, 'before': sample_before, 'after': sample_after}
                )
            if not body['dry_run']:
                self.edits[image_id] = new
        op_id = None
        if not body['dry_run']:
            op_id = f'op-e{len(self.ops) + 1}'
            self.ops[op_id] = (ids, before)
        return {
            'dry_run': body['dry_run'],
            'n_media': len(ids),
            'samples': samples,
            'op_id': op_id,
            'job_id': None,
        }

    def undo(self, op_id: str) -> None:
        ids, before = self.ops[op_id]
        for image_id in ids:
            self.edits[image_id] = before[image_id]

    def neighbours_in(
        self, image_id: str, query: dict[str, list[str]]
    ) -> tuple[int, dict[str, Any]]:
        """The status and answer of the neighbours route: `reach` photos each side, nearest first,
        in the list the query names (a served list when the test gave one, else the timeline).
        A `reach` the route would refuse is a 422."""
        self.neighbour_queries.append(query)
        reach = int(query.get('reach', ['1'])[0])
        if not 1 <= reach <= MAX_REACH:
            return 422, {'detail': f'reach must be 1 to {MAX_REACH}'}
        ids = self.lists.get(list_key(query))
        if ids is None:
            return 200, self.neighbours(image_id, reach)
        at = ids.index(image_id) if image_id in ids else None
        before, after = (
            ([], [])
            if at is None
            else (ids[max(0, at - reach) : at][::-1], ids[at + 1 : at + 1 + reach])
        )
        return 200, _answer(before, after, at, len(ids))

    def neighbours(self, image_id: str, reach: int = 1) -> dict[str, Any]:
        if not in_timeline(image_id):
            return _answer([], [], None, 1)
        at = position_of(self.lib, image_id)
        before = [photo_at(self.lib, at - d) for d in range(1, min(reach, at) + 1)]
        after = [p for d in range(1, reach + 1) if (p := photo_at(self.lib, at + d))]
        return _answer(before, after, at, self.lib.total)


# What the server serves for a picture with no blur or cover to draw (`PictureRedaction`).
NO_REDACTION = {'redact': [], 'redact_pending': False}


def _thumbnail_url(image_id: str) -> str:
    return f'{LIBRARY_PREFIX}/library/photos/{image_id}/thumbnail'


def _answer(before: list[Any], after: list[Any], at: int | None, total: int) -> dict[str, Any]:
    return {
        'before': before,
        'after': after,
        'before_kinds': ['photo'] * len(before),
        'after_kinds': ['photo'] * len(after),
        'before_thumbnail_urls': [_thumbnail_url(i) for i in before],
        'after_thumbnail_urls': [_thumbnail_url(i) for i in after],
        'before_preview_urls': [_thumbnail_url(i) for i in before],
        'after_preview_urls': [_thumbnail_url(i) for i in after],
        'before_redactions': [dict(NO_REDACTION) for _ in before],
        'after_redactions': [dict(NO_REDACTION) for _ in after],
        'position': at,
        'total': total,
        'total_capped': False,
        'total_unknown': False,
    }


def list_key(query: dict[str, list[str]]) -> str:
    """The list a neighbours query names, as `Viewer.lists` keys it: a search by its words, a
    track by its id, and an album (a timeline narrowed by `album`) by its id."""
    context = query.get('context', ['timeline'])[0]
    if context == 'search':
        return f'search:{query.get("q", [""])[0]}'
    if context.startswith('track:'):
        return context
    if 'album' in query:
        return f'album:{query["album"][0]}'
    return context


def _change(
    kind: str, body: dict[str, Any], current: dict[str, Any], edit: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply `body` to the edit state of one photo; return its before and after for the sample."""
    cap = current['capture']
    if kind == 'capture_time':
        if body.get('shift_minutes') is not None:
            moved = datetime.fromisoformat(cap['taken_local']) + timedelta(
                minutes=body['shift_minutes']
            )
            edit['taken_local'] = moved.isoformat()
        elif body.get('set_taken_local') is not None:
            edit['taken_local'] = body['set_taken_local']
        else:
            edit['offset_minutes'] = body['set_offset_minutes']
            return (
                {'offset_minutes': cap['offset_minutes']},
                {'offset_minutes': body['set_offset_minutes']},
            )
        return {'taken_local': cap['taken_local']}, {'taken_local': edit['taken_local']}
    if kind == 'location':
        loc = cap['location']
        edit['location'] = {'latitude': body['lat'], 'longitude': body['lon']}
        return (
            {'latitude': loc['latitude'], 'longitude': loc['longitude']},
            {'latitude': body['lat'], 'longitude': body['lon']},
        )
    if kind == 'geotag':
        loc = cap['location']
        point = {'latitude': 38.7100, 'longitude': -9.1400}
        edit['geotag'] = {'location': point, 'track_id': body['track_id']}
        return (
            {'latitude': loc['latitude'], 'longitude': loc['longitude']},
            point,
        )
    if kind == 'text':
        before, after = {}, {}
        for name in ('title', 'caption'):
            if body.get(name) is not None:
                before[name], after[name] = current[name], body[name] or None
                edit[name] = body[name]
        return before, after
    added = [*edit.get('add_keywords', []), *body['add']]
    removed = [*edit.get('remove_keywords', []), *body['remove']]
    edit['add_keywords'], edit['remove_keywords'] = added, removed
    return {'keywords': ', '.join(current['keywords'])}, {
        'keywords': ', '.join(
            k for k in [*current['keywords'], *body['add']] if k not in body['remove']
        )
    }


TRACK = {
    'track_id': 'trk-1',
    'title': 'GPS track of December 25, 2024',
    'source_kind': 'gpx',
    'source_label': 'GPX file',
    'device': 'Garmin Edge 530',
    'file_name': 'lisbon_walk.gpx',
    'start_utc': '2024-12-25T09:00:00Z',
    'end_utc': '2024-12-25T13:30:00Z',
    'n_points': 5400,
    'bbox': [-9.2, 38.7, -9.1, 38.8],
    'image_id': None,
}

KEYWORDS = (
    ('Travel/Portugal', 212),
    ('Travel/Spain', 87),
    ('Travel', 299),
    ('Family', 540),
    ('Family/Birthdays', 61),
)


def serve_viewer(stub: Any, total: int = 1204, n_months: int = 24) -> Viewer:
    """Serve a library with the viewer's reads and the annotation writes that change a photo."""
    lib = serve_library(stub, total, n_months)
    serve_writes(stub, lib)
    v = Viewer(lib)
    # The info panel reads what a photo was recognised as; a viewer test sees none unless it says.
    serve_photo_things(stub, Things(recognised=False))

    def detail(request: Any, match: Any) -> Any:
        return v.detail(match.group(1))

    def metadata(request: Any, match: Any) -> Any:
        return v.metadata(match.group(1))

    def neighbours(request: Any, match: Any) -> Any:
        return v.neighbours_in(match.group(1), parse_qs(urlparse(request.url).query))

    def preview(request: Any, match: Any) -> Any:
        return (200, picture(match.group(1)), 'image/svg+xml')

    def thumbnail(request: Any, match: Any) -> Any:
        return (200, picture(match.group(1), 360, 240), 'image/svg+xml')

    def annotate(request: Any, _match: Any) -> Any:
        body = request.post_data_json
        change = body['set']
        for image_id in body['selection']['image_ids']:
            if change.get('favourite') is not None:
                (v.favourite.add if change['favourite'] else v.favourite.discard)(image_id)
            if change.get('pick') is not None:
                v.pick[image_id] = change['pick']
        return {
            'dry_run': False,
            'n_photos': len(body['selection']['image_ids']),
            'changes': {},
            'op_id': f'op-{len(stub.calls)}',
            'job_id': None,
        }

    def trash(request: Any, _match: Any) -> Any:
        ids = request.post_data_json['selection']['image_ids']
        v.trashed.update(ids)
        return {
            'dry_run': False,
            'n_photos': len(ids),
            'changes': {},
            'op_id': f'op-{len(stub.calls)}',
            'job_id': None,
        }

    def by_content(request: Any, match: Any) -> Any:
        return {'image_id': match.group(1), 'present': True}

    def locate(request: Any, _match: Any) -> Any:
        image_id = parse_qs(urlparse(request.url).query)['image_id'][0]
        key, index = split_id(image_id)
        return {'bucket': key, 'index': index}

    stub.on('GET', r'/library/timeline/locate$', locate)
    # The viewer reads the settings once for its look-up button; a library starts without one.
    stub.on('GET', r'/library/settings$', lambda _r, _m: library_model('LibrarySettings'))
    stub.on('GET', r'/library/photos/([^/]+)$', detail)
    stub.on('GET', r'/library/photos/by_content/([^/]+)$', by_content)
    stub.on('GET', r'/library/photos/([^/]+)/neighbours$', neighbours)
    stub.on('GET', r'/library/media/([^/]+)/metadata$', metadata)
    stub.on('GET', r'/library/photos/([^/]+)/preview$', preview)
    stub.on('GET', r'/(?:library/photos|images)/([^/]+)/thumbnail$', thumbnail)

    def edit(kind: str) -> Any:
        def handle(request: Any, _match: Any) -> Any:
            return v.edit(kind, request.post_data_json)

        return handle

    def undo(request: Any, match: Any) -> Any:
        if match.group(1) in v.ops:
            v.undo(match.group(1))
        return {'dry_run': False, 'n_media': 0, 'samples': [], 'op_id': None, 'job_id': None}

    def keywords(request: Any, _match: Any) -> Any:
        return {
            'next_cursor': None,
            'total': len(KEYWORDS),
            'total_capped': False,
            'total_unknown': False,
            'keywords': [
                {
                    'keyword_id': f'kw-{i}',
                    'name': path.rsplit('/', 1)[-1],
                    'parent_id': None,
                    'path': path,
                    'count': count,
                    'source': 'user',
                }
                for i, (path, count) in enumerate(KEYWORDS)
            ],
        }

    def list_tracks(request: Any, _match: Any) -> Any:
        return {
            'next_cursor': None,
            'total': len(v.tracks),
            'total_capped': False,
            'total_unknown': False,
            'tracks': v.tracks,
        }

    def upload_gpx(request: Any, _match: Any) -> Any:
        names = re.findall(rb'filename="([^"]+)"', request.post_data_buffer or b'')
        added = [
            {**TRACK, 'track_id': f'trk-{len(v.tracks) + i + 1}', 'file_name': n.decode()}
            for i, n in enumerate(names)
        ]
        v.tracks.extend(added)
        return {
            'next_cursor': None,
            'total': len(added),
            'total_capped': False,
            'total_unknown': False,
            'tracks': added,
            'files': [
                {
                    'file_name': t['file_name'],
                    'accepted': True,
                    'track_ids': [t['track_id']],
                    'code': None,
                    'sentence': None,
                }
                for t in added
            ],
        }

    def geotag(request: Any, match: Any) -> Any:
        return v.edit('geotag', {**request.post_data_json, 'track_id': match.group(1)})

    stub.on('GET', r'/library/tracks(\?|$)', list_tracks)
    stub.on('POST', r'/library/tracks/gpx$', upload_gpx)
    stub.on('POST', r'/library/tracks/([^/]+)/geotag$', geotag)
    for kind in ('capture_time', 'location', 'text', 'keywords'):
        stub.on('POST', rf'/library/media/{kind}$', edit(kind))
    stub.on('POST', r'/library/operations/([^/]+)/undo$', undo)
    stub.on('GET', r'/library/keywords(\?|$)', keywords)
    stub.on('POST', r'/library/photos/annotations$', annotate)
    stub.on('POST', r'/library/photos/trash$', trash)
    return v


@dataclass
class Sends:
    """What `serve_sends` serves: the copy jobs started, and how the next one ends."""

    lib: Library
    jobs: dict[str, dict[str, Any]] = field(default_factory=dict)
    left_out: int = 0
    trashed: int = 0
    stills: int = 0
    still_boxes: int = 0
    stills_failed: int = 0
    job_error: str | None = None


def serve_sends(stub: Any, total: int = 1204, n_months: int = 24) -> Sends:
    """Serve the library timeline, a labelling project to send to, and the send route with its jobs."""
    lib = serve_library(stub, total, n_months)
    serve_writes(stub, lib)
    sends = Sends(lib)
    stub.on(
        'GET',
        rf'^{API_PREFIX}/projects$',
        projects_response(
            API_PREFIX,
            [library_project(), project(API_PREFIX, 'cars', display_name='Street cars')],
            default_slug=LIBRARY_SLUG,
        ),
    )

    def send(request: Any, _match: Any) -> Any:
        body = request.post_data_json
        photos = selected_photos(lib, body['selection']) - sends.left_out - sends.trashed
        items = photos * 2 if body['include_items'] else 0
        classes = (
            [
                {'class_name': 'bicycle', 'count': photos},
                {'class_name': 'dog', 'count': photos // 2},
            ]
            if body['include_items']
            else []
        )
        job_id = None
        if not body['dry_run']:
            job_id = f'job-send-{len(sends.jobs) + 1}'
            sends.jobs[job_id] = {'photos': photos, 'items': items}
        return {
            'dry_run': body['dry_run'],
            'n_photos': photos,
            'n_items': items,
            'n_video_stills': sends.stills,
            'n_still_boxes': sends.still_boxes if body['include_items'] else 0,
            'classes': classes,
            'n_left_out_by_rules': sends.left_out,
            'n_left_out_trashed': sends.trashed,
            'job_id': job_id,
        }

    def job(_request: Any, match: Any) -> Any:
        made = sends.jobs[match.group(1)]
        failed = sends.job_error is not None
        return {
            'id': match.group(1),
            'kind': 'send_to_project',
            'status': 'failed' if failed else 'completed',
            'project': LIBRARY_SLUG,
            'scope': 'project',
            'queue': 'default',
            'progress': {},
            'progress_updated_at': None,
            'result': None
            if failed
            else {
                'n_photos_copied': made['photos'],
                'n_items_copied': made['items'],
                'n_classes_copied': 2 if made['items'] else 0,
                'n_left_out_by_rules': sends.left_out,
                'n_video_stills_copied': sends.stills - sends.stills_failed,
                'n_still_items_copied': sends.still_boxes if made['items'] else 0,
                'n_video_stills_failed': sends.stills_failed,
            },
            'error_code': 'copy_failed' if failed else None,
            'error_message': sends.job_error,
            'pause_reason': None,
            'pause_requested': False,
            'cancel_requested': False,
            'attempt': 1,
            'max_attempts': 1,
            'retry_count': 0,
            'requested_by': 'test',
            'created_at': '2026-01-01T00:00:00Z',
            'queued_at': None,
            'started_at': None,
        }

    stub.on('POST', r'/library/send_to_project$', send)
    stub.on('GET', r'/jobs/(job-send-\d+)$', job)
    return sends
