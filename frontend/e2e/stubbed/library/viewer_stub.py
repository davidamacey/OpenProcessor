"""Stub data for the photo viewer, the info panel and the dialogs, on top of `stub_data.py`'s
library: one photo's served detail, its neighbours in the timeline order, the annotation writes
that change it, and pictures to look at. Shaped like the wire models of
`contracts/ts/libraryWire.ts`; a test overrides any route with a later `stub.on(...)`.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# The UX audit loads this module as `library.viewer_stub`; its sibling is imported by plain name,
# as pytest does for the tests of this folder.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stub_data import LIBRARY_PREFIX, PLACES, Library, serve_library, serve_writes, tile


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


_ID = re.compile(r'^p(\d{4})(\d{2})-(\d{5})$')


def split_id(image_id: str) -> tuple[str, int]:
    """`p202412-00003` is photo 3 of month `2024-12` (the id `stub_data.photo_id` makes)."""
    m = _ID.match(image_id)
    assert m, image_id
    return f'{m[1]}-{m[2]}', int(m[3])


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
    overrides: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def detail(self, image_id: str) -> dict[str, Any]:
        key, i = split_id(image_id)
        label = self.lib.month(key).label
        t = tile(key, i, label)
        place = PLACES[i % len(PLACES)]
        faces = self.faces.get(image_id, [])
        return {
            'image_id': image_id,
            'file_name': f'IMG_{i:04d}.JPG',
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
                },
                'has_location': True,
            },
            'place': {
                'country': {'key': 'pt', 'name': 'Portugal'},
                'admin1': {'key': 'pt-11', 'name': 'Lisbon District'},
                'locality': {'key': f'pt-{place.lower()}', 'name': place},
                'label': f'{place}, Portugal',
            },
            'objects': [{'class_name': 'bicycle', 'count': 2}, {'class_name': 'dog', 'count': 1}],
            'text': {'ocr': 'Rua Augusta 24', 'available': True},
            'title': None,
            'caption': None,
            'keywords': ['Travel/Portugal'],
            'albums': [{'album_id': 'alb-1', 'title': 'Summer in Portugal'}],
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
            'file_url': f'{LIBRARY_PREFIX}/images/{image_id}/file',
            'people': [{'person_id': 'per-1', 'name': 'Ana'}] if faces else [],
            'files': [],
            'faces': faces,
        }

    def metadata(self, image_id: str) -> dict[str, Any]:
        d = self.detail(image_id)
        return {
            'media_id': image_id,
            'read': d['capture'],
            'effective': d['capture'],
            'overrides': self.overrides.get(image_id, []),
            'title': d['title'],
            'caption': d['caption'],
            'keywords': [
                {'keyword_id': f'kw-{i}', 'path': path, 'source': 'file'}
                for i, path in enumerate(d['keywords'])
            ],
            'track_id': d['track_id'],
        }

    def neighbours(self, image_id: str) -> dict[str, Any]:
        at = position_of(self.lib, image_id)
        return {
            'previous_image_id': photo_at(self.lib, at - 1) if at > 0 else None,
            'next_image_id': photo_at(self.lib, at + 1),
            'position': at,
            'total': self.lib.total,
            'total_capped': False,
            'total_unknown': False,
        }


def serve_viewer(stub: Any, total: int = 1204, n_months: int = 24) -> Viewer:
    """Serve a library with the viewer's reads and the annotation writes that change a photo."""
    lib = serve_library(stub, total, n_months)
    serve_writes(stub, lib)
    v = Viewer(lib)

    def detail(request: Any, match: Any) -> Any:
        return v.detail(match.group(1))

    def metadata(request: Any, match: Any) -> Any:
        return v.metadata(match.group(1))

    def neighbours(request: Any, match: Any) -> Any:
        return v.neighbours(match.group(1))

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

    stub.on('GET', r'/library/photos/([^/]+)$', detail)
    stub.on('GET', r'/library/photos/([^/]+)/neighbours$', neighbours)
    stub.on('GET', r'/library/media/([^/]+)/metadata$', metadata)
    stub.on('GET', r'/library/photos/([^/]+)/preview$', preview)
    stub.on('GET', r'/(?:library/photos|images)/([^/]+)/thumbnail$', thumbnail)
    stub.on('POST', r'/library/photos/annotations$', annotate)
    stub.on('POST', r'/library/photos/trash$', trash)
    return v
