"""Stub data for photos that are several files (lane L-F4), on top of `viewer_stub.py`: a month
of the timeline whose first photos are a Live Photo, an edited photo, a RAW photo, one of each at
once, an edit recipe on its own and a Live Photo whose clip cannot be played. Shaped like
`PhotoTile.badges` and `PhotoDetail.files` of `contracts/ts/libraryWire.ts`.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


sys.path.insert(0, str(Path(__file__).resolve().parent))
from motion_plan_stub import serve_motion_plan
from stub_data import LIBRARY_PREFIX, photo_id, photos_page
from viewer_stub import Viewer, picture, serve_viewer, split_id


LIVE, EDITED, RAW, ALL, ORPHAN, BROKEN = range(6)

BADGES: dict[int, list[str]] = {
    LIVE: ['live'],
    EDITED: ['edited'],
    RAW: ['raw'],
    ALL: ['live', 'edited', 'raw'],
    ORPHAN: [],
    BROKEN: ['live'],
}


def _file(role: str, name: str, image_id: str) -> dict[str, Any]:
    return {
        'role': role,
        'display_name': name,
        'size_bytes': 4_200_000,
        'format': name.rsplit('.', 1)[-1].upper(),
        'path': f'{LIBRARY_PREFIX}/library/files/{image_id}/{role}',
    }


def files_of(image_id: str) -> list[dict[str, Any]]:
    _, i = split_id(image_id)
    stem = f'IMG_{i:04d}'
    return {
        LIVE: [_file('motion', f'{stem}.MOV', image_id)],
        EDITED: [_file('edited', f'IMG_E{i:04d}.JPG', image_id)],
        RAW: [_file('raw', f'{stem}.RAF', image_id)],
        ALL: [
            _file('motion', f'{stem}.MOV', image_id),
            _file('edited', f'IMG_E{i:04d}.JPG', image_id),
            _file('raw', f'{stem}.RAF', image_id),
        ],
        ORPHAN: [_file('recipe', f'{stem}.AAE', image_id)],
        BROKEN: [_file('motion', f'{stem}.MOV', image_id)],
    }.get(i, [])


_CLIP: list[bytes] = []


def motion_clip() -> bytes:
    """A 6 second WebM clip (a web-playable stand-in for the served motion proxy)."""
    if not _CLIP:
        out = Path(tempfile.mkdtemp(prefix='bundles-clip-')) / 'clip.webm'
        subprocess.run(
            [
                'ffmpeg',
                '-v',
                'error',
                '-f',
                'lavfi',
                '-i',
                'testsrc=size=320x240:rate=10:duration=6',
                '-c:v',
                'libvpx',
                '-b:v',
                '200k',
                str(out),
            ],
            check=True,
            timeout=60,
        )
        _CLIP.append(out.read_bytes())
    return _CLIP[0]


def serve_bundles(stub: Any, *, hevc: bool = False) -> Viewer:
    """The viewer's stub with the bundle photos: tiles carry badges, details carry files, and a clip
    has its served playback plan (`hevc`: one the browser only plays as a transcode)."""
    v = serve_viewer(stub)
    v.media = serve_motion_plan(stub, hevc=hevc)

    def timeline(request: Any, _match: Any) -> Any:
        query = parse_qs(urlparse(request.url).query)
        page = photos_page(v.lib, query)
        for t in page['photos']:
            _, i = split_id(t['image_id'])
            t['badges'] = BADGES.get(i, t['badges'])
        return page

    def detail(request: Any, match: Any) -> Any:
        d = v.detail(match.group(1))
        d['files'] = files_of(match.group(1))
        if split_id(match.group(1))[1] == ORPHAN:
            d['source_state'] = (
                'missing'  # only its edit recipe is left; the library keeps a preview
            )
        return d

    def file(request: Any, match: Any) -> Any:
        image_id, role = match.group(1), match.group(2)
        _, i = split_id(image_id)
        if role == 'motion':
            if i == BROKEN:
                return (404, {'detail': 'This clip is not available.'})
            return (200, motion_clip(), 'video/webm')
        return (200, picture(f'{image_id}-{role}'), 'image/svg+xml')

    stub.on('GET', r'/library/timeline/photos$', timeline)
    stub.on('GET', r'/library/photos/([^/]+)$', detail)
    stub.on('GET', r'/library/files/([^/]+)/([^/]+)$', file)
    return v


def first_photo(v: Viewer, i: int) -> str:
    return photo_id(v.lib.months[0].key, i)
