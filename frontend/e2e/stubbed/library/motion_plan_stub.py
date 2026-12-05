"""The playback plan of a Live Photo's clip (`GET` and `POST {L}/photos/{image_id}/motion/playback`).

A plan asked after a failed way is the served refusal (`unavailable`, with its sentence). A clip the browser opens as it is is served as a `direct` plan whose url is the stub's member file
route; an HEVC clip (`hevc=True`) has no direct plan in Playwright's Chromium, so the plan is the
`transcode` one, played from the HLS set of `e2e/fixtures/media/` through the video routes of the
still's id, as the server's plan is. Bodies are built from the generated `MotionPlayback` model.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixtures.wire import library_model
from stub_data import LIBRARY_PREFIX
from stub_video import probe, serve_media


HEVC = 'video/mp4; codecs="hvc1.1.6.L93.B0, mp4a.40.2"'
H264_HLS = 'video/mp4; codecs="avc1.4d401f, mp4a.40.2"'


UNPLAYABLE = 'This clip cannot be played in this browser.'


def motion_plan(image_id: str, *, hevc: bool, failed: bool = False) -> dict[str, Any]:
    probes = [
        probe(mime=HEVC if hevc else 'video/webm; codecs="vp9, opus"'),
        *([probe('transcode', mime=H264_HLS, decoding_type='media-source')] if hevc else []),
    ]
    served = (
        {
            'mode': 'none',
            'state': 'unavailable',
            'media': None,
            'url': None,
            'mime': None,
            'note': UNPLAYABLE,
        }
        if failed
        else {
            'mode': 'transcode',
            'state': 'ready',
            'media': 'hls',
            'url': f'{LIBRARY_PREFIX}/library/videos/{image_id}/hls/index.m3u8',
            'mime': 'application/vnd.apple.mpegurl',
        }
        if hevc
        else {
            'mode': 'direct',
            'state': 'ready',
            'media': 'video',
            'url': f'{LIBRARY_PREFIX}/library/files/{image_id}/motion',
            'mime': 'video/webm',
        }
    )
    return library_model(
        'MotionPlayback',
        image_id=image_id,
        ready_s=None,
        duration_s=2.5,
        retry_after_s=None,
        can_retry=False,
        probe_types=probes,
        **{'note': '', **served},
    )


def serve_motion_plan(stub: Any, *, hevc: bool = False) -> Any:
    """Serves the plan of every photo's clip; returns the media log (the HLS requests of a transcode)."""
    stub.on(
        'GET',
        r'/library/photos/([^/]+)/motion/playback$',
        lambda request, match: motion_plan(
            match.group(1),
            hevc=hevc,
            failed=bool(parse_qs(urlparse(request.url).query).get('failed')),
        ),
    )
    stub.on(
        'POST',
        r'/library/photos/([^/]+)/motion/playback$',
        lambda _request, match: motion_plan(match.group(1), hevc=hevc),
    )
    return serve_media(stub)
