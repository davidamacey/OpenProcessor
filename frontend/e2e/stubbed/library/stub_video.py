"""Stub data for a video on the map: the video, its route in the video's own time, the playback
plan in each of its states, the videos recorded along a GPX track, and the media bytes.

Bodies are built from the examples of the generated library wire models
(`contracts/openapi/library_models.json`, lane W-V); an override key a model lacks raises, so a
backend rename fails the stub instead of leaving it speaking the old wire. The media files are the
generated fixtures of `e2e/fixtures/media/` (a WebM for direct play, a two-segment fMP4 HLS set);
Playwright's Chromium has no H.264 decoder, so the direct video is the WebM.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


sys.path.insert(0, str(Path(__file__).resolve().parent))

from collections_stub import serve_media_trash
from fixtures.wire import library_model
from harness.constants import API_PREFIX
from stub_data import LIBRARY_PREFIX, serve_library
from stub_places_search import serve_map, serve_tracks, track_card, track_detail


MEDIA = Path(__file__).resolve().parents[2] / 'fixtures' / 'media'
VIDEO_ID = 'vid-1'
TRACK_VIDEO_ID = 'trk-3'
GPX_ID = 'trk-1'
GPX_NAME = 'lisbon.gpx'
DURATION_S = 6.0
VIDEO = f'{LIBRARY_PREFIX}/library/videos/{VIDEO_ID}'
VIDEO_URL = f'/p/holiday/library/videos/{VIDEO_ID}'
START_UTC = '2019-06-14T08:00:00Z'
NO_PEOPLE = 'No one has been found in this video.'


def probe(key: str = 'original', *, mime: str, decoding_type: str = 'file') -> dict[str, Any]:
    """One served `ProbeType`: the browser answers it through `canPlayType` (no video facts)."""
    return library_model(
        'ProbeType',
        key=key,
        mime=mime,
        alt_mime=None,
        decoding_type=decoding_type,
        video=None,
        audio=None,
    )


def detail(*, portrait: bool = False, has_track: bool = True, **over: Any) -> dict[str, Any]:
    width, height = (360, 640) if portrait else (640, 360)
    return library_model(
        'VideoDetail',
        image_id=VIDEO_ID,
        file_name='drone-flight.webm',
        taken_local='2019-06-14T10:00:00',
        start_utc=START_UTC,
        duration_s=DURATION_S,
        start_offset_s=None,
        width=width,
        height=height,
        rotation_deg=90 if portrait else 0,
        frame_rate=30.0,
        bitrate_bps=300000,
        codec_label='VP9, Opus',
        file_path=f'{VIDEO}/file',
        probe_types=[
            probe(mime='video/webm; codecs="vp9, opus"'),
            probe(
                'transcode',
                mime='video/mp4; codecs="avc1.4d401f, mp4a.40.2"',
                decoding_type='media-source',
            ),
        ],
        has_track=has_track,
        track_id=None,
        **over,
    )


# ---------------------------------------------------------------- the route in the video's time


def _points(times: list[float], origin: float = 0.0) -> list[dict[str, Any]]:
    return [
        {
            't_s': t,
            'lat': round(38.700 + 0.01 * (i % 2), 5),
            'lon': round(-9.140 + 0.04 * (t + origin), 5),
            'alt_m': 60.0 + i,
            'speed_mps': 5.0 + i,
            'heading_deg': 90.0,
        }
        for i, t in enumerate(times)
    ]


def _bbox(segments: list[dict[str, Any]]) -> list[float]:
    pts = [p for s in segments for p in s['points']]
    return [
        min(p['lon'] for p in pts),
        min(p['lat'] for p in pts),
        max(p['lon'] for p in pts),
        max(p['lat'] for p in pts),
    ]


NOTES = {
    'no_track': 'This video has no GPS track.',
    'not_stored': 'The location setting of this library keeps no positions, so there is no route to show.',
    'no_time': 'This video has no capture time, so its route cannot be placed on the video.',
    'outside': 'The GPS track in this library does not cover the time of this video.',
}


def track(kind: str = 'ok', *, source: str = 'video') -> dict[str, Any]:
    """The served `VideoTrack`: `ok`, `coarse`, `partial`, `thinned`, or one of the empty states."""
    if kind in NOTES:
        return library_model(
            'VideoTrack',
            image_id=VIDEO_ID,
            track_id=None,
            source_kind=None,
            state=kind,
            alignment='none',
            note=NOTES[kind],
            empty_title='No route to show',
            source_label=None,
            source_caption=None,
            interpolate=False,
            covered_from_s=None,
            covered_to_s=None,
            bbox=None,
            segments=[],
            thinned=False,
        )
    segments = [{'points': _points([0, 1, 2, 3, 4, 5, 6])}]
    if kind == 'partial':
        segments = [{'points': _points([0, 1, 2])}, {'points': _points([4, 5, 6])}]
    if kind == 'coarse':
        segments = [{'points': _points([0, 3, 6])}]
    return library_model(
        'VideoTrack',
        image_id=VIDEO_ID,
        track_id=GPX_ID if source == 'gpx' else TRACK_VIDEO_ID,
        source_kind=source,
        state='ok',
        alignment='utc' if source == 'gpx' else 'sample_time',
        note='',
        source_label=f'GPS from {GPX_NAME}' if source == 'gpx' else 'GPS from the video',
        source_caption=f'From {GPX_NAME}' if source == 'gpx' else "From the video's own GPS",
        interpolate=kind != 'coarse',
        covered_from_s=segments[0]['points'][0]['t_s'],
        covered_to_s=segments[-1]['points'][-1]['t_s'],
        bbox=_bbox(segments),
        segments=segments,
        thinned=kind == 'thinned',
    )


# ---------------------------------------------------------------- the playback plan

WAITING = 'Waiting for another video to be prepared first.'


def plan(scenario: str) -> dict[str, Any]:
    """The served `PlaybackPlan` of a scenario: `direct`, `remux_*`, `transcode_preparing`, `transcode_ready`, `waiting`,
    `failed`, `failed_retry`, `unavailable`."""
    url = f'{VIDEO}'
    base = {'retry_after_s': 2, 'can_retry': False, 'duration_s': DURATION_S, 'ready_s': None}
    plans: dict[str, dict[str, Any]] = {
        'direct': {
            'mode': 'direct',
            'state': 'ready',
            'media': 'video',
            'url': f'{url}/file',
            'mime': 'video/webm',
            'note': '',
            'retry_after_s': None,
        },
        'remux_not_started': {
            'mode': 'remux',
            'state': 'not_started',
            'media': 'video',
            'url': f'{url}/remux',
            'mime': 'video/mp4',
            'note': 'This video needs a version your browser can play. Preparing it now.',
        },
        'remux_preparing': {
            'mode': 'remux',
            'state': 'preparing',
            'media': 'video',
            'url': f'{url}/remux',
            'mime': 'video/mp4',
            'note': 'Preparing this video for your browser.',
        },
        'transcode_preparing': {
            'mode': 'transcode',
            'state': 'preparing',
            'media': 'hls',
            'url': f'{url}/hls/index.m3u8',
            'mime': 'application/vnd.apple.mpegurl',
            'ready_s': 3.0,
            'note': 'Preparing this video for your browser: 0:03 of 0:06 ready. It plays up to that point.',
        },
        'waiting': {
            'mode': 'transcode',
            'state': 'not_started',
            'media': 'hls',
            'url': None,
            'mime': None,
            'note': WAITING,
        },
        'failed': {
            'mode': 'remux',
            'state': 'failed',
            'media': 'video',
            'url': None,
            'mime': None,
            'note': 'The version for your browser could not be prepared. The original file is not changed.',
        },
        'failed_retry': {
            'mode': 'remux',
            'state': 'failed',
            'media': 'video',
            'url': None,
            'mime': None,
            'can_retry': True,
            'note': 'The version for your browser could not be prepared. You can try again.',
        },
        'transcode_ready': {
            'mode': 'transcode',
            'state': 'ready',
            'media': 'hls',
            'url': f'{url}/hls/index.m3u8',
            'mime': 'application/vnd.apple.mpegurl',
            'note': '',
            'retry_after_s': None,
        },
        'unavailable': {
            'mode': 'none',
            'state': 'unavailable',
            'media': None,
            'url': None,
            'mime': None,
            'note': 'This browser cannot play this video and the server cannot prepare a version for it.',
            'retry_after_s': None,
        },
    }
    return library_model('PlaybackPlan', **{**base, **plans[scenario]})


# ---------------------------------------------------------------- media bytes


class Media:
    """What the media routes were asked for: `(path, range header)`, and how often each segment."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str | None]] = []
        self.segment_hits: dict[str, int] = {}


def _ranged(route: Any, data: bytes, content_type: str, **headers: str) -> None:
    """The bytes, `206` for a `Range` request (RFC 9110 section 14), as the real route answers."""
    ask = route.request.headers.get('range')
    match = re.match(r'bytes=(\d*)-(\d*)$', ask or '')
    if not match:
        route.fulfill(
            status=200,
            body=data,
            content_type=content_type,
            headers={'accept-ranges': 'bytes', **headers},
        )
        return
    start = int(match.group(1) or 0)
    end = min(len(data) - 1, int(match.group(2)) if match.group(2) else len(data) - 1)
    route.fulfill(
        status=206,
        body=data[start : end + 1],
        content_type=content_type,
        headers={
            'accept-ranges': 'bytes',
            'content-range': f'bytes {start}-{end}/{len(data)}',
            **headers,
        },
    )


def serve_media(stub: Any, *, flaky_segment: int = 0, portrait: bool = False) -> Media:
    """The original (a WebM, with ranges) and the HLS set. With `flaky_segment` the second
    segment answers `503` with `Retry-After` that many times first, as a segment not yet written
    does."""
    media = Media()

    def handle(route: Any) -> None:
        path = urlparse(route.request.url).path
        if not re.search(r'/library/videos/[^/]+/(file|remux|hls/[^/]+)$', path):
            route.fallback()
            return
        media.requests.append((path, route.request.headers.get('range')))
        name = path.rsplit('/', 1)[-1]
        if name in ('file', 'remux'):
            _ranged(
                route,
                (MEDIA / ('clip_portrait.webm' if portrait else 'clip.webm')).read_bytes(),
                'video/webm',
            )
        elif name == 'index.m3u8':
            route.fulfill(
                status=200,
                body=(MEDIA / 'hls' / 'index.m3u8').read_text(),
                content_type='application/vnd.apple.mpegurl',
                headers={'cache-control': 'no-cache'},
            )
        elif (MEDIA / 'hls' / name).is_file():
            hits = media.segment_hits[name] = media.segment_hits.get(name, 0) + 1
            if name == 'seg_00001.m4s' and hits <= flaky_segment:
                route.fulfill(
                    status=503, body='', content_type='text/plain', headers={'retry-after': '1'}
                )
                return
            _ranged(route, (MEDIA / 'hls' / name).read_bytes(), 'video/mp4')
        else:
            route.fulfill(status=404, body='', content_type='text/plain')

    stub.page.route(f'**{stub.api_prefix}/**', handle)
    return media


# ---------------------------------------------------------------- the routes


def serve_video(
    stub: Any,
    *,
    scenario: str = 'direct',
    route: str = 'ok',
    source: str = 'video',
    portrait: bool = False,
    flaky_segment: int = 0,
) -> Media:
    """The video page's reads. A `remux_not_started` plan becomes `remux_preparing` after the POST
    that starts it, as the server's does. Returns the media log."""
    serve_library(stub)
    serve_media_trash(stub)
    serve_map(stub)
    state = {'scenario': scenario}

    def get_plan(_request: Any, _m: Any) -> dict[str, Any]:
        return plan(state['scenario'])

    def post_plan(_request: Any, _m: Any) -> dict[str, Any]:
        if state['scenario'] == 'remux_not_started':
            state['scenario'] = 'remux_preparing'
        return plan(state['scenario'])

    # Any `vid-N` is the same clip under its own id (the videos along a GPX track).
    def one(_request: Any, match: Any) -> dict[str, Any]:
        return {
            **detail(portrait=portrait, has_track=route == 'ok'),
            'image_id': match.group(1),
            'storyboard_url': f'{LIBRARY_PREFIX}/library/videos/{match.group(1)}/storyboard.vtt',
        }

    # What the video page reads beside the video itself: its people (backend lane L-VFT, stage 2) and
    # its storyboard (lane L-TP); the served fixtures are built from the generated types.
    def people(_request: Any, match: Any) -> dict[str, Any]:
        return library_model('VideoPeople', image_id=match.group(1), people=[], note=NO_PEOPLE)

    def plates(_request: Any, _m: Any) -> dict[str, Any]:
        return library_model('VideoPlates', tracks=[])

    def redaction(_request: Any, _m: Any) -> dict[str, Any]:
        return library_model('VideoRedaction', spans=[], pending=False, next_from_s=None)

    def storyboard(_request: Any, match: Any) -> Any:
        thumb = f'{LIBRARY_PREFIX}/library/photos/{match.group(1)}/thumbnail'
        return (200, f'WEBVTT\n\n00:00.000 --> 00:06.000\n{thumb}#xywh=0,0,160,90\n', 'text/vtt')

    def its_track(_request: Any, match: Any) -> dict[str, Any]:
        return {**track(route, source=source), 'image_id': match.group(1)}

    stub.on('GET', r'/library/videos/(vid-[0-9]+)$', one)
    stub.on('GET', r'/library/videos/(vid-[0-9]+)/track$', its_track)
    stub.on('GET', r'/library/videos/(vid-[0-9]+)/people$', people)
    # The "Analyze again with" dialog asks what a run would do before it starts one.
    stub.on('POST', r'/library/videos/analyse/preview$', library_model('VideoAnalysePreview'))
    stub.on('GET', r'/library/videos/(vid-[0-9]+)/plates$', plates)
    stub.on('GET', r'/library/videos/(vid-[0-9]+)/redaction', redaction)
    stub.on('GET', r'/library/videos/(vid-[0-9]+)/storyboard\.vtt$', storyboard)
    stub.on('GET', r'/library/videos/vid-[0-9]+/playback$', get_plan)
    stub.on('POST', r'/library/videos/vid-[0-9]+/playback$', post_plan)
    return serve_media(stub, flaky_segment=flaky_segment, portrait=portrait)


def along(image_id: str, name: str, offset_s: float) -> dict[str, Any]:
    return library_model(
        'VideoAlong',
        image_id=image_id,
        file_name=name,
        start_utc=START_UTC,
        duration_s=DURATION_S,
        offset_s=offset_s,
    )


def serve_track_page(stub: Any, kind: str = 'video') -> None:
    """The track page of a video's own track (`video`), a GPX track with videos along it
    (`gpx`), or one with none (`gpx_none`). A press on a video opens the video page, so its reads
    are served too."""
    serve_video(stub)
    serve_tracks(stub)
    if kind == 'video':
        card = {
            **track_card(TRACK_VIDEO_ID, 'drone-flight.webm', 'Mavic 3'),
            'title': 'Track from a video of June 14, 2019',
            'source_kind': 'video',
            'source_label': 'Video',
            'image_id': VIDEO_ID,
        }
        stub.on('GET', rf'/library/tracks/{TRACK_VIDEO_ID}$', {**track_detail(), **card})
        return
    videos = (
        []
        if kind == 'gpx_none'
        else [
            along(VIDEO_ID, 'drone-flight.webm', 312.0),
            along('vid-2', 'phone-clip-from-the-beach-walk.mp4', 1260.0),
        ]
    )
    stub.on(
        'GET',
        rf'/library/tracks/{GPX_ID}/videos$',
        library_model('TrackVideos', next_cursor=None, total=len(videos), videos=videos),
    )


def query_of(request: Any) -> dict[str, list[str]]:
    return parse_qs(urlparse(request.url).query)


__all__ = ['API_PREFIX', 'GPX_NAME', 'VIDEO_ID', 'VIDEO_URL', 'serve_track_page', 'serve_video']
