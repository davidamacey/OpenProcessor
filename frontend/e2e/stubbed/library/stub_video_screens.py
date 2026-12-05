"""Stub data for videos in the gallery (chapter 14, F14a): video tiles in the Videos list, a video
opened in the photo viewer with its poster, storyboard, captions, analysis words, moments and
people. Bodies are built from the examples of the generated library wire models, so a backend
rename fails the stub. The viewer reads a photo's detail first; its `media_kind` is assumed from
chapter 14 (lane L-VI1a) and added here after the contract-checked body is built.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import parse_qs, urlparse

from fixtures.wire import library_model
from harness.constants import TRANSPARENT_GIF
from stub_data import LIBRARY_PREFIX, serve_library, tile
from stub_video import VIDEO_ID, detail as video_detail, serve_video
from viewer_stub import Viewer, serve_viewer


STORYBOARD = f'{LIBRARY_PREFIX}/library/videos/{VIDEO_ID}/storyboard.vtt'
CAPTION_ID = 'cap-1'
CAPTION = f'{LIBRARY_PREFIX}/library/videos/{VIDEO_ID}/captions/{CAPTION_ID}.vtt'
POSTER = f'{LIBRARY_PREFIX}/library/photos/{VIDEO_ID}/thumbnail'
VTT_CAPTION = 'WEBVTT\n\n00:00.000 --> 00:03.000\nHello from the beach.\n'
VTT_STORYBOARD = f'WEBVTT\n\n00:00.000 --> 00:06.000\n{POSTER}#xywh=0,0,160,90\n'


def video_tile(key: str, i: int, label: str, *, preview: bool = False) -> dict[str, Any]:
    """One `PhotoTile` of a video: the length in words, a preview only once it is prepared."""
    return {
        **tile(key, i, label),
        'media_kind': 'video',
        'duration_s': 62.0 + i,
        'duration_words': f'1:{(2 + i) % 60:02d}',
        'preview_url': f'{LIBRARY_PREFIX}/library/videos/vid-{i + 1}/preview' if preview else None,
    }


def serve_video_list(stub: Any, total: int = 6) -> Any:
    """The Videos list: the timeline's reads, every tile a video."""
    lib = serve_library(stub, total=total, n_months=2)

    def photos(request: Any, _m: Any) -> dict[str, Any]:
        query = parse_qs(urlparse(request.url).query)
        key = query['bucket'][0]
        month = lib.month(key)
        return {
            'next_cursor': None,
            'total': month.count,
            'total_capped': False,
            'total_unknown': False,
            'bucket': key,
            'photos': [video_tile(key, i, month.label) for i in range(month.count)],
        }

    stub.on('GET', r'/library/timeline/photos$', photos)
    return lib


# What the server says for an empty list of people, by where the analysis stands
# (`video_words.people_note`): nobody was found only once the analysis ended.
PEOPLE_NOTE = {
    'analysing': 'People will show here when the analysis has finished.',
    'waiting': 'People will show here when the analysis has finished.',
    'refused': 'This video could not be analyzed.',
    'done': 'No one has been found in this video.',
}


def analysis(state: str = 'analysing') -> dict[str, Any]:
    words = {
        'analysing': 'Analyzing this video.',
        'waiting': 'Waiting to be analyzed.',
        'refused': 'This video is too long to analyze.',
        'done': 'This video has been analyzed.',
    }[state]
    return library_model(
        'VideoAnalysis',
        state=state,
        words=words,
        progress=0.4 if state == 'analysing' else None,
        refusal='video_too_long' if state == 'refused' else None,
    )


def serve_video_viewer(
    stub: Any,
    *,
    state: str = 'done',
    moments: bool = False,
    people: bool = True,
    has_track: bool = False,
) -> Viewer:
    """The viewer on the library with one video, `VIDEO_ID`, opened in it."""
    v = serve_viewer(stub)
    serve_video(stub, route='ok' if has_track else 'no_track')
    base = v.detail(VIDEO_ID)
    stub.on(
        'GET', rf'/library/photos/({VIDEO_ID})$', lambda _r, _m: {**base, 'media_kind': 'video'}
    )

    def one(_request: Any, _m: Any) -> dict[str, Any]:
        return video_detail(
            has_track=has_track,
            analysis=analysis(state),
            poster_url=POSTER,
            storyboard_url=STORYBOARD,
            captions=[
                library_model(
                    'CaptionTrack',
                    caption_id=CAPTION_ID,
                    label='English',
                    language='en',
                    url=CAPTION,
                )
            ],
        )

    stub.on('GET', rf'/library/videos/{VIDEO_ID}$', one)
    stub.on(
        'GET', rf'/library/videos/{VIDEO_ID}/storyboard\.vtt$', (200, VTT_STORYBOARD, 'text/vtt')
    )
    stub.on(
        'GET',
        rf'/library/videos/{VIDEO_ID}/captions/{CAPTION_ID}\.vtt$',
        (200, VTT_CAPTION, 'text/vtt'),
    )
    stub.on(
        'GET',
        rf'/library/videos/{VIDEO_ID}/people$',
        library_model(
            'VideoPeople',
            image_id=VIDEO_ID,
            people=[library_model('VideoPerson', name='Ana')] if people else [],
            note='' if people else PEOPLE_NOTE[state],
        ),
    )
    stub.on('GET', r'/library/people/[^/]+/cover$', (200, TRANSPARENT_GIF, 'image/gif'))
    found = [library_model('VideoMoment')] if moments else []
    stub.on(
        'GET',
        rf'/library/videos/{VIDEO_ID}/moments$',
        library_model(
            'VideoMoments',
            image_id=VIDEO_ID,
            moments=found,
            note='' if moments else 'Nothing in this video matches.',
        ),
    )
    return v
