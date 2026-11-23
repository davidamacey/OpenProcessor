"""Views of a video on the map and of the track page's way in (lane L-V2b), on
`library/stub_video.py`. The player's and the map's states are states of one view: each is a served
scenario. `build()` is called by `states.all_views()`; it imports `states` at call time because
`states` imports this module.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any


def build() -> list[Any]:
    """A video on the map and the track page's way in (lane L-V2b), on `library/stub_video.py`.
    The player's and the map's states are states of one view: each is the served scenario."""
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    video = load('library.stub_video')
    places = load('library.stub_places_search')
    marker = '[data-testid=video-marker]'
    note = '[data-testid=playback-note]'

    def scenario(**serve: Any) -> Callable[[Any], None]:
        return lambda stub: video.serve_video(stub, **serve)

    def held(*, fail: bool) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            video.serve_video(stub)
            places.hold(stub, rf'/library/videos/{video.VIDEO_ID}$', fail=fail)

        return run

    def empty_route(kind: str) -> State:
        return State(kind, scenario(route=kind), '[data-testid=empty-state]')

    def no_map(stub: Any) -> None:
        video.serve_video(stub)
        places.serve_map(stub, available=False)

    video_states = (
        State('full', scenario(), marker),
        State('loading', held(fail=False), '[data-testid=video-loading]'),
        State('failed', held(fail=True), '[data-testid=error-state]'),
        State('preparing-remux', scenario(scenario='remux_not_started'), note),
        State('transcode-part-ready', scenario(scenario='transcode_preparing'), note),
        State('waiting', scenario(scenario='waiting'), note),
        State('prepared-failed', scenario(scenario='failed_retry'), note),
        State('unavailable', scenario(scenario='unavailable'), note),
        State('no-map', no_map, '[data-testid=empty-state]'),
        State('route-coarse', scenario(route='coarse'), marker),
        State('route-partial', scenario(route='partial'), marker),
        State('route-thinned', scenario(route='thinned'), marker),
        State('gpx-source', scenario(source='gpx'), marker),
        State('portrait', scenario(portrait=True), marker),
        *(empty_route(k) for k in ('no_track', 'not_stored', 'no_time', 'outside')),
    )

    def track(kind: str) -> Callable[[Any], None]:
        return lambda stub: video.serve_track_page(stub, kind)

    base = load('library.stub_data').LIBRARY_URL

    def trash_press(page: Any) -> None:
        page.get_by_test_id('move-to-trash').click()
        page.get_by_test_id('move-to-trash-text').wait_for(state='visible')

    trash_states = (
        State('full', scenario(), '[data-testid=move-to-trash]'),
        State('confirm', scenario(), '[data-testid=move-to-trash]', trash_press),
    )
    return [
        View('library-video', video.VIDEO_URL, video_states),
        View('library-video-trash', video.VIDEO_URL, trash_states),
        View(
            'library-track-video',
            f'{base}/tracks/trk-3',
            (State('full', track('video'), '[data-testid=track-play-video]'),),
        ),
        View(
            'library-track-gpx-videos',
            f'{base}/tracks/{video.GPX_ID}',
            (
                State('full', track('gpx'), '[data-testid=video-along]'),
                State('trash-action', track('gpx'), '[data-testid=move-to-trash]'),
                State('empty', track('gpx_none'), '[data-testid=track-no-videos]'),
            ),
        ),
    ]
