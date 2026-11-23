"""Live tier (writes): a video on the map against a real deployment, gate row 18.

For each video of the library project (`OP_LIVE_VIDEO_LIMIT`, default 20; the first ones as served)
that has a route: the route has at most 7,200 points, the marker is within a second of the player at
the start, the middle and the end, and dragging the marker moves the player to within a second of
it. Each stage is shot to `--screenshots-dir` named by video id, never by file name, so a private
clip's pictures can go to a folder nobody opens. A video with no route is listed as skipped for the
report, not failed.

Marked `writes`: opening a video makes the media workers prepare the version this browser needs
(`POST .../playback`), which is the app working, not a test write. Run it by name:

    OP_CROPWRIGHT_LIVE_URL=... npm run test:live -- -m writes -k video_on_map --screenshots-dir DIR
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import pytest
from conftest import api_get, page_path, skip_unless_seeded
from fixtures import video_pictures
from playwright.sync_api import Error as PlaywrightError


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.writes

MAX_ROUTE_POINTS = 7_200
DEFAULT_LIMIT = 20
PLAYER_READY_MS = 90_000  # a transcode may have to start
DRAG_FRACTION = 0.7
CANVAS = '[data-testid="video-route-map"] canvas.maplibregl-canvas'


def _route_points(track: dict[str, Any]) -> int:
    return sum(len(segment['points']) for segment in track.get('segments') or [])


def _drag_marker(page: Any) -> float:
    """Drag the marker to `DRAG_FRACTION` of the map's width, release, and return how far the
    player is from the marker afterwards (seconds)."""
    marker = page.locator(video_pictures.MARKER)
    box = marker.bounding_box()
    x, y = box['x'] + box['width'] / 2, box['y'] + box['height'] / 2
    canvas = page.locator(CANVAS).bounding_box()
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(canvas['x'] + canvas['width'] * DRAG_FRACTION, y, steps=12)
    page.mouse.up()
    page.wait_for_function(
        f"""([sel, tol]) => {{
          const v = {video_pictures.PLAYER_JS};
          const m = document.querySelector(sel);
          return Math.abs(parseFloat(m.dataset.t) - v.currentTime) <= tol;
        }}""",
        arg=[video_pictures.MARKER, video_pictures.MARKER_TOLERANCE_S],
        timeout=video_pictures.SEEK_WAIT_MS,
    )
    return video_pictures.seek_offset(page)


def _check_one(page: Any, live_url: str, slug: str, video_id: str, pictures: Path) -> None:
    page.goto(f'{live_url}{page_path({"slug": slug}, f"/library/videos/{video_id}")}')
    page.locator(video_pictures.MARKER).wait_for(state='visible', timeout=PLAYER_READY_MS)
    page.wait_for_function(
        f'() => {{ const v = {video_pictures.PLAYER_JS}; return !!v && v.duration > 0; }}',
        timeout=PLAYER_READY_MS,
    )
    video_pictures.check_marker_follows_video(page, pictures, video_id)
    _drag_marker(page)
    video_pictures.take(page, pictures, video_id, 'drag')


def test_the_marker_follows_every_video_of_the_library(
    page: Any,
    live_url: str,
    live_library: dict[str, Any],
    screenshots_dir: Path | None,
    screenshot_run_dir: Path,
) -> None:
    limit = int(os.environ.get('OP_LIVE_VIDEO_LIMIT') or DEFAULT_LIMIT)
    videos = api_get(live_url, live_library, f'/library/videos?limit={limit}')['videos']
    if not videos:
        skip_unless_seeded(f'project {live_library["slug"]} has no video')
    pictures = screenshots_dir or screenshot_run_dir / 'video'
    failed: list[str] = []
    skipped: list[str] = []
    for video in videos:
        video_id = video['video_id']
        track = api_get(live_url, live_library, f'/library/videos/{video_id}/track')
        points = _route_points(track)
        if points == 0:
            skipped.append(f'{video_id}: no route ({track.get("state")})')
        elif points > MAX_ROUTE_POINTS:
            failed.append(f'{video_id}: route has {points} points, over {MAX_ROUTE_POINTS}')
        else:
            try:
                _check_one(page, live_url, live_library['slug'], video_id, pictures)
            except PlaywrightError as exc:
                failed.append(f'{video_id}: {type(exc).__name__}: {str(exc)[:200]}')
    print(f'video_on_map: {len(videos)} videos, {len(skipped)} without a route: {skipped}')
    assert failed == [], failed
