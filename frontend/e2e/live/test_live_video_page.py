"""Live tier (writes): a video page of the library project reaches a playable state.

Opening a video page makes the server prepare the version this browser can play (a remux or a
transcode, started by `POST .../library/videos/{id}/playback`). That is a write, so the read-only
route sweep does not open the page (`fixtures/live_routes.py` lists it as covered by this tier) and
this test does, with the plain `page` rather than the read-only `guarded_page`.

The first video of the library project, as served: the page starts its own preparation, and within a
bounded wait the player knows its length (`duration > 0`). Marked `writes`; run it by name:

    OP_CROPWRIGHT_LIVE_URL=... npm run test:live -- -m writes -k video_page
"""

from __future__ import annotations

from typing import Any

import pytest
from conftest import api_get, page_path, skip_unless_seeded
from fixtures import video_pictures


pytestmark = pytest.mark.writes

PLAYER_READY_MS = 90_000  # a transcode may have to start


def test_a_video_page_prepares_its_video_and_reaches_a_playable_state(
    page: Any, live_url: str, live_library: dict[str, Any]
) -> None:
    videos = api_get(live_url, live_library, '/library/videos?limit=1')['videos']
    if not videos:
        skip_unless_seeded(f'project {live_library["slug"]} has no video')
    image_id = videos[0]['image_id']
    page_errors: list[str] = []
    page.on('pageerror', lambda exc: page_errors.append(str(exc)))

    page.goto(
        f'{live_url}{page_path(live_library, f"/library/videos/{image_id}")}',
        wait_until='domcontentloaded',
    )
    page.wait_for_function(video_pictures.PLAYABLE_JS, timeout=PLAYER_READY_MS)

    assert page_errors == [], page_errors
