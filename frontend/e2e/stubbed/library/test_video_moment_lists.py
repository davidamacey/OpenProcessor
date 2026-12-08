"""A video a list holds because of what is in it opens at that second: the Photos grid with a class or person
filter serves such a video with its moment, the tile shows the frame's time, and pressing it opens the viewer
with `?t=` (the one mechanism a search hit uses). A photo, and a video with no single moment, open as before.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import parse_qs, urlparse

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import Page, expect
from stub_data import LIBRARY_URL, photo_id, photos_page
from viewer_stub import serve_viewer


DESKTOP = {'width': 1440, 'height': 900}
SECOND = 42.0


def _moment() -> dict[str, Any]:
    return {
        't_s': SECOND,
        'time_words': '0:42',
        'start_s': 40.0,
        'end_s': 44.0,
        'why': 'object',
        'why_words': 'An object in the picture matches.',
        'frame': None,
    }


def _serve_videos(stub: Any) -> Any:
    """The Photos timeline whose first photo of a month is a video with a moment and whose second is a video
    listed by date (no moment); every other tile is a photo."""
    v = serve_viewer(stub, total=60, n_months=2)

    def photos(request: Any, _match: Any) -> Any:
        page = photos_page(v.lib, parse_qs(urlparse(request.url).query))
        shown = []
        for i, p in enumerate(page['photos']):
            video = i in (0, 1)
            shown.append(
                {
                    **p,
                    'media_kind': 'video' if video else 'photo',
                    'duration_s': 120.0 if video else None,
                    'duration_words': '2:00' if video else None,
                    'analysis_words': None,
                    'preview_url': None,
                    'motion_url': None,
                    'panorama': None,
                    'moment': _moment() if i == 0 else None,
                }
            )
        return {**page, 'photos': shown}

    stub.on('GET', r'/library/timeline/photos$', photos)
    return v


def test_a_video_found_by_what_is_in_it_shows_its_time_and_opens_there(stub, page: Page, app_url):
    v = _serve_videos(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}')
    key = v.lib.months[0].key
    found = page.locator(f'[data-testid="photo-tile"][data-image-id="{photo_id(key, 0)}"]')
    expect(found).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    # The moment's band lies over the tile, beside its button in the tile's box.
    expect(found.locator('xpath=..').get_by_test_id('tile-moment')).to_contain_text('0:42')

    by_date = page.locator(f'[data-testid="photo-tile"][data-image-id="{photo_id(key, 1)}"]')
    expect(by_date.locator('xpath=..').get_by_test_id('tile-moment')).to_have_count(0)

    found.click()
    expect(page).to_have_url(re.compile(r'[?&]t=42(&|$)'), timeout=ACTION_TIMEOUT_MS)


def test_a_video_with_no_single_moment_opens_without_a_time(stub, page: Page, app_url):
    v = _serve_videos(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}')
    key = v.lib.months[0].key
    by_date = page.locator(f'[data-testid="photo-tile"][data-image-id="{photo_id(key, 1)}"]')
    expect(by_date).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    by_date.click()
    expect(page).to_have_url(
        re.compile(rf'/photo/{re.escape(photo_id(key, 1))}(\?|$)'), timeout=ACTION_TIMEOUT_MS
    )
    assert 't=' not in page.url
