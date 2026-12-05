"""Favourite on the open photo changes a flag, not the pixels: the picture stays shown (it is not
fetched again, and a browser fires no second load for an unchanged address), the text layer the
person opened keeps selecting and copying, and a Live Photo still plays on hover."""

from __future__ import annotations

import pytest
from bundles_stub import motion_clip
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import expect_handled
from motion_plan_stub import serve_motion_plan
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError, expect
from stub_data import LIBRARY_PREFIX, LIBRARY_URL, photo_id
from viewer9_stub import serve_viewer9


DESKTOP = {'width': 1440, 'height': 900}
INDEX = 3  # the photo the stub gives the sign's text lines


def _open(stub, page, app_url, live):
    v = serve_viewer9(stub)
    if live:
        _serve_motion(stub, v)
    page.context.grant_permissions(['clipboard-read', 'clipboard-write'])
    page.set_viewport_size(DESKTOP)
    first = v.viewer.lib.months[0].key
    image_id = photo_id(first, INDEX)
    page.goto(f'{app_url}{LIBRARY_URL}/photo/{image_id}')
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    return v, image_id


def _serve_motion(stub, v):
    """The photo with text is a Live Photo too: its detail lists a motion file the route serves."""

    def detail(_request, match):
        image_id = match.group(1)
        d = v.viewer.detail(image_id)
        return {
            **d,
            'has_text_lines': bool(v.text.get(image_id)),
            'panorama': None,
            'motion': None,
            'hdr_kind': None,
            'hdr_label': None,
            'phone_hints': [],
            'files': [
                {
                    'role': 'motion',
                    'display_name': 'IMG_0003.MOV',
                    'path': f'{LIBRARY_PREFIX}/library/files/{image_id}/motion',
                }
            ],
        }

    stub.on('GET', r'/library/photos/([^/]+)$', detail)
    serve_motion_plan(stub)
    stub.on(
        'GET',
        r'/library/files/([^/]+)/motion$',
        lambda _request, _match: (200, motion_clip(), 'video/webm'),
    )


def _shown(page):
    """The picture is decoded and drawn, not faded out (the fade-in takes 150 ms)."""
    try:
        page.wait_for_function(
            """() => {
              const e = document.querySelector('[data-testid=viewer-image]');
              return !!e && e.complete && e.naturalWidth > 0 && getComputedStyle(e).opacity === '1';
            }""",
            timeout=ACTION_TIMEOUT_MS,
        )
    except PlaywrightTimeoutError:
        return False
    return True


def _favourite(page, v, image_id):
    with expect_handled(page, lambda r: r.method == 'POST' and 'annotations' in r.url):
        page.get_by_test_id('viewer-favourite').click()
    expect(page.get_by_test_id('viewer-favourite')).to_have_attribute('aria-pressed', 'true')
    assert image_id in v.viewer.favourite
    # A fade out starts from the opacity the picture had: let the 150 ms transition run its
    # course, or a picture that is going blank still reads as shown on the first frame.
    page.wait_for_timeout(400)


@pytest.mark.parametrize('live', [False, True], ids=['plain', 'live'])
def test_favourite_keeps_the_picture_and_the_text_layer(stub, page, app_url, live):
    v, image_id = _open(stub, page, app_url, live)
    page.get_by_test_id('viewer-text').click()
    expect(page.get_by_test_id('text-line').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert _shown(page)
    previews = []
    page.on('request', lambda r: previews.append(r.url) if r.url.endswith('/preview') else None)

    _favourite(page, v, image_id)

    expect(page.get_by_test_id('viewer-image')).to_be_visible()
    assert _shown(page), 'the picture went blank after the favorite'
    assert previews == [], 'the picture was fetched again for a flag'
    expect(page.get_by_test_id('viewer-text')).to_have_attribute('aria-pressed', 'true')
    page.get_by_test_id('text-line').nth(1).click(click_count=3)
    page.keyboard.press('Control+c')
    expect(page.get_by_text('Copied 1 line', exact=True)).to_be_visible()
    assert page.evaluate('navigator.clipboard.readText()').strip() == 'Lisboa, Portugal'
    stub.assert_fail_closed()


def test_a_live_photo_still_plays_on_hover_after_a_favourite(stub, page, app_url):
    v, image_id = _open(stub, page, app_url, live=True)
    _favourite(page, v, image_id)
    assert _shown(page)
    page.get_by_test_id('motion-player').hover()
    expect(page.get_by_test_id('motion-video')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    stub.assert_fail_closed()
