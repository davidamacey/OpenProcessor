"""A 360 photo opens as a sphere to look around in; any other photo opens flat as before."""

from __future__ import annotations

import struct
import zlib

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, photo_id
from viewer9_stub import serve_viewer9


def sky_png(width: int = 512, height: int = 256) -> bytes:
    """An equirectangular picture (twice as wide as high) with a left-to-right colour ramp, so
    turning the view changes what the canvas shows. Drawn here: WebGL cannot take an SVG as a texture."""
    rows = b''.join(
        b'\x00' + b''.join(bytes((x * 255 // width, y * 255 // height, 160)) for x in range(width))
        for y in range(height)
    )

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack('>I', len(data)) + body + struct.pack('>I', zlib.crc32(body))

    header = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    return (
        b'\x89PNG\r\n\x1a\n'
        + chunk(b'IHDR', header)
        + chunk(b'IDAT', zlib.compress(rows))
        + chunk(b'IEND', b'')
    )


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}


def _open(stub, page, app_url, index, *, flagged, viewport=DESKTOP, picture=None):
    v = serve_viewer9(stub)
    first = v.viewer.lib.months[0].key
    if flagged:
        v.panorama.add(photo_id(first, index))
        if picture is None:
            stub.on(
                'GET',
                r'/library/photos/([^/]+)/preview$',
                lambda _request, _match: (200, sky_png(), 'image/png'),
            )
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}/photo/{photo_id(first, index)}')
    return v


def test_a_360_photo_opens_as_a_sphere_with_its_controls(stub, page, app_url):
    _open(stub, page, app_url, 3, flagged=True)
    sphere = page.get_by_test_id('viewer-panorama')
    expect(sphere).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(sphere.locator('canvas')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('viewer-image')).to_have_count(0)
    box = sphere.bounding_box()
    stage = page.get_by_test_id('viewer-stage').bounding_box()
    assert box['width'] > stage['width'] * 0.9
    assert box['height'] > stage['height'] * 0.9
    stub.assert_fail_closed()


def test_the_toolbar_leaves_out_what_does_nothing_on_a_sphere(stub, page, app_url):
    _open(stub, page, app_url, 3, flagged=True)
    expect(page.get_by_test_id('viewer-panorama')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('viewer-favourite')).to_be_visible()
    for gone in ('viewer-zoom', 'viewer-faces', 'viewer-draw-face', 'viewer-text'):
        expect(page.get_by_test_id(gone)).to_have_count(0)
    expect(page.get_by_role('group', name='Zoom')).to_have_count(0)
    page.keyboard.press('ArrowRight')
    # the next photo is flat: its toolbar is whole again
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('viewer-zoom')).to_have_text('100%')
    expect(page.get_by_test_id('viewer-faces')).to_be_visible()
    stub.assert_fail_closed()


def test_the_more_menu_of_a_sphere_has_no_zoom_acts(stub, page, app_url):
    _open(stub, page, app_url, 3, flagged=True, viewport=NARROW)
    expect(page.get_by_test_id('viewer-panorama')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('viewer-more').click()
    expect(page.get_by_role('menuitem', name='Mark as pick')).to_be_visible()
    for gone in ('Zoom in', 'Zoom out', 'Add a face', 'Select text'):
        expect(page.get_by_role('menuitem', name=gone)).to_have_count(0)
    stub.assert_fail_closed()


def test_a_picture_that_cannot_be_a_sphere_gets_its_toolbar_back(stub, page, app_url):
    _open(stub, page, app_url, 3, flagged=True, picture='svg')
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('viewer-zoom')).to_have_text('100%')


def test_dragging_turns_the_view_and_the_next_photo_is_flat_again(stub, page, app_url):
    _open(stub, page, app_url, 3, flagged=True)
    canvas = page.get_by_test_id('viewer-panorama').locator('canvas')
    expect(canvas).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    before = canvas.screenshot()
    c = canvas.bounding_box()
    page.mouse.move(c['x'] + c['width'] / 2, c['y'] + c['height'] / 2)
    page.mouse.down()
    page.mouse.move(c['x'] + c['width'] / 2 + 200, c['y'] + c['height'] / 2, steps=8)
    page.mouse.up()
    page.wait_for_timeout(300)
    assert canvas.screenshot() != before
    page.keyboard.press('ArrowRight')
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('viewer-panorama')).to_have_count(0)
    stub.assert_fail_closed()


def test_a_photo_that_is_not_a_360_photo_opens_flat(stub, page, app_url):
    _open(stub, page, app_url, 3, flagged=False)
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('viewer-panorama')).to_have_count(0)
    stub.assert_fail_closed()


def test_the_sphere_fits_a_phone(stub, page, app_url):
    _open(stub, page, app_url, 3, flagged=True, viewport=NARROW)
    sphere = page.get_by_test_id('viewer-panorama')
    expect(sphere.locator('canvas')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert page.evaluate('document.documentElement.scrollWidth') <= NARROW['width']
    stub.assert_fail_closed()


def test_a_picture_that_cannot_be_a_sphere_is_shown_flat(stub, page, app_url):
    # the stub's own preview is an SVG, which WebGL cannot take as a texture
    _open(stub, page, app_url, 3, flagged=True, picture='svg')
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('viewer-panorama')).to_have_count(0)
