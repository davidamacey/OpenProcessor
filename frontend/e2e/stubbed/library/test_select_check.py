"""The round select check keeps 3:1 against its own backing on a light photo (WCAG 2.2, 1.4.11):
the picture is forced near-white or yellow and the check's pixels are measured."""

from __future__ import annotations

import io

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from PIL import Image
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, serve_library


LIGHT_PHOTOS = ('#ffffff', '#ffe600', '#f4f1de')


def _luminance(rgb: tuple[int, int, int]) -> float:
    def channel(v: int) -> float:
        c = v / 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(v) for v in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _ratio(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize('photo', LIGHT_PHOTOS)
def test_the_unselected_check_ring_keeps_3_to_1_on_a_light_photo(stub, page, app_url, photo):
    serve_library(stub)
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.goto(f'{app_url}{LIBRARY_URL}')
    tile = page.get_by_test_id('photo-tile-box').first
    expect(tile).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.add_style_tag(
        content=f"""[data-testid=photo-tile] {{ background-image: none !important;
        background-color: {photo} !important; }}
        [data-testid=photo-tile] img {{ visibility: hidden; }}
        * {{ transition: none !important; }}"""
    )
    tile.hover()
    check = tile.get_by_test_id('photo-check')
    page.wait_for_function(
        "(el) => getComputedStyle(el).opacity === '1'", arg=check.element_handle()
    )
    box = check.locator('svg').bounding_box()
    margin = 3
    clip = {
        'x': box['x'] - margin,
        'y': box['y'],
        'width': box['width'] + 2 * margin,
        'height': box['height'],
    }
    shot = Image.open(io.BytesIO(page.screenshot(clip=clip))).convert('RGB')
    w, h = shot.size
    row = [shot.getpixel((x, h // 2)) for x in range(w)]
    ring = max(row, key=_luminance)
    # The disc is read against the picture around it and the ring against the disc.
    backing = row[w // 2]
    around = row[0]
    assert _ratio(ring, backing) >= 3.0, (photo, ring, backing)
    assert _ratio(backing, around) >= 3.0, (photo, backing, around)
