"""No scroll jump: a month above the screen that loads and replaces its estimated height moves
the scroll by the same amount, so the month on screen stays exactly where it is."""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from stub_data import LIBRARY_URL, serve_library


def test_a_jump_stays_put_while_the_months_above_load(stub, page, app_url):
    lib = serve_library(stub, total=20_000, n_months=40)
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.goto(f'{app_url}{LIBRARY_URL}')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    bar = page.get_by_test_id('timeline-scrubber')
    bar.focus()
    page.keyboard.press('PageDown')
    page.keyboard.press('PageDown')
    target = lib.months[24]
    heading = page.locator(f'[data-bucket="{target.key}"] h2')
    heading.wait_for(timeout=ACTION_TIMEOUT_MS)
    # The month above the target loads (its photos are read a screen and a half ahead).
    above = lib.months[23].key
    page.wait_for_load_state('networkidle')
    assert above in {q['bucket'][0] for q in lib.photo_requests}
    grid_top = page.get_by_test_id('timeline-grid').bounding_box()['y']
    section_top = page.locator(f'[data-bucket="{target.key}"]').bounding_box()['y']
    assert abs(section_top - grid_top) <= 1, (section_top, grid_top)
