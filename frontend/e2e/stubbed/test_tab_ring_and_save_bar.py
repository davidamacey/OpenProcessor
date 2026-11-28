"""Two kit parts measured in a real browser on the text-on-objects screens: the tab focus ring stays inside its tab (the strip clips anything outside it), and the
save bar is exactly as wide as the content column, with its text padded inside.
"""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from test_identity_text import URL, serve


def _box(locator):
    box = locator.bounding_box()
    assert box is not None
    return box


def test_a_focused_tab_draws_its_ring_inside_the_strip(stub, page, app_url):
    serve(stub)
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.goto(f'{app_url}{URL}/privacy')
    tab = page.locator('[data-testid="tabs"] a[data-tab]').nth(1)
    expect(tab).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    tab.focus()
    page.keyboard.press('Shift+Tab')
    page.keyboard.press('Tab')
    style = tab.evaluate(
        'el => { const s = getComputedStyle(el); return [s.outlineStyle, s.outlineOffset, s.outlineWidth]; }'
    )
    assert style == ['solid', '-2px', '2px']
    strip, box = _box(page.get_by_test_id('tabs-strip')), _box(tab)
    assert box['y'] >= strip['y'] and box['y'] + box['height'] <= strip['y'] + strip['height']


def test_the_save_bar_is_as_wide_as_the_content_column_and_pads_its_text(stub, page, app_url):
    serve(stub)
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.goto(f'{app_url}{URL}/privacy')
    bar = page.get_by_test_id('save-bar')
    expect(bar).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    column = page.locator('[data-page-width]').first.evaluate(
        """el => { const r = el.getBoundingClientRect(), s = getComputedStyle(el);
          return [r.left + parseFloat(s.paddingLeft), r.right - parseFloat(s.paddingRight)]; }"""
    )
    box = _box(bar)
    assert abs(box['x'] - column[0]) <= 1 and abs(box['x'] + box['width'] - column[1]) <= 1
    text = _box(bar.get_by_role('status'))
    assert text['x'] - box['x'] >= 12
