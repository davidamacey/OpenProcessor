"""Focus and the select check without a mouse: the check shows when focus is inside the tile
(UX rule 7.4), the unselected ring keeps 3:1 on a light picture (6.4), and the Empty trash
dialog gives focus back to its button (7.2)."""

from __future__ import annotations

from collections_stub import serve_collections
from harness.constants import ACTION_TIMEOUT_MS
from people_stub import serve_people
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, serve_library
from stub_places_search import serve_search


DESKTOP = {'width': 1440, 'height': 900}
RING_ON_BACKING = """(sel) => {
  const icon = document.querySelector(sel);
  const px = (css) => {
    const c = document.createElement('canvas');
    c.width = c.height = 1;
    const x = c.getContext('2d', { willReadFrequently: true });
    x.fillStyle = css;
    x.fillRect(0, 0, 1, 1);
    const d = x.getImageData(0, 0, 1, 1).data;
    return [d[0], d[1], d[2], d[3] / 255];
  };
  const bg = px(getComputedStyle(icon).backgroundColor);
  const alpha = bg[3];
  // The darkest and lightest picture under the backing: a white picture is the worst case.
  const under = 255;
  const channel = (c) => {
    const v = c / 255;
    return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
  };
  const lum = (r, g, b) => 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b);
  const mixed = bg.slice(0, 3).map((c) => c * alpha + under * (1 - alpha));
  const ring = lum(255, 255, 255);
  const back = lum(...mixed);
  return (ring + 0.05) / (back + 0.05);
}"""


def test_a_search_tile_shows_its_check_when_focus_is_inside_it(stub, page, app_url):
    serve_library(stub)
    serve_search(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/search?q=beach')
    tile = page.get_by_test_id('photo-tile').first
    expect(tile).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    check = page.get_by_test_id('photo-check').first
    assert float(check.evaluate('(el) => getComputedStyle(el).opacity')) == 0
    tile.focus()
    page.wait_for_function(
        "() => getComputedStyle(document.querySelector('[data-testid=photo-check]')).opacity === '1'",
        timeout=ACTION_TIMEOUT_MS,
    )


def test_the_unselected_ring_keeps_3_to_1_on_a_white_picture(stub, page, app_url):
    serve_library(stub)
    serve_search(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/search?q=beach')
    expect(page.get_by_test_id('photo-check').first).to_be_attached(timeout=ACTION_TIMEOUT_MS)
    ratio = page.evaluate(RING_ON_BACKING, '[data-testid=photo-check] svg')
    assert ratio >= 3, ratio
    data = serve_people(stub)
    page.goto(f'{app_url}{LIBRARY_URL}/people/{data.person("Ana").id}?tab=faces')
    expect(page.get_by_test_id('face-tile').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    # The check's own icon: the tile's first svg is the person glyph under the picture, which has
    # no backing and shows until the thumbnail loads.
    ratio = page.evaluate(RING_ON_BACKING, '[data-testid=face-check] svg')
    assert ratio >= 3, ratio
    page.goto(f'{app_url}{LIBRARY_URL}/people')
    expect(page.get_by_test_id('person-check').first).to_be_attached(timeout=ACTION_TIMEOUT_MS)
    ratio = page.evaluate(RING_ON_BACKING, '[data-testid=person-check] svg')
    assert ratio >= 3, ratio


def test_the_empty_trash_dialog_gives_focus_back_on_escape_and_on_cancel(stub, page, app_url):
    serve_collections(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/trash')
    button = page.get_by_test_id('empty-trash')
    expect(button).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    for close in ('escape', 'cancel'):
        button.click()
        dialog = page.get_by_role('dialog', name='Empty the trash?')
        expect(dialog).to_be_visible()
        if close == 'escape':
            page.keyboard.press('Escape')
        else:
            dialog.get_by_role('button', name='Cancel').click()
        expect(dialog).to_have_count(0)
        expect(button).to_be_focused()
