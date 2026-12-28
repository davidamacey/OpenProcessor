"""The tile-size slider of every grid: it makes the tiles bigger and smaller without remounting, keeps
the page small at the smallest size, asks for a stored rendition that is sharp at the tile's size (never
the original), and the size is the person's, served: it survives a reload. What a screen of tiles costs in
bytes is measured by hand with `scripts/bench/tile_size_perf.py`, not here."""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, serve_library
from stub_places_search import serve_search


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
# the timeline draws at most 600 tiles; a screen of the smallest size holds far fewer
MAX_TILES = 600
THUMBNAIL = re.compile(r'/images/[^/]+/thumbnail')


def _slider(page):
    return page.get_by_role('slider', name='Tile size')


def _patches(stub):
    return [
        body
        for (method, path, body) in stub.calls
        if method == 'PATCH' and path.endswith('/account/ui_preferences')
    ]


def _wait_for_patch(page, stub, expected: dict) -> None:
    """Waits until the stub has answered a PATCH of the preferences that ends in `expected`."""
    for _ in range(50):
        if _patches(stub) and _patches(stub)[-1] == expected:
            return
        page.wait_for_timeout(100)
    raise AssertionError(f'no PATCH ending in {expected}: {_patches(stub)}')


def _heights(page) -> list[float]:
    return page.evaluate(
        """() => [...document.querySelectorAll('[data-testid=photo-tile-box]')]
            .map(el => el.getBoundingClientRect().height)"""
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _record_thumbnails(page) -> list[str]:
    seen: list[str] = []
    page.on('request', lambda r: seen.append(r.url) if THUMBNAIL.search(r.url) else None)
    return seen


def _open_timeline(stub, page, app_url, viewport=DESKTOP):
    serve_library(stub, total=1_000, n_months=20)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)


def test_the_timeline_slider_changes_the_tiles_and_the_page_stays_small(stub, page, app_url):
    _open_timeline(stub, page, app_url)
    slider = _slider(page)
    expect(slider).to_have_value('2')
    middle = _mean(_heights(page))
    slider.focus()
    page.keyboard.press('Home')
    expect(slider).to_have_value('0')
    expect(slider).to_have_attribute('aria-valuetext', 'Smallest, 1 of 5')
    page.wait_for_function(
        """h => { const t = [...document.querySelectorAll('[data-testid=photo-tile-box]')];
           return t.length > 0 && t.reduce((a, e) => a + e.getBoundingClientRect().height, 0) / t.length < h }""",
        arg=middle * 0.8,
    )
    smallest = page.get_by_test_id('photo-tile').count()
    assert 0 < smallest <= MAX_TILES, smallest
    assert smallest < 1_000
    page.keyboard.press('End')
    expect(slider).to_have_value('4')
    page.wait_for_function(
        """h => { const t = [...document.querySelectorAll('[data-testid=photo-tile-box]')];
           return t.length > 0 && t.reduce((a, e) => a + e.getBoundingClientRect().height, 0) / t.length > h }""",
        arg=middle * 1.3,
    )
    assert page.get_by_test_id('photo-tile').count() < smallest


def test_the_size_is_the_persons_served_choice_and_survives_a_reload(stub, page, app_url):
    _open_timeline(stub, page, app_url)
    slider = _slider(page)
    slider.focus()
    page.keyboard.press('ArrowRight')
    page.keyboard.press('ArrowRight')
    expect(slider).to_have_value('4')
    _wait_for_patch(page, stub, {'tile_size': {'timeline': 4}})
    page.reload()
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    expect(_slider(page)).to_have_value('4')
    assert not page.evaluate('() => Object.keys(localStorage).some(k => /tile/i.test(k))')


def test_a_tile_offers_the_stored_renditions_and_never_asks_for_the_original(stub, page, app_url):
    seen = _record_thumbnails(page)
    _open_timeline(stub, page, app_url)
    page.wait_for_load_state('networkidle')
    imgs = page.locator('[data-testid=photo-tile] img')
    assert imgs.count() > 0
    for i in range(min(imgs.count(), 12)):
        srcset = imgs.nth(i).get_attribute('srcset')
        assert srcset, 'a tile with no srcset'
        entries = srcset.split(', ')
        assert len(entries) == 3
        assert all(re.fullmatch(r'\d+w', e.split()[1]) for e in entries)
        assert 'size=720' in entries[1] and 'size=1600' in entries[2]
        assert imgs.nth(i).get_attribute('sizes').endswith('px')
    assert seen
    for url in seen:
        query = parse_qs(urlparse(url).query)
        assert '/file' not in url and 'max_dim' not in query, url
        assert int(query.get('size', ['360'])[0]) <= 1600, url


def test_a_phone_draws_the_same_slider_and_a_bounded_page(stub, page, app_url):
    _open_timeline(stub, page, app_url, NARROW)
    slider = _slider(page)
    expect(slider).to_be_visible()
    slider.focus()
    page.keyboard.press('Home')
    expect(slider).to_have_value('0')
    page.wait_for_load_state('networkidle')
    # A count has no web-first upper bound, so the page polls it; an empty grid is not a bounded one.
    page.wait_for_function(
        """max => { const n = document.querySelectorAll('[data-testid=photo-tile]').length;
           return n > 0 && n <= max }""",
        arg=MAX_TILES,
    )
    assert page.evaluate('() => document.documentElement.scrollWidth <= window.innerWidth')


def test_the_search_slider_is_its_own_family_and_survives_a_reload(stub, page, app_url):
    serve_library(stub, total=1_000, n_months=20)
    serve_search(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/search?q=beach')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    slider = _slider(page)
    expect(slider).to_have_value('2')
    middle = _mean(_heights(page))
    slider.focus()
    page.keyboard.press('End')
    page.wait_for_function(
        """h => { const t = [...document.querySelectorAll('[data-testid=photo-tile-box]')];
           return t.length > 0 && t.reduce((a, e) => a + e.getBoundingClientRect().height, 0) / t.length > h }""",
        arg=middle * 1.3,
    )
    _wait_for_patch(page, stub, {'tile_size': {'search': 4}})
    page.reload()
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    expect(_slider(page)).to_have_value('4')


_TOP_PHOTO = """() => {
  let scroller = document.querySelector('[data-testid=photo-tile]');
  while (scroller && !/(auto|scroll)/.test(getComputedStyle(scroller).overflowY)) scroller = scroller.parentElement;
  const edge = scroller.getBoundingClientRect().top;
  const tiles = [...document.querySelectorAll('[data-testid=photo-tile]')]
    .map(el => ({ id: el.dataset.imageId, top: el.getBoundingClientRect().top, bottom: el.getBoundingClientRect().bottom }))
    .filter(t => t.bottom > edge + 1);
  tiles.sort((a, b) => a.top - b.top || a.id.localeCompare(b.id));
  return tiles[0] ? tiles[0].id : null;
}"""


def _top_photo_once_drawn(page) -> str:
    """The photo at the top, read once every month near the screen has its photos: a month just scrolled to
    is placeholder tiles until its page answers."""
    page.wait_for_function(
        f"""() => !document.querySelector('[data-testid=tile-placeholder]') && ({_TOP_PHOTO})() !== null"""
    )
    return page.evaluate(_TOP_PHOTO)


def _visible(page, image_id: str) -> bool:
    """The tile is below the top of its scroller and above the bottom of the window."""
    return page.evaluate(
        """id => { const el = document.querySelector(`[data-image-id="${id}"]`);
           if (!el) return false;
           let scroller = el;
           while (scroller && !/(auto|scroll)/.test(getComputedStyle(scroller).overflowY)) scroller = scroller.parentElement;
           const r = el.getBoundingClientRect();
           return r.bottom > scroller.getBoundingClientRect().top + 1 && r.top < window.innerHeight }""",
        image_id,
    )


def test_the_photo_at_the_top_stays_on_screen_when_the_timeline_tiles_change_size(
    stub, page, app_url
):
    _open_timeline(stub, page, app_url)
    grid = page.get_by_test_id('timeline-grid')
    page.evaluate('el => { el.scrollTop = 5200 }', grid.element_handle())
    before = _top_photo_once_drawn(page)
    slider = _slider(page)
    slider.focus()
    page.keyboard.press('Home')
    page.wait_for_timeout(600)
    assert _visible(page, before), f'{before} left the screen when the tiles got smaller'
    page.keyboard.press('End')
    page.wait_for_timeout(600)
    assert _visible(page, before), f'{before} left the screen when the tiles got larger'


def test_the_photo_at_the_top_stays_on_screen_when_search_tiles_change_size(stub, page, app_url):
    serve_library(stub, total=1_000, n_months=20)
    serve_search(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/search?q=beach')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    scroller = page.evaluate_handle(
        """() => { let el = document.querySelector('[data-testid=search-grid]');
           while (el && el.scrollHeight <= el.clientHeight + 1) el = el.parentElement; return el }"""
    )
    page.evaluate('el => { el.scrollTop = 2500 }', scroller)
    before = _top_photo_once_drawn(page)
    slider = _slider(page)
    slider.focus()
    page.keyboard.press('End')
    page.wait_for_timeout(900)
    assert _visible(page, before), f'{before} left the screen when the tiles got larger'
