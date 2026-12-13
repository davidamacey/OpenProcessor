"""The Photos timeline: the library shell around it, months as sections laid out from the served
counts, a month's photos read only as it nears the screen, and never more than 600 tiles in the
page however far a 20,000-photo library is scrolled."""

from __future__ import annotations

import re

from fixtures.wire import library_model as model
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import wait_for_paint
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, photo_id, serve_library


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
MAX_TILES = 600


def _open(page, app_url, viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)


def _scroll_to(page, y):
    page.get_by_test_id('timeline-grid').evaluate('(el, y) => el.scrollTo(0, y)', y)


def test_the_library_opens_on_photos_with_its_sidebar(stub, page, app_url):
    lib = serve_library(stub)
    _open(page, app_url)
    expect(page.get_by_role('heading', level=1)).to_have_text('Photos')
    expect(page.get_by_text(f'{lib.total:,} photos').first).to_be_visible()
    nav = page.get_by_test_id('sidebar-nav')
    expect(nav.get_by_role('link', name='Photos')).to_have_attribute('aria-current', 'page')
    for path in ('albums/favourites', 'albums', 'people', 'trash', 'metadata'):
        expect(nav.locator(f'a[href="{LIBRARY_URL}/{path}"]')).to_be_visible()
    expect(page.get_by_test_id('primary-nav').get_by_role('link', name='Library')).to_be_visible()


def test_months_are_sections_and_only_near_months_load(stub, page, app_url):
    lib = serve_library(stub, total=20_000, n_months=40)
    _open(page, app_url)
    sections = page.get_by_test_id('timeline-section')
    expect(sections.first.get_by_role('heading', level=2)).to_contain_text(lib.months[0].label)
    asked = {q['bucket'][0] for q in lib.photo_requests}
    assert 0 < len(asked) < 10, asked


def test_never_more_than_600_tiles_while_scrolling_20000_photos(stub, page, app_url):
    lib = serve_library(stub, total=20_000, n_months=40)
    _open(page, app_url)
    height = page.get_by_test_id('timeline-grid').evaluate('el => el.scrollHeight')
    counts = []
    for step in range(21):
        _scroll_to(page, height * step / 20)
        wait_for_paint(page)
        counts.append(page.get_by_test_id('photo-tile').count())
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    assert max(counts) <= MAX_TILES, counts
    assert page.get_by_test_id('photo-tile').count() > 0
    # The end of the list: the last month (the scroll height settles as months load).
    page.wait_for_function(
        """key => {
            const el = document.querySelector('[data-testid=timeline-grid]');
            el.scrollTo(0, el.scrollHeight);
            return !!document.querySelector(`[data-bucket="${key}"] [data-testid=photo-tile]`);
        }""",
        arg=lib.months[-1].key,
        timeout=ACTION_TIMEOUT_MS,
    )
    assert page.get_by_test_id('photo-tile').count() <= MAX_TILES


def test_two_photos_side_by_side_at_430(stub, page, app_url):
    serve_library(stub)
    _open(page, app_url, NARROW)
    tops = page.get_by_test_id('photo-tile').evaluate_all(
        'els => els.slice(0, 6).map(e => Math.round(e.getBoundingClientRect().top))'
    )
    assert tops.count(tops[0]) in (2, 3), tops
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0


def test_an_address_that_is_no_screen_says_so_inside_the_library(stub, page, app_url):
    serve_library(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/no-such-page')
    expect(page.get_by_role('heading', level=1)).to_have_text('Page not found')
    expect(page.get_by_text('There is no library page here')).to_be_visible()
    expect(page.get_by_test_id('sidebar-nav')).to_be_visible()
    page.get_by_role('link', name='Back to the library').click()
    expect(page.get_by_role('heading', level=1)).to_have_text('Photos')


def test_an_empty_library_says_why_and_what_to_do(stub, page, app_url):
    serve_library(stub, total=0)
    # The empty library offers "Connect a phone", whose words are the served phone list's.
    stub.on('GET', r'/library/phone/devices(\?|$)', model('PhoneDevices', devices=[], total=0))
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}')
    expect(page.get_by_text('No photos yet')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('connect-phone-open')).to_be_visible()
    expect(page.get_by_role('link', name='Add photos')).to_be_visible()


def test_a_tile_shows_its_placeholder_and_served_badges(stub, page, app_url):
    lib = serve_library(stub)
    _open(page, app_url)
    first = page.locator(f'[data-image-id="{photo_id(lib.months[0].key, 0)}"]')
    expect(first).to_have_attribute('aria-label', re.compile(r'^Photo of '))
    assert 'data:image/png' in first.evaluate('el => el.style.backgroundImage')
    # Photo 0 is a favourite with the `location` badge; photo 1 has neither.
    box = page.locator('[data-testid=photo-tile-box]')
    first_box = box.filter(has=first)
    expect(first_box.locator('[data-badge=location]')).to_have_count(1)
    second = page.locator(f'[data-image-id="{photo_id(lib.months[0].key, 1)}"]')
    expect(box.filter(has=second).get_by_test_id('tile-badges')).to_be_hidden()


def test_a_class_filter_shows_as_a_chip_and_comes_off(stub, page, app_url):
    serve_library(stub)
    asked = []
    page.on(
        'request',
        lambda r: asked.append(r.url) if '/timeline/buckets' in r.url else None,
    )
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}?class=widget')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    assert 'class_name=widget' in asked[-1], asked
    chip = page.get_by_test_id('class-chip')
    expect(chip).to_have_text('Object: widget')
    with page.expect_request(lambda r: '/timeline/buckets' in r.url) as again:
        chip.get_by_test_id('filter-chip-remove').click()
    assert 'class_name' not in again.value.url, again.value.url
    expect(page).to_have_url(f'{app_url}{LIBRARY_URL}')
    expect(page.get_by_test_id('class-chip')).to_have_count(0)
