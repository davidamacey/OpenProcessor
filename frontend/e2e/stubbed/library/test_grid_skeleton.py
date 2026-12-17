"""One loading skeleton for every photo grid (UX rule 5): while the photos load, the screen
shows month headings over rows of tiles of mixed widths, not uniform boxes."""

from __future__ import annotations

import pytest
from collections_stub import PORTUGAL_ID, serve_collections, serve_duplicates
from harness.constants import ACTION_TIMEOUT_MS
from held_library_reads import HeldReads
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, serve_library
from stub_places_search import hold, serve_search


def _timeline(stub):
    serve_library(stub)
    hold(stub, r'/library/timeline/buckets$', fail=False)
    return LIBRARY_URL, 'timeline-loading'


def _album(stub):
    serve_collections(stub)
    hold(stub, r'/library/timeline/buckets$', fail=False)
    return f'{LIBRARY_URL}/albums/{PORTUGAL_ID}', 'timeline-loading'


def _search(stub):
    serve_library(stub)
    serve_search(stub)
    hold(stub, r'/library/search$', fail=False)
    return f'{LIBRARY_URL}/search?q=beach', 'search-loading'


@pytest.mark.parametrize('width', [1440, 430])
@pytest.mark.parametrize('route', [_timeline, _album, _search])
def test_a_loading_grid_shows_the_month_layout(stub, page, app_url, route, width):
    path, loading = route(stub)
    page.set_viewport_size({'width': width, 'height': 900})
    page.goto(f'{app_url}{path}')
    holder = page.get_by_test_id(loading)
    expect(holder).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(holder.get_by_test_id('grid-skeleton-heading').first).to_be_visible()
    first_row = holder.get_by_test_id('grid-skeleton-row').first
    widths = first_row.locator('> div').evaluate_all(
        '(tiles) => tiles.map((t) => Math.round(t.getBoundingClientRect().width))'
    )
    assert len(set(widths)) > 1, widths
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0


def _top(page, test_id):
    return page.get_by_test_id(test_id).first.evaluate(
        '(el) => Math.round(el.getBoundingClientRect().top)'
    )


@pytest.mark.parametrize('width', [1440, 430])
@pytest.mark.parametrize(
    ('path', 'pattern', 'loading', 'ready', 'serve'),
    [
        ('trash', r'/library/trash(\?|$)', 'trash-loading', 'trash-grid', serve_collections),
        (
            'duplicates',
            r'/near_duplicates/groups(\?|$)',
            'duplicates-loading',
            'duplicate-groups',
            serve_duplicates,
        ),
    ],
)
def test_the_trash_and_duplicates_skeleton_starts_where_the_real_grid_does(
    stub, page, app_url, width, path, pattern, loading, ready, serve
):
    serve(stub)
    held = HeldReads(stub, pattern)
    page.set_viewport_size({'width': width, 'height': 900})
    page.goto(f'{app_url}{LIBRARY_URL}/{path}')
    expect(page.get_by_test_id(loading)).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    skeleton = page.get_by_test_id(loading).get_by_test_id('grid-skeleton-tile').first
    expect(skeleton).to_be_visible()
    skeleton_top = _top(page, 'grid-skeleton-tile')
    tile = skeleton.bounding_box()
    if path == 'trash':
        square = page.get_by_test_id(loading).locator('li > div').first.bounding_box()
        assert abs(square['width'] - square['height']) <= 1, square
    assert tile['width'] > 0
    held.release()
    expect(page.get_by_test_id(ready)).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert abs(_top(page, ready) - skeleton_top) <= 4, (skeleton_top, _top(page, ready))
