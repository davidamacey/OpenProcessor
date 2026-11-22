"""One loading skeleton for every photo grid (UX rule 5): while the photos load, the screen
shows month headings over rows of tiles of mixed widths, not uniform boxes."""

from __future__ import annotations

import pytest
from collections_stub import PORTUGAL_ID, serve_collections
from harness.constants import ACTION_TIMEOUT_MS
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
