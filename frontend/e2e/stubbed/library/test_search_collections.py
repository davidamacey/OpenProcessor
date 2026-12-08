"""Search: the "Collections" section above the photos, with the served kind word, title and the
matching line of the note; each hit is a link; none draws nothing."""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, serve_library
from stub_places_search import search_tile, serve_search


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
HITS = [
    {
        'kind': 'trip',
        'kind_label': 'Trip',
        'collection_id': 'trip-1',
        'title': 'Lisbon 2024',
        'photo_count': 12,
        'cover_url': None,
        'snippet': 'Sunset at the miradouro with the whole family',
    },
    {
        'kind': 'memory',
        'kind_label': 'Memory',
        'collection_id': 'mem-1',
        'title': 'Summer by the sea',
        'photo_count': 12,
        'cover_url': None,
        'snippet': None,
    },
]


def _serve(stub, hits, photos=3):
    serve_library(stub)
    serve_search(stub)

    def search(_request, _m):
        return {
            'photos': [search_tile(i) for i in range(photos)],
            'total': photos,
            'total_capped': False,
            'total_unknown': False,
            'next_cursor': None,
            'query_echo': 'miradouro',
            'collections': hits,
        }

    stub.on('GET', r'/library/search$', search)


def _open(page, app_url, viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}/search?q=miradouro')


def test_collections_show_above_the_photos_as_served(stub, page, app_url):
    _serve(stub, HITS)
    _open(page, app_url)
    section = page.get_by_test_id('search-collections')
    expect(section).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(section.get_by_role('heading', name='Collections')).to_be_visible()
    rows = section.get_by_test_id('collection-hit')
    expect(rows).to_have_count(2)
    expect(rows.first).to_contain_text('Trip')
    expect(rows.first).to_contain_text('Lisbon 2024')
    expect(rows.first.get_by_test_id('collection-line')).to_have_text(HITS[0]['snippet'])
    expect(rows.nth(1).get_by_test_id('collection-line')).to_have_count(0)
    assert page.evaluate(
        "document.querySelector('[data-testid=search-collections]').compareDocumentPosition("
        "document.querySelector('[data-testid=search-results] [data-testid=search-echo]'))"
        ' & Node.DOCUMENT_POSITION_FOLLOWING'
    )
    stub.assert_fail_closed()


def test_a_hit_is_a_link_to_its_collection_reachable_by_keyboard(stub, page, app_url):
    _serve(stub, HITS)
    _open(page, app_url)
    first = page.get_by_test_id('collection-hit').first
    expect(first).to_have_attribute(
        'href', f'{LIBRARY_URL}/events/trip-1', timeout=ACTION_TIMEOUT_MS
    )
    first.focus()
    expect(first).to_be_focused()
    expect(page.get_by_test_id('collection-hit').nth(1)).to_have_attribute(
        'href', f'{LIBRARY_URL}/memories/mem-1'
    )
    stub.assert_fail_closed()


def test_without_collections_the_section_is_not_drawn(stub, page, app_url):
    _serve(stub, [])
    _open(page, app_url)
    expect(page.get_by_test_id('search-echo')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('search-collections')).to_have_count(0)
    stub.assert_fail_closed()


def test_collections_without_photos_still_show_above_the_empty_state(stub, page, app_url):
    _serve(stub, HITS, photos=0)
    _open(page, app_url, NARROW)
    expect(page.get_by_test_id('search-collections')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_text('No results match')).to_be_visible()
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0
    stub.assert_fail_closed()
