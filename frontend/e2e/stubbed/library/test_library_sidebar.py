"""The library sidebar's order and its collapsible groups: what a person looks at first (photos,
then memories, events and collections) is on top, utilities and the server last; a collapsed group
stays collapsed for the tab; the group holding the current page never hides it. Set
OP_E2E_SHOT_DIR=<dir> to save the sidebar at 1440 and 430 px."""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from harness.screens import shot
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, serve_library


DESKTOP = {'width': 1440, 'height': 1000}
NARROW = {'width': 430, 'height': 900}
HEADINGS = ['Library', 'Collections', 'Create', 'Curate', 'Utilities', 'Server']


def _open(page, app_url, viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}')
    expect(page.get_by_test_id('photo-tile').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_the_groups_run_from_the_library_and_collections_down_to_the_server(stub, page, app_url):
    serve_library(stub)
    _open(page, app_url)
    toggles = page.get_by_test_id('sidebar-nav').get_by_test_id('sidebar-group-toggle')
    expect(toggles).to_have_text(HEADINGS)
    shot(page, 'sidebar-desktop', height=1400)
    links = page.get_by_test_id('sidebar-nav').get_by_role('link').all_inner_texts()
    names = [t.split('\n')[0].strip() for t in links]
    assert names.index('Memories') < names.index('Duplicates') < names.index('Health')
    assert names.index('Albums') < names.index('Trash')
    assert names[:3] == ['Photos', 'Favorites', 'Recently added']


def test_a_collapsed_group_stays_collapsed_and_the_current_one_never_hides(stub, page, app_url):
    serve_library(stub)
    _open(page, app_url)
    nav = page.get_by_test_id('sidebar-nav')
    nav.get_by_role('button', name='Utilities').click()
    expect(nav.get_by_role('link', name='Trash')).to_have_count(0)
    expect(nav.get_by_role('button', name='Utilities')).to_have_attribute('aria-expanded', 'false')
    page.reload()
    expect(nav.get_by_role('button', name='Utilities')).to_have_attribute(
        'aria-expanded', 'false', timeout=ACTION_TIMEOUT_MS
    )
    nav.get_by_role('button', name='Collections').click()
    expect(nav.get_by_role('link', name='Albums')).to_have_count(0)
    # The photos entry's group is open and stays so even when asked to collapse.
    nav.get_by_role('button', name='Library').click()
    expect(nav.get_by_role('link', name='Photos')).to_have_attribute('aria-current', 'page')


def test_the_phone_menu_lists_every_group_in_order(stub, page, app_url):
    serve_library(stub)
    _open(page, app_url, NARROW)
    select = page.get_by_test_id('sidebar-select')
    labels = select.locator('optgroup').evaluate_all('els => els.map(e => e.label)')
    assert labels == HEADINGS
    shot(page, 'sidebar-phone')
    select.focus()
    shot(page, 'sidebar-phone-focused')
