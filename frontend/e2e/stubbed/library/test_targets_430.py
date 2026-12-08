"""Pointer targets at 430 px: every button, select, segment, menu item and photo check of the
library screens is at least 44 px high (UX rule 7.3), and the sidebar select has a visible
label (3.2). The shared control classes carry the rule, so the views here cover the kinds of
control: buttons and icon buttons (timeline empty and failed, the photo info), segments and
selects (places, people), menu items (the photo's More menu) and the photo check (timeline)."""

from __future__ import annotations

import pytest
from collections_stub import serve_collections
from harness.constants import ACTION_TIMEOUT_MS
from people_stub import serve_people
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, photo_id, serve_library
from stub_places_search import hold, serve_map, serve_places, serve_search
from viewer_stub import serve_viewer


NARROW = {'width': 430, 'height': 900}
TARGETS = '.btn, .btn-sm, select, [role=radio], [role=menuitem], [data-testid=photo-check]'
MIN_HEIGHT = 43.5

SHORT = """([sel, min]) => [...document.querySelectorAll(sel)]
  .filter((e) => {
    const r = e.getBoundingClientRect();
    return r.width > 0 && r.height > 0 && getComputedStyle(e).visibility !== 'hidden';
  })
  .map((e) => ({
    tag: e.tagName.toLowerCase(),
    name: e.getAttribute('aria-label') || e.getAttribute('data-testid')
      || e.textContent.trim().slice(0, 30),
    height: Math.round(e.getBoundingClientRect().height * 10) / 10,
  }))
  .filter((x) => x.height < min)"""


def _timeline(stub):
    serve_library(stub)
    return LIBRARY_URL, 'photo-tile', None


def _timeline_empty(stub):
    serve_library(stub, total=0)
    return LIBRARY_URL, 'empty-state', None


def _timeline_failed(stub):
    serve_library(stub)
    stub.on(
        'GET', r'/library/timeline/buckets$', (500, {'detail': 'The photos could not be read.'})
    )
    return LIBRARY_URL, 'error-state', None


def _people(stub):
    serve_people(stub)
    return f'{LIBRARY_URL}/people', 'person-tile', None


def _places(stub):
    serve_library(stub)
    serve_places(stub)
    serve_search(stub)
    serve_map(stub)
    return f'{LIBRARY_URL}/places', 'places-grid', None


def _smart_album_new(stub):
    serve_collections(stub)
    return f'{LIBRARY_URL}/smart-albums/new', 'smart-album-editor', None


def _photo_info(stub):
    v = serve_viewer(stub)
    path = f'{LIBRARY_URL}/photo/{photo_id(v.lib.months[0].key, 3)}'

    def reveal(page):
        page.get_by_test_id('viewer-info-toggle').click()
        expect(page.get_by_test_id('info-time')).to_be_visible()

    return path, 'viewer-image', reveal


def _photo_more(stub):
    path, ready, _ = _photo_info(stub)

    def reveal(page):
        page.get_by_test_id('viewer-more').click()
        expect(page.get_by_role('menuitem').first).to_be_visible()

    return path, ready, reveal


VIEWS = {
    'timeline': _timeline,
    'timeline-empty': _timeline_empty,
    'timeline-failed': _timeline_failed,
    'people': _people,
    'places': _places,
    'smart-album-new': _smart_album_new,
    'photo-info': _photo_info,
    'photo-more-menu': _photo_more,
}


@pytest.mark.parametrize('view', list(VIEWS))
def test_every_target_is_44px_high_at_430(stub, page, app_url, view):
    path, ready, reveal = VIEWS[view](stub)
    page.set_viewport_size(NARROW)
    page.goto(f'{app_url}{path}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    if reveal is not None:
        reveal(page)
    page.wait_for_load_state('networkidle')
    assert page.locator(TARGETS).count() > 0
    assert page.evaluate(SHORT, [TARGETS, MIN_HEIGHT]) == []


def test_the_sidebar_select_has_a_visible_label_and_44px(stub, page, app_url):
    _timeline(stub)
    page.set_viewport_size(NARROW)
    page.goto(f'{app_url}{LIBRARY_URL}')
    select = page.get_by_test_id('sidebar-select')
    expect(select).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    label = page.locator('label[for]', has_text='Library section')
    expect(label).to_be_visible()
    assert label.get_attribute('for') == select.get_attribute('id')
    assert select.bounding_box()['height'] >= 44
    expect(select.locator('optgroup').first).to_be_attached()


def test_the_section_select_takes_one_row_of_a_phone_screen(stub, page, app_url):
    # the aside stays above the grid's own scroller, so it is pinned: one 44 px row with its label
    # beside the select, not a label above it
    _timeline(stub)
    page.set_viewport_size(NARROW)
    page.goto(f'{app_url}{LIBRARY_URL}')
    select = page.get_by_test_id('sidebar-select')
    expect(select).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    aside = page.get_by_test_id('library-sidebar').bounding_box()
    assert aside['height'] <= 62, aside
    label = page.locator('label[for]', has_text='Library section').bounding_box()
    assert abs(label['y'] - select.bounding_box()['y']) < 30


def test_a_held_timeline_shows_no_targets_it_cannot_serve(stub, page, app_url):
    """Loading keeps the same rule: the skeleton has no control under 44 px."""
    serve_library(stub)
    hold(stub, r'/library/timeline/buckets$', fail=False)
    page.set_viewport_size(NARROW)
    page.goto(f'{app_url}{LIBRARY_URL}')
    expect(page.get_by_test_id('timeline-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert page.evaluate(SHORT, [TARGETS, MIN_HEIGHT]) == []


# The shell's and the people screens' own targets: the About button, the project switcher, the
# person's tabs and the review's "Open the photo" link.
CHROME = (
    '[aria-label^="About "], [data-testid=project-switcher-trigger], [data-tab], '
    '[data-testid=review-open-photo]'
)


@pytest.mark.parametrize('where', ['person', 'review'])
def test_the_shell_and_person_targets_are_44px_high_at_430(stub, page, app_url, where):
    data = serve_people(stub)
    ana = data.person('Ana').id
    path = f'{LIBRARY_URL}/people/{ana}' + ('/review' if where == 'review' else '')
    page.set_viewport_size(NARROW)
    page.goto(f'{app_url}{path}')
    ready = 'review-open-photo' if where == 'review' else 'tabs'
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.wait_for_load_state('networkidle')
    assert page.locator(CHROME).count() >= 3
    assert page.evaluate(SHORT, [CHROME, MIN_HEIGHT]) == []
    for about in page.locator('[aria-label^="About "]').all():
        assert about.bounding_box()['width'] >= 43.5
