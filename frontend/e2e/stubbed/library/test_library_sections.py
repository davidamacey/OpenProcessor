"""A library's header offers only the sections whose pages call routes a library may use, and a
link to any other section lands on the library home, not on a page of 409 `project_is_library`.

The fail-closed stub also proves the project shell asks a library for no workspace route: the
workspace `GET /map` is not served here, so a call to it would be recorded as unhandled and fail
the test at teardown. Set OP_E2E_SHOT_DIR=<dir> to save the navs at 1440 and 430 px.
"""

from __future__ import annotations

import re

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from harness.screens import shot
from playwright.sync_api import expect
from stub_data import LIBRARY_SLUG, LIBRARY_URL, serve_library


DESKTOP = {'width': 1600, 'height': 1000}
NARROW = {'width': 430, 'height': 900}
LIBRARY_HOME = f'/p/{LIBRARY_SLUG}/library'
LIBRARY_SECTIONS = ['library', 'ingest', 'models', 'settings']
WORKSPACE_SECTIONS = [
    'dashboard',
    'ingest',
    'classes',
    'identity_text',
    'workspace',
    'quality',
    'export',
    'train',
    'bakeoff',
    'models',
    'settings',
]


HREFS = 'els => els.map(e => e.getAttribute("href"))'


def _sections(page, nav_testid: str) -> list[str]:
    """The sections the nav links to, in order: the first path segment under `/p/<slug>/` of every
    link and, opening a menu at a time, of its items."""
    nav = page.get_by_test_id(nav_testid)
    hrefs: list[str] = []
    for item in nav.locator(':scope > a, :scope > div > button, :scope > button').all():
        if item.evaluate('e => e.tagName') == 'A':
            hrefs.append(item.get_attribute('href'))
            continue
        item.click()
        hrefs += page.get_by_role('menuitem').locator('visible=true').evaluate_all(HREFS)
        page.keyboard.press('Escape')
    return _section_names(hrefs)


def _section_names(hrefs: list[str]) -> list[str]:
    found: list[str] = []
    for href in hrefs:
        section = re.match(r'/p/[^/]+/([^/?#]+)', href).group(1)
        if section not in found:
            found.append(section)
    return found


def test_a_library_nav_shows_only_the_sections_it_may_use(stub, page, app_url):
    serve_library(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}')
    page.get_by_test_id('primary-nav').wait_for(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('photo-tile').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert _sections(page, 'primary-nav') == LIBRARY_SECTIONS
    shot(page, 'library-nav', widths=(1440, 430))


def test_a_library_drawer_lists_the_same_sections(stub, page, app_url):
    serve_library(stub)
    page.set_viewport_size(NARROW)
    page.goto(f'{app_url}{LIBRARY_URL}')
    page.get_by_test_id('nav-open').click()
    page.get_by_test_id('drawer-nav').wait_for(timeout=ACTION_TIMEOUT_MS)
    hrefs = page.get_by_test_id('drawer-nav').locator('a[href^="/p/"]').evaluate_all(HREFS)
    assert _section_names(hrefs) == LIBRARY_SECTIONS
    shot(page, 'library-drawer')


def test_a_workspace_nav_keeps_every_section(stub, page, app_url):
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
    stub.on('GET', r'/review/new_class_proposals/summary(\?|$)', {'total': 0, 'proposals': []})
    stub.on('GET', r'/test_holdout/stats(\?|$)', {'total': 0, 'by_class': []})
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}/p/default/classes')
    page.get_by_test_id('primary-nav').wait_for(timeout=ACTION_TIMEOUT_MS)
    assert _sections(page, 'primary-nav') == WORKSPACE_SECTIONS
    shot(page, 'workspace-nav', widths=(1440, 430))


@pytest.mark.parametrize(
    'path',
    ['workspace', 'workspace?view=clusters', 'dashboard', 'classes', 'export', 'train', 'images'],
)
def test_a_workspace_section_url_lands_a_library_on_its_home(stub, page, app_url, path):
    serve_library(stub)
    page.goto(f'{app_url}/p/{LIBRARY_SLUG}/{path}')
    page.wait_for_url(re.compile(rf'{re.escape(LIBRARY_HOME)}$'), timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('photo-tile').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_the_bare_project_url_opens_a_library_on_its_photos(stub, page, app_url):
    serve_library(stub)
    page.goto(f'{app_url}/p/{LIBRARY_SLUG}')
    page.wait_for_url(re.compile(rf'{re.escape(LIBRARY_HOME)}$'), timeout=ACTION_TIMEOUT_MS)


def test_a_library_address_no_screen_owns_marks_no_sidebar_entry_current(stub, page, app_url):
    # Every address under /library belongs to Photos by prefix; the not-found page is not Photos.
    serve_library(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_HOME}/nothing-here')
    expect(page.get_by_role('heading', level=1)).to_have_text(
        'Page not found', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('library-sidebar').locator('[aria-current=page]')).to_have_count(0)
    page.goto(f'{app_url}{LIBRARY_HOME}')
    expect(page.get_by_test_id('library-sidebar').locator('[aria-current=page]')).to_have_count(
        1, timeout=ACTION_TIMEOUT_MS
    )
