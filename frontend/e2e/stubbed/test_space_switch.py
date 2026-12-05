"""The top bar's space switch: a "Library | Workspace" radio group beside the project switcher.

- choosing the other space opens the only project of that kind, the one used last in this tab,
  the project switcher on that kind (several), or the create flow (none)
- the switch works from the keyboard (radio group arrows) and in the mobile drawer
- the project switcher is two labelled groups and its button names the kind
Set OP_E2E_SHOT_DIR=<dir> to save full-page screenshots at 1440 and 430 px.
"""

from __future__ import annotations

import re
from typing import Any

from fixtures.wire import project, projects_response
from harness.constants import ACTION_TIMEOUT_MS
from harness.screens import shot
from library.stub_data import LIBRARY_SLUG, serve_library
from playwright.sync_api import expect
from test_gallery_view import serve as serve_gallery


WIDTHS = (1440, 430)
API = '/curation'
WORKSPACE_URL = '/p/default/workspace?view=gallery'


def _serve_dashboard(stub: Any) -> None:
    """The reads a workspace's dashboard makes on landing: a test that ends on `/dashboard` must
    answer them, or the ones that arrive before the page closes are unhandled and fail the test."""
    stub.on('GET', r'/stats/classes(\?|$)', {'classes': []})
    stub.on(
        'GET',
        r'/stats/dataset(\?|$)',
        {'total_crops': 0, 'validated': 0, 'test_holdout': 0, 'by_source': {}},
    )
    stub.on(
        'GET', r'/test_holdout/stats(\?|$)', {'total': 0, 'by_class': [], 'min_test_per_class': 5}
    )
    stub.on('GET', r'/crops(\?|$)', {'total': 0, 'next_cursor': None, 'limit': 60, 'crops': []})


def _serve(stub: Any, libraries: tuple[str, ...] = (LIBRARY_SLUG,)) -> None:
    serve_gallery(stub, [])
    _serve_dashboard(stub)
    # the last handler that matches answers: the library's own reads come first, then the list
    serve_library(stub)
    rows = [
        project(API, 'default', is_default=True, deletable=False),
        project(API, 'cars', display_name='Cars'),
    ]
    rows += [project(API, s, display_name=s.capitalize(), kind='library') for s in libraries]
    stub.on('GET', rf'^{re.escape(API)}/projects$', projects_response(API, rows))


def _radio(page: Any, name: str) -> Any:
    return page.get_by_test_id('space-switch-bar').get_by_role('radio', name=name)


def _open_workspace(stub, page, app_url, libraries=(LIBRARY_SLUG,)):
    _serve(stub, libraries)
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.goto(f'{app_url}{WORKSPACE_URL}')
    expect(page.get_by_test_id('space-switch-bar')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_the_switch_names_the_current_space_and_the_kind_chip_agrees(stub, page, app_url):
    _open_workspace(stub, page, app_url)
    expect(_radio(page, 'Workspace')).to_be_checked()
    expect(_radio(page, 'Library')).not_to_be_checked()
    expect(page.get_by_test_id('project-switcher-trigger')).to_have_attribute(
        'aria-label', re.compile(r'^Workspace ')
    )
    shot(page, 'space-switch-workspace', widths=WIDTHS)


BAR_GEOMETRY = """() => {
  const q = (id) => document.querySelector(`[data-testid="${id}"]`);
  const header = document.querySelector('header');
  const trigger = q('project-switcher-trigger');
  const sw = q('space-switch-bar').getBoundingClientRect();
  const tr = trigger.getBoundingClientRect();
  return {
    overflow: header.scrollWidth - header.clientWidth,
    cutOff: trigger.scrollWidth - trigger.clientWidth,
    switchToSwitcher: tr.left - sw.right,
    switcherToNav: q('primary-nav').getBoundingClientRect().left - tr.right,
  };
}"""


def test_the_bar_neither_overflows_nor_overlaps_at_every_desktop_nav_width(stub, page, app_url):
    _serve(stub)
    for width in (768, 900, 1024, 1280):
        for url in (WORKSPACE_URL, f'/p/{LIBRARY_SLUG}/library'):
            page.set_viewport_size({'width': width, 'height': 900})
            page.goto(f'{app_url}{url}')
            expect(page.get_by_test_id('space-switch-bar')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
            expect(page.get_by_test_id('primary-nav')).to_be_visible()
            geo = page.evaluate(BAR_GEOMETRY)
            where = f'at {width}px on {url}: {geo}'
            assert geo['overflow'] <= 0, f'the top bar overflows {where}'
            assert geo['cutOff'] <= 0, f'the project switcher is cut off {where}'
            assert geo['switchToSwitcher'] >= 0, f'the switches overlap {where}'
            assert geo['switcherToNav'] >= 0, f'the switcher overlaps the nav {where}'
            if url == WORKSPACE_URL:
                shot(page, f'space-switch-bar-{width}')


def test_the_only_library_opens_straight_and_workspace_returns_to_the_last_one(stub, page, app_url):
    _open_workspace(stub, page, app_url)
    _radio(page, 'Library').click()
    page.wait_for_url(re.compile(rf'/p/{LIBRARY_SLUG}/library'), timeout=ACTION_TIMEOUT_MS)
    expect(_radio(page, 'Library')).to_be_checked(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('project-switcher-trigger')).to_have_attribute(
        'aria-label', re.compile(r'^Library ')
    )
    shot(page, 'space-switch-library', widths=WIDTHS)
    page.set_viewport_size({'width': 1440, 'height': 900})
    # back to the workspace this tab used last: `default`, not the other workspace `cars`
    _radio(page, 'Workspace').click()
    page.wait_for_url(re.compile(r'/p/default/dashboard'), timeout=ACTION_TIMEOUT_MS)


def test_several_libraries_open_the_project_switcher_on_libraries_only(stub, page, app_url):
    _open_workspace(stub, page, app_url, libraries=(LIBRARY_SLUG, 'family'))
    _radio(page, 'Library').click()
    menu = page.get_by_test_id('project-switcher-menu')
    expect(menu).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_role('group', name='Photo libraries')).to_be_visible()
    expect(page.get_by_role('group', name='Workspaces')).to_have_count(0)
    expect(menu.get_by_role('option')).to_have_count(2)
    shot(page, 'space-switch-picker-libraries', widths=WIDTHS)
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.get_by_test_id('project-switcher-show-all').click()
    expect(page.get_by_role('group', name='Workspaces')).to_be_visible()
    shot(page, 'space-switch-picker-all', widths=WIDTHS)


def test_picking_a_workspace_from_a_library_lands_on_the_workspace_home(stub, page, app_url):
    _serve(stub)
    stub.on(
        'GET',
        rf'^{re.escape(API)}/projects$',
        projects_response(
            API,
            [
                project(API, 'default', is_default=True, deletable=False),
                project(API, 'cars', display_name='Cars'),
                project(API, 'trucks', display_name='Trucks'),
                project(API, LIBRARY_SLUG, display_name='Photos', kind='library'),
            ],
        ),
    )
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.goto(f'{app_url}/p/{LIBRARY_SLUG}/library')
    expect(page.get_by_test_id('space-switch-bar')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    _radio(page, 'Workspace').click()
    expect(page.get_by_test_id('project-switcher-menu')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('project-option-cars').click()
    page.wait_for_url(re.compile(r'/p/cars/dashboard'), timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_role('heading', name='Dashboard')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_text('This project is not a photo library')).to_have_count(0)


def test_no_library_routes_to_the_create_flow_on_a_photo_library(stub, page, app_url):
    _open_workspace(stub, page, app_url, libraries=())
    _radio(page, 'Library').click()
    page.wait_for_url(re.compile(r'/projects\?create=library'), timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('create-project-dialog')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(
        page.get_by_test_id('create-project-kind').get_by_role('radio', name='Photo library')
    ).to_be_checked()


def test_closing_the_create_dialog_the_switch_opened_leaves_focus_on_the_new_project_button(
    stub, page, app_url
):
    # The switch that opened the dialog is gone with the screen it was on, so the projects screen's
    # own "New project" button takes focus when the dialog closes (focus is never dropped on the page).
    _open_workspace(stub, page, app_url, libraries=())
    _radio(page, 'Library').click()
    expect(page.get_by_test_id('create-project-dialog')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.keyboard.press('Escape')
    expect(page.get_by_test_id('create-project-dialog')).to_have_count(0)
    expect(page.get_by_test_id('projects-create')).to_be_focused()


def test_the_switch_works_from_the_keyboard(stub, page, app_url):
    _open_workspace(stub, page, app_url)
    _radio(page, 'Workspace').focus()
    page.keyboard.press('ArrowLeft')
    page.wait_for_url(re.compile(rf'/p/{LIBRARY_SLUG}/library'), timeout=ACTION_TIMEOUT_MS)
    expect(_radio(page, 'Library')).to_be_checked(timeout=ACTION_TIMEOUT_MS)


def _open_drawer(stub, page, app_url):
    _serve(stub)
    page.set_viewport_size({'width': 430, 'height': 900})
    page.goto(f'{app_url}{WORKSPACE_URL}')
    expect(page.get_by_test_id('nav-open')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('space-switch-bar')).to_be_hidden()
    page.get_by_test_id('nav-open').click()
    drawer = page.get_by_test_id('drawer-space-switch')
    expect(drawer).to_be_visible()
    return drawer


def test_the_drawer_switch_is_a_phone_sized_target(stub, page, app_url):
    drawer = _open_drawer(stub, page, app_url)
    assert drawer.get_by_role('radio', name='Library').bounding_box()['height'] >= 44
    # the shot resets the viewport to desktop, which closes the drawer: keep it last
    shot(page, 'space-switch-drawer', widths=(430,))


def test_the_drawer_carries_the_switch_on_a_phone(stub, page, app_url):
    drawer = _open_drawer(stub, page, app_url)
    drawer.get_by_role('radio', name='Library').click()
    page.wait_for_url(re.compile(rf'/p/{LIBRARY_SLUG}/library'), timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('drawer')).to_have_count(0)


def test_the_switch_opens_the_library_picker_from_the_quality_page(stub, page, app_url):
    _serve(stub, (LIBRARY_SLUG, 'family'))
    stub.on(
        'GET',
        r'/quality/readiness(\?|$)',
        {'verdict': 'ready', 'checks': [], 'coverage': [], 'min_photos_per_class': 5},
    )
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.goto(f'{app_url}/p/default/quality/ready')
    expect(page.get_by_test_id('space-switch-bar')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    _radio(page, 'Library').click()
    menu = page.get_by_test_id('project-switcher-menu')
    expect(menu).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_role('group', name='Workspaces')).to_have_count(0)
    expect(menu.get_by_role('option')).to_have_count(2)
