"""The header follows the loop, and the breadcrumb is only for object pages.

Dashboard | Data (Ingest, Classes) | Workspace | Data quality | Model (Export, Train, Bake-off,
Models) | Settings. Section and tab pages show no breadcrumb; the image editor's last crumb is the
served file name.
"""

from __future__ import annotations

from fixtures.image_editor import Editor
from fixtures.wire import default_project, projects_response
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import wait_for_paint
from playwright.sync_api import expect
from test_app_shell import DESKTOP, _stub_classes


def test_header_order_follows_the_loop_and_export_is_in_model(stub, page, app_url):
    _stub_classes(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}/p/default/classes')
    nav = page.get_by_test_id('primary-nav')
    nav.wait_for(timeout=ACTION_TIMEOUT_MS)
    order = nav.locator('> a, > div > button, > button').all_inner_texts()
    assert [t.strip() for t in order] == [
        'Dashboard',
        'Data',
        'Workspace',
        'Data quality',
        'Training',
        'Settings',
    ]
    expect(nav.get_by_role('link', name='Workspace')).to_have_attribute(
        'href', '/p/default/workspace'
    )
    nav.get_by_role('button', name='Training').click()
    expect(nav.get_by_role('menuitem')).to_have_text(['Export', 'Train', 'Bake-off', 'Models'])


def test_no_breadcrumb_on_a_section_page(stub, page, app_url):
    _stub_classes(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}/p/default/classes')
    page.get_by_test_id('primary-nav').wait_for(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('breadcrumb')).to_have_count(0)


def test_the_editor_breadcrumb_shows_the_file_name(stub, page, app_url):
    page.set_viewport_size(DESKTOP)
    Editor(stub).open(page, app_url)
    crumb = page.get_by_test_id('breadcrumb')
    expect(crumb).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(crumb).to_contain_text('Images')
    expect(crumb.locator('[aria-current="page"]')).not_to_have_text('img-1')


def test_a_long_project_name_is_cut_short_and_never_runs_under_the_breadcrumb(stub, page, app_url):
    long_name = 'A very long project name that has to be cut short in the bar'
    stub.on(
        'GET',
        rf'^{stub.api_prefix}/projects$',
        projects_response(
            stub.api_prefix, [{**default_project(stub.api_prefix), 'display_name': long_name}]
        ),
    )
    page.set_viewport_size({'width': 1440, 'height': 900})
    Editor(stub).open(page, app_url)
    crumbs = page.get_by_test_id('breadcrumb')
    expect(crumbs).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    wait_for_paint(page)
    trigger = page.get_by_test_id('project-switcher').get_by_role('button').first
    box, crumb_box = trigger.bounding_box(), crumbs.bounding_box()
    assert box and crumb_box
    assert box['x'] + box['width'] <= crumb_box['x'] + 1, (box, crumb_box)
    assert trigger.evaluate('el => el.scrollWidth - el.clientWidth') <= 1
