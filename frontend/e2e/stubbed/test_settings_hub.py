"""The settings area is one place: the account menu in one order, About as a dialog, one close
control that returns to the page the person came from, and below 768 px a section list that opens
one section. Needs real layout and navigation, so it runs in a browser against the stub."""

from __future__ import annotations

import pytest
from fixtures.wire import library_model, session_view, user_self
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
ORIGIN = '/p/default/classes'

MENU_ORDER = [
    'Account',
    'Settings',
    'Shared with me',
    'Users',
    'Audit log',
    'About',
    'Sign out',
]


def _serve(stub) -> None:
    """What the origin page and the account screens read."""
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
    stub.on('GET', r'/review/new_class_proposals/summary(\?|$)', {'total': 0, 'proposals': []})
    stub.on('GET', r'/test_holdout/stats(\?|$)', {'total': 0, 'by_class': []})
    stub.on('GET', r'/account$', library_model('AccountView', user=user_self()))
    stub.on(
        'GET',
        r'/account/sessions(\?|$)',
        {
            'sessions': [session_view(session_id='cur', device='Chrome on Linux', current=True)],
            'next_cursor': None,
        },
    )


def _open_menu(page) -> None:
    page.get_by_test_id('account-menu').click()
    expect(page.get_by_role('menu')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _enter(page, app_url, item: str) -> None:
    """From the origin page through the account menu."""
    page.goto(f'{app_url}{ORIGIN}')
    page.get_by_test_id('account-menu').wait_for(timeout=ACTION_TIMEOUT_MS)
    _open_menu(page)
    page.get_by_role('menuitem', name=item, exact=True).click()


def test_the_menu_lists_the_same_items_in_one_order(stub, page, app_url):
    _serve(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{ORIGIN}')
    page.get_by_test_id('account-menu').wait_for(timeout=ACTION_TIMEOUT_MS)
    _open_menu(page)
    items = page.get_by_role('menuitem')
    assert [t.strip() for t in items.all_inner_texts()][1:] == MENU_ORDER
    groups = page.get_by_role('menu').get_by_role('group')
    assert groups.count() == 4
    for name in MENU_ORDER:
        assert page.get_by_role('menuitem', name=name, exact=True).locator('svg').count() == 1
    # The keyboard model of the APG menu button: the first item takes focus, arrows move, Escape
    # closes and returns focus to the button.
    expect(page.get_by_role('menuitem', name='Account', exact=True)).to_be_focused()
    page.keyboard.press('ArrowDown')
    expect(page.get_by_role('menuitem', name='Settings', exact=True)).to_be_focused()
    page.keyboard.press('End')
    expect(page.get_by_role('menuitem', name='Sign out')).to_be_focused()
    page.keyboard.press('Escape')
    expect(page.get_by_role('menu')).to_have_count(0)
    expect(page.get_by_test_id('account-menu')).to_be_focused()


def test_about_is_a_dialog_from_the_menu_not_a_page(stub, page, app_url):
    _serve(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{ORIGIN}')
    page.get_by_test_id('account-menu').wait_for(timeout=ACTION_TIMEOUT_MS)
    _open_menu(page)
    page.get_by_role('menuitem', name='About', exact=True).click()
    dialog = page.get_by_role('dialog', name='About Cropwright')
    expect(dialog).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert page.url == f'{app_url}{ORIGIN}'
    page.keyboard.press('Escape')
    expect(dialog).to_have_count(0)
    _open_menu(page)
    page.get_by_role('menuitem', name='About', exact=True).click()
    dialog.get_by_role('button', name='Close').click()
    expect(dialog).to_have_count(0)


@pytest.mark.parametrize(
    ('item', 'path'),
    [('Account', '/account'), ('Users', '/admin/users'), ('Audit log', '/admin/audit')],
)
def test_the_close_control_returns_to_the_page_you_came_from(stub, page, app_url, item, path):
    _serve(stub)
    stub.on('GET', r'/admin/users(\?|$)', {'users': [], 'next_cursor': None})
    stub.on('GET', r'/admin/audit(\?|$)', {'events': [], 'next_cursor': None})
    page.set_viewport_size(DESKTOP)
    _enter(page, app_url, item)
    page.wait_for_url(f'{app_url}{path}', timeout=ACTION_TIMEOUT_MS)
    back = page.get_by_test_id('settings-back')
    expect(back).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    # Top left of the content, the same place on every screen.
    box = back.bounding_box()
    assert box and box['y'] < 140 and box['x'] < 120, box
    back.click()
    page.wait_for_url(f'{app_url}{ORIGIN}', timeout=ACTION_TIMEOUT_MS)


def test_tab_changes_and_a_reload_do_not_lose_the_origin(stub, page, app_url):
    _serve(stub)
    page.set_viewport_size(DESKTOP)
    _enter(page, app_url, 'Account')
    page.wait_for_url(f'{app_url}/account', timeout=ACTION_TIMEOUT_MS)
    nav = page.get_by_test_id('sidebar-nav')
    nav.get_by_role('link', name='Sessions', exact=True).click()
    page.wait_for_url(f'{app_url}/account?tab=sessions', timeout=ACTION_TIMEOUT_MS)
    nav.get_by_role('link', name='Profile', exact=True).click()
    page.wait_for_url(f'{app_url}/account', timeout=ACTION_TIMEOUT_MS)
    nav.get_by_role('link', name='Sessions', exact=True).click()
    page.reload()
    page.get_by_test_id('settings-back').click()
    page.wait_for_url(f'{app_url}{ORIGIN}', timeout=ACTION_TIMEOUT_MS)


def test_a_direct_visit_closes_to_the_home_page_not_to_a_dead_end(stub, page, app_url):
    _serve(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}/account')
    back = page.get_by_test_id('settings-back')
    expect(back).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    back.click()
    page.wait_for_url('**/p/default/dashboard', timeout=ACTION_TIMEOUT_MS)


def test_settings_from_the_menu_opens_the_project_settings_in_the_same_layout(stub, page, app_url):
    _serve(stub)
    page.set_viewport_size(DESKTOP)
    _enter(page, app_url, 'Settings')
    page.wait_for_url(f'{app_url}/p/default/settings', timeout=ACTION_TIMEOUT_MS)
    expect(
        page.get_by_test_id('sidebar-nav').get_by_role('link', name='Profile', exact=True)
    ).to_be_visible()
    expect(page.get_by_test_id('account-menu')).to_be_visible()
    page.get_by_test_id('settings-back').click()
    page.wait_for_url(f'{app_url}{ORIGIN}', timeout=ACTION_TIMEOUT_MS)


def test_below_768_px_the_sections_are_a_list_that_opens_one(stub, page, app_url):
    _serve(stub)
    page.set_viewport_size(NARROW)
    page.goto(f'{app_url}/account?tab=sessions')
    to_list = page.get_by_test_id('settings-to-list')
    expect(to_list).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert page.get_by_test_id('sidebar-nav').count() == 0
    to_list.click()
    page.wait_for_url(f'{app_url}/account?menu', timeout=ACTION_TIMEOUT_MS)
    listing = page.get_by_test_id('settings-list')
    expect(listing).to_be_visible()
    assert page.get_by_test_id('settings-content').count() == 0
    rows = listing.get_by_role('link')
    for name in ('Profile', 'Sessions', 'General', 'Keyboard shortcuts', 'Users'):
        expect(rows.filter(has_text=name).first).to_be_visible()
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 1
    rows.filter(has_text='Sessions').first.click()
    page.wait_for_url(f'{app_url}/account?tab=sessions', timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('session-cur')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 1
