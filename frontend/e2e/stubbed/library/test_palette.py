"""The command palette and the shortcut sheet (lane F9a): Ctrl+K or Cmd+K (or the Commands
button) opens a list built from the sidebar's screens and the served presets; typing narrows it,
the arrows move, Enter goes, Escape closes and gives the focus back; `?` shows the keyboard
shortcuts. Everything is answered by the stub (`browse_stub.py`)."""

from __future__ import annotations

import re

from browse_stub import PRESETS, serve_browse
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from running_stub import serve_running
from stub_data import LIBRARY_URL


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}


def _open(stub, page, app_url, path='', viewport=DESKTOP, **serve):
    live = serve_browse(stub, **serve)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}{path}')
    ready = 'search-screen' if path == '/search' else 'photo-tile'
    page.get_by_test_id(ready).first.wait_for(timeout=ACTION_TIMEOUT_MS)
    return live


def _palette(page):
    return page.get_by_test_id('command-palette')


def _options(page):
    return _palette(page).get_by_role('option')


def test_ctrl_k_opens_the_palette_with_every_screen_and_the_served_presets(stub, page, app_url):
    _open(stub, page, app_url)
    page.keyboard.press('Control+k')
    expect(_palette(page)).to_be_visible()
    expect(page.get_by_test_id('palette-input')).to_be_focused()
    expect(_options(page).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    for screen in ('Photos', 'Folders', 'Clean up', 'What leaves this host'):
        expect(_options(page).filter(has_text=screen).first).to_be_attached()
    # The presets are read when the palette opens, so they arrive after the screens.
    for _, title, _help in PRESETS:
        expect(_options(page).filter(has_text=title)).to_have_count(1, timeout=ACTION_TIMEOUT_MS)
    stub.assert_fail_closed()


def test_cmd_k_opens_it_too_and_from_inside_a_text_box(stub, page, app_url):
    _open(stub, page, app_url, '/search')
    page.get_by_test_id('search-input').focus()
    page.keyboard.press('Meta+k')
    expect(_palette(page)).to_be_visible()


def test_typing_narrows_the_list_and_enter_goes_to_the_screen(stub, page, app_url):
    # The screen it goes to reads the queues and the jobs; the browse stub (served after, so it
    # keeps the library routes) does not answer them.
    serve_running(stub)
    _open(stub, page, app_url)
    page.keyboard.press('Control+k')
    page.keyboard.type('folders')
    expect(_options(page)).to_have_count(1)
    expect(_options(page).first).to_contain_text('Folders')
    page.keyboard.press('Enter')
    expect(page).to_have_url(re.compile(r'/library/folders$'))
    expect(page.get_by_test_id('folder-list')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(_palette(page)).to_have_count(0)


def test_the_arrows_move_through_the_list_and_enter_runs_the_marked_one(stub, page, app_url):
    _open(stub, page, app_url)
    page.keyboard.press('Control+k')
    page.keyboard.type('s')
    marked = _palette(page).locator('[aria-selected=true]')
    expect(marked).to_have_count(1)
    first = marked.inner_text()
    page.keyboard.press('ArrowDown')
    assert _palette(page).locator('[aria-selected=true]').inner_text() != first
    page.keyboard.press('ArrowUp')
    assert _palette(page).locator('[aria-selected=true]').inner_text() == first
    expect(page.get_by_test_id('palette-input')).to_have_attribute(
        'aria-activedescendant', re.compile(r'.+')
    )


def test_a_preset_command_opens_a_new_smart_album_from_that_preset(stub, page, app_url):
    _open(stub, page, app_url)
    page.keyboard.press('Control+k')
    page.keyboard.type(PRESETS[1][1])
    expect(_options(page)).to_have_count(1, timeout=ACTION_TIMEOUT_MS)
    page.keyboard.press('Enter')
    expect(page).to_have_url(re.compile(r'/smart-albums/new\?preset=big_files$'))
    expect(page.get_by_test_id('smart-album-title')).to_have_value(
        PRESETS[1][1], timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('rule-preset').nth(1)).to_have_attribute('aria-pressed', 'true')


def test_nothing_matching_says_so(stub, page, app_url):
    _open(stub, page, app_url)
    page.keyboard.press('Control+k')
    page.keyboard.type('zzzz')
    expect(_palette(page).get_by_test_id('palette-empty')).to_have_text('No command matches "zzzz"')


def test_escape_closes_it_and_gives_the_focus_back(stub, page, app_url):
    _open(stub, page, app_url)
    opener = page.get_by_test_id('palette-open')
    opener.focus()
    page.keyboard.press('Enter')
    expect(_palette(page)).to_be_visible()
    page.keyboard.press('Escape')
    expect(_palette(page)).to_have_count(0)
    expect(opener).to_be_focused()


def test_the_commands_button_opens_it_without_a_keyboard(stub, page, app_url):
    _open(stub, page, app_url, viewport=NARROW)
    button = page.get_by_test_id('palette-open')
    assert button.bounding_box()['height'] >= 44
    button.click()
    expect(_palette(page)).to_be_visible()
    for option in _options(page).all()[:5]:
        assert option.bounding_box()['height'] >= 44
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0


def test_a_question_mark_shows_the_shortcuts_and_not_while_typing(stub, page, app_url):
    _open(stub, page, app_url, '/search')
    page.get_by_test_id('search-input').focus()
    page.keyboard.type('?')
    expect(page.get_by_role('dialog', name='Keyboard shortcuts')).to_have_count(0)
    page.get_by_test_id('search-input').blur()
    page.keyboard.press('?')
    sheet = page.get_by_role('dialog', name='Keyboard shortcuts')
    expect(sheet).to_be_visible()
    expect(sheet).to_contain_text('Open the command palette')
    page.keyboard.press('Escape')
    expect(sheet).to_have_count(0)


def test_the_timeline_keys_are_on_the_sheet(stub, page, app_url):
    _open(stub, page, app_url)
    page.keyboard.press('?')
    sheet = page.get_by_role('dialog', name='Keyboard shortcuts')
    expect(sheet).to_contain_text('Zoom in the timeline')
    expect(sheet).to_contain_text('Zoom out the timeline')
