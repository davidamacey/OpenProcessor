"""Copy text from a photo: the lines the server read are laid over the picture as selectable
text, the mouse selects them and the keys pick them line by line, a copy says how many lines it
took, and every state of the layer (loading, empty, failed) reads well at both widths."""

from __future__ import annotations

import re

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, photo_id
from stub_places_search import SERVER_FAILURE, hold
from viewer9_stub import SIGN_LINES, serve_viewer9, text_line


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}


def _open(stub, page, app_url, index=3, viewport=DESKTOP):
    v = serve_viewer9(stub)
    page.context.grant_permissions(['clipboard-read', 'clipboard-write'])
    page.set_viewport_size(viewport)
    first = v.viewer.lib.months[0].key
    page.goto(f'{app_url}{LIBRARY_URL}/photo/{photo_id(first, index)}')
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    return v, first


def _on(page):
    page.get_by_test_id('viewer-text').click()
    expect(page.get_by_test_id('text-line').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_the_select_text_button_exists_only_for_a_photo_with_text(stub, page, app_url):
    _, first = _open(stub, page, app_url)
    expect(page.get_by_test_id('viewer-text')).to_have_attribute('aria-pressed', 'false')
    page.keyboard.press('ArrowRight')
    expect(page).to_have_url(re.compile(photo_id(first, 4)))
    expect(page.get_by_test_id('viewer-position')).to_have_text(re.compile(r'^5 of'))
    expect(page.get_by_test_id('viewer-text')).to_have_count(0)
    stub.assert_fail_closed()


def test_the_served_lines_sit_on_their_boxes_over_the_picture(stub, page, app_url):
    _open(stub, page, app_url)
    _on(page)
    lines = page.get_by_test_id('text-line')
    expect(lines).to_have_count(len(SIGN_LINES))
    expect(lines.first).to_have_text('Rua Augusta 24')
    img = page.get_by_test_id('stage-overlay').bounding_box()
    box = lines.first.bounding_box()
    x1, y1, x2, _ = SIGN_LINES[0]['box']
    assert abs(box['x'] - (img['x'] + img['width'] * x1)) < 3
    assert abs(box['y'] - (img['y'] + img['height'] * y1)) < 4
    assert abs(box['width'] - img['width'] * (x2 - x1)) < 6
    assert (
        page.get_by_test_id('text-line').first.evaluate('e => getComputedStyle(e).userSelect')
        != 'none'
    )
    page.get_by_test_id('viewer-text').click()
    expect(lines).to_have_count(0)
    stub.assert_fail_closed()


def test_a_line_that_looks_like_markup_is_shown_as_text(stub, page, app_url):
    v, first = _open(stub, page, app_url)
    v.text[photo_id(first, 3)] = [
        text_line(0, '<img src=x onerror=alert(1)>', [0.1, 0.2, 0.6, 0.3])
    ]
    page.reload()
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    _on(page)
    expect(page.get_by_test_id('text-line')).to_have_text('<img src=x onerror=alert(1)>')
    expect(page.get_by_test_id('text-layer').locator('img')).to_have_count(0)
    stub.assert_fail_closed()


def test_the_mouse_selects_a_line_and_a_copy_says_how_many_lines(stub, page, app_url):
    _open(stub, page, app_url)
    _on(page)
    page.get_by_test_id('text-line').nth(1).click(click_count=3)
    page.keyboard.press('Control+c')
    expect(page.get_by_text('Copied 1 line', exact=True)).to_be_visible()
    assert page.evaluate('navigator.clipboard.readText()').strip() == 'Lisboa, Portugal'
    stub.assert_fail_closed()


def test_the_keys_pick_lines_one_by_one_and_ctrl_c_copies_them(stub, page, app_url):
    _open(stub, page, app_url)
    _on(page)
    layer = page.get_by_test_id('text-layer')
    layer.focus()
    page.keyboard.press('ArrowDown')
    page.keyboard.press('Space')
    page.keyboard.press('ArrowDown')
    page.keyboard.press('ArrowDown')
    page.keyboard.press('Space')
    expect(page.locator('[data-testid=text-line][data-picked=true]')).to_have_count(2)
    page.keyboard.press('Control+c')
    expect(page.get_by_text('Copied 2 lines', exact=True)).to_be_visible()
    assert page.evaluate('navigator.clipboard.readText()') == 'Rua Augusta 24\nTel +351 21 000 0000'
    stub.assert_fail_closed()


def test_a_photo_the_server_found_no_lines_in_says_so(stub, page, app_url):
    _open(stub, page, app_url)
    stub.on('GET', r'/library/photos/[^/]+/text$', {'image_id': 'x', 'lines': []})
    page.get_by_test_id('viewer-text').click()
    expect(page.get_by_test_id('text-empty')).to_have_text('No text was found in this photo.')
    stub.assert_fail_closed()


def test_a_failed_read_shows_the_served_sentence_and_tries_again(stub, page, app_url):
    _open(stub, page, app_url)
    stub.on('GET', r'/library/photos/[^/]+/text$', (500, SERVER_FAILURE))
    page.get_by_test_id('viewer-text').click()
    expect(page.get_by_test_id('text-failed')).to_contain_text(SERVER_FAILURE['detail'])
    stub.on('GET', r'/library/photos/[^/]+/text$', {'image_id': 'x', 'lines': SIGN_LINES})
    page.get_by_test_id('text-retry').click()
    expect(page.get_by_test_id('text-line')).to_have_count(len(SIGN_LINES))
    stub.assert_fail_closed()


def test_while_the_lines_load_the_layer_says_so(stub, page, app_url):
    _open(stub, page, app_url)
    hold(stub, r'/library/photos/[^/]+/text$', fail=False)
    page.get_by_test_id('viewer-text').click()
    expect(page.get_by_test_id('text-loading')).to_be_visible()
    stub.assert_fail_closed()


def test_on_a_phone_select_text_is_in_the_bar_not_only_in_a_menu(stub, page, app_url):
    _open(stub, page, app_url, viewport=NARROW)
    button = page.get_by_test_id('viewer-text')
    expect(button).to_be_visible()
    expect(page.get_by_role('menuitem', name='Select text')).to_have_count(0)
    button.click()
    expect(page.get_by_test_id('text-line').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    expect(button).to_have_attribute('aria-pressed', 'true')
    expect(button).to_have_accessible_name('Stop selecting text')
    stub.assert_fail_closed()
