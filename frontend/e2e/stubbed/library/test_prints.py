"""Prints and books: the list, the create dialog, and the page editor (spreads, one page at a time
at 430 px, swapping a photo, moving a crop by keyboard, a caption, the conflict and refusal
sentences), on `prints_stub.py`. The export panel and the acts on other screens are F12b's."""

from __future__ import annotations

import re

from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import scroll_to_end
from playwright.sync_api import expect
from prints_stub import PRINTS_URL, STALE, default_prints, serve_prints
from stub_places_search import hold


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}


def _open(page, app_url, path=PRINTS_URL, ready='print-card', viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{path}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _editor(page, app_url, print_id='print-1', viewport=DESKTOP):
    _open(page, app_url, f'{PRINTS_URL}/{print_id}', ready='page-view', viewport=viewport)


def test_the_list_shows_each_document_with_its_kind_and_pages(stub, page, app_url):
    data = serve_prints(stub)
    _open(page, app_url)
    expect(page.get_by_role('heading', level=1)).to_have_text('Prints and books')
    cards = page.get_by_test_id('print-card')
    expect(cards).to_have_count(len(data.docs))
    expect(cards.first).to_contain_text(
        'Photo book, Prodigi photo book, 210 x 210 mm, 9 pages, 60 photos'
    )
    expect(
        page.get_by_test_id('print-card').filter(
            has_text=re.compile(r'Printed calendar, .+, 13 pages')
        )
    ).to_have_count(1)
    expect(cards.first.get_by_test_id('print-link')).to_have_attribute(
        'href', f'{PRINTS_URL}/{data.order[-1]}'
    )


def test_an_empty_list_names_the_kinds_the_server_serves(stub, page, app_url):
    data = default_prints(n=0)
    serve_prints(stub, data)
    _open(page, app_url, ready='empty-state')
    kinds = page.get_by_test_id('print-kinds')
    for label in ('Photo book', 'Printed calendar', 'Prints', 'Collage', 'Contact sheet'):
        expect(kinds).to_contain_text(label)


def test_a_failed_list_shows_the_error(stub, page, app_url):
    serve_prints(stub)
    hold(stub, r'/library/prints$', fail=True)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{PRINTS_URL}')
    expect(page.get_by_test_id('error-state').filter(has_text='did not load')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )


def test_a_long_list_pages_by_the_served_cursor(stub, page, app_url):
    data = default_prints(n=12)
    data.page_size = 5
    serve_prints(stub, data)
    _open(page, app_url)
    scroll_to_end(page, 'more-prints')
    expect(page.get_by_test_id('print-card')).to_have_count(12, timeout=ACTION_TIMEOUT_MS)
    assert [q['cursor'] for q in data.list_requests if 'cursor' in q][:2] == [['5'], ['10']]


def test_a_book_is_made_from_a_memory_and_opens_in_the_editor(stub, page, app_url):
    data = serve_prints(stub)
    _open(page, app_url)
    page.get_by_test_id('print-new').click()
    dialog = page.get_by_test_id('print-create-dialog')
    expect(dialog.get_by_test_id('print-kind').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    dialog.get_by_test_id('print-source-choice-input').click()
    dialog.get_by_test_id('print-source-choice-option').nth(1).click()
    dialog.get_by_test_id('print-title').fill('Lisbon book')
    dialog.get_by_test_id('print-start').click()
    expect(page).to_have_url(re.compile(rf'{PRINTS_URL}/print-\d+$'), timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('page-view').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    body = data.created[0]
    assert body['kind'] == 'book'
    assert body['source']['memory_id'] == 'mem-1'
    assert body['title'] == 'Lisbon book'
    assert body['options'] == {'kind': 'book', 'captions': True}


def test_the_source_is_chosen_by_typing_and_the_keyboard(stub, page, app_url):
    data = serve_prints(stub)
    _open(page, app_url)
    page.get_by_test_id('print-new').click()
    box = page.get_by_test_id('print-source-choice-input')
    expect(box).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_role('button', name=re.compile('more', re.I))).to_have_count(0)
    box.click()
    expect(box).to_have_attribute('aria-expanded', 'true')
    box.press('ArrowDown')
    box.press('Enter')
    expect(box).to_have_attribute('aria-expanded', 'false')
    expect(box).not_to_have_value('')
    page.get_by_test_id('print-title').fill('Typed pick')
    page.get_by_test_id('print-start').click()
    expect(page).to_have_url(re.compile(rf'{PRINTS_URL}/print-\d+$'), timeout=ACTION_TIMEOUT_MS)
    assert data.created[0]['source']['memory_id'] == 'mem-1'


def test_the_dialog_will_not_start_without_a_source_and_says_why(stub, page, app_url):
    data = serve_prints(stub)
    _open(page, app_url)
    page.get_by_test_id('print-new').click()
    start = page.get_by_test_id('print-start')
    expect(start).to_have_attribute('aria-disabled', 'true', timeout=ACTION_TIMEOUT_MS)
    expect(start).to_have_attribute('title', 'Choose a memory')
    assert data.created == []


def test_a_calendar_shows_thirteen_pages(stub, page, app_url):
    serve_prints(stub)
    _editor(page, app_url, 'print-2')
    expect(page.get_by_test_id('strip-page')).to_have_count(13)
    expect(page.get_by_test_id('editor-position')).to_have_text('Page 1 of 13')


def test_a_spread_shows_its_left_and_right_pages_side_by_side(stub, page, app_url):
    serve_prints(stub)
    _editor(page, app_url)
    page.get_by_test_id('editor-next').click()
    expect(page.get_by_test_id('stage-page')).to_have_count(2)
    boxes = [p.bounding_box() for p in page.get_by_test_id('stage-page').all()]
    assert boxes[0]['x'] + boxes[0]['width'] <= boxes[1]['x'] + 1
    assert abs(boxes[0]['y'] - boxes[1]['y']) < 2


def test_at_430_px_one_page_is_shown_at_a_time_with_the_strip_below_it(stub, page, app_url):
    serve_prints(stub)
    _editor(page, app_url, viewport=NARROW)
    page.get_by_test_id('editor-next').click()
    expect(page.get_by_test_id('stage-page')).to_have_count(1)
    stage = page.get_by_test_id('stage-page').first.bounding_box()
    strip = page.get_by_test_id('page-strip').bounding_box()
    assert strip['y'] > stage['y'] + stage['height']
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')


def test_a_photo_is_swapped_for_a_candidate_with_its_resolution_shown(stub, page, app_url):
    data = serve_prints(stub)
    _editor(page, app_url)
    page.get_by_test_id('slot-swap').click()
    expect(page.get_by_test_id('add-photo-mark').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('add-photo-mark').first).to_contain_text(
        re.compile(r'sharp|soft|small')
    )
    page.get_by_test_id('add-photo-check').nth(1).check()
    page.get_by_test_id('add-photos-submit').click()
    expect(page.get_by_test_id('add-photos-dialog')).to_have_count(0)
    write = next(w for w in data.writes if w[0] == 'PUT')
    assert write[2]['expected_revision'] == 1
    assert write[2]['pages'][0]['slots'][0]['image_id'] == 'cand-2'
    expect(page.get_by_test_id('slot-locked')).to_be_visible()


def test_a_caption_is_edited_within_its_served_length(stub, page, app_url):
    data = serve_prints(stub)
    _editor(page, app_url)
    page.get_by_test_id('editor-next').click()
    field = page.get_by_test_id('text-field').first
    expect(field).to_have_attribute('maxlength', '80')
    field.fill('Alfama at dusk')
    page.get_by_test_id('text-save').first.click()
    expect(page.get_by_test_id('page-text').filter(has_text='Alfama at dusk').first).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    assert data.docs['print-1']['revision'] == 2


def test_a_crop_moves_by_keyboard_and_the_server_sentence_shows_when_it_refuses(
    stub, page, app_url
):
    data = serve_prints(stub)
    _editor(page, app_url)
    page.get_by_test_id('slot-crop').click()
    frame = page.get_by_test_id('crop-frame')
    frame.focus()
    for _ in range(3):
        page.keyboard.press('ArrowRight')
    page.get_by_test_id('crop-save').click()
    expect(page.get_by_test_id('crop-dialog')).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
    saved = next(w for w in data.writes if w[0] == 'PUT')[2]['pages'][0]['slots'][0]['crop']
    assert len(saved) == 4
    page.get_by_test_id('slot-crop').click()
    page.get_by_test_id('crop-frame').focus()
    for _ in range(30):
        page.keyboard.press('ArrowRight')
    page.get_by_test_id('crop-save').click()
    expect(page.get_by_test_id('crop-error')).to_contain_text('would cut a face')


def test_a_change_made_elsewhere_shows_the_served_sentence_and_reloads(stub, page, app_url):
    data = serve_prints(stub)
    _editor(page, app_url)
    page.get_by_test_id('editor-next').click()
    data.docs['print-1']['revision'] += 1
    field = page.get_by_test_id('text-field').first
    field.fill('Changed')
    page.get_by_test_id('text-save').first.click()
    expect(page.get_by_test_id('print-edit-error')).to_contain_text(STALE)
    page.get_by_test_id('print-reload').click()
    expect(page.get_by_test_id('print-edit-error')).to_have_count(0)


def test_a_layout_is_followed_until_the_pages_are_ready(stub, page, app_url):
    data = serve_prints(stub)
    data.layout_script = ['laying_out', 'laying_out', 'draft']
    _open(page, app_url)
    page.get_by_test_id('print-new').click()
    page.get_by_test_id('print-source-choice-input').click()
    page.get_by_test_id('print-source-choice-option').nth(1).click()
    page.get_by_test_id('print-start').click()
    expect(page.get_by_test_id('page-view').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
