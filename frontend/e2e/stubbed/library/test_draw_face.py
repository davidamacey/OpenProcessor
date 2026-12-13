"""Draw a face the detector missed: a drag (or the keys) makes the box, a dialog gives it to a
named person or a new name, the served sentence says when the face has no match data, Undo takes
the face away again, and a refusal is shown as served."""

from __future__ import annotations

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, photo_id
from viewer9_stub import SENTENCE_BOX_OUTSIDE, SENTENCE_NO_VECTOR, serve_viewer9


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}


def _open(stub, page, app_url, viewport=DESKTOP):
    v = serve_viewer9(stub)
    page.set_viewport_size(viewport)
    first = v.viewer.lib.months[0].key
    page.goto(f'{app_url}{LIBRARY_URL}/photo/{photo_id(first, 3)}')
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    return v, photo_id(first, 3)


def _drag(page, x1, y1, x2, y2):
    img = page.get_by_test_id('stage-overlay').bounding_box()
    page.mouse.move(img['x'] + img['width'] * x1, img['y'] + img['height'] * y1)
    page.mouse.down()
    page.mouse.move(img['x'] + img['width'] * x2, img['y'] + img['height'] * y2, steps=5)
    page.mouse.up()


def _draw_and_name(page, x1=0.3, y1=0.3, x2=0.5, y2=0.6):
    page.get_by_test_id('viewer-draw-face').click()
    expect(page.get_by_test_id('draw-face')).to_be_visible()
    _drag(page, x1, y1, x2, y2)
    page.get_by_test_id('draw-confirm').click()
    expect(page.get_by_role('dialog', name='Who is this?')).to_be_visible()


def test_a_drag_draws_the_box_and_the_chosen_person_gets_the_face(stub, page, app_url):
    v, image_id = _open(stub, page, app_url)
    _draw_and_name(page)
    dialog = page.get_by_role('dialog', name='Who is this?')
    expect(dialog.get_by_test_id('draw-save')).to_have_attribute('aria-disabled', 'true')
    dialog.get_by_label('Bruno').check()
    dialog.get_by_test_id('draw-save').click()
    expect(page.get_by_text('Face added to Bruno')).to_be_visible()
    body = v.drawn[0]
    assert body['image_id'] == image_id
    assert body['person_id'] == v.people.person('Bruno').id and body['name'] is None
    for got, want in zip(body['box'], [0.3, 0.3, 0.5, 0.6], strict=True):
        assert abs(got - want) < 0.03
    expect(page.get_by_test_id('face-box')).to_have_count(1)
    expect(page.get_by_test_id('face-box')).to_contain_text('Bruno')
    stub.assert_fail_closed()


def test_the_keys_draw_the_box_and_a_typed_name_makes_a_new_person(stub, page, app_url):
    v, _ = _open(stub, page, app_url)
    page.get_by_test_id('viewer-draw-face').click()
    expect(page.get_by_test_id('draw-face')).to_be_focused()
    for _ in range(5):
        page.keyboard.press('ArrowRight')
    page.keyboard.press('Shift+ArrowDown')
    page.keyboard.press('Enter')
    dialog = page.get_by_role('dialog', name='Who is this?')
    dialog.get_by_test_id('draw-name').fill('Grandma')
    dialog.get_by_test_id('draw-save').click()
    expect(page.get_by_text('Face added to Grandma')).to_be_visible()
    body = v.drawn[0]
    assert body['person_id'] is None and body['name'] == 'Grandma'
    for got, want in zip(body['box'], [0.45, 0.4, 0.65, 0.61], strict=True):
        assert abs(got - want) < 0.001
    stub.assert_fail_closed()


def test_a_face_the_engine_found_no_landmarks_in_is_kept_and_says_so(stub, page, app_url):
    v, _ = _open(stub, page, app_url)
    v.engine_finds_face = False
    _draw_and_name(page)
    page.get_by_role('dialog').get_by_label('Ana').check()
    page.get_by_test_id('draw-save').click()
    expect(page.get_by_text(SENTENCE_NO_VECTOR.format(name='Ana'))).to_be_visible()
    assert len(v.drawn) == 1
    stub.assert_fail_closed()


def test_undo_takes_the_drawn_face_away(stub, page, app_url):
    v, _ = _open(stub, page, app_url)
    _draw_and_name(page)
    page.get_by_role('dialog').get_by_label('Ana').check()
    page.get_by_test_id('draw-save').click()
    expect(page.get_by_test_id('face-box')).to_have_count(1)
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_text('Face removed')).to_be_visible()
    assert v.drawn == []
    expect(page.get_by_test_id('face-box')).to_have_count(0)
    stub.assert_fail_closed()


def test_a_refusal_is_shown_as_served_and_the_dialog_stays(stub, page, app_url):
    v, _ = _open(stub, page, app_url)
    stub.on('POST', r'/library/photos/[^/]+/faces$', (422, {'detail': SENTENCE_BOX_OUTSIDE}))
    _draw_and_name(page)
    page.get_by_role('dialog').get_by_label('Ana').check()
    page.get_by_test_id('draw-save').click()
    expect(page.get_by_test_id('draw-error')).to_have_text(SENTENCE_BOX_OUTSIDE)
    expect(page.get_by_role('dialog', name='Who is this?')).to_be_visible()
    assert v.drawn == []
    stub.assert_fail_closed()


def test_escape_and_cancel_stop_without_sending_anything(stub, page, app_url):
    v, _ = _open(stub, page, app_url)
    page.get_by_test_id('viewer-draw-face').click()
    expect(page.get_by_test_id('draw-face')).to_be_focused()
    page.keyboard.press('Escape')
    expect(page.get_by_test_id('draw-face')).to_have_count(0)
    expect(page.get_by_test_id('photo-viewer')).to_be_visible()
    _draw_and_name(page)
    page.get_by_role('dialog', name='Who is this?').get_by_role('button', name='Cancel').click()
    expect(page.get_by_role('dialog', name='Who is this?')).to_have_count(0)
    # Cancelling the question goes back to the box, still drawn, with "Name this face" focused.
    expect(page.get_by_test_id('draw-box')).to_be_visible()
    expect(page.get_by_test_id('draw-confirm')).to_be_focused()
    page.get_by_test_id('draw-cancel').click()
    expect(page.get_by_test_id('draw-face')).to_have_count(0)
    assert v.drawn == []
    stub.assert_fail_closed()


def test_the_picker_lists_only_named_people_and_pages_them(stub, page, app_url):
    v, _ = _open(stub, page, app_url)
    _draw_and_name(page)
    radios = page.get_by_role('dialog').locator('[name=drawn-person]')
    named = [p for p in v.people.people.values() if p.name]
    expect(radios).to_have_count(len(named))
    stub.assert_fail_closed()


def test_a_long_picker_keeps_every_row_whole_and_scrolls(stub, page, app_url):
    # A scrolling list of rows must not squeeze them: the face of each row is 32 px and sits in a
    # row with its padding, so a row is at least 40 px high at any list length.
    _open(stub, page, app_url)
    _draw_and_name(page)
    rows = page.get_by_role('dialog').locator('label:has([name=drawn-person])')
    # The people list arrives after the dialog opens; under load a bare count reads it empty.
    expect(rows.nth(8)).to_be_attached(timeout=ACTION_TIMEOUT_MS)
    assert rows.count() > 8
    for i in range(rows.count()):
        assert rows.nth(i).bounding_box()['height'] >= 40, i
    stub.assert_fail_closed()


@pytest.mark.parametrize('viewport', [NARROW], ids=['430'])
def test_on_a_phone_the_menu_starts_drawing_and_the_acts_are_finger_sized(
    stub, page, app_url, viewport
):
    _open(stub, page, app_url, viewport=viewport)
    expect(page.get_by_test_id('viewer-draw-face')).to_be_hidden()
    page.get_by_test_id('viewer-more').click()
    page.get_by_role('menuitem', name='Add a face').click()
    expect(page.get_by_test_id('draw-face')).to_be_visible()
    for test_id in ('draw-confirm', 'draw-cancel'):
        assert page.get_by_test_id(test_id).bounding_box()['height'] >= 44
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    stub.assert_fail_closed()


def test_stopping_the_drawing_returns_focus_to_the_add_a_face_button(stub, page, app_url):
    _open(stub, page, app_url)
    _draw_and_name(page)
    page.keyboard.press('Escape')
    expect(page.get_by_role('dialog', name='Who is this?')).to_have_count(0)
    expect(page.get_by_test_id('draw-confirm')).to_be_focused()
    page.get_by_test_id('draw-cancel').click()
    expect(page.get_by_test_id('draw-face')).to_have_count(0)
    expect(page.get_by_test_id('viewer-draw-face')).to_be_focused()
    page.get_by_test_id('viewer-draw-face').click()
    page.keyboard.press('Escape')
    expect(page.get_by_test_id('draw-face')).to_have_count(0)
    expect(page.get_by_test_id('viewer-draw-face')).to_be_focused()
