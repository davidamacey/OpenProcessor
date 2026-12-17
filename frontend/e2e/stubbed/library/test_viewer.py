"""The photo viewer: a photo opens full screen, the arrows and `[` `]` step through its served
context, the keys act on it, the filmstrip shows the photos around it, faces draw on request,
and Escape closes it and returns focus to the photo's tile."""

from __future__ import annotations

import re

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import expect_handled
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, photo_id
from stub_places_search import hold
from viewer_stub import picture, serve_viewer


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}


def _photo_url(app_url, image_id, query=''):
    return f'{app_url}{LIBRARY_URL}/photo/{image_id}{query}'


def _open(stub, page, app_url, index=3, viewport=DESKTOP):
    v = serve_viewer(stub)
    page.set_viewport_size(viewport)
    first = v.lib.months[0].key
    page.goto(_photo_url(app_url, photo_id(first, index)))
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    return v, first


def _current(page):
    return re.search(r'/photo/([^/?]+)', page.url).group(1)


def test_a_tile_opens_the_viewer_on_that_photo(stub, page, app_url):
    v = serve_viewer(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}')
    first = v.lib.months[0].key
    page.locator(f'[data-image-id="{photo_id(first, 2)}"]').click()
    expect(page.get_by_test_id('photo-viewer')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('viewer-position')).to_have_text(re.compile(r'^3 of 1,204$'))
    expect(page.get_by_role('heading', level=1)).to_have_text('IMG_0002.JPG')


def test_the_arrows_step_through_the_served_context(stub, page, app_url):
    _, first = _open(stub, page, app_url)
    page.keyboard.press('ArrowRight')
    expect(page).to_have_url(_photo_url(app_url, photo_id(first, 4)))
    expect(page.get_by_test_id('viewer-position')).to_have_text(re.compile(r'^5 of'))
    page.keyboard.press('ArrowLeft')
    page.keyboard.press('ArrowLeft')
    expect(page).to_have_url(_photo_url(app_url, photo_id(first, 2)))
    expect(page.get_by_test_id('viewer-position')).to_have_text(re.compile(r'^3 of'))


def test_the_bracket_keys_step_too(stub, page, app_url):
    _, first = _open(stub, page, app_url)
    page.keyboard.press(']')
    expect(page).to_have_url(_photo_url(app_url, photo_id(first, 4)))
    page.keyboard.press('[')
    expect(page).to_have_url(_photo_url(app_url, photo_id(first, 3)))


def test_stepping_crosses_into_the_next_month(stub, page, app_url):
    v, first = _open(stub, page, app_url)
    last = v.lib.months[0].count - 1
    page.goto(_photo_url(app_url, photo_id(first, last)))
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.keyboard.press('ArrowRight')
    expect(page).to_have_url(_photo_url(app_url, photo_id(v.lib.months[1].key, 0)))


def test_a_photo_opened_by_address_raises_no_page_error(stub, page, app_url):
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    _open(stub, page, app_url)
    page.keyboard.press('ArrowRight')
    expect(page.get_by_test_id('viewer-position')).to_have_text(re.compile(r'^5 of'))
    assert errors == []


def test_the_first_photo_has_no_previous(stub, page, app_url):
    _open(stub, page, app_url, index=0)
    expect(page.get_by_test_id('viewer-previous')).to_be_disabled()
    expect(page.get_by_test_id('viewer-next')).to_be_enabled()
    page.keyboard.press('ArrowLeft')
    expect(page.get_by_test_id('viewer-position')).to_have_text(re.compile(r'^1 of'))


def test_a_step_keeps_one_back_press_from_the_grid(stub, page, app_url):
    v = serve_viewer(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}')
    first = v.lib.months[0].key
    page.locator(f'[data-image-id="{photo_id(first, 1)}"]').click()
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.keyboard.press('ArrowRight')
    page.keyboard.press('ArrowRight')
    page.go_back()
    expect(page).to_have_url(f'{app_url}{LIBRARY_URL}')


def test_the_filmstrip_shows_the_photos_around_and_a_tile_opens_one(stub, page, app_url):
    _, first = _open(stub, page, app_url, index=5)
    # The strip fills its width, so how many photos it holds depends on the viewport; the open
    # photo is the one marked current and its neighbours are named by their place in the order.
    current = page.locator('[data-testid="filmstrip-item"][aria-current="true"]')
    expect(current).to_have_count(1, timeout=ACTION_TIMEOUT_MS)
    expect(current).to_have_attribute('aria-label', 'Open photo 6 of 1,204')
    expect(current).to_have_attribute('title', 'Open photo 6 of 1,204')
    for place in (3, 4, 5, 7, 8, 9):
        expect(
            page.get_by_role('button', name=f'Open photo {place} of 1,204', exact=True)
        ).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_role('button', name='Open photo 8 of 1,204', exact=True).click()
    expect(page).to_have_url(_photo_url(app_url, photo_id(first, 7)))


def test_escape_closes_and_returns_focus_to_the_tile(stub, page, app_url):
    v = serve_viewer(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}')
    first = v.lib.months[0].key
    tile = page.locator(f'[data-image-id="{photo_id(first, 1)}"]')
    tile.click()
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.keyboard.press('Escape')
    expect(page).to_have_url(f'{app_url}{LIBRARY_URL}')
    expect(tile).to_be_focused(timeout=ACTION_TIMEOUT_MS)


def test_close_on_a_shared_link_goes_to_the_library(stub, page, app_url):
    _open(stub, page, app_url)
    page.get_by_test_id('viewer-close').click()
    expect(page).to_have_url(f'{app_url}{LIBRARY_URL}')


def test_favourite_key_writes_and_offers_undo(stub, page, app_url):
    v, first = _open(stub, page, app_url)
    fav = page.get_by_test_id('viewer-favourite')
    expect(fav).to_have_attribute('aria-pressed', 'false')
    with expect_handled(page, lambda r: r.method == 'POST' and 'annotations' in r.url):
        page.keyboard.press('f')
    expect(fav).to_have_attribute('aria-pressed', 'true')
    assert photo_id(first, 3) in v.favourite
    expect(page.get_by_text('1 photo added to favorites')).to_be_visible()
    page.keyboard.press('f')
    expect(fav).to_have_attribute('aria-pressed', 'false')


def test_pick_reject_and_unflag_keys_mark_the_photo(stub, page, app_url):
    v, first = _open(stub, page, app_url)
    marks = []
    for key in ('p', 'x', 'u'):
        with expect_handled(page, lambda r: r.method == 'POST' and 'annotations' in r.url):
            page.keyboard.press(key)
        marks.append(v.pick[photo_id(first, 3)])
        # The page drops a key while the previous mark is still in flight; the favourite button is
        # disabled for exactly that time, so the next key waits for it rather than for a clock.
        expect(page.get_by_test_id('viewer-favourite')).to_be_enabled()
    assert marks == ['pick', 'reject', 'none']


def test_delete_moves_to_trash_and_carries_on_with_the_next_photo(stub, page, app_url):
    v, first = _open(stub, page, app_url)
    with expect_handled(page, lambda r: r.method == 'POST' and r.url.endswith('/photos/trash')):
        page.keyboard.press('Delete')
    assert photo_id(first, 3) in v.trashed
    expect(page).to_have_url(_photo_url(app_url, photo_id(first, 4)))
    expect(page.get_by_text('1 photo moved to trash')).to_be_visible()


def test_the_keys_leave_a_text_field_alone(stub, page, app_url):
    v, first = _open(stub, page, app_url)
    page.evaluate(
        "() => { const i = document.createElement('input'); i.id = 'probe'; "
        "document.querySelector('[data-testid=photo-viewer]').appendChild(i); i.focus(); }"
    )
    page.keyboard.type('fp]')
    assert not v.favourite
    expect(page).to_have_url(_photo_url(app_url, photo_id(first, 3)))


def test_faces_draw_on_request_named_by_person(stub, page, app_url):
    v = serve_viewer(stub)
    first = v.lib.months[0].key
    v.faces[photo_id(first, 3)] = [
        {'face_id': 'f1', 'box': [0.1, 0.2, 0.3, 0.5], 'person_id': 'per-1', 'name': 'Ana'},
        {'face_id': 'f2', 'box': [0.6, 0.2, 0.8, 0.5], 'person_id': None, 'name': None},
    ]
    page.set_viewport_size(DESKTOP)
    page.goto(_photo_url(app_url, photo_id(first, 3)))
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('face-box')).to_have_count(0)
    page.get_by_test_id('viewer-faces').click()
    boxes = page.get_by_test_id('face-box')
    expect(boxes).to_have_count(2)
    expect(boxes.first).to_contain_text('Ana')
    expect(boxes.nth(1)).to_contain_text('Unnamed person')
    img = page.get_by_test_id('stage-overlay').bounding_box()
    box = boxes.first.bounding_box()
    assert abs(box['x'] - (img['x'] + img['width'] * 0.1)) < 3
    assert abs(box['width'] - img['width'] * 0.2) < 3
    page.get_by_test_id('viewer-faces').click()
    expect(boxes).to_have_count(0)


def _photo_with_three_faces(stub, page, app_url):
    v = serve_viewer(stub)
    first = v.lib.months[0].key
    v.faces[photo_id(first, 3)] = [
        {'face_id': 'f1', 'box': [0.1, 0.2, 0.3, 0.5], 'person_id': 'per-1', 'name': 'Ana'},
        {'face_id': 'f2', 'box': [0.4, 0.2, 0.5, 0.5], 'person_id': 'per-2', 'name': None},
        {'face_id': 'f3', 'box': [0.6, 0.2, 0.8, 0.5], 'person_id': None, 'name': None},
    ]
    page.set_viewport_size(DESKTOP)
    page.goto(_photo_url(app_url, photo_id(first, 3)))
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    return v


def test_tab_reaches_a_face_box_that_belongs_to_a_person(stub, page, app_url):
    _photo_with_three_faces(stub, page, app_url)
    page.get_by_test_id('viewer-faces').click()
    boxes = page.get_by_test_id('face-box')
    expect(boxes).to_have_count(3)
    expect(boxes.first).to_have_attribute('title', 'Ana')
    page.get_by_test_id('viewer-faces').focus()
    reached = []
    for _ in range(25):
        page.keyboard.press('Tab')
        reached.append(page.evaluate('document.activeElement.dataset.testid ?? null'))
        if reached[-1] == 'face-box':
            break
    assert 'face-box' in reached, reached
    assert page.evaluate("document.activeElement.getAttribute('href')").endswith(
        '/library/people/per-1'
    )


def test_tab_reaches_every_face_box_and_an_ungrouped_face_says_why_it_has_no_act(
    stub, page, app_url
):
    _photo_with_three_faces(stub, page, app_url)
    page.get_by_test_id('viewer-faces').click()
    expect(page.get_by_test_id('face-box')).to_have_count(3)
    page.get_by_test_id('viewer-faces').focus()
    reached = set()
    for _ in range(40):
        page.keyboard.press('Tab')
        reached.add(page.evaluate('document.activeElement.dataset.faceId ?? null'))
    assert {'f1', 'f2', 'f3'} <= reached, reached
    ungrouped = page.get_by_test_id('info-people').get_by_test_id('info-face').nth(2)
    expect(ungrouped.get_by_test_id('info-face-reason')).to_have_text(
        'Not grouped into a person yet'
    )


def test_the_people_section_lists_every_face_and_an_unnamed_one_can_be_named(stub, page, app_url):
    _photo_with_three_faces(stub, page, app_url)
    stub.on('GET', r'/library/people/per-2$', {'revision': 3})
    stub.on('PATCH', r'/library/people/per-2$', {'revision': 4})
    faces = page.get_by_test_id('info-people').get_by_test_id('info-face')
    expect(faces).to_have_count(3)
    expect(faces.nth(0)).to_contain_text('Ana')
    expect(faces.nth(1)).to_contain_text('Unnamed person')
    expect(faces.nth(2)).to_contain_text('Unnamed person')
    naming = page.get_by_test_id('name-person')
    expect(naming).to_have_count(1)
    naming.click()
    dialog = page.get_by_role('dialog', name='Name this person')
    dialog.get_by_test_id('person-name-input').fill('Bruno')
    dialog.get_by_test_id('person-name-save').click()
    expect(page.get_by_text('Named Bruno')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    patch = next(c for c in stub.calls if c[0] == 'PATCH')
    assert patch[2]['name'] == 'Bruno' and patch[2]['expected_revision'] == 3


def test_a_photo_without_faces_says_so(stub, page, app_url):
    _open(stub, page, app_url)
    faces = page.get_by_test_id('viewer-faces')
    expect(faces).to_be_disabled()
    expect(faces).to_have_attribute('title', 'No faces were found in this photo')


def test_zoom_in_changes_the_zoom_and_fit_returns_to_the_whole_photo(stub, page, app_url):
    _open(stub, page, app_url)
    zoom = page.get_by_test_id('viewer-zoom')
    page.get_by_test_id('viewer-fit').wait_for(timeout=ACTION_TIMEOUT_MS)
    expect(zoom).to_have_text(re.compile(r'^\d+%$'), timeout=ACTION_TIMEOUT_MS)
    fitted = zoom.inner_text()
    page.get_by_role('button', name='Zoom in').click()
    expect(zoom).not_to_have_text(fitted, timeout=ACTION_TIMEOUT_MS)
    page.keyboard.press('0')
    expect(zoom).to_have_text(fitted, timeout=ACTION_TIMEOUT_MS)


def test_a_photo_that_cannot_be_read_shows_the_failure_with_retry(stub, page, app_url):
    v = serve_viewer(stub)
    stub.on('GET', r'/library/photos/[^/]+$', (500, {'detail': 'This photo could not be read.'}))
    page.set_viewport_size(DESKTOP)
    page.goto(_photo_url(app_url, photo_id(v.lib.months[0].key, 1)))
    expect(page.get_by_test_id('error-state')).to_contain_text(
        'This photo could not be read.', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_role('button', name='Retry')).to_be_visible()


def test_neighbours_failing_leaves_the_photo_open_with_the_arrows_off(stub, page, app_url):
    v = serve_viewer(stub)
    stub.on('GET', r'/library/photos/[^/]+/neighbours$', (500, {'detail': 'no'}))
    page.set_viewport_size(DESKTOP)
    page.goto(_photo_url(app_url, photo_id(v.lib.months[0].key, 3)))
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('viewer-context-failed')).to_be_visible()
    expect(page.get_by_test_id('viewer-next')).to_be_disabled()


def test_at_430_the_acts_are_reachable_without_sideways_scroll(stub, page, app_url):
    _open(stub, page, app_url, viewport=NARROW)
    assert page.evaluate('document.documentElement.scrollWidth') <= 430
    for testid in ('viewer-close', 'viewer-favourite', 'viewer-more'):
        box = page.get_by_test_id(testid).bounding_box()
        assert box['height'] >= 43, (testid, box)
    page.get_by_test_id('viewer-more').click()
    for name in ('Mark as pick', 'Mark as reject', 'Zoom in', 'Move to trash'):
        expect(page.get_by_role('menuitem', name=name)).to_be_visible()


def test_the_info_panel_shows_each_value_with_where_it_came_from(stub, page, app_url):
    _open(stub, page, app_url)
    panel = page.get_by_test_id('info-panel')
    expect(panel.get_by_test_id('info-time')).to_have_text(
        re.compile(r'^Dec 25, 2024, 12:00:00 PM$')
    )
    expect(panel.get_by_test_id('info-offset')).to_have_text('UTC+00:00')
    expect(panel.get_by_test_id('info-place')).to_contain_text('Faro, Portugal')
    expect(panel.get_by_test_id('info-coordinates')).to_have_text('38.7223, -9.1393')
    sources = panel.get_by_test_id('info-source')
    expect(sources.filter(has_text='From the capture time in the file')).to_have_count(1)
    expect(sources.filter(has_text='From the GPS position in the file')).to_have_count(1)
    expect(panel.get_by_test_id('info-objects')).to_contain_text('bicycle')
    expect(panel.get_by_test_id('info-objects')).to_contain_text('dog')
    expect(panel.get_by_test_id('info-ocr')).to_have_text('Rua Augusta 24')
    expect(panel.get_by_test_id('info-keywords')).to_contain_text('Travel/Portugal')
    expect(panel.get_by_test_id('info-albums')).to_contain_text('Summer in Portugal')
    expect(panel.get_by_test_id('info-file')).to_have_text('IMG_0003.JPG')
    # The served kind and size, never a dash for a file the server sized.
    expect(panel.get_by_test_id('file-facts')).to_contain_text('JPEG · 4.2 MB')


def test_a_photo_taken_near_a_landmark_says_so_in_its_place_line(stub, page, app_url):
    v = serve_viewer(stub)
    first = v.lib.months[0].key
    v.landmarks[photo_id(first, 3)] = {
        'key': 'point:08f2a1c9-4d3b-4e7a-9c11-5b6e0d3f7a01',
        'name': 'Belem Tower',
    }
    page.set_viewport_size(DESKTOP)
    page.goto(_photo_url(app_url, photo_id(first, 3)))
    expect(page.get_by_test_id('info-place')).to_have_text(
        'Near Belem Tower, Faro, Portugal', timeout=ACTION_TIMEOUT_MS
    )


def test_a_value_you_set_says_so(stub, page, app_url):
    v = serve_viewer(stub)
    first = v.lib.months[0].key
    v.overrides[photo_id(first, 3)] = [{'field': 'taken_local', 'value': 'x', 'op_id': 'op-1'}]
    page.set_viewport_size(DESKTOP)
    page.goto(_photo_url(app_url, photo_id(first, 3)))
    expect(page.get_by_test_id('info-source').filter(has_text='Set by you')).to_have_count(
        1, timeout=ACTION_TIMEOUT_MS
    )


def test_the_panel_still_shows_the_values_when_the_sources_cannot_be_read(stub, page, app_url):
    v = serve_viewer(stub)
    stub.on('GET', r'/library/media/[^/]+/metadata$', (500, {'detail': 'no'}))
    page.set_viewport_size(DESKTOP)
    page.goto(_photo_url(app_url, photo_id(v.lib.months[0].key, 3)))
    expect(page.get_by_test_id('info-time')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_text('Where each value came from could not be read.')).to_be_visible()
    expect(page.get_by_role('button', name='Retry')).to_be_visible()


def test_the_info_button_hides_and_shows_the_panel(stub, page, app_url):
    _open(stub, page, app_url)
    expect(page.get_by_test_id('viewer-info')).to_be_visible()
    page.get_by_test_id('viewer-info-toggle').click()
    expect(page.get_by_test_id('viewer-info')).to_have_count(0)
    page.get_by_test_id('viewer-info-toggle').click()
    expect(page.get_by_test_id('viewer-info')).to_be_visible()


def test_at_430_the_panel_is_closed_and_opens_over_the_picture(stub, page, app_url):
    _open(stub, page, app_url, viewport=NARROW)
    expect(page.get_by_test_id('viewer-info')).to_have_count(0)
    page.get_by_test_id('viewer-info-toggle').click()
    expect(page.get_by_test_id('viewer-info')).to_be_visible()
    expect(page.get_by_test_id('info-time')).to_be_visible()
    assert page.evaluate('document.documentElement.scrollWidth') <= 430


def test_at_768_the_panel_is_closed_so_the_photo_keeps_the_window(stub, page, app_url):
    # A 384 px column beside the photo left a tablet window half a photo.
    _open(stub, page, app_url, viewport={'width': 768, 'height': 900})
    expect(page.get_by_test_id('viewer-info')).to_have_count(0)
    assert page.get_by_test_id('viewer-stage').bounding_box()['width'] >= 700
    page.get_by_test_id('viewer-info-toggle').click()
    expect(page.get_by_test_id('viewer-info')).to_be_visible()


def test_from_1024_the_panel_sits_beside_the_photo(stub, page, app_url):
    _open(stub, page, app_url, viewport={'width': 1024, 'height': 800})
    expect(page.get_by_test_id('viewer-info')).to_be_visible()
    stage = page.get_by_test_id('viewer-stage').bounding_box()
    info = page.get_by_test_id('viewer-info').bounding_box()
    assert info['x'] >= stage['x'] + stage['width'] - 1


PHOTO_READS = r'/library/photos/[^/]+(?:/neighbours)?$'


def _open_held(stub, page, app_url, *, fail, viewport=DESKTOP):
    v = serve_viewer(stub)
    hold(stub, PHOTO_READS, fail=fail)
    page.set_viewport_size(viewport)
    page.goto(_photo_url(app_url, photo_id(v.lib.months[0].key, 3)))


def test_a_loading_photo_shows_the_real_layout_not_a_lone_box(stub, page, app_url):
    _open_held(stub, page, app_url, fail=False)
    expect(page.get_by_test_id('viewer-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('filmstrip-skeleton')).to_be_visible()
    panel = page.get_by_test_id('viewer-info')
    expect(panel.get_by_test_id('info-skeleton-heading')).to_have_count(9)
    expect(page.get_by_test_id('viewer-more')).to_be_disabled()
    expect(page.get_by_test_id('viewer-more')).to_have_attribute(
        'title', 'Available once the photo has loaded'
    )


def test_a_photo_that_did_not_load_is_centred_and_says_what_is_off_and_why(stub, page, app_url):
    _open_held(stub, page, app_url, fail=True)
    failed = page.get_by_test_id('viewer-failed')
    expect(failed).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    stage = page.get_by_test_id('viewer-stage').bounding_box()
    box = page.get_by_test_id('error-state').bounding_box()
    assert abs((box['x'] + box['width'] / 2) - (stage['x'] + stage['width'] / 2)) <= 8
    assert abs((box['y'] + box['height'] / 2) - (stage['y'] + stage['height'] / 2)) <= 8
    expect(page.get_by_test_id('info-missing')).to_have_text(
        'No details while the photo is missing'
    )
    reason = 'The photo did not load, so there is nothing to act on'
    for testid in ('viewer-more', 'viewer-favourite', 'viewer-info-toggle'):
        expect(page.get_by_test_id(testid)).to_be_disabled()
        expect(page.get_by_test_id(testid)).to_have_attribute('title', reason)


def test_at_430_the_failed_photo_box_clears_the_previous_and_next_buttons(stub, page, app_url):
    _open_held(stub, page, app_url, fail=True, viewport=NARROW)
    expect(page.get_by_test_id('viewer-failed')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    box = page.get_by_test_id('error-state').bounding_box()
    previous = page.get_by_test_id('viewer-previous').bounding_box()
    following = page.get_by_test_id('viewer-next').bounding_box()
    assert box['x'] >= previous['x'] + previous['width'], (box, previous)
    assert box['x'] + box['width'] <= following['x'], (box, following)


def test_at_430_the_zoom_acts_are_in_the_more_menu_and_zoom(stub, page, app_url):
    _open(stub, page, app_url, viewport=NARROW)
    expect(page.get_by_role('group', name='Zoom')).to_be_hidden()
    page.get_by_test_id('viewer-more').click()
    for name in ('Zoom in', 'Zoom out', 'Fit', '100%'):
        expect(page.get_by_role('menuitem', name=name)).to_be_visible()
    expect(page.get_by_role('menuitem', name='Zoom out')).to_be_disabled()
    page.get_by_role('menuitem', name='Zoom in').click()
    page.get_by_test_id('viewer-more').click()
    expect(page.get_by_role('menuitem', name='Zoom out')).to_be_enabled(timeout=ACTION_TIMEOUT_MS)
    page.get_by_role('menuitem', name='Fit').click()
    page.get_by_test_id('viewer-more').click()
    expect(page.get_by_role('menuitem', name='Zoom out')).to_be_disabled(timeout=ACTION_TIMEOUT_MS)


def _preview_answers(stub, state):
    def preview(_request, match):
        if state['status'] == 200:
            return (200, picture(match.group(1)), 'image/svg+xml')
        return (state['status'], {'detail': state['detail']})

    stub.on('GET', r'/library/photos/([^/]+)/preview$', preview)


def test_a_preview_the_engine_cannot_make_shows_its_message_and_retry_shows_the_photo(
    stub, page, app_url
):
    v = serve_viewer(stub)
    down = {
        'error': 'image_engine_unavailable',
        'message': 'The image engine is not running. Start it, or ask the administrator.',
    }
    state = {'status': 503, 'detail': down}
    _preview_answers(stub, state)
    page.set_viewport_size(DESKTOP)
    first = v.lib.months[0].key
    page.goto(_photo_url(app_url, photo_id(first, 3)))
    failed = page.get_by_test_id('viewer-picture-failed')
    expect(failed).to_contain_text(down['message'], timeout=ACTION_TIMEOUT_MS)
    # The rest of the viewer keeps working beside the failed picture.
    expect(page.get_by_test_id('viewer-next')).to_be_enabled()
    state['status'] = 200
    failed.get_by_role('button', name='Retry').click()
    expect(failed).to_have_count(0)
    expect(page.get_by_test_id('viewer-image')).to_have_attribute('data-loaded', 'true')


@pytest.mark.parametrize(
    ('status', 'detail'),
    [
        (404, {'error': 'source_missing', 'message': 'The original file is gone from disk.'}),
        (409, {'error': 'source_changed', 'message': 'The file changed after it was ingested.'}),
    ],
)
def test_a_missing_or_changed_original_shows_its_served_message(
    stub, page, app_url, status, detail
):
    v = serve_viewer(stub)
    _preview_answers(stub, {'status': status, 'detail': detail})
    page.set_viewport_size(DESKTOP)
    page.goto(_photo_url(app_url, photo_id(v.lib.months[0].key, 3)))
    expect(page.get_by_test_id('viewer-picture-failed')).to_contain_text(
        detail['message'], timeout=ACTION_TIMEOUT_MS
    )
