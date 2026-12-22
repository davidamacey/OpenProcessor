"""Plate text as a first-class part of the library (pending wave run; headed with DISPLAY=:11):
the photo's readings in the info panel with the served agreement words, an edit that sticks,
"Use this reading" when the readers disagree, "Not a plate" after a confirm, the plate boxes over
the picture, Settings > Privacy (on by default, disabled with a reason when the detector is not
installed, a confirm before turning off), the plate chip of the photo lists, and the Vehicles page:
the list, the search box, the sorts a search serves, one vehicle's sightings and the viewer opened at the plates."""

from __future__ import annotations

import re

from harness.constants import ACTION_TIMEOUT_MS
from plate_text_stub import (
    OFF_SENTENCE,
    UNAVAILABLE,
    UNAVAILABLE_SENTENCE,
    WORD_AGREE,
    WORD_DISAGREE,
    Plates,
    reading,
    serve_plates,
)
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, photo_id
from viewer_stub import Viewer


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
DISAGREE = {'line_reader': 'AB-123-CD', 'ocr': 'A8-123-CD'}


def _until(page, done, what):
    """Waits (bounded) for the stub to have recorded what `done()` looks for: a checked box or a chip
    shows before the request that carries it has been answered."""
    for _ in range(100):
        if done():
            return
        page.wait_for_timeout(100)
    raise AssertionError(f'the stub never recorded {what}')


def _photo(stub, **over):
    """A plates stub with two readings on the first photo of the library."""
    p = serve_plates(stub, Plates(**over))
    first = p.viewer.lib.months[0].key
    image_id = photo_id(first, 3)
    p.readings[image_id] = [
        reading('b1', 'AB-123-CD'),
        reading(
            'b2',
            'A8-123-CD',
            agreement='disagree',
            texts=DISAGREE,
            tier='partial',
            box=[0.1, 0.2, 0.3, 0.28],
            vehicle='veh-2',
        ),
    ]
    p.refresh(image_id)
    return p, image_id


def _open_photo(page, app_url, image_id, viewport=DESKTOP, query=''):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}/photo/{image_id}{query}')
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_the_info_panel_lists_the_readings_with_the_served_words(stub, page, app_url):
    _, image_id = _photo(stub)
    _open_photo(page, app_url, image_id)
    section = page.get_by_test_id('info-plates')
    expect(section.get_by_role('heading', name='Plate text')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    expect(section.get_by_test_id('plate-text')).to_have_text(['AB-123-CD', 'A8-123-CD'])
    expect(section.get_by_test_id('plate-agreement')).to_have_text([WORD_AGREE, WORD_DISAGREE])
    expect(section.get_by_test_id('plate-use-reading')).to_have_count(2)


def test_use_this_reading_takes_the_other_readers_text_and_marks_it_corrected(stub, page, app_url):
    p, image_id = _photo(stub)
    _open_photo(page, app_url, image_id)
    page.get_by_role('button', name='Use this reading: AB-123-CD').nth(0).click()
    expect(page.get_by_test_id('plate-corrected')).to_have_count(1, timeout=ACTION_TIMEOUT_MS)
    assert p.corrections == [(image_id, 'b2', 'AB-123-CD')]
    stub.assert_fail_closed()


def test_an_edit_sticks_and_a_refused_text_shows_the_servers_sentence(stub, page, app_url):
    p, image_id = _photo(stub)
    _open_photo(page, app_url, image_id)
    row = page.get_by_test_id('plate-reading').first
    row.get_by_test_id('plate-edit').click()
    field = row.get_by_test_id('plate-edit-input')
    field.fill('AB#123')
    row.get_by_test_id('plate-edit-save').click()
    expect(page.get_by_test_id('plate-error')).to_contain_text('letters, digits')
    field.fill('AB-124-CD')
    row.get_by_test_id('plate-edit-save').click()
    expect(page.get_by_test_id('plate-text').first).to_have_text(
        'AB-124-CD', timeout=ACTION_TIMEOUT_MS
    )
    assert p.corrections[-1] == (image_id, 'b1', 'AB-124-CD')
    page.reload()
    expect(page.get_by_test_id('plate-text').first).to_have_text(
        'AB-124-CD', timeout=ACTION_TIMEOUT_MS
    )


def test_not_a_plate_asks_first_and_then_removes_the_reading(stub, page, app_url):
    p, image_id = _photo(stub)
    _open_photo(page, app_url, image_id)
    page.get_by_test_id('plate-not-a-plate').first.click()
    assert p.rejections == []
    page.get_by_role('dialog', name='Not a plate').get_by_role('button', name='Not a plate').click()
    expect(page.get_by_test_id('plate-reading')).to_have_count(1, timeout=ACTION_TIMEOUT_MS)
    assert p.rejections == [(image_id, 'b1')]


def test_the_plate_boxes_show_over_the_picture_and_a_plate_list_opens_with_them(
    stub, page, app_url
):
    _, image_id = _photo(stub)
    _open_photo(page, app_url, image_id)
    expect(page.get_by_test_id('plate-box')).to_have_count(0)
    page.get_by_test_id('viewer-plates').click()
    expect(page.get_by_test_id('plate-box')).to_have_count(2, timeout=ACTION_TIMEOUT_MS)
    # Opened from a list narrowed by a plate, the boxes are already on.
    _open_photo(page, app_url, image_id, query='?plate_text=AB-123-CD&plate_text_match=exact')
    expect(page.get_by_test_id('plate-box')).to_have_count(2, timeout=ACTION_TIMEOUT_MS)


def test_a_photo_with_no_plate_has_no_toggle_and_off_says_so_in_the_servers_words(
    stub, page, app_url
):
    p, image_id = _photo(stub)
    other = photo_id(p.viewer.lib.months[0].key, 4)
    p.readings[other] = []
    p.refresh(other)
    _open_photo(page, app_url, other)
    expect(page.get_by_test_id('viewer-plates')).to_have_count(0)
    expect(page.get_by_test_id('plate-state')).to_have_attribute('data-state', 'none_found')
    p.mode = 'off'
    p.refresh(image_id)
    _open_photo(page, app_url, image_id)
    expect(page.get_by_test_id('plate-state')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('plate-reading')).to_have_count(0)


# --- Settings > Privacy --------------------------------------------------------------------


def _settings(page, app_url, viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}/settings')
    expect(page.get_by_test_id('privacy-table')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _pick_mode(page, label):
    page.get_by_test_id('privacy-mode').get_by_role('radio', name=label).click()
    page.get_by_test_id('save-bar').get_by_role('button', name='Save').click()


def test_plates_are_on_by_default_and_turning_them_off_asks_first(stub, page, app_url):
    p, _ = _photo(stub)
    _settings(page, app_url)
    modes = page.get_by_test_id('privacy-mode').get_by_role('radio')
    expect(modes.nth(1)).to_have_attribute('aria-checked', 'true')
    _pick_mode(page, 'Do not keep text')
    assert p.privacy_writes == []
    page.get_by_role('dialog').get_by_role('button', name='Turn off and remove').click()
    _until(
        page,
        lambda: p.privacy_writes and p.privacy_writes[-1]['plate_mode'] == 'off',
        'the off write',
    )
    expect(modes.nth(0)).to_have_attribute('aria-checked', 'true', timeout=ACTION_TIMEOUT_MS)
    _pick_mode(page, 'Keep the text')
    _until(
        page,
        lambda: len(p.privacy_writes) == 2 and p.privacy_writes[-1]['plate_mode'] == 'raw',
        'the second privacy write',
    )


def test_turning_plates_on_is_not_offered_when_the_detector_is_not_installed(stub, page, app_url):
    _photo(stub, mode='off', available=False, reason='model_not_built')
    _settings(page, app_url)
    expect(
        page.get_by_test_id('privacy-mode').get_by_role('radio', name='Keep the text')
    ).to_be_disabled()
    expect(page.get_by_text(UNAVAILABLE_SENTENCE, exact=False).first).to_be_visible()


def test_a_refused_turn_on_shows_the_servers_sentence(stub, page, app_url):
    p, _ = _photo(stub, mode='off')
    _settings(page, app_url)
    # The page was read while the detector was installed; the server now refuses with its own sentence.
    p.available = False
    _pick_mode(page, 'Keep the text')
    expect(page.get_by_test_id('privacy-error')).to_have_text(UNAVAILABLE)


def test_a_plate_the_detector_missed_is_drawn_and_typed_without_naming_a_vehicle(
    stub, page, app_url
):
    p, _ = _photo(stub)
    other = photo_id(p.viewer.lib.months[0].key, 4)
    p.readings[other] = []
    p.refresh(other)
    _open_photo(page, app_url, other)
    page.get_by_test_id('plate-add').click()
    expect(page.get_by_test_id('draw-face')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('draw-confirm').click()
    page.get_by_test_id('draw-plate-text').fill('NOCAR 1')
    page.get_by_test_id('draw-plate-save').click()
    expect(page.get_by_test_id('draw-plate-error')).to_contain_text('does not lie inside a vehicle')
    page.get_by_test_id('draw-plate-text').fill('ZZ 99')
    page.get_by_test_id('draw-plate-save').click()
    expect(page.get_by_test_id('plate-text')).to_have_text(['ZZ 99'], timeout=ACTION_TIMEOUT_MS)
    assert [(i, t) for i, _, t in p.draws] == [(other, 'ZZ 99')]
    assert p.draws[0][1] == [0.4, 0.4, 0.6, 0.6]
    stub.assert_fail_closed()


# --- Settings: the estimate and removing all plate text ------------------------------------


def test_the_turn_on_estimate_is_the_servers_sentence_while_reading_is_off(stub, page, app_url):
    _photo(stub, mode='off')
    _settings(page, app_url)
    expect(page.get_by_test_id('plate-estimate')).to_have_text(
        '1,204 photos hold a vehicle large enough to read a plate.', timeout=ACTION_TIMEOUT_MS
    )


def test_remove_all_plate_text_asks_first_and_starts_the_removal_while_reading_is_off(
    stub, page, app_url
):
    p, _ = _photo(stub, mode='off')
    _settings(page, app_url)
    page.get_by_test_id('plate-remove-open').click()
    assert p.purges == []
    page.get_by_role('dialog').get_by_role('button', name='Remove all plate text').click()
    expect(page.get_by_role('dialog')).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('followed-job')).to_have_text(
        'Remove all plate text finished', timeout=ACTION_TIMEOUT_MS
    )
    assert len(p.purges) == 1 and len(p.purges[0]) >= 8


def test_there_is_no_remove_button_while_reading_is_on(stub, page, app_url):
    _photo(stub)
    _settings(page, app_url)
    expect(page.get_by_test_id('plate-remove-open')).to_have_count(0)


# --- Plates to check -------------------------------------------------------------------------


def test_vehicles_lists_the_plates_to_check_as_a_chip_and_a_list_asked_of_the_server(
    stub, page, app_url
):
    p, _ = _photo(stub)
    _vehicles(page, app_url)
    page.get_by_test_id('vehicles-to-check').click()
    chip = page.get_by_test_id('filter-chip')
    expect(chip).to_have_text(re.compile(r'Plate text: To check'), timeout=ACTION_TIMEOUT_MS)
    _until(
        page,
        lambda: any(r.get('plate_text_to_check') == ['true'] for r in p.viewer.lib.photo_requests),
        'a photo list asked for the plates to check',
    )
    chip.get_by_test_id('filter-chip-remove').click()
    expect(chip).to_have_count(0)


# --- Search ------------------------------------------------------------------------------


def test_a_plate_in_the_address_shows_as_a_chip_and_narrows_the_list(stub, page, app_url):
    p, _ = _photo(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}?plate_text=ABC-123&plate_text_match=fuzzy')
    chip = page.get_by_test_id('filter-chip')
    expect(chip).to_have_text(
        re.compile(r'Plate text: ABC-123 \(close\)'), timeout=ACTION_TIMEOUT_MS
    )
    asked = p.viewer.lib.photo_requests
    assert asked and asked[-1]['plate_text'] == ['ABC-123']
    assert asked[-1]['plate_text_match'] == ['fuzzy']
    chip.get_by_test_id('filter-chip-remove').click()
    expect(chip).to_have_count(0)


# --- Vehicles ----------------------------------------------------------------------------


def _vehicles(page, app_url, viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}/vehicles')
    expect(page.get_by_test_id('vehicles-grid')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_the_sidebar_has_vehicles_next_to_people(stub, page, app_url):
    serve_plates(stub, Plates())
    _vehicles(page, app_url)
    nav = page.get_by_role('navigation', name='Library')
    expect(nav.get_by_role('link', name='Vehicles')).to_have_attribute('aria-current', 'page')
    labels = nav.get_by_role('link').all_inner_texts()
    assert labels.index('Vehicles') == labels.index('People') + 1


def test_the_page_lists_vehicles_in_plate_order_with_the_last_seen(stub, page, app_url):
    serve_plates(stub, Plates())
    _vehicles(page, app_url)
    expect(page.get_by_role('heading', level=1)).to_have_text('Vehicles')
    cards = page.get_by_test_id('vehicle-card')
    expect(cards).to_have_text(
        [
            re.compile(r'AB-123-CD\s*12 photos'),
            re.compile(r'KLM 4567\s*3 photos'),
            re.compile(r'XY-999-ZZ\s*40 photos'),
        ]
    )
    expect(cards.first).to_contain_text('last seen Jun 3, 2024')
    # Without a search the server serves the plate order only, so there is nothing to pick.
    expect(page.get_by_role('radio', name='Last seen')).to_have_count(0)


def test_a_search_serves_more_sorts_and_the_plate_search_asks_the_server(stub, page, app_url):
    p = serve_plates(stub, Plates())
    _vehicles(page, app_url)
    page.get_by_test_id('vehicles-search').fill('9')
    page.get_by_test_id('vehicles-find').click()
    expect(page.get_by_role('radio', name='Last seen')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_role('radio', name='Most sightings').check()
    expect(page.get_by_test_id('vehicle-card').first).to_contain_text('XY-999-ZZ')
    assert p.vehicle_queries[-1]['sort'] == ['count']
    page.get_by_test_id('vehicles-search').fill('ab123cd')
    page.get_by_test_id('vehicles-find').click()
    expect(page.get_by_test_id('vehicle-card')).to_have_count(1, timeout=ACTION_TIMEOUT_MS)
    assert p.vehicle_queries[-1]['q'] == ['ab123cd']
    page.get_by_test_id('vehicles-search').fill('NOPE999')
    page.get_by_test_id('vehicles-find').click()
    expect(page.get_by_test_id('empty-state')).to_contain_text('No vehicle has this plate')


def test_more_vehicles_come_by_the_served_cursor(stub, page, app_url):
    p = serve_plates(stub, Plates(page_size=2))
    _vehicles(page, app_url)
    # The footer asks for the next page by itself once it is in view, so the second page may be
    # in already; what counts is that it was asked by the served cursor.
    expect(page.get_by_test_id('vehicle-card')).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    assert [q.get('cursor') for q in p.vehicle_queries][:2] == [None, ['2']]


def test_off_says_so_in_the_servers_sentence(stub, page, app_url):
    serve_plates(stub, Plates(mode='off'))
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/vehicles')
    expect(page.get_by_test_id('empty-state')).to_contain_text(
        OFF_SENTENCE, timeout=ACTION_TIMEOUT_MS
    )


def test_a_vehicle_opens_its_sightings_and_a_sighting_opens_the_viewer_at_the_plates(
    stub, page, app_url
):
    p, _ = _photo(stub)
    _vehicles(page, app_url)
    page.get_by_test_id('vehicle-card').filter(has_text='AB-123-CD').click()
    expect(page.get_by_role('heading', level=1)).to_have_text('AB-123-CD')
    expect(page.get_by_test_id('vehicle-sighting').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('vehicle-sighting').first.click()
    expect(page).to_have_url(re.compile(r'plate_text=AB-123-CD'))
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert isinstance(p.viewer, Viewer)


def test_the_vehicles_page_fits_a_phone(stub, page, app_url):
    serve_plates(stub, Plates())
    _vehicles(page, app_url, NARROW)
    expect(page.get_by_test_id('vehicle-card').first).to_be_visible()
    overflow = page.evaluate('document.documentElement.scrollWidth > window.innerWidth')
    assert overflow is False
