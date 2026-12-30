"""The other metadata edits of the photo viewer: location, keywords, and the title and caption
fields. Each posts a dry run first and shows what it would change; applying records one
operation and offers Undo."""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from harness.screens import shot
from harness.waits import expect_handled
from held_library_reads import HeldReads
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, photo_id
from viewer_stub import serve_viewer


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}


def _open(stub, page, app_url, viewport=DESKTOP):
    v = serve_viewer(stub)
    page.set_viewport_size(viewport)
    first = v.lib.months[0].key
    page.goto(f'{app_url}{LIBRARY_URL}/photo/{photo_id(first, 3)}')
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    if viewport['width'] < 768:
        page.get_by_test_id('viewer-info-toggle').click()
    expect(page.get_by_test_id('info-time')).to_be_visible()
    return v, photo_id(first, 3)


def _posts(stub, suffix):
    return [c for c in stub.calls if c[0] == 'POST' and c[1].endswith(suffix)]


# --- location ---------------------------------------------------------------


def _location_dialog(page):
    page.get_by_test_id('edit-place').click()
    dialog = page.get_by_role('dialog', name='Set location')
    expect(dialog).to_be_visible()
    return dialog


def test_location_dry_run_then_apply_then_undo(stub, page, app_url):
    v, image_id = _open(stub, page, app_url)
    dialog = _location_dialog(page)
    field = dialog.get_by_test_id('location-input')
    field.fill('41.1579, -8.6291')
    sample = dialog.get_by_test_id('edit-sample')
    expect(sample).to_contain_text('Position', timeout=ACTION_TIMEOUT_MS)
    expect(sample).to_contain_text('38.7223, -9.1393')
    expect(sample).to_contain_text('41.1579, -8.6291')
    dry = _posts(stub, '/media/location')[-1][2]
    assert dry['dry_run'] is True
    assert (dry['lat'], dry['lon']) == (41.1579, -8.6291)
    assert v.edits.get(image_id) is None  # nothing written yet
    dialog.get_by_test_id('edit-apply').click()
    expect(page.get_by_text('Location set for 1 photo')).to_be_visible()
    assert v.edits[image_id]['location'] == {'latitude': 41.1579, 'longitude': -8.6291}
    expect(page.get_by_test_id('info-coordinates')).to_have_text('41.1579, -8.6291')
    expect(page.get_by_test_id('info-source').filter(has_text='Set by you')).to_have_count(1)
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_test_id('info-coordinates')).to_have_text('38.7223, -9.1393')


def test_location_says_what_is_wrong_with_the_text_and_blocks_apply(stub, page, app_url):
    _open(stub, page, app_url)
    dialog = _location_dialog(page)
    dialog.get_by_test_id('location-input').fill('95, 10')
    expect(dialog.get_by_test_id('location-help')).to_contain_text('latitude from -90 to 90')
    expect(dialog.get_by_test_id('edit-apply')).to_be_disabled()
    # the dialog opens on the photo's own position and may have tried that one before the text was typed
    sent = [body for _, _, body in _posts(stub, '/media/location')]
    assert [b for b in sent if not b['dry_run'] or (b['lat'], b['lon']) == (95, 10)] == []


def test_location_starts_from_the_photos_own_position(stub, page, app_url):
    _open(stub, page, app_url)
    dialog = _location_dialog(page)
    expect(dialog.get_by_test_id('location-input')).to_have_value('38.7223, -9.1393')


def test_location_shows_the_served_refusal(stub, page, app_url):
    _open(stub, page, app_url)
    stub.on(
        'POST',
        r'/library/media/location$',
        (409, {'detail': 'This library does not keep positions.'}),
    )
    dialog = _location_dialog(page)
    dialog.get_by_test_id('location-input').fill('41.1579, -8.6291')
    expect(dialog.get_by_test_id('edit-error')).to_have_text(
        'This library does not keep positions.', timeout=ACTION_TIMEOUT_MS
    )
    expect(dialog.get_by_test_id('edit-apply')).to_be_disabled()


# --- keywords ---------------------------------------------------------------


def _keyword_dialog(page):
    page.get_by_test_id('edit-keywords').click()
    dialog = page.get_by_role('dialog', name='Edit keywords')
    expect(dialog).to_be_visible()
    return dialog


def test_keywords_add_by_typing_with_a_dry_run_then_apply(stub, page, app_url):
    v, image_id = _open(stub, page, app_url)
    dialog = _keyword_dialog(page)
    expect(dialog.get_by_test_id('edit-apply')).to_be_disabled()
    field = dialog.get_by_test_id('keyword-input')
    field.fill('Family/Birthdays')
    field.press('Enter')
    expect(dialog.get_by_test_id('keywords-added')).to_contain_text('Family/Birthdays')
    expect(dialog.get_by_test_id('edit-sample')).to_contain_text(
        'Travel/Portugal, Family/Birthdays', timeout=ACTION_TIMEOUT_MS
    )
    dry = _posts(stub, '/media/keywords')[-1][2]
    assert dry['dry_run'] is True
    assert dry['add'] == ['Family/Birthdays'] and dry['remove'] == []
    dialog.get_by_test_id('edit-apply').click()
    expect(page.get_by_text('Keywords changed for 1 photo')).to_be_visible()
    expect(page.get_by_test_id('info-keywords')).to_contain_text('Family/Birthdays')
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_test_id('info-keywords')).not_to_contain_text('Family/Birthdays')
    assert v.edits[image_id] == {}


def test_keywords_suggest_the_librarys_own_while_typing(stub, page, app_url):
    _open(stub, page, app_url)
    dialog = _keyword_dialog(page)
    dialog.get_by_test_id('keyword-input').fill('spa')
    suggestions = dialog.get_by_test_id('keyword-suggestions')
    expect(suggestions).to_contain_text('Travel/Spain')
    expect(suggestions).to_contain_text('87')
    suggestions.get_by_role('button', name='Travel/Spain').click()
    expect(dialog.get_by_test_id('keywords-added')).to_contain_text('Travel/Spain')
    expect(dialog.get_by_test_id('keyword-input')).to_have_value('')


def test_keywords_remove_one_the_photo_has_and_take_it_back(stub, page, app_url):
    _open(stub, page, app_url)
    dialog = _keyword_dialog(page)
    toggle = dialog.get_by_test_id('keyword-toggle')
    toggle.click()
    expect(toggle).to_have_attribute('aria-pressed', 'true')
    expect(dialog.get_by_test_id('edit-sample')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert _posts(stub, '/media/keywords')[-1][2]['remove'] == ['Travel/Portugal']
    toggle.click()
    expect(dialog.get_by_test_id('edit-apply')).to_be_disabled()
    expect(dialog.get_by_test_id('edit-preview-idle')).to_be_visible()


def test_keywords_apply_says_why_it_is_off_in_the_keyword_words(stub, page, app_url):
    _open(stub, page, app_url)
    dialog = _keyword_dialog(page)
    apply = dialog.get_by_test_id('edit-apply')
    expect(apply).to_be_disabled()
    expect(apply).to_have_attribute('title', 'Add or remove a keyword first')


def test_keywords_add_needs_text(stub, page, app_url):
    _open(stub, page, app_url)
    dialog = _keyword_dialog(page)
    add = dialog.get_by_test_id('keyword-add')
    expect(add).to_be_disabled()
    expect(add).to_have_attribute('title', 'Type a keyword first')


def test_keywords_still_work_when_suggestions_cannot_be_read(stub, page, app_url):
    _open(stub, page, app_url)
    stub.on('GET', r'/library/keywords(\?|$)', (500, {'detail': 'no'}))
    dialog = _keyword_dialog(page)
    dialog.get_by_test_id('keyword-input').fill('Family')
    expect(dialog.get_by_test_id('keyword-suggestions')).to_have_count(0)
    dialog.get_by_test_id('keyword-add').click()
    expect(dialog.get_by_test_id('keywords-added')).to_contain_text('Family')


# --- title and caption ------------------------------------------------------


def test_title_and_caption_save_only_what_changed_and_offer_undo(stub, page, app_url):
    v, image_id = _open(stub, page, app_url)
    page.get_by_test_id('text-edit').click()
    save = page.get_by_test_id('text-save')
    expect(save).to_be_disabled()
    page.get_by_test_id('title-input').fill('Lisbon at dusk')
    expect(save).to_be_enabled()
    save.click()
    expect(page.get_by_text('Title and caption changed for 1 photo')).to_be_visible()
    write = _posts(stub, '/media/text')[-1][2]
    assert write['dry_run'] is False
    assert write['title'] == 'Lisbon at dusk' and write['caption'] is None
    expect(page.get_by_test_id('info-title')).to_have_text('Lisbon at dusk')
    expect(page.get_by_test_id('info-source').filter(has_text='Edited by you')).to_have_count(1)
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_test_id('info-title')).to_have_text('No title')
    assert v.edits[image_id] == {}


def test_machine_caption_is_labelled_as_the_models_and_apart_from_the_persons(stub, page, app_url):
    v = serve_viewer(stub)
    image_id = photo_id(v.lib.months[0].key, 3)
    v.machine_captions[image_id] = ('a dog running on a beach', 'Qwen3-VL-4B')
    for viewport in (DESKTOP, NARROW):
        page.set_viewport_size(viewport)
        page.goto(f'{app_url}{LIBRARY_URL}/photo/{image_id}')
        if viewport['width'] < 768:
            page.get_by_test_id('viewer-info-toggle').click()
        block = page.get_by_test_id('info-machine-caption')
        expect(block).to_contain_text('a dog running on a beach', timeout=ACTION_TIMEOUT_MS)
        expect(page.get_by_test_id('info-machine-caption-label')).to_contain_text(
            'Written by a model: Qwen3-VL-4B'
        )
        expect(page.get_by_test_id('info-caption')).to_have_text('No caption')
        shot(page, f'info-machine-caption-{viewport["width"]}')


def test_no_machine_caption_block_when_none_is_served(stub, page, app_url):
    _open(stub, page, app_url)
    expect(page.get_by_test_id('info-machine-caption')).to_have_count(0)


def test_title_and_caption_cancel_writes_nothing(stub, page, app_url):
    _open(stub, page, app_url)
    page.get_by_test_id('text-edit').click()
    page.get_by_test_id('caption-input').fill('A long day')
    page.get_by_role('button', name='Cancel').click()
    expect(page.get_by_test_id('text-form')).to_have_count(0)
    expect(page.get_by_test_id('info-caption')).to_have_text('No caption')
    assert _posts(stub, '/media/text') == []


def test_title_and_caption_show_the_served_refusal(stub, page, app_url):
    _open(stub, page, app_url)
    stub.on('POST', r'/library/media/text$', (422, {'detail': 'The title is too long.'}))
    page.get_by_test_id('text-edit').click()
    page.get_by_test_id('title-input').fill('x')
    page.get_by_test_id('text-save').click()
    expect(page.get_by_test_id('text-error')).to_have_text('The title is too long.')
    expect(page.get_by_test_id('text-form')).to_be_visible()


def test_at_430_a_dialog_fits_and_returns_focus(stub, page, app_url):
    _open(stub, page, app_url, NARROW)
    dialog = _keyword_dialog(page)
    box = dialog.get_by_test_id('keyword-input').bounding_box()
    assert box['x'] >= 0 and box['x'] + box['width'] <= 430
    assert page.evaluate('document.documentElement.scrollWidth') <= 430
    page.keyboard.press('Escape')
    expect(dialog).to_have_count(0)
    expect(page.get_by_test_id('edit-keywords')).to_be_focused()


# --- GPX --------------------------------------------------------------------


def _gpx_dialog(page):
    page.get_by_test_id('edit-gpx').click()
    dialog = page.get_by_role('dialog', name='Geotag from a GPX track')
    expect(dialog).to_be_visible()
    return dialog


def test_gpx_pick_a_track_dry_run_apply_undo(stub, page, app_url):
    v, image_id = _open(stub, page, app_url)
    dialog = _gpx_dialog(page)
    tracks = dialog.get_by_test_id('gpx-track')
    expect(tracks).to_have_count(1)
    expect(dialog.get_by_test_id('gpx-tracks')).to_contain_text('lisbon_walk.gpx')
    expect(dialog.get_by_test_id('edit-apply')).to_be_disabled()
    tracks.first.check()
    expect(dialog.get_by_test_id('edit-sample')).to_contain_text(
        'Position', timeout=ACTION_TIMEOUT_MS
    )
    dry = _posts(stub, '/tracks/trk-1/geotag')[-1][2]
    assert dry['dry_run'] is True
    assert dry['selection'] == {'media_ids': [image_id], 'filter': None}
    assert dry['camera_offset_minutes'] == 0
    assert v.edits.get(image_id) is None
    dialog.get_by_test_id('edit-apply').click()
    expect(page.get_by_text('Position set from the track for 1 photo')).to_be_visible()
    expect(
        page.get_by_test_id('info-source').filter(has_text='Placed from a GPX track')
    ).to_have_count(1)
    page.get_by_role('button', name='Undo').click()
    expect(
        page.get_by_test_id('info-source').filter(has_text='From the GPS position in the file')
    ).to_have_count(1)


def test_gpx_apply_uses_the_act_words_and_says_why_it_is_off(stub, page, app_url):
    _open(stub, page, app_url)
    dialog = _gpx_dialog(page)
    apply = dialog.get_by_test_id('edit-apply')
    expect(apply).to_have_text('Geotag from this track')
    expect(apply).to_be_disabled()
    expect(apply).to_have_attribute('title', 'Upload or choose a track first')
    expect(page.get_by_test_id('edit-gpx')).to_contain_text('Geotag')


def test_gpx_apply_says_why_it_is_off_while_the_tracks_load_and_after_they_fail(
    stub, page, app_url
):
    _open(stub, page, app_url)
    held = HeldReads(stub, r'/library/tracks(\?|$)')
    dialog = _gpx_dialog(page)
    apply = dialog.get_by_test_id('edit-apply')
    expect(apply).to_have_attribute('title', 'The tracks are still loading')
    held.fail(500, '{"detail":"down"}')
    expect(dialog.get_by_test_id('error-state')).to_be_visible()
    expect(apply).to_have_attribute('title', 'Load the tracks again first')


def test_gpx_track_cards_show_their_times_in_the_locale(stub, page, app_url):
    _open(stub, page, app_url)
    dialog = _gpx_dialog(page)
    text = dialog.get_by_test_id('gpx-tracks').inner_text()
    expected = page.evaluate(
        """() => [...['2024-12-25T09:00:00Z', '2024-12-25T13:30:00Z']].map((t) =>
          new Intl.DateTimeFormat(undefined, {
            dateStyle: 'medium', timeStyle: 'medium', timeZone: 'UTC',
          }).format(new Date(t)))"""
    )
    assert f'{expected[0]} to {expected[1]}' in text
    assert 'T09:00' not in text and ' UTC' not in text


def test_gpx_the_camera_clock_correction_goes_with_the_dry_run(stub, page, app_url):
    _open(stub, page, app_url)
    dialog = _gpx_dialog(page)
    dialog.get_by_test_id('gpx-track').first.check()
    expect(dialog.get_by_test_id('edit-sample')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    with expect_handled(
        page,
        lambda r: (
            r.method == 'POST'
            and 'geotag' in r.url
            and r.post_data_json['camera_offset_minutes'] == -90
        ),
    ):
        dialog.get_by_test_id('gpx-clock').fill('-90')


def test_gpx_upload_adds_the_track_and_selects_it(stub, page, app_url):
    _open(stub, page, app_url)
    dialog = _gpx_dialog(page)
    dialog.get_by_test_id('gpx-file-input').set_input_files(
        files=[{'name': 'porto_run.gpx', 'mimeType': 'application/gpx+xml', 'buffer': b'<gpx/>'}]
    )
    expect(page.get_by_text('1 track added')).to_be_visible()
    expect(dialog.get_by_test_id('gpx-tracks')).to_contain_text('porto_run.gpx')
    expect(dialog.get_by_test_id('gpx-track').nth(1)).to_be_checked()
    expect(dialog.get_by_test_id('edit-sample')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_gpx_with_no_tracks_says_what_to_do(stub, page, app_url):
    _open(stub, page, app_url)
    stub.on(
        'GET',
        r'/library/tracks(\?|$)',
        {
            'next_cursor': None,
            'total': 0,
            'total_capped': False,
            'total_unknown': False,
            'tracks': [],
        },
    )
    dialog = _gpx_dialog(page)
    expect(dialog.get_by_test_id('gpx-empty')).to_contain_text('Upload a GPX file')
    expect(dialog.get_by_test_id('edit-apply')).to_be_disabled()


def test_gpx_tracks_that_cannot_be_read_show_the_failure_with_retry(stub, page, app_url):
    _open(stub, page, app_url)
    stub.on('GET', r'/library/tracks(\?|$)', (500, {'detail': 'The tracks could not be read.'}))
    dialog = _gpx_dialog(page)
    expect(dialog.get_by_test_id('error-state')).to_contain_text('The tracks could not be read.')
    expect(dialog.get_by_role('button', name='Retry')).to_be_visible()


def test_gpx_a_refused_upload_says_why(stub, page, app_url):
    _open(stub, page, app_url)
    stub.on('POST', r'/library/tracks/gpx$', (422, {'detail': 'That file is not a GPX track.'}))
    dialog = _gpx_dialog(page)
    dialog.get_by_test_id('gpx-file-input').set_input_files(
        files=[{'name': 'notes.gpx', 'mimeType': 'application/gpx+xml', 'buffer': b'nope'}]
    )
    expect(page.get_by_text('That file is not a GPX track.')).to_be_visible()
