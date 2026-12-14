"""The timeline (lane F9a): zoom levels (year, month and day) chosen by the control, the keys
plus and minus or a trackpad pinch, kept in the address, and the photo that was on screen kept in
view; a photo with a clip plays it muted on hover; the map opens the timeline of the area it
shows. Everything is answered by the stub (`browse_stub.py`)."""

from __future__ import annotations

import re

from browse_stub import serve_browse
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import expect_handled
from playwright.sync_api import expect
from stub_data import LIBRARY_URL


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}


def _open(stub, page, app_url, query='', viewport=DESKTOP):
    live = serve_browse(stub)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}{query}')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    return live


def _asked(live, granularity):
    return any(q.get('granularity') == [granularity] for q in live.timeline_reads)


def test_the_zoom_control_groups_photos_by_year_month_or_day(stub, page, app_url):
    live = _open(stub, page, app_url)
    zoom = page.get_by_test_id('timeline-zoom')
    expect(zoom.get_by_role('radio', name='Months')).to_be_checked()
    zoom.get_by_role('radio', name='Days').click()
    expect(page).to_have_url(re.compile(r'\?zoom=day$'))
    expect(
        page.get_by_test_id('timeline-section').first.get_by_role('heading', level=2)
    ).to_contain_text('December 28, 2024', timeout=ACTION_TIMEOUT_MS)
    assert _asked(live, 'day')
    zoom.get_by_role('radio', name='Years').click()
    expect(page).to_have_url(re.compile(r'\?zoom=year$'))
    expect(
        page.get_by_test_id('timeline-section').first.get_by_role('heading', level=2)
    ).to_contain_text('2024', timeout=ACTION_TIMEOUT_MS)
    zoom.get_by_role('radio', name='Months').click()
    expect(page).not_to_have_url(re.compile(r'zoom='))
    stub.assert_fail_closed()


def test_a_zoomed_address_opens_at_that_zoom(stub, page, app_url):
    live = _open(stub, page, app_url, '?zoom=year')
    expect(page.get_by_test_id('timeline-zoom').get_by_role('radio', name='Years')).to_be_checked()
    assert _asked(live, 'year')
    stub.assert_fail_closed()


def test_minus_and_plus_zoom_out_and_in_and_stop_at_the_ends(stub, page, app_url):
    _open(stub, page, app_url)
    page.keyboard.press('-')
    expect(page).to_have_url(re.compile(r'\?zoom=year$'))
    page.keyboard.press('-')
    expect(page).to_have_url(re.compile(r'\?zoom=year$'))
    page.keyboard.press('+')
    expect(page).not_to_have_url(re.compile(r'zoom='))
    page.keyboard.press('+')
    expect(page).to_have_url(re.compile(r'\?zoom=day$'))
    page.keyboard.press('+')
    expect(page).to_have_url(re.compile(r'\?zoom=day$'))
    stub.assert_fail_closed()


def test_a_trackpad_pinch_zooms_and_the_browser_page_does_not(stub, page, app_url):
    _open(stub, page, app_url)
    page.get_by_test_id('timeline-grid').hover()
    page.keyboard.down('Control')
    page.mouse.wheel(0, 150)
    page.keyboard.up('Control')
    expect(page).to_have_url(re.compile(r'\?zoom=year$'))
    stub.assert_fail_closed()


def test_the_photo_on_screen_stays_in_view_when_the_zoom_changes(stub, page, app_url):
    live = _open(stub, page, app_url)
    first = page.get_by_test_id('photo-tile').first.get_attribute('data-image-id')
    with expect_handled(page, lambda r: '/library/timeline/locate' in r.url):
        page.get_by_test_id('timeline-zoom').get_by_role('radio', name='Days').click()
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    assert live.locates, 'the new zoom never asked where the photo on screen is'
    assert live.locates[-1]['image_id'] == [first]
    assert live.locates[-1]['granularity'] == ['day']
    stub.assert_fail_closed()


def test_select_a_bucket_names_the_level(stub, page, app_url):
    _open(stub, page, app_url, '?zoom=year')
    expect(page.get_by_test_id('select-month').first).to_have_text('Select year')
    stub.assert_fail_closed()


def test_at_430_the_zoom_control_fits_and_nothing_scrolls_sideways(stub, page, app_url):
    _open(stub, page, app_url, viewport=NARROW)
    zoom = page.get_by_test_id('timeline-zoom')
    expect(zoom).to_be_visible()
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0
    for radio in zoom.get_by_role('radio').all():
        assert radio.bounding_box()['height'] >= 44
    stub.assert_fail_closed()


# ------------------------------------------------------------------ hover play


def _tile(page, index):
    return page.get_by_test_id('photo-tile').nth(index)


def test_a_photo_with_a_clip_plays_it_muted_after_a_short_hover(stub, page, app_url):
    _open(stub, page, app_url)
    box = _tile(page, 0).locator('xpath=..')
    _tile(page, 0).hover()
    # The 300 ms rest before a clip starts is pinned by hoverPlay.test.ts on a fake clock; a wall-clock
    # check of it here fails whenever the host stalls longer than the delay.
    clip = box.get_by_test_id('tile-clip')
    expect(clip).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert clip.evaluate('el => el.muted && el.loop && el.playsInline')
    page.mouse.move(0, 0)
    expect(clip).to_have_count(0)
    stub.assert_fail_closed()


def test_a_photo_without_a_clip_never_plays_one(stub, page, app_url):
    _open(stub, page, app_url)
    _tile(page, 1).hover()
    page.wait_for_timeout(600)
    expect(page.get_by_test_id('tile-clip')).to_have_count(0)


def test_a_touch_never_starts_a_clip(stub, page, app_url):
    _open(stub, page, app_url)
    _tile(page, 0).dispatch_event('pointerenter', {'pointerType': 'touch'})
    page.wait_for_timeout(600)
    expect(page.get_by_test_id('tile-clip')).to_have_count(0)


def test_reduced_motion_keeps_the_clips_still(stub, page, app_url):
    page.emulate_media(reduced_motion='reduce')
    _open(stub, page, app_url)
    _tile(page, 0).hover()
    page.wait_for_timeout(600)
    expect(page.get_by_test_id('tile-clip')).to_have_count(0)


# ------------------------------------------------------------------ the map


def test_the_map_opens_the_timeline_of_the_area_it_shows(stub, page, app_url):
    live = serve_browse(stub, compiled=('colour',))
    from stub_places_search import serve_map

    serve_map(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/places?view=map&from=2019-06-01&to=2019-06-30')
    link = page.get_by_test_id('map-show-photos')
    expect(link).to_have_attribute('href', re.compile(r'bbox='), timeout=ACTION_TIMEOUT_MS)
    link.click()
    expect(page).to_have_url(re.compile(r'/library\?.*bbox=.+'))
    expect(page).to_have_url(re.compile(r'from=2019-06-01'))
    expect(page).to_have_url(re.compile(r'to=2019-06-30'))
    expect(page.get_by_test_id('filter-chip').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    asked = [q for q in live.timeline_reads if q.get('geo_bbox')]
    assert asked and asked[-1]['taken_from'] == ['2019-06-01']
    stub.assert_fail_closed()
