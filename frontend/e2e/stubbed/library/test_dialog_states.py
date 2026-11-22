"""The states of the edit and send dialogs and of the smart-album editor (UX rule 5, 3.4, 6.2,
6.4): a loading skeleton that is exactly the result rows and stays in its card, a send dialog
with no labelling project that offers the next step, the GPX card's text contrast, the smart
album's preview that waits for its rules, the pin act and the date range as one unit."""

from __future__ import annotations

import re

import pytest
from collections_stub import serve_collections
from fixtures.wire import projects_response
from harness.constants import ACTION_TIMEOUT_MS, API_PREFIX
from playwright.sync_api import expect
from stub_data import LIBRARY_SLUG, LIBRARY_URL, library_project, photo_id
from stub_places_search import hold
from viewer_stub import serve_sends, serve_viewer


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
NEW_SMART = f'{LIBRARY_URL}/smart-albums/new'

SURFACE_RATIO = """(el) => {
  const px = (css) => {
    const c = document.createElement('canvas');
    c.width = c.height = 1;
    const x = c.getContext('2d', { willReadFrequently: true });
    x.fillStyle = css;
    x.fillRect(0, 0, 1, 1);
    const d = x.getImageData(0, 0, 1, 1).data;
    return [d[0], d[1], d[2], d[3] / 255];
  };
  const layers = [];
  for (let n = el; n; n = n.parentElement) layers.unshift(px(getComputedStyle(n).backgroundColor));
  let under = [255, 255, 255];
  for (const [r, g, b, a] of layers) {
    under = [r * a + under[0] * (1 - a), g * a + under[1] * (1 - a), b * a + under[2] * (1 - a)];
  }
  const lum = ([r, g, b]) => {
    const c = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
    return 0.2126 * c(r) + 0.7152 * c(g) + 0.0722 * c(b);
  };
  const fg = px(getComputedStyle(el).color);
  const text = [0, 1, 2].map((i) => fg[i] * fg[3] + under[i] * (1 - fg[3]));
  const [hi, lo] = [lum(text), lum(under)].sort((a, b) => b - a);
  return (hi + 0.05) / (lo + 0.05);
}"""


def _inside_card_above_buttons(page, dialog, loading):
    card = dialog.locator(f'[data-testid={loading}]').locator('xpath=..')
    loading_box = dialog.get_by_test_id(loading).bounding_box()
    card_box = card.bounding_box()
    cancel = dialog.get_by_role('button', name='Cancel').bounding_box()
    assert loading_box['y'] + loading_box['height'] <= card_box['y'] + card_box['height'] + 0.5, (
        loading_box,
        card_box,
    )
    assert loading_box['y'] + loading_box['height'] <= cancel['y'], (loading_box, cancel)
    bars = dialog.get_by_test_id(loading).locator('[aria-hidden=true] > div')
    assert bars.count() == 2


def test_the_capture_time_loading_skeleton_is_two_rows_inside_its_card(stub, page, app_url):
    v = serve_viewer(stub)
    hold(stub, r'/media/capture_time$', fail=False)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/photo/{photo_id(v.lib.months[0].key, 3)}')
    page.get_by_test_id('edit-time').click()
    dialog = page.get_by_role('dialog', name='Change capture time')
    expect(dialog.get_by_test_id('edit-preview-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    _inside_card_above_buttons(page, dialog, 'edit-preview-loading')


def _open_send(page, app_url):
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}')
    page.get_by_test_id('photo-tile').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('select-month').first.click()
    page.get_by_test_id('bulk-more').click()
    page.get_by_test_id('bulk-send').click()
    dialog = page.get_by_role('dialog', name='Send to project')
    expect(dialog).to_be_visible()
    return dialog


def test_the_send_loading_skeleton_is_two_rows_inside_its_card(stub, page, app_url):
    serve_sends(stub)
    hold(stub, r'/library/send_to_project$', fail=False)
    dialog = _open_send(page, app_url)
    expect(dialog.get_by_test_id('send-preview-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    _inside_card_above_buttons(page, dialog, 'send-preview-loading')


def test_with_no_labelling_project_the_send_dialog_offers_to_create_one(stub, page, app_url):
    serve_sends(stub)
    stub.on(
        'GET',
        rf'^{API_PREFIX}/projects$',
        projects_response(API_PREFIX, [library_project()], default_slug=LIBRARY_SLUG),
    )
    dialog = _open_send(page, app_url)
    empty = dialog.get_by_test_id('send-no-projects')
    expect(empty).to_contain_text('You have no labelling project yet.')
    expect(dialog.get_by_test_id('send-apply')).to_have_attribute(
        'title', 'You have no labelling project yet: choose "A new project"'
    )
    empty.get_by_role('button', name='Create a new project').click()
    expect(dialog.get_by_role('radio', name='A new project')).to_be_checked()
    expect(dialog.get_by_test_id('send-new-name')).to_be_visible()
    expect(dialog.get_by_test_id('send-no-projects')).to_have_count(0)


def test_the_gpx_card_meta_text_reaches_4_5_to_1_on_the_selected_card(stub, page, app_url):
    v = serve_viewer(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/photo/{photo_id(v.lib.months[0].key, 3)}')
    page.get_by_test_id('edit-gpx').click()
    dialog = page.get_by_role('dialog', name='Geotag from a GPX track')
    dialog.get_by_test_id('gpx-track').first.check()
    meta = dialog.get_by_test_id('gpx-tracks').locator('label span.tabular-nums')
    expect(meta.first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert meta.count() == 2
    for i in range(2):
        ratio = meta.nth(i).evaluate(SURFACE_RATIO)
        assert ratio >= 4.5, (i, ratio)


@pytest.mark.parametrize('state', ['loading', 'failed'])
def test_the_preview_hint_waits_for_the_rules(stub, page, app_url, state):
    serve_collections(stub)
    if state == 'loading':
        hold(stub, r'/library/rules/schema$', fail=False)
    else:
        stub.on('GET', r'/library/rules/schema$', (500, {'detail': 'The rules could not be read.'}))
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{NEW_SMART}')
    expect(page.get_by_test_id('smart-album-editor')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(
        page.get_by_test_id('rule-loading' if state == 'loading' else 'error-state')
    ).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('preview-incomplete')).to_have_count(0)
    expect(page.get_by_role('heading', name='Preview')).to_have_count(0)


def test_pin_this_album_has_its_own_icon_and_toggles_aria_pressed(stub, page, app_url):
    serve_collections(stub)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{NEW_SMART}')
    pin = page.get_by_test_id('smart-album-pinned')
    expect(pin).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(pin.locator('svg')).to_have_class(re.compile(r'lucide-pin\b'))
    expect(pin).to_have_attribute('aria-pressed', 'false')
    pin.click()
    expect(pin).to_have_attribute('aria-pressed', 'true')
    pin.click()
    expect(pin).to_have_attribute('aria-pressed', 'false')


def test_the_date_range_is_one_unit_at_430(stub, page, app_url):
    serve_collections(stub)
    page.set_viewport_size(NARROW)
    page.goto(f'{app_url}{NEW_SMART}')
    row = page.get_by_test_id('rule-condition').first
    expect(row).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    row.get_by_label('Test 1: what to test').select_option('taken_at')
    unit = row.get_by_test_id('rule-date-range')
    expect(unit).to_be_visible()
    start = row.get_by_label('Test 1: from').bounding_box()
    end = row.get_by_label('Test 1: to').bounding_box()
    assert abs(start['y'] - end['y']) < 1, (start, end)
    word = unit.get_by_text('to', exact=True).bounding_box()
    assert abs(word['y'] + word['height'] / 2 - (start['y'] + start['height'] / 2)) < 12
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0
