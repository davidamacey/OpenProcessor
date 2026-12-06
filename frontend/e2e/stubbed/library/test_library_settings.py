"""Library settings: every setting with its words, a switch or a pick that applies at once with a
message and Undo, the revision every write carries and the refusal of a stale one, the home place
and the holiday country, and the line that says whether things in photos are on."""

from __future__ import annotations

import pytest
from calendar_stub import SENTENCE_STALE_SETTINGS, serve_calendar as serve_library_calendar
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, serve_ranking
from stub_places_search import hold


TIME_ZONES = ['Europe/Lisbon', 'Europe/London', 'America/New_York']


def serve_calendar(stub, **scenario):
    """The calendar stub, with the settings' time zone and its options, and the ranking read the
    settings screen makes."""
    data = serve_library_calendar(stub, **scenario)
    data.settings.update(time_zone='Europe/Lisbon', time_zone_options=TIME_ZONES)
    serve_ranking(stub)
    return data


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
SETTINGS = f'{LIBRARY_URL}/settings'


def _open(page, app_url, viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{SETTINGS}')
    expect(page.get_by_test_id('setting-memories-enabled')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _patches(stub):
    return [body for (m, _path, body) in stub.calls if m == 'PATCH']


def test_the_sidebar_lists_library_settings_in_the_server_group(stub, page, app_url):
    serve_calendar(stub)
    _open(page, app_url)
    nav = page.get_by_test_id('sidebar-nav')
    expect(nav.get_by_role('link', name='Library settings')).to_have_attribute(
        'aria-current', 'page'
    )


def test_every_setting_shows_its_served_value_in_words(stub, page, app_url):
    serve_calendar(stub)
    _open(page, app_url)
    expect(page.get_by_role('heading', level=1)).to_have_text('Library settings')
    expect(page.get_by_test_id('setting-language')).to_have_value('en')
    expect(page.get_by_test_id('setting-language').locator('option')).to_have_text(['English'])
    vlm = page.get_by_test_id('setting-vlm-titles')
    expect(vlm).to_have_value('off')
    expect(vlm.locator('option')).to_have_text(
        ['Templates only', 'A hosted writing service, sent text only']
    )
    expect(page.get_by_test_id('setting-memories-enabled')).to_be_checked()
    expect(page.get_by_test_id('setting-calendar-descriptions')).not_to_be_checked()
    expect(page.get_by_test_id('setting-hide-low-quality')).not_to_be_checked()
    expect(page.get_by_text('Nothing is deleted. Choose Low quality', exact=False)).to_be_visible()
    expect(page.get_by_test_id('setting-body-link')).not_to_be_checked()
    expect(page.get_by_test_id('setting-holiday-country-input')).to_have_value('Portugal')
    expect(page.get_by_test_id('home-place-name')).to_have_text('Not set')


def test_a_switch_applies_at_once_against_the_revision_and_can_be_undone(stub, page, app_url):
    data = serve_calendar(stub)
    _open(page, app_url)
    page.get_by_test_id('setting-memories-enabled').uncheck()
    expect(page.get_by_text('Making memories is off')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert _patches(stub)[-1] == {'memories_enabled': False, 'expected_revision': 3}
    assert data.settings['memories_enabled'] is False
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_test_id('setting-memories-enabled')).to_be_checked(timeout=ACTION_TIMEOUT_MS)
    assert _patches(stub)[-1] == {'memories_enabled': True, 'expected_revision': 4}


@pytest.mark.parametrize(
    ('test_id', 'key', 'said'),
    [
        (
            'setting-calendar-descriptions',
            'calendar_store_descriptions',
            'Keeping calendar descriptions is on',
        ),
        ('setting-hide-low-quality', 'hide_low_quality', 'Hiding low-quality photos is on'),
        ('setting-body-link', 'body_link', 'Suggesting people seen from behind is on'),
    ],
)
def test_each_other_switch_writes_its_own_setting(stub, page, app_url, test_id, key, said):
    data = serve_calendar(stub)
    _open(page, app_url)
    page.get_by_test_id(test_id).check()
    expect(page.get_by_text(said)).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert _patches(stub)[-1] == {key: True, 'expected_revision': 3}
    assert data.settings[key] is True


def test_who_writes_the_titles_is_picked_from_the_served_choices(stub, page, app_url):
    serve_calendar(stub)
    _open(page, app_url)
    page.get_by_test_id('setting-vlm-titles').select_option('hosted_text_only')
    expect(page.get_by_text('Titles: a hosted writing service')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    assert _patches(stub)[-1] == {'vlm_titles': 'hosted_text_only', 'expected_revision': 3}


def test_a_stale_page_is_refused_in_the_servers_words_and_shows_what_is_saved(stub, page, app_url):
    serve_calendar(stub)
    _open(page, app_url)
    stub.on('PATCH', r'/library/settings$', (409, {'detail': SENTENCE_STALE_SETTINGS}))
    # click, not check(): check() also asserts the box stayed ticked after the press, but the refused write puts
    # it back at once (what is saved), which is what this test then asserts
    page.get_by_test_id('setting-hide-low-quality').click()
    error = page.get_by_test_id('settings-error')
    expect(error).to_contain_text(SENTENCE_STALE_SETTINGS, timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('setting-hide-low-quality')).not_to_be_checked()
    error.get_by_role('button', name='Reload settings').click()
    expect(page.get_by_test_id('settings-error')).to_have_count(0, timeout=ACTION_TIMEOUT_MS)


def test_the_suggested_home_is_set_by_a_press_and_cleared_again(stub, page, app_url):
    serve_calendar(stub)
    _open(page, app_url)
    page.get_by_test_id('use-suggested-home').click()
    expect(page.get_by_test_id('home-place-name')).to_have_text(
        'Portugal', timeout=ACTION_TIMEOUT_MS
    )
    assert _patches(stub)[-1] == {'home_place': 'country:PT', 'expected_revision': 3}
    expect(page.get_by_test_id('use-suggested-home')).to_have_count(0)
    page.get_by_test_id('clear-home').click()
    expect(page.get_by_test_id('home-place-name')).to_have_text('Not set')
    assert _patches(stub)[-1] == {'home_place': None, 'expected_revision': 4}


def test_another_place_is_found_by_typing_and_picked_from_the_list(stub, page, app_url):
    serve_calendar(stub)
    _open(page, app_url)
    page.get_by_test_id('home-place-input').fill('por')
    option = page.get_by_test_id('home-place-option')
    expect(option).to_have_count(1, timeout=ACTION_TIMEOUT_MS)
    option.click()
    expect(page.get_by_test_id('home-place-name')).to_have_text('Portugal')
    assert _patches(stub)[-1]['home_place'] == 'country:PT'


def test_the_holiday_country_is_saved_together_with_its_region(stub, page, app_url):
    serve_calendar(stub)
    _open(page, app_url)
    save = page.get_by_test_id('save-holidays')
    expect(save).to_be_disabled()
    country = page.get_by_test_id('setting-holiday-country-input')
    country.fill('spa')
    option = page.get_by_test_id('setting-holiday-country-option')
    expect(option).to_have_count(1, timeout=ACTION_TIMEOUT_MS)
    option.click()
    expect(country).to_have_value('Spain')
    save.click()
    expect(page.get_by_text('Holiday settings saved')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert _patches(stub)[-1] == {
        'holiday_country': 'ES',
        'holiday_subdivision': None,
        'expected_revision': 3,
    }
    expect(save).to_be_disabled()


def test_the_line_says_whether_things_in_photos_are_on_with_the_served_reason(stub, page, app_url):
    data = serve_calendar(stub)
    _open(page, app_url)
    line = page.get_by_test_id('things-status')
    expect(line).to_contain_text('On', timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('things-reason')).to_have_text(data.things['reason'])
    expect(line).to_contain_text('96 things')
    # The served reason says what is less exact; the count line does not repeat it.
    expect(line).not_to_contain_text('not measured yet')

    serve_calendar(stub, things_on=False)
    page.goto(f'{app_url}{SETTINGS}')
    off = page.get_by_test_id('things-status')
    expect(off).to_contain_text('Off', timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('things-reason')).to_contain_text('Things in photos are off')


def test_no_word_of_the_screen_names_meanings(stub, page, app_url):
    serve_calendar(stub)
    _open(page, app_url)
    expect(page.get_by_test_id('settings-page')).not_to_contain_text('meaning', ignore_case=True)


def test_a_loading_page_draws_the_sections_and_a_failed_one_can_be_retried(stub, page, app_url):
    serve_calendar(stub)
    hold(stub, r'/library/settings$', fail=False)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{SETTINGS}')
    expect(page.get_by_test_id('settings-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_role('heading', level=1)).to_have_text('Library settings')

    serve_calendar(stub)
    hold(stub, r'/library/settings$', fail=True)
    page.goto(f'{app_url}{SETTINGS}')
    error = page.get_by_test_id('error-state')
    expect(error).to_contain_text('Your settings did not load', timeout=ACTION_TIMEOUT_MS)
    expect(error.get_by_role('button', name='Retry')).to_be_visible()


def test_at_430_px_nothing_scrolls_sideways_and_the_controls_are_44_px_high(stub, page, app_url):
    serve_calendar(stub)
    _open(page, app_url, NARROW)
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0
    for test_id in ('setting-language', 'setting-vlm-titles', 'use-suggested-home'):
        box = page.get_by_test_id(test_id).bounding_box()
        assert box and box['height'] >= 44, (test_id, box)


def test_the_time_zone_is_picked_from_the_served_options_and_can_be_undone(stub, page, app_url):
    data = serve_calendar(stub)
    _open(page, app_url)
    field = page.get_by_test_id('setting-time-zone')
    expect(field).to_have_value('Europe/Lisbon')
    expect(page.locator('#time-zone-options option')).to_have_count(len(TIME_ZONES))
    expect(page.get_by_text('Decides when a day starts for memories.')).to_be_visible()
    field.fill('America/New_York')
    field.blur()
    expect(page.get_by_text('Time zone is America/New_York')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    assert _patches(stub)[-1] == {'time_zone': 'America/New_York', 'expected_revision': 3}
    assert data.settings['time_zone'] == 'America/New_York'
    page.get_by_role('button', name='Undo').click()
    expect(field).to_have_value('Europe/Lisbon', timeout=ACTION_TIMEOUT_MS)


def test_a_time_zone_that_is_not_served_is_refused_without_a_write(stub, page, app_url):
    serve_calendar(stub)
    _open(page, app_url)
    field = page.get_by_test_id('setting-time-zone')
    field.fill('Mars/Olympus')
    field.blur()
    expect(page.get_by_test_id('settings-error')).to_contain_text(
        'Choose a time zone from the list'
    )
    expect(field).to_have_value('Europe/Lisbon')
    assert _patches(stub) == []
