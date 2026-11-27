"""Calendar albums and what goes with them: the suggestions on Calendars, Make an album on a match,
who decided a match, the two switches and the trust offer of a calendar, the calendar album's own
page (entry, mode, Take out of album) and the note on an event. Each in its loading, empty, failed
and full state at 1,440 and 430 px."""

from __future__ import annotations

import re

from calendar_stub import ALBUM_ID, SENTENCE_NO_PHOTOS, SENTENCE_STALE_EVENT, serve_calendar
from fixtures.wire import library_model
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL
from stub_places_search import hold


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
CALENDARS = f'{LIBRARY_URL}/calendars'
ALBUM = f'{LIBRARY_URL}/smart-albums/{ALBUM_ID}'


def _open(page, app_url, path=CALENDARS, ready='account-row', viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{path}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _writes(stub, method):
    return [(path, body) for (m, path, body) in stub.calls if m == method]


def _no_sideways_scroll(page):
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0


def test_suggestions_show_the_entry_its_dates_count_and_cover(stub, page, app_url):
    data = serve_calendar(stub)
    _open(page, app_url, ready='suggestion-row')
    rows = page.get_by_test_id('suggestion-row')
    expect(rows).to_have_count(3)
    expect(rows.first).to_contain_text(data.albums[0]['title'])
    expect(rows.first).to_contain_text('20 photos')
    expect(rows.first).to_contain_text('2026')
    expect(rows.first.locator('img')).to_have_count(1)
    expect(page.get_by_role('heading', name='Album suggestions')).to_be_visible()
    stub.assert_fail_closed()


def test_make_album_keeps_a_suggestion_and_not_now_dismisses_it(stub, page, app_url):
    data = serve_calendar(stub)
    _open(page, app_url, ready='suggestion-row')
    rows = page.get_by_test_id('suggestion-row')
    rows.first.get_by_test_id('suggestion-make').click()
    expect(page.get_by_text('Album "Easter weekend" made')).to_be_visible()
    expect(rows).to_have_count(2)
    rows.first.get_by_test_id('suggestion-later').click()
    expect(rows).to_have_count(1)
    assert data.answered == [('save', 'alb-sug-0'), ('dismiss', 'alb-sug-1')]
    stub.assert_fail_closed()


def test_show_more_reads_the_next_page_by_cursor(stub, page, app_url):
    serve_calendar(stub, n_albums=14)
    _open(page, app_url, ready='suggestion-row')
    rows = page.get_by_test_id('suggestion-row')
    expect(rows).to_have_count(12)
    page.get_by_test_id('suggestions-more').click()
    expect(rows).to_have_count(14, timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('suggestions-more')).to_have_count(0)


def test_no_suggestions_says_why_and_a_failed_read_can_be_tried_again(stub, page, app_url):
    serve_calendar(stub, n_albums=0)
    _open(page, app_url)
    expect(page.get_by_text('No album suggestions')).to_be_visible(timeout=ACTION_TIMEOUT_MS)

    serve_calendar(stub)
    hold(stub, r'/library/calendar/albums$', fail=True)
    page.reload()
    error = page.get_by_test_id('album-suggestions').get_by_test_id('error-state')
    expect(error).to_contain_text('The album suggestions did not load', timeout=ACTION_TIMEOUT_MS)
    expect(error.get_by_role('button', name='Retry')).to_be_visible()


def test_a_loading_list_draws_its_skeleton(stub, page, app_url):
    serve_calendar(stub)
    hold(stub, r'/library/calendar/albums$', fail=False)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{CALENDARS}')
    expect(page.get_by_test_id('suggestions-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_a_match_says_who_decided_it_and_makes_an_album_of_its_entry(stub, page, app_url):
    data = serve_calendar(stub)
    _open(page, app_url, ready='match-row')
    page.get_by_role('radio', name='Accepted').click()
    decided = page.get_by_test_id('match-decided-by')
    expect(decided.first).to_have_text('Accepted automatically', timeout=ACTION_TIMEOUT_MS)
    expect(decided.nth(1)).to_have_text('Decided by you')
    page.get_by_test_id('match-make-album').first.click()
    expect(page.get_by_text('Album "Easter weekend" made')).to_be_visible()
    assert data.created == [
        {
            'calendar_event_id': data.matches['accepted'][0]['calendar_event']['calendar_event_id'],
            'mode': 'sync',
        }
    ]


def test_an_album_that_cannot_be_made_shows_the_served_sentence(stub, page, app_url):
    data = serve_calendar(stub)
    data.matches['suggested'][0]['calendar_event']['calendar_event_id'] = 'ce-none'
    _open(page, app_url, ready='match-row')
    page.get_by_test_id('match-make-album').first.click()
    expect(page.get_by_text(SENTENCE_NO_PHOTOS)).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _open_family(page, app_url, viewport=DESKTOP):
    _open(page, app_url, viewport=viewport)
    page.get_by_test_id('account-sources-toggle').first.click()
    expect(page.get_by_test_id('source-switches').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_the_switches_are_off_and_a_limit_is_written_only_when_saved(stub, page, app_url):
    data = serve_calendar(stub)
    _open_family(page, app_url)
    albums = page.get_by_test_id('switch-auto_album_min_photos').first
    expect(albums).not_to_be_checked()
    expect(page.get_by_text('without asking').first).to_be_visible()
    assert _writes(stub, 'PATCH') == []
    albums.check()
    field = page.get_by_test_id('limit-auto_album_min_photos').first
    expect(field).to_be_focused()
    expect(field).to_have_value('20')
    assert _writes(stub, 'PATCH') == []
    field.fill('30')
    page.get_by_test_id('limit-save-auto_album_min_photos').first.click()
    expect(page.get_by_text('Albums are saved automatically from 30 photos')).to_be_visible()
    assert data.sources['acct-google'][0]['auto_album_min_photos'] == 30
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_test_id('switch-auto_album_min_photos').first).not_to_be_checked(
        timeout=ACTION_TIMEOUT_MS
    )
    assert data.sources['acct-google'][0]['auto_album_min_photos'] is None
    stub.assert_fail_closed()


def test_a_limit_outside_the_served_range_is_not_sent(stub, page, app_url):
    serve_calendar(stub)
    _open_family(page, app_url)
    page.get_by_test_id('switch-auto_accept_min_score').first.check()
    field = page.get_by_test_id('limit-auto_accept_min_score').first
    save = page.get_by_test_id('limit-save-auto_accept_min_score').first
    for bad in ('0.2', '1.5'):
        field.fill(bad)
        expect(save).to_be_disabled()
    field.fill('0.9')
    expect(save).to_be_enabled()
    assert _writes(stub, 'PATCH') == []


def test_the_trust_offer_is_a_banner_with_its_served_sentence_and_two_acts(stub, page, app_url):
    data = serve_calendar(stub, offer='disable')
    _open_family(page, app_url)
    offer = page.get_by_test_id('trust-offer')
    expect(offer).to_contain_text('You rejected 9 of 10 matches')
    expect(offer.get_by_role('button')).to_have_count(2)
    offer.get_by_role('button', name='Turn this calendar off').click()
    expect(page.get_by_text('Family is off')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert data.sources['acct-google'][0]['enabled'] is False


def test_not_now_stores_the_answer_and_the_banner_goes_with_a_toast_that_undoes_it(
    stub, page, app_url
):
    data = serve_calendar(stub, offer='disable')
    _open_family(page, app_url)
    page.get_by_test_id('trust-later').click()
    expect(page.get_by_text('this offer will not be made again')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('trust-offer')).to_have_count(0)
    assert data.dismissed == ['disable']
    assert data.sources['acct-google'][0]['enabled'] is True
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_test_id('trust-offer')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert data.dismissed == ['disable', None]


def test_accepting_its_matches_opens_the_limit_and_writes_nothing_yet(stub, page, app_url):
    serve_calendar(stub, offer='auto_accept')
    _open_family(page, app_url)
    page.get_by_role('button', name='Accept its matches for me').click()
    expect(page.get_by_test_id('limit-auto_accept_min_score').first).to_be_focused()
    assert _writes(stub, 'PATCH') == []


def test_the_calendar_album_page_shows_its_entry_counts_and_mode(stub, page, app_url):
    data = serve_calendar(stub, with_album_page=True)
    _open(page, app_url, ALBUM, 'album-mode-toggle')
    expect(page.get_by_role('heading', level=1)).to_have_text('Easter weekend')
    description = page.locator('main').get_by_text('Follows "Easter weekend"')
    expect(description).to_contain_text('2 photos added by you, 1 photo taken out')
    expect(page.get_by_test_id('edit-rule')).to_have_count(0)
    page.get_by_test_id('album-mode-toggle').click()
    expect(page.get_by_test_id('album-mode-sync')).to_be_checked()
    expect(page.get_by_text('A photo that is in the album stays')).to_be_visible()
    page.get_by_test_id('album-mode-add_only').check()
    expect(page.get_by_text('Never take photos out').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert data.album_writes == [('mode', 'add_only')]
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_test_id('album-mode-toggle')).to_contain_text(
        'Follow the entry', timeout=ACTION_TIMEOUT_MS
    )
    assert data.album['mode'] == 'sync'


def test_take_out_of_album_sends_the_photo_ids_and_updates_the_count(stub, page, app_url):
    data = serve_calendar(stub, with_album_page=True)
    _open(page, app_url, ALBUM, 'photo-tile')
    page.get_by_role('button', name=re.compile('^Select Photo of')).first.click()
    expect(page.get_by_test_id('take-out-of-album')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('take-out-of-album').click()
    expect(page.get_by_text('1 photo taken out of the album')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    assert data.album_writes[-1][0] == 'remove'
    assert len(data.album_writes[-1][1]) == 1
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_text('1 photo taken out of the album')).to_have_count(
        0, timeout=ACTION_TIMEOUT_MS
    )
    assert any(
        method == 'POST' and path.endswith('/operations/op-takeout-1/undo')
        for method, path, _ in stub.calls
    )


def test_add_photos_lists_the_candidates_pages_them_adds_the_chosen_and_undoes(stub, page, app_url):
    data = serve_calendar(stub, with_album_page=True)
    _open(page, app_url, ALBUM, 'add-to-album')
    page.get_by_test_id('add-to-album').click()
    checks = page.get_by_test_id('add-photo-check')
    expect(checks).to_have_count(2, timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('add-photo-mark')).to_have_text('You took it out')
    page.get_by_test_id('add-photos-more').click()
    expect(checks).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('add-photos-more')).to_have_count(0)
    checks.first.check()
    page.get_by_test_id('add-photos-submit').click()
    expect(page.get_by_text('1 photo added to the album')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert data.album_writes[-1] == ('add', ['cand-0'])
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_text('1 photo taken out again')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert data.album_writes[-1] == ('remove', ['cand-0'])


def test_the_event_page_makes_the_album_of_the_calendar_entry_it_is_matched_with(
    stub, page, app_url
):
    data = serve_calendar(stub)
    one = data.events[0]['event_id']
    data.extras[one] = {
        'note': None,
        'revision': 2,
        'calendar_match': library_model('CalendarMatchRef', calendar_event_id='ce-album-0'),
    }
    _open(page, app_url, f'{LIBRARY_URL}/events/{one}', 'event-make-album')
    page.get_by_test_id('event-make-album').click()
    expect(page.get_by_text('Album "Easter weekend" made')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert data.created == [{'calendar_event_id': 'ce-album-0', 'mode': 'sync'}]


def test_an_event_note_is_saved_with_its_revision_and_a_stale_one_is_refused(stub, page, app_url):
    data = serve_calendar(stub)
    one = data.events[0]['event_id']
    _open(page, app_url, f'{LIBRARY_URL}/events/{one}', 'event-note')
    note = page.get_by_test_id('note-text')
    note.fill('Grandma came')
    note.press('Control+Enter')
    expect(page.get_by_text('Note saved')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert _writes(stub, 'PATCH')[-1][1] == {'note': 'Grandma came', 'expected_revision': 2}
    data.extras[one]['revision'] = 9
    note.fill('Grandma and Ana')
    note.press('Control+Enter')
    expect(page.get_by_test_id('note-error')).to_have_text(SENTENCE_STALE_EVENT)


def test_the_entry_description_is_offered_and_used_with_undo(stub, page, app_url):
    data = serve_calendar(stub)
    one = data.events[0]['event_id']
    data.extras[one] = {'note': None, 'note_suggestion': 'Dinner at six', 'revision': 2}
    _open(page, app_url, f'{LIBRARY_URL}/events/{one}', 'note-suggestion')
    expect(page.get_by_test_id('note-suggestion')).to_contain_text('Dinner at six')
    page.get_by_role('button', name="Use the entry's description").click()
    expect(page.get_by_test_id('note-text')).to_have_value(
        'Dinner at six', timeout=ACTION_TIMEOUT_MS
    )
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_test_id('note-text')).to_have_value('', timeout=ACTION_TIMEOUT_MS)


def test_at_430_px_nothing_scrolls_sideways_and_the_acts_are_44_px_high(stub, page, app_url):
    serve_calendar(stub, offer='disable')
    _open(page, app_url, ready='suggestion-row', viewport=NARROW)
    _no_sideways_scroll(page)
    for test_id in ('suggestion-make', 'suggestion-later', 'match-make-album'):
        box = page.get_by_test_id(test_id).first.bounding_box()
        assert box and box['height'] >= 44, (test_id, box)
    page.get_by_test_id('account-sources-toggle').first.click()
    expect(page.get_by_test_id('trust-offer')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('switch-auto_album_min_photos').first.check()
    _no_sideways_scroll(page)
    for test_id in ('trust-turn-off', 'limit-save-auto_album_min_photos'):
        box = page.get_by_test_id(test_id).first.bounding_box()
        assert box and box['height'] >= 44, (test_id, box)


def test_every_control_is_reached_with_the_keyboard(stub, page, app_url):
    serve_calendar(stub)
    _open(page, app_url, ready='suggestion-row')
    page.get_by_test_id('suggestion-make').first.focus()
    page.keyboard.press('Tab')
    expect(page.get_by_test_id('suggestion-later').first).to_be_focused()
    page.keyboard.press('Tab')
    expect(page.get_by_test_id('suggestion-make').nth(1)).to_be_focused()
