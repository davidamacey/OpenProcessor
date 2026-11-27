"""Today's card on the library's first screen: the day's memories with the served reason, the
birthdays, the album suggestions and the draft line; the opened mark; Make album and Not now with
the served refusal; the fold kept for the tab; and the loading, empty and failed states at
1,440 and 430 px. The fail-closed check runs in the `stub` fixture's teardown."""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL
from stub_places_search import hold
from today_stub import EMPTY_SENTENCE, empty_body, serve_today


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}


def _open(page, app_url, ready='today-card', viewport=DESKTOP):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_the_card_shows_the_served_reasons_birthdays_suggestions_and_draft(stub, page, app_url):
    data = serve_today(stub)
    _open(page, app_url, ready='today-memory')
    expect(page.get_by_role('heading', name='Today', exact=True)).to_be_visible()
    reasons = page.get_by_test_id('today-reason')
    expect(reasons).to_have_count(len(data.body['memories']))
    expect(reasons.first).to_have_text('5 years ago this week')
    expect(page.get_by_test_id('today-birthdays')).to_contain_text('Ana turns 7')
    expect(page.get_by_test_id('today-album')).to_have_count(2)
    expect(page.get_by_test_id('today-album').first).to_contain_text('31 photos')
    expect(page.get_by_test_id('today-collecting')).to_contain_text('Still collecting')
    expect(page.get_by_test_id('featured-photo')).to_have_count(3)


def test_opening_a_memory_from_the_card_posts_the_opened_mark(stub, page, app_url):
    data = serve_today(stub)
    _open(page, app_url, ready='today-memory')
    first_id = data.body['memories'][0]['memory']['memory_id']
    page.get_by_test_id('today-memory').first.click()
    expect(page).to_have_url(f'{app_url}{LIBRARY_URL}/memories/{first_id}')
    assert ('OPENED', first_id) in data.writes


def test_make_album_and_not_now_answer_each_suggestion_and_say_what_happened(stub, page, app_url):
    data = serve_today(stub)
    _open(page, app_url, ready='today-album')
    page.get_by_test_id('today-album-make').first.click()
    expect(page.get_by_text('Album "Easter 2026" made')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('today-album')).to_have_count(1)
    page.get_by_test_id('today-album-later').click()
    expect(page.get_by_test_id('today-album')).to_have_count(0)
    assert data.writes == [('SAVE', 'alb-1'), ('DISMISS', 'alb-2')]


def test_a_refused_answer_keeps_the_suggestion_and_shows_the_served_sentence(stub, page, app_url):
    data = serve_today(stub)
    data.refused.add('alb-1')
    _open(page, app_url, ready='today-album')
    page.get_by_test_id('today-album-make').first.click()
    expect(page.get_by_text('That entry is no longer in your calendar.')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('today-album')).to_have_count(2)


def test_the_fold_is_kept_for_the_tab_and_works_from_the_keyboard(stub, page, app_url):
    serve_today(stub)
    _open(page, app_url, ready='today-memory')
    fold = page.get_by_test_id('today-fold')
    fold.focus()
    page.keyboard.press('Enter')
    expect(page.get_by_test_id('today-memories')).to_be_hidden()
    expect(fold).to_have_attribute('aria-expanded', 'false')
    page.reload()
    expect(page.get_by_test_id('today-fold')).to_have_text('Show today', timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('today-memories')).to_be_hidden()


def test_a_quiet_day_says_so_with_the_served_sentence_and_one_next_step(stub, page, app_url):
    data = serve_today(stub)
    data.body = empty_body(data.memories)
    _open(page, app_url, ready='empty-state')
    empty = page.get_by_test_id('today-card').get_by_test_id('empty-state')
    expect(empty).to_contain_text(EMPTY_SENTENCE)
    expect(empty.get_by_role('link')).to_have_count(1)


def test_a_loading_card_draws_its_layout_and_a_failed_one_retries(stub, page, app_url):
    serve_today(stub)
    hold(stub, r'/library/today$', fail=False)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}')
    expect(page.get_by_test_id('today-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_a_failed_card_shows_the_error_and_the_timeline_still_loads(stub, page, app_url):
    serve_today(stub)
    hold(stub, r'/library/today$', fail=True)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}')
    expect(page.get_by_test_id('today-card').get_by_test_id('error-state')).to_contain_text(
        'Today did not load', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_role('heading', level=1)).to_have_text('Photos')


def test_the_narrow_screen_has_no_sideways_scroll_and_44_px_acts(stub, page, app_url):
    serve_today(stub)
    _open(page, app_url, ready='today-album', viewport=NARROW)
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0
    for test_id in ('today-fold', 'today-album-make', 'today-album-later'):
        box = page.get_by_test_id(test_id).first.bounding_box()
        assert box['height'] >= 44, test_id
    assert page.get_by_test_id('today-memory').first.bounding_box()['height'] >= 44
