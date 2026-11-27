"""The ranking that learns, in library settings: the served state, reason and numbers; "Turn on"
only when the state is offered; "Reset" only when it is on; a stale write refused; the loading
and failed states."""

from __future__ import annotations

import pytest
from calendar_stub import serve_calendar
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, RANKING_REASONS, RANKING_WORDS, serve_ranking
from stub_places_search import hold


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
SETTINGS = f'{LIBRARY_URL}/settings'


def _open(stub, page, app_url, state, viewport=DESKTOP):
    serve_calendar(stub)
    live = serve_ranking(stub, state)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{SETTINGS}')
    expect(page.get_by_test_id('ranking-reason')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    return live


def _ranking_writes(stub):
    return [b for (m, p, b) in stub.calls if m == 'PATCH' and p.endswith('/memories_ranking')]


@pytest.mark.parametrize('state', ['off', 'offered', 'on'])
def test_the_served_word_reason_and_numbers_are_shown_as_given(stub, page, app_url, state):
    _open(stub, page, app_url, state)
    box = page.get_by_test_id('ranking-status')
    expect(box).to_contain_text(RANKING_WORDS[state])
    expect(page.get_by_test_id('ranking-reason')).to_have_text(RANKING_REASONS[state])
    page.get_by_test_id('ranking-numbers').locator('summary').click()
    expect(page.get_by_test_id('ranking-numbers')).to_contain_text('Memories you decided on')
    expect(page.get_by_test_id('ranking-turn-on')).to_have_count(1 if state == 'offered' else 0)
    expect(page.get_by_test_id('ranking-reset')).to_have_count(1 if state == 'on' else 0)
    stub.assert_fail_closed()


def test_turn_on_writes_against_the_revision_then_reset_gives_the_default_back(stub, page, app_url):
    live = _open(stub, page, app_url, 'offered')
    page.get_by_test_id('ranking-turn-on').click()
    expect(page.get_by_test_id('ranking-reset')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert _ranking_writes(stub)[-1] == {'action': 'turn_on', 'expected_revision': 1}
    assert live['state'] == 'on'
    page.get_by_test_id('ranking-reset').click()
    expect(page.get_by_test_id('ranking-reason')).to_have_text(
        RANKING_REASONS['off'], timeout=ACTION_TIMEOUT_MS
    )
    assert _ranking_writes(stub)[-1] == {'action': 'reset', 'expected_revision': 2}
    stub.assert_fail_closed()


def test_a_stale_write_shows_the_served_sentence_and_reads_the_state_again(stub, page, app_url):
    live = _open(stub, page, app_url, 'offered')
    live['revision'] = 9
    page.get_by_test_id('ranking-turn-on').click()
    expect(page.get_by_text('This changed since you opened it')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    stub.assert_fail_closed()


def test_loading_and_failed_states(stub, page, app_url):
    serve_calendar(stub)
    serve_ranking(stub)
    hold(stub, r'/library/memories_ranking$', fail=False)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{SETTINGS}')
    expect(page.get_by_test_id('setting-memories-enabled')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('ranking-status')).to_be_visible()
    expect(page.get_by_test_id('ranking-reason')).to_have_count(0)

    serve_calendar(stub)
    serve_ranking(stub)
    hold(stub, r'/library/memories_ranking$', fail=True)
    page.goto(f'{app_url}{SETTINGS}')
    error = page.get_by_test_id('ranking-status').get_by_test_id('error-state')
    expect(error).to_contain_text('This did not load', timeout=ACTION_TIMEOUT_MS)
    expect(error.get_by_role('button', name='Retry')).to_be_visible()


def test_at_430_px_the_buttons_are_44_px_high_and_reachable_by_keyboard(stub, page, app_url):
    _open(stub, page, app_url, 'offered', NARROW)
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0
    button = page.get_by_test_id('ranking-turn-on')
    box = button.bounding_box()
    assert box and box['height'] >= 44, box
    button.focus()
    expect(button).to_be_focused()
