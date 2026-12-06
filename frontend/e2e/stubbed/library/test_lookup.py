"""The viewer's "What is this?": the button is the library's to offer, the panel shows a busy state
and then the served answer, the model's name and the served caveat, Escape closes it and returns
focus, a failed look-up is asked again, a refused start is shown in the server's words."""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, photo_id
from stub_lookup import (
    ANSWER,
    CAVEAT,
    MODEL,
    SENTENCE_BUSY,
    SENTENCE_NOT_HOST,
    SENTENCE_UNSURE,
    serve_lookup,
)


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}


def _open(stub, page, app_url, viewport=DESKTOP, **serve):
    look = serve_lookup(stub, **serve)
    page.set_viewport_size(viewport)
    first = look.viewer9.viewer.lib.months[0].key
    page.goto(f'{app_url}{LIBRARY_URL}/photo/{photo_id(first, 3)}')
    expect(page.get_by_test_id('viewer-image')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    return look, photo_id(first, 3)


def test_the_button_is_absent_while_the_library_has_no_look_up(stub, page, app_url):
    _open(stub, page, app_url, available=False)
    expect(page.get_by_test_id('viewer-info-toggle')).to_be_visible()
    expect(page.get_by_test_id('viewer-lookup')).to_have_count(0)
    page.get_by_test_id('viewer-more').click()
    expect(page.get_by_role('menuitem', name='Mark as pick')).to_be_visible()
    expect(page.get_by_role('menuitem', name='What is this?')).to_have_count(0)
    stub.assert_fail_closed()


def test_a_press_shows_the_answer_with_the_model_and_the_caveat_and_escape_closes(
    stub, page, app_url
):
    look, image_id = _open(stub, page, app_url)
    button = page.get_by_test_id('viewer-lookup')
    button.click()
    panel = page.get_by_role('complementary', name='What is this?')
    expect(panel.get_by_test_id('lookup-answer')).to_have_text(ANSWER, timeout=ACTION_TIMEOUT_MS)
    expect(panel.get_by_test_id('lookup-model')).to_have_text(MODEL)
    expect(panel.get_by_test_id('lookup-caveat')).to_have_text(CAVEAT)
    assert look.started == [image_id]
    expect(panel.get_by_role('button', name='Save')).to_have_count(0)
    # The pane sits beside the photo: the toolbar's zoom stays reachable while it is open.
    page.get_by_role('button', name='Zoom in').click()
    expect(page.get_by_test_id('viewer-zoom')).not_to_have_text('100%')
    page.keyboard.press('Escape')
    expect(panel).to_have_count(0)
    expect(page.get_by_test_id('photo-viewer')).to_be_visible()
    expect(button).to_be_focused()
    stub.assert_fail_closed()


def test_the_panel_shows_a_busy_state_until_the_job_ends(stub, page, app_url):
    look, _ = _open(stub, page, app_url)
    look.running_reads = 1
    page.get_by_test_id('viewer-lookup').click()
    expect(page.get_by_test_id('lookup-busy')).to_be_visible()
    expect(page.get_by_test_id('lookup-answer')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('lookup-busy')).to_have_count(0)


def test_a_look_up_that_could_not_tell_shows_only_the_served_caveat(stub, page, app_url):
    look, _ = _open(stub, page, app_url)
    look.outcome = 'unsure'
    page.get_by_test_id('viewer-lookup').click()
    expect(page.get_by_test_id('lookup-caveat')).to_have_text(
        SENTENCE_UNSURE, timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('lookup-answer')).to_have_count(0)
    stub.assert_fail_closed()


def test_a_failed_look_up_says_why_and_is_asked_again(stub, page, app_url):
    look, _ = _open(stub, page, app_url)
    look.outcome = 'failed'
    page.get_by_test_id('viewer-lookup').click()
    expect(page.get_by_test_id('lookup-caveat')).to_have_text(
        SENTENCE_BUSY, timeout=ACTION_TIMEOUT_MS
    )
    look.outcome = 'done'
    page.get_by_test_id('lookup-again').click()
    expect(page.get_by_test_id('lookup-answer')).to_have_text(ANSWER, timeout=ACTION_TIMEOUT_MS)
    assert len(look.started) == 2
    stub.assert_fail_closed()


def test_an_unavailable_look_up_shows_the_served_sentence_and_no_retry(stub, page, app_url):
    look, _ = _open(stub, page, app_url)
    look.outcome = 'unavailable'
    page.get_by_test_id('viewer-lookup').click()
    expect(page.get_by_test_id('lookup-caveat')).to_have_text(
        SENTENCE_NOT_HOST, timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('lookup-again')).to_have_count(0)


def test_a_refused_start_is_shown_in_the_server_words_with_a_retry(stub, page, app_url):
    look, _ = _open(stub, page, app_url)
    look.start_refusal = SENTENCE_NOT_HOST
    page.get_by_test_id('viewer-lookup').click()
    expect(page.get_by_test_id('error-state-message')).to_have_text(
        SENTENCE_NOT_HOST, timeout=ACTION_TIMEOUT_MS
    )
    look.start_refusal = None
    page.get_by_role('button', name='Retry').click()
    expect(page.get_by_test_id('lookup-answer')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_on_a_phone_the_more_menu_holds_it_and_escape_returns_to_the_menu(stub, page, app_url):
    _open(stub, page, app_url, NARROW)
    expect(page.get_by_test_id('viewer-lookup')).to_be_hidden()
    more = page.get_by_test_id('viewer-more')
    more.click()
    page.get_by_role('menuitem', name='What is this?').click()
    expect(page.get_by_test_id('lookup-answer')).to_have_text(ANSWER, timeout=ACTION_TIMEOUT_MS)
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    page.keyboard.press('Escape')
    expect(page.get_by_role('dialog', name='What is this?')).to_have_count(0)
    expect(more).to_be_focused()
    stub.assert_fail_closed()
