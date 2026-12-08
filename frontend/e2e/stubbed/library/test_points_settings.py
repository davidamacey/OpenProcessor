"""The Places of interest section of the library settings: the served sentences and sizes, the
download and its progress (a total that is not known yet shows a bar with no value), the refusals
(an install already running, a data file not published), the licence and credit lines, a failed
read with a retry, and the section at 430 px. Every sentence checked here is the stub's served one."""

from __future__ import annotations

import pytest
from calendar_stub import serve_calendar
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from points_stub import (
    CREDIT,
    DOWNLOADING,
    LICENCE,
    NOT_PUBLISHED,
    QUEUED,
    SENTENCE_BUSY,
    SENTENCE_LOADED,
    SENTENCE_NOT_LOADED,
    SENTENCE_NOT_PUBLISHED,
    SENTENCE_OFFER,
    install_step,
    serve_points,
)
from stub_data import LIBRARY_URL, serve_ranking


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
SETTINGS = f'{LIBRARY_URL}/settings'


def _open(stub, page, app_url, viewport=DESKTOP, **serve):
    serve_calendar(stub)
    serve_ranking(stub)
    data = serve_points(stub, **serve)
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{SETTINGS}')
    expect(page.get_by_test_id('points-section')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    return data


def _section(page):
    return page.get_by_test_id('points-section')


def test_the_section_says_the_served_state_offer_licence_and_credit(stub, page, app_url):
    _open(stub, page, app_url)
    section = _section(page)
    expect(page.get_by_role('heading', name='Places of interest')).to_be_visible()
    expect(section.get_by_test_id('points-sentence')).to_have_text(SENTENCE_NOT_LOADED)
    expect(section.get_by_test_id('points-offer')).to_have_text(SENTENCE_OFFER)
    expect(section.get_by_test_id('points-licence')).to_have_text(LICENCE)
    expect(section.get_by_test_id('points-credit')).to_have_text(CREDIT)
    expect(section.get_by_test_id('points-install-start')).to_have_text('Download the places')
    expect(section.get_by_test_id('points-progress')).to_have_count(0)


def test_a_loaded_set_says_so_and_offers_to_download_again(stub, page, app_url):
    _open(stub, page, app_url, loaded=True)
    expect(_section(page).get_by_test_id('points-sentence')).to_have_text(SENTENCE_LOADED)
    expect(_section(page).get_by_test_id('points-install-start')).to_have_text('Download again')


def test_the_download_starts_once_shows_its_progress_and_ends_loaded(stub, page, app_url):
    data = _open(stub, page, app_url)
    start = _section(page).get_by_test_id('points-install-start')
    start.click()
    expect(_section(page).get_by_test_id('points-install')).to_contain_text('Waiting')
    expect(start).to_be_disabled()
    assert data.starts == [{'countries': None}]
    expect(_section(page).get_by_test_id('points-phase')).to_have_text(
        DOWNLOADING['phase_label'], timeout=ACTION_TIMEOUT_MS
    )
    bar = _section(page).get_by_test_id('points-progress')
    expect(bar).to_have_attribute('aria-valuenow', '37')
    expect(_section(page).get_by_test_id('points-counts')).to_have_text('140,000,000 / 375,000,000')
    expect(_section(page).get_by_test_id('points-sentence')).to_have_text(
        SENTENCE_LOADED, timeout=ACTION_TIMEOUT_MS
    )
    expect(_section(page).get_by_test_id('points-install')).to_contain_text('Done')
    expect(_section(page).get_by_test_id('points-progress')).to_have_count(0)
    expect(start).to_be_enabled()
    assert len(data.starts) == 1


def test_a_total_that_is_not_known_yet_shows_a_bar_with_no_value(stub, page, app_url):
    data = _open(stub, page, app_url)
    data.reads = [install_step('running', 'Running', 'download', 'Downloading the file', 0, None)]
    _section(page).get_by_test_id('points-install-start').click()
    bar = _section(page).get_by_test_id('points-progress')
    expect(bar).to_be_visible()
    assert bar.get_attribute('aria-valuenow') is None
    expect(_section(page).get_by_test_id('points-counts')).to_have_text('0')


def test_an_install_that_runs_elsewhere_says_the_served_sentence(stub, page, app_url):
    data = _open(stub, page, app_url)
    data.refusal = (409, {'detail': {'error': 'job_busy', 'message': SENTENCE_BUSY}})
    _section(page).get_by_test_id('points-install-start').click()
    expect(_section(page).get_by_test_id('points-notice')).to_have_text(SENTENCE_BUSY)
    expect(_section(page).get_by_test_id('points-install-start')).to_be_enabled()


def test_a_file_that_is_not_published_says_so_and_can_be_tried_again(stub, page, app_url):
    data = _open(stub, page, app_url)
    data.reads = [QUEUED, NOT_PUBLISHED]
    _section(page).get_by_test_id('points-install-start').click()
    expect(_section(page).get_by_test_id('points-error')).to_have_text(
        SENTENCE_NOT_PUBLISHED, timeout=ACTION_TIMEOUT_MS
    )
    expect(_section(page).get_by_test_id('points-progress')).to_have_count(0)
    expect(_section(page).get_by_test_id('points-install-start')).to_be_enabled()


def test_a_failed_read_says_so_and_the_retry_reads_again(stub, page, app_url):
    serve_calendar(stub)
    serve_ranking(stub)
    data = serve_points(stub)
    data.fail_reads = 1
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{SETTINGS}')
    failed = page.get_by_test_id('points-failed')
    expect(failed).to_contain_text('could not be read', timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('setting-memories-enabled')).to_be_visible()
    failed.get_by_role('button', name='Try again').click()
    expect(_section(page).get_by_test_id('points-sentence')).to_have_text(SENTENCE_NOT_LOADED)
    assert data.starts == []


@pytest.mark.parametrize('viewport', [DESKTOP, NARROW], ids=['1440', '430'])
def test_the_section_fits_the_width(stub, page, app_url, viewport):
    _open(stub, page, app_url, viewport=viewport)
    page.get_by_test_id('points-install-start').scroll_into_view_if_needed()
    assert page.evaluate('document.documentElement.scrollWidth') <= viewport['width']
    box = page.get_by_test_id('points-install-start').bounding_box()
    if viewport is NARROW:
        assert box['height'] >= 43, box
