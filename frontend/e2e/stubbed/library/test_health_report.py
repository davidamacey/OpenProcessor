"""The health report on stub data: the findings grouped by kind with the served sentences, the
last run's facts, Run now, dismissing with Undo, Show dismissed and fixed, and the loading, empty
and failed states at 1440 and 430 px."""

from __future__ import annotations

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from running_stub import hold_reads, serve_running
from stub_data import LIBRARY_URL


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
VIEWPORTS = pytest.mark.parametrize('viewport', [DESKTOP, NARROW], ids=['1440', '430'])
URL = f'{LIBRARY_URL}/health'


def _open(page, app_url, viewport=DESKTOP, ready='finding'):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _no_sideways_scroll(page):
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')


@VIEWPORTS
def test_open_findings_are_grouped_by_kind_with_their_served_sentences(
    stub, page, app_url, viewport
):
    data = serve_running(stub)
    _open(page, app_url, viewport)
    open_findings = [f for f in data.findings if f['state'] == 'open']
    expect(page.get_by_test_id('finding')).to_have_count(len(open_findings))
    expect(page.get_by_text(open_findings[0]['sentence'])).to_be_visible()
    assert page.get_by_test_id('finding-group').count() >= 2
    expect(page.get_by_text(open_findings[0]['kind_label'], exact=True)).to_be_visible()
    expect(page.get_by_role('heading', level=1)).to_have_text('Health')
    expect(page.get_by_test_id('health-last-run')).not_to_have_text('Not run yet')
    _no_sideways_scroll(page)
    stub.assert_fail_closed()


def test_dismissing_a_finding_hides_it_and_undo_shows_it_again(stub, page, app_url):
    data = serve_running(stub)
    _open(page, app_url)
    first = data.findings[0]
    before = page.get_by_test_id('finding').count()
    page.get_by_test_id('finding-dismiss').first.click()
    expect(page.get_by_test_id('finding')).to_have_count(before - 1)
    assert ('dismiss', (first['finding_id'], True)) in data.writes
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_test_id('finding')).to_have_count(before)
    assert ('dismiss', (first['finding_id'], False)) in data.writes
    stub.assert_fail_closed()


def test_show_all_adds_the_dismissed_and_fixed_findings(stub, page, app_url):
    data = serve_running(stub)
    _open(page, app_url)
    page.get_by_test_id('health-show-all').check()
    expect(page.get_by_test_id('finding')).to_have_count(len(data.findings))
    expect(page.get_by_test_id('finding-show-again')).to_have_count(1)
    expect(page.get_by_text('Fixed', exact=True)).to_be_visible()
    stub.assert_fail_closed()


def test_run_now_starts_the_check_and_says_so(stub, page, app_url):
    data = serve_running(stub)
    _open(page, app_url)
    page.get_by_test_id('health-run').click()
    expect(page.get_by_text('Health check started')).to_be_visible()
    expect(page.get_by_test_id('followed-job')).to_contain_text('Health check finished')
    assert data.writes.count(('health_run', None)) == 1
    stub.assert_fail_closed()


def test_a_run_that_stopped_at_its_limit_says_so(stub, page, app_url):
    data = serve_running(stub)
    data.stopped_at_limit = True
    _open(page, app_url)
    expect(page.get_by_test_id('health-stopped')).to_be_visible()
    stub.assert_fail_closed()


@VIEWPORTS
def test_nothing_found_is_an_empty_state_with_the_served_sentence(stub, page, app_url, viewport):
    serve_running(stub, n_findings=0)
    _open(page, app_url, viewport, ready='empty-state')
    expect(page.get_by_test_id('empty-state')).to_contain_text('Nothing needs attention')
    expect(page.get_by_text('Nothing needs a look.')).to_be_visible()
    _no_sideways_scroll(page)
    stub.assert_fail_closed()


def test_the_report_shows_a_skeleton_while_loading(stub, page, app_url):
    serve_running(stub)
    hold_reads(stub, r'/health_report')
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_test_id('health-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    stub.assert_fail_closed()


def test_a_failed_read_shows_the_served_sentence_and_retries(stub, page, app_url):
    serve_running(stub)
    hold_reads(stub, r'/health_report', fail=True)
    page.set_viewport_size(NARROW)
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_text('This list could not be read. Try again.')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_role('button', name='Retry')).to_be_visible()
    stub.assert_fail_closed()


def test_every_control_is_reached_by_the_keyboard(stub, page, app_url):
    serve_running(stub)
    _open(page, app_url)
    for testid in ('health-show-all', 'health-run', 'finding-dismiss'):
        page.get_by_test_id(testid).first.focus()
        expect(page.get_by_test_id(testid).first).to_be_focused()
    page.get_by_test_id('health-run').focus()
    page.keyboard.press('Enter')
    expect(page.get_by_text('Health check started')).to_be_visible()
    stub.assert_fail_closed()
