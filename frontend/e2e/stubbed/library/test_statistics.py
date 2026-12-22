"""The statistics screen on stub data: the figures with their "as of", the per-day heatmap and
the per-year bars, Refresh, and the not-computed, loading and failed states at 1440 and 430 px."""

from __future__ import annotations

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from running_stub import hold_reads, serve_running
from stub_data import LIBRARY_URL


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
VIEWPORTS = pytest.mark.parametrize('viewport', [DESKTOP, NARROW], ids=['1440', '430'])
URL = f'{LIBRARY_URL}/statistics'


def _open(page, app_url, viewport=DESKTOP, ready='stats-as-of'):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


@VIEWPORTS
def test_the_snapshot_shows_figures_heatmap_and_years(stub, page, app_url, viewport):
    data = serve_running(stub)
    _open(page, app_url, viewport)
    expect(page.get_by_role('heading', level=1)).to_have_text('Statistics')
    # The time it was computed says it once; the served sentence is not repeated beside it.
    expect(page.get_by_test_id('stats-as-of')).to_contain_text('As of')
    expect(page.get_by_text(data.stats['sentence'])).to_have_count(0)
    expect(page.get_by_text('240,000')).to_have_count(0)
    expect(page.get_by_test_id('year-row')).to_have_count(len(data.stats['photos_by_year']))
    cells = page.locator('[data-testid=upload-heatmap] rect[data-day]')
    assert cells.count() > 300
    served = data.stats['days'][0]
    title = page.locator(f'rect[data-day="{served["day"]}"] title')
    assert str(served['photos']) in title.text_content()
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    stub.assert_fail_closed()


def test_refresh_starts_the_job_once(stub, page, app_url):
    data = serve_running(stub)
    _open(page, app_url)
    page.get_by_test_id('stats-refresh').click()
    expect(page.get_by_text('Statistics started')).to_be_visible()
    expect(page.get_by_test_id('followed-job')).to_contain_text('Statistics finished')
    assert data.writes.count(('stats_refresh', None)) == 1
    stub.assert_fail_closed()


def test_before_the_first_snapshot_the_screen_says_so_and_offers_one_step(stub, page, app_url):
    serve_running(stub, stats=False)
    _open(page, app_url, ready='empty-state')
    expect(page.get_by_test_id('empty-state')).to_contain_text(
        'The statistics have not been computed yet.'
    )
    expect(page.get_by_role('button', name='Compute now')).to_be_visible()
    stub.assert_fail_closed()


def test_the_screen_shows_a_skeleton_while_loading(stub, page, app_url):
    serve_running(stub)
    hold_reads(stub, r'/statistics')
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_test_id('stats-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    stub.assert_fail_closed()


def test_a_failed_read_shows_the_served_sentence(stub, page, app_url):
    serve_running(stub)
    hold_reads(stub, r'/statistics', fail=True)
    page.set_viewport_size(NARROW)
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_text('This list could not be read. Try again.')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    stub.assert_fail_closed()


def test_the_heatmap_scroll_region_is_reached_by_the_keyboard(stub, page, app_url):
    serve_running(stub)
    _open(page, app_url, NARROW)
    region = page.get_by_test_id('upload-heatmap')
    region.focus()
    expect(region).to_be_focused()
    stub.assert_fail_closed()
