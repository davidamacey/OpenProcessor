"""What leaves this host on stub data: one row per served entry with its state and where it is
changed, and the loading, empty and failed states at 1440 and 430 px."""

from __future__ import annotations

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from running_stub import hold_reads, serve_running
from stub_data import LIBRARY_URL


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
VIEWPORTS = pytest.mark.parametrize('viewport', [DESKTOP, NARROW], ids=['1440', '430'])
URL = f'{LIBRARY_URL}/outbound'


def _open(page, app_url, viewport=DESKTOP, ready='outbound-entry'):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


@VIEWPORTS
def test_one_row_per_served_entry_with_its_words(stub, page, app_url, viewport):
    data = serve_running(stub)
    _open(page, app_url, viewport)
    expect(page.get_by_test_id('outbound-entry')).to_have_count(len(data.outbound))
    first = data.outbound[0]
    expect(page.get_by_text(first['sends'])).to_be_visible()
    expect(page.get_by_text(first['where_to_change'])).to_be_visible()
    expect(page.get_by_role('heading', level=1)).to_have_text('What leaves this host')
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    stub.assert_fail_closed()


def test_the_state_of_each_entry_is_in_words(stub, page, app_url):
    data = serve_running(stub)
    _open(page, app_url)
    for row, entry in zip(page.get_by_test_id('outbound-entry').all(), data.outbound, strict=True):
        expect(row.get_by_text(entry['state_label'], exact=True)).to_be_visible()
        expect(row.get_by_text(entry['scope_label'], exact=True)).to_be_visible()
    stub.assert_fail_closed()


def test_an_empty_list_says_nothing_leaves(stub, page, app_url):
    serve_running(stub, n_outbound=0)
    _open(page, app_url, ready='empty-state')
    expect(page.get_by_test_id('empty-state')).to_contain_text(
        'Nothing is sent away from this host.'
    )
    # The sentence is said once: under the title it is the empty state's body, not also the subtitle.
    expect(page.get_by_text('Nothing is sent away from this host.')).to_have_count(1)
    stub.assert_fail_closed()


def test_the_list_shows_a_skeleton_while_loading(stub, page, app_url):
    serve_running(stub)
    hold_reads(stub, r'/outbound')
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_test_id('outbound-loading')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    stub.assert_fail_closed()


def test_a_failed_read_shows_the_served_sentence(stub, page, app_url):
    serve_running(stub)
    hold_reads(stub, r'/outbound', fail=True)
    page.set_viewport_size(NARROW)
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_text('This list could not be read. Try again.')).to_be_visible(
        timeout=ACTION_TIMEOUT_MS
    )
    stub.assert_fail_closed()
