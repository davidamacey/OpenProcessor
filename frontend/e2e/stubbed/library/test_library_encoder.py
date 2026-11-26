"""The library's search model on screen: a switch that is needed is seen and started from the
library settings, progress shows while it runs and the row reads ready after; a search the
server refuses for the other model shows the served message and a link to that row.

Set OP_E2E_SHOT_DIR=<dir> to save full-page screenshots at 1440 and 430 px."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from calendar_stub import serve_calendar
from encoder_stub import SENTENCES, serve_encoder
from harness.constants import ACTION_TIMEOUT_MS
from harness.screens import shot
from playwright.sync_api import expect
from stub_data import LIBRARY_URL
from stub_places_search import serve_search


DESKTOP = {'width': 1440, 'height': 900}
SETTINGS = f'{LIBRARY_URL}/settings'
POLL_WAIT_MS = 20_000
MISMATCH = (
    "the core library's frame vectors are of the pe encoder, but this API serves "
    'OP_CORE_ENCODER=mobileclip: finish the switch first'
)


def _open(stub, page, app_url, state):
    served = serve_encoder(stub, state)
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{SETTINGS}')
    expect(page.get_by_test_id('encoder-row')).to_contain_text('PE-Core', timeout=ACTION_TIMEOUT_MS)
    return served


def _shots(page, name):
    """The Search model section at both widths; the app scrolls inside itself, so the section
    is shot as an element."""
    out = os.environ.get('OP_E2E_SHOT_DIR')
    if not out:
        return
    Path(out).mkdir(parents=True, exist_ok=True)
    section = page.get_by_test_id('encoder-row').locator('xpath=ancestor::section')
    for width in (1440, 430):
        page.set_viewport_size({'width': width, 'height': 900})
        section.screenshot(path=str(Path(out) / f'{name}-{width}.png'))
    page.set_viewport_size(DESKTOP)


@pytest.mark.parametrize('state', ['ready', 'switch_needed', 'failed'])
def test_each_state_shows_its_served_sentence_and_only_then_the_button(stub, page, app_url, state):
    serve_calendar(stub)
    _open(stub, page, app_url, state)
    row = page.get_by_test_id('encoder-row')
    expect(page.get_by_test_id('encoder-reason')).to_have_text(SENTENCES[state])
    button = row.get_by_role('button', name='Re-embed')
    if state == 'ready':
        expect(button).to_have_count(0)
    else:
        expect(button).to_be_visible()
    _shots(page, f'encoder-{state}')


def test_re_embed_runs_with_progress_then_ready(stub, page, app_url):
    serve_calendar(stub)
    served = _open(stub, page, app_url, 'switch_needed')
    row = page.get_by_test_id('encoder-row')
    row.get_by_role('button', name='Re-embed').click()
    expect(page.get_by_test_id('encoder-progress')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(row.get_by_role('button', name='Re-embed')).to_have_count(0)
    assert len(served.starts) == 1 and 8 <= len(served.starts[0]) <= 190
    _shots(page, 'encoder-re_embedding-start')
    expect(page.get_by_test_id('encoder-counts')).to_contain_text(
        '5,000 / 12,400', timeout=POLL_WAIT_MS
    )
    _shots(page, 'encoder-re_embedding')
    expect(page.get_by_test_id('encoder-state')).to_contain_text('Ready', timeout=POLL_WAIT_MS)
    expect(page.get_by_test_id('encoder-progress')).to_have_count(0)
    expect(page.get_by_test_id('encoder-reason')).to_have_text(SENTENCES['ready'])


def test_a_search_refused_for_the_other_model_shows_the_message_and_the_link(stub, page, app_url):
    serve_calendar(stub)
    serve_search(stub)
    serve_encoder(stub, 'switch_needed')
    stub.on(
        'GET',
        r'/library/search$',
        (409, {'detail': {'error': 'encoder_mismatch', 'message': MISMATCH}}),
    )
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{LIBRARY_URL}/search?q=beach')
    expect(page.get_by_test_id('error-state-message')).to_have_text(
        MISMATCH, timeout=ACTION_TIMEOUT_MS
    )
    link = page.get_by_test_id('encoder-mismatch-link')
    shot(page, 'encoder-mismatch-search', widths=(1440, 430), height=900)
    link.click()
    expect(page.get_by_test_id('encoder-row')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert page.url.endswith('/library/settings')
