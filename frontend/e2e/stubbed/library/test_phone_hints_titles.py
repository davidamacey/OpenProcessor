"""The HDR words and the phone's hints in a photo's info, and a title the phone suggested for a
memory: shown with the server's words, used (with Undo) or dismissed, and the served sentence when
the memory changed. Pending wave run."""

from __future__ import annotations

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import wait_for_write
from memories_stub import MEMORY_URL, serve_memories
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, photo_id
from viewer9_stub import serve_viewer9


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
HINT_LABELS = 'Labels from your iPhone'
HINTS = [
    {
        'kind': 'labels',
        'label': HINT_LABELS,
        'device': 'Anna iPhone',
        'model': 'classifier-1',
        'at': '2026-12-01T10:00:00Z',
        'payload': {'labels': [{'label': 'beach', 'confidence': 0.93}]},
    },
    {
        'kind': 'text',
        'label': 'Text read by your iPhone',
        'device': 'Anna iPhone',
        'model': 'ocr-1',
        'at': '2026-12-01T10:00:00Z',
        'payload': {'lines': [{'text': 'Rua Augusta', 'box': [0, 0, 1, 1], 'confidence': 0.9}]},
    },
]


def _photo(stub, page, app_url, *, hints, viewport=DESKTOP):
    v = serve_viewer9(stub)
    image_id = photo_id(v.viewer.lib.months[0].key, 3)
    if hints:
        v.hdr[image_id] = ('gain_map', 'HDR (gain map)')
        v.hints[image_id] = HINTS
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{LIBRARY_URL}/photo/{image_id}')
    if viewport['width'] < 1024:
        # Below 1,024 px the panel is closed and opens over the picture.
        page.get_by_test_id('viewer-info-toggle').click()
    expect(page.get_by_test_id('info-file')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_info_shows_the_hdr_words_and_the_phone_hints_collapsed(stub, page, app_url):
    _photo(stub, page, app_url, hints=True)
    expect(page.get_by_test_id('info-hdr')).to_have_text('HDR (gain map)')
    box = page.get_by_test_id('phone-hints')
    expect(box).not_to_have_attribute('open', '')
    box.locator('summary').click()
    expect(box.get_by_text(HINT_LABELS)).to_be_visible()
    expect(box.get_by_test_id('phone-hint-chip')).to_have_text('beach')
    expect(box.get_by_test_id('phone-hint-text')).to_contain_text('Rua Augusta')
    stub.assert_fail_closed()


def test_info_without_hints_has_no_phone_section_and_no_hdr_line(stub, page, app_url):
    _photo(stub, page, app_url, hints=False, viewport=NARROW)
    expect(page.get_by_test_id('phone-hints')).to_have_count(0)
    expect(page.get_by_test_id('info-hdr')).to_have_count(0)
    stub.assert_fail_closed()


def _memory(stub, page, app_url, state, viewport=DESKTOP):
    data = serve_memories(stub)
    if state:
        data.details['mem-1']['title_draft'] = {
            'text': 'Summer in Lisbon',
            'device': 'Anna iPhone',
            'state': state,
        }
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{MEMORY_URL}/mem-1')
    expect(page.get_by_test_id('memory-chapters')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    return data


def test_an_offered_title_is_used_and_undo_writes_the_old_title_back(stub, page, app_url):
    data = _memory(stub, page, app_url, 'offered')
    card = page.get_by_test_id('title-suggestion')
    expect(card).to_contain_text('Summer in Lisbon')
    page.get_by_test_id('title-suggestion-use').click()
    expect(page.get_by_test_id('title-suggestion')).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_role('heading', name='Summer in Lisbon').first).to_be_visible()
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_text('Undone')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert ('USE', 'mem-1', None) in data.writes
    wait_for_write(page, data.writes, lambda w: w[2]['title'] == 'Lisbon, June 2026')
    stub.assert_fail_closed()


def test_an_offered_title_can_be_dismissed(stub, page, app_url):
    data = _memory(stub, page, app_url, 'offered', NARROW)
    page.get_by_test_id('title-suggestion-dismiss').click()
    expect(page.get_by_test_id('title-suggestion')).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
    assert ('DISMISS', 'mem-1', None) in data.writes
    stub.assert_fail_closed()


def test_a_changed_memory_shows_the_served_sentence(stub, page, app_url):
    data = _memory(stub, page, app_url, 'offered')
    data.draft_stale = True
    page.get_by_test_id('title-suggestion-use').click()
    expect(page.get_by_test_id('title-suggestion-error')).to_contain_text(
        'changed since your phone read it', timeout=ACTION_TIMEOUT_MS
    )
    stub.assert_fail_closed()


@pytest.mark.parametrize('state', ['used', 'dismissed', None])
def test_used_and_dismissed_drafts_and_none_show_no_suggestion(stub, page, app_url, state):
    _memory(stub, page, app_url, state)
    expect(page.get_by_test_id('title-suggestion')).to_have_count(0)
    stub.assert_fail_closed()
