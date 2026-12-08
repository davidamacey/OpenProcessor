"""A motion photo whose clip was refused says why, in the sentence the server serves; a photo with
no note shows nothing."""

from __future__ import annotations

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, photo_id
from viewer9_stub import serve_viewer9


NOTE = 'The motion clip is listed outside the file, so it was not taken out.'


def _open(stub, page, app_url, *, note, viewport=None):
    v = serve_viewer9(stub)
    first = v.viewer.lib.months[0].key
    if note:
        v.motion[photo_id(first, 3)] = {'code': 'outside_file', 'note': NOTE}
    page.set_viewport_size(viewport or {'width': 1440, 'height': 900})
    page.goto(f'{app_url}{LIBRARY_URL}/photo/{photo_id(first, 3)}')
    return v


def test_the_info_panel_says_why_a_motion_clip_was_not_taken_out(stub, page, app_url):
    _open(stub, page, app_url, note=True)
    note = page.get_by_test_id('viewer-info').get_by_test_id('info-motion-note')
    expect(note).to_have_text(NOTE, timeout=ACTION_TIMEOUT_MS)
    stub.assert_fail_closed()


def test_a_photo_without_a_note_shows_none(stub, page, app_url):
    _open(stub, page, app_url, note=False)
    expect(page.get_by_test_id('info-file')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('info-motion-note')).to_have_count(0)
    stub.assert_fail_closed()
