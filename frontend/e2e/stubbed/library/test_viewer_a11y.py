"""axe-core on the photo viewer, the info panel and every dialog at desktop width and at 430 px.
Any violation fails (the rule of `stubbed/test_a11y_axe.py`, with the same pinned axe build)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, photo_id
from viewer_stub import serve_sends, serve_viewer


AXE_JS = Path(__file__).resolve().parents[3] / 'node_modules' / 'axe-core' / 'axe.min.js'
PHOTO = f'{LIBRARY_URL}/photo/{photo_id("2024-12", 3)}'


def _panel(page):
    if page.viewport_size['width'] < 768:
        page.get_by_test_id('viewer-info-toggle').click()
    expect(page.get_by_test_id('info-time')).to_be_visible()


def _dialog(button):
    def run(page):
        _panel(page)
        page.get_by_test_id(button).click()
        expect(page.get_by_test_id('edit-dialog')).to_be_visible()
        page.wait_for_timeout(500)

    return run


def _faces(page):
    page.get_by_test_id('viewer-faces').click()
    expect(page.get_by_test_id('face-box').first).to_be_visible()


def _text(page):
    _panel(page)
    page.get_by_test_id('text-edit').click()
    expect(page.get_by_test_id('text-form')).to_be_visible()


def _serve_faces(stub):
    v = serve_viewer(stub)
    v.faces[photo_id('2024-12', 3)] = [
        {'face_id': 'f1', 'box': [0.1, 0.2, 0.3, 0.5], 'person_id': 'per-1', 'name': 'Ana'}
    ]


def _send(page):
    page.get_by_test_id('select-month').first.click()
    page.get_by_test_id('bulk-more').click()
    page.get_by_test_id('bulk-send').click()
    expect(page.get_by_test_id('send-counts')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


VIEWS = [
    ('viewer', PHOTO, serve_viewer, '[data-testid=viewer-image]', _panel),
    ('faces', PHOTO, _serve_faces, '[data-testid=viewer-image]', _faces),
    ('capture-time', PHOTO, serve_viewer, '[data-testid=viewer-image]', _dialog('edit-time')),
    ('location', PHOTO, serve_viewer, '[data-testid=viewer-image]', _dialog('edit-place')),
    ('keywords', PHOTO, serve_viewer, '[data-testid=viewer-image]', _dialog('edit-keywords')),
    ('gpx', PHOTO, serve_viewer, '[data-testid=viewer-image]', _dialog('edit-gpx')),
    ('text', PHOTO, serve_viewer, '[data-testid=viewer-image]', _text),
    ('send', LIBRARY_URL, serve_sends, '[data-testid=photo-tile]', _send),
]


@pytest.mark.parametrize('width', [1440, 430])
@pytest.mark.parametrize(
    ('path', 'setup', 'ready', 'reveal'), [v[1:] for v in VIEWS], ids=[v[0] for v in VIEWS]
)
def test_screen_has_no_axe_violations(stub, page, app_url, width, path, setup, ready, reveal):
    setup(stub)
    page.set_viewport_size({'width': width, 'height': 900})
    page.goto(f'{app_url}{path}')
    expect(page.locator(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    reveal(page)
    page.wait_for_load_state('networkidle')
    page.add_script_tag(path=str(AXE_JS))
    result = page.evaluate("axe.run(document, { resultTypes: ['violations'] })")
    found = [
        {'rule': v['id'], 'impact': v['impact'], 'nodes': [n['target'] for n in v['nodes'][:5]]}
        for v in result['violations']
    ]
    assert found == [], json.dumps(found, indent=2)
