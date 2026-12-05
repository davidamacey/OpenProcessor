"""axe-core on the library screens at desktop width and at 430 px: the timeline full, empty,
with the bulk bar up, and a screen still to come. Any violation fails (the rule of
`stubbed/test_a11y_axe.py`, with the same pinned axe build)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from memories_stub import MEMORY_URL, serve_memories
from people_stub import serve_people
from playwright.sync_api import expect
from stub_data import LIBRARY_URL, serve_library, serve_writes
from stub_places_search import serve_search


AXE_JS = Path(__file__).resolve().parents[3] / 'node_modules' / 'axe-core' / 'axe.min.js'


def _full(stub):
    serve_library(stub)


def _empty(stub):
    serve_library(stub, total=0)


def _selecting(stub):
    serve_writes(stub, serve_library(stub))


def _search(stub):
    serve_library(stub)
    serve_search(stub)


def _select(page):
    page.get_by_test_id('select-month').first.click()
    expect(page.get_by_test_id('library-bulk-bar')).to_be_visible()


def _faces_selecting(stub):
    serve_people(stub)


def _select_faces(page):
    for i in range(2):
        page.get_by_test_id('face-tile').nth(i).get_by_role('button').first.click()
    expect(page.get_by_test_id('faces-bar')).to_be_visible()


def _review_selecting(page):
    page.get_by_role('radio', name='All at once').click()
    page.get_by_test_id('review-bar-select-loaded').click()
    expect(page.get_by_test_id('review-bar')).to_be_visible()


def _face_act_question(page):
    _review_selecting(page)
    page.get_by_test_id('review-bar-confirm').click()
    expect(page.get_by_test_id('face-act-count')).to_be_visible()


def _move_picker(page):
    _review_selecting(page)
    page.get_by_test_id('review-bar-move').click()
    expect(page.get_by_test_id('picker-person').first).to_be_visible()


VIEWS = [
    ('timeline', LIBRARY_URL, _full, '[data-testid=photo-tile]', None),
    ('timeline-empty', LIBRARY_URL, _empty, '[data-testid=empty-state]', None),
    # long lists are feeds of articles: the virtual list's markup must stay valid
    ('search-results', f'{LIBRARY_URL}/search?q=beach', _search, '[data-testid=photo-tile]', None),
    ('people', f'{LIBRARY_URL}/people', serve_people, '[data-testid=person-tile]', None),
    # choosing faces: the bar of acts, the counted question and the person picker of a move
    (
        'faces-selecting',
        f'{LIBRARY_URL}/people/person-000?tab=faces',
        _faces_selecting,
        '[data-testid=face-tile]',
        _select_faces,
    ),
    (
        'face-act-question',
        f'{LIBRARY_URL}/people/person-000/review',
        _faces_selecting,
        '[data-testid=review-yes]',
        _face_act_question,
    ),
    (
        'face-move-picker',
        f'{LIBRARY_URL}/people/person-000/review',
        _faces_selecting,
        '[data-testid=review-yes]',
        _move_picker,
    ),
    ('timeline-selecting', LIBRARY_URL, _selecting, '[data-testid=photo-tile]', _select),
    # the start button's accessible name must contain its visible text (WCAG 2.5.3)
    ('memory-start', f'{MEMORY_URL}/mem-1', serve_memories, '[data-testid=player-toggle]', None),
    ('no-such-page', f'{LIBRARY_URL}/no-such-page', _full, '[data-testid=empty-state]', None),
]


@pytest.mark.parametrize('width', [1440, 430])
@pytest.mark.parametrize(
    ('path', 'setup', 'ready', 'reveal'), [v[1:] for v in VIEWS], ids=[v[0] for v in VIEWS]
)
def test_library_screen_has_no_axe_violations(
    stub, page, app_url, width, path, setup, ready, reveal
):
    setup(stub)
    page.set_viewport_size({'width': width, 'height': 900})
    page.goto(f'{app_url}{path}')
    expect(page.locator(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    if reveal is not None:
        reveal(page)
    page.wait_for_load_state('networkidle')
    page.add_script_tag(path=str(AXE_JS))
    result = page.evaluate("axe.run(document, { resultTypes: ['violations'] })")
    found = [
        {'rule': v['id'], 'impact': v['impact'], 'nodes': [n['target'] for n in v['nodes'][:5]]}
        for v in result['violations']
    ]
    assert found == [], json.dumps(found, indent=2)
