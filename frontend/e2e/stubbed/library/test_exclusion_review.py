"""The review of the photos an exclusion rule might cover: one photo at a time with the evidence
the server gives, the review keys (Enter keeps it under the rule, D lets it go, N skips, the
arrows move), the served counts, Undo, and the states when nothing is left or the read fails."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from exclusions_stub import serve_exclusions
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from stub_data import LIBRARY_URL
from stub_places_search import SERVER_FAILURE


DESKTOP = {'width': 1440, 'height': 900}
REVIEW_URL = f'{LIBRARY_URL}/exclusions/rule-001/review'
AXE_JS = Path(__file__).resolve().parents[3] / 'node_modules' / 'axe-core' / 'axe.min.js'


def _open(page, app_url, path=REVIEW_URL, viewport=DESKTOP, ready='review-yes'):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{path}')
    page.get_by_test_id(ready).first.wait_for(timeout=ACTION_TIMEOUT_MS)


def test_the_review_shows_one_photo_with_why_it_might_match(stub, page, app_url):
    serve_exclusions(stub)
    _open(page, app_url)
    expect(page.get_by_role('heading', level=1)).to_have_text('Review photos')
    expect(page.get_by_text('the rule for Ana')).to_be_visible()
    expect(page.get_by_test_id('review-position')).to_have_text('Photo 1 of 6')
    first = page.get_by_test_id('review-evidence').locator('li')
    expect(first).to_have_count(1)
    expect(first).to_contain_text('A face matches')
    expect(first).to_contain_text('62%')
    expect(first).to_contain_text('How alike the faces are.')
    expect(first.locator('img')).to_have_count(1)
    page.keyboard.press('n')
    expect(page.get_by_test_id('review-evidence').locator('li')).to_have_count(2)
    expect(page.get_by_test_id('review-evidence')).to_contain_text(
        'A face nearly matches, close in time to a confirmed one'
    )
    page.wait_for_function(
        "() => { const i = document.querySelector('[data-testid=review-photo]');"
        ' return i.complete && i.naturalWidth > 0; }',
        timeout=ACTION_TIMEOUT_MS,
    )


def test_the_keys_decide_skip_and_move_and_each_decision_is_written_with_its_count(
    stub, page, app_url
):
    data = serve_exclusions(stub)
    _open(page, app_url)
    page.keyboard.press('n')
    expect(page.get_by_test_id('review-position')).to_have_text('Photo 2 of 6')
    page.keyboard.press('ArrowLeft')
    expect(page.get_by_test_id('review-position')).to_have_text('Photo 1 of 6')
    page.keyboard.press('Enter')
    expect(page.get_by_text('1 photo kept under the rule')).to_be_visible()
    expect(page.get_by_test_id('review-position')).to_have_text('Photo 1 of 5')
    page.keyboard.press('d')
    expect(page.get_by_text('1 photo let go of the rule')).to_be_visible()
    expect(page.get_by_test_id('review-position')).to_have_text('Photo 1 of 4')
    assert [d['decision'] for d in data.decisions] == ['forced', 'released']
    assert all(len(d['image_ids']) == 1 and d['rule_id'] == 'rule-001' for d in data.decisions)
    assert data.rule('rule-001')['n_candidates'] == 4


def test_undo_brings_the_photo_back_to_the_queue(stub, page, app_url):
    data = serve_exclusions(stub)
    _open(page, app_url)
    page.get_by_test_id('review-no').click()
    expect(page.get_by_test_id('review-position')).to_have_text('Photo 1 of 5')
    page.get_by_role('button', name='Undo').click()
    expect(page.get_by_test_id('review-position')).to_have_text('Photo 1 of 6')
    assert data.rule('rule-001')['n_candidates'] == 6


def test_the_buttons_say_what_each_decision_does_and_the_ends_of_the_queue_are_disabled(
    stub, page, app_url
):
    serve_exclusions(stub, candidates=1)
    _open(page, app_url)
    expect(page.get_by_test_id('review-yes')).to_contain_text('Yes, exclude it')
    expect(page.get_by_test_id('review-no')).to_contain_text('No, keep it in view')
    expect(page.get_by_test_id('review-prev')).to_be_disabled()
    expect(page.get_by_test_id('review-skip')).to_be_disabled()
    expect(page.get_by_test_id('review-skip')).to_have_attribute('title', 'This is the last photo')


def test_deciding_the_last_photo_ends_in_an_empty_state_with_the_way_back(stub, page, app_url):
    serve_exclusions(stub, candidates=1)
    _open(page, app_url)
    page.get_by_test_id('review-yes').click()
    expect(page.get_by_text('Nothing to review')).to_be_visible()
    expect(page.get_by_role('link', name='Back to the rule').last).to_have_attribute(
        'href', f'{LIBRARY_URL}/exclusions/rule-001'
    )


def test_a_rule_with_no_candidates_says_so(stub, page, app_url):
    serve_exclusions(stub)
    _open(page, app_url, f'{LIBRARY_URL}/exclusions/rule-002/review', ready='empty-state')
    expect(page.get_by_text('Nothing to review')).to_be_visible()


def test_a_failed_read_shows_the_served_sentence_and_retries(stub, page, app_url):
    serve_exclusions(stub)
    stub.on(
        'GET',
        r'/exclusions/rule-001/candidates$',
        (500, {'detail': 'The candidates could not be read. Try again in a moment.'}),
    )
    _open(page, app_url, ready='error-state')
    expect(
        page.get_by_text('The candidates could not be read. Try again in a moment.')
    ).to_be_visible()
    stub.on(
        'GET',
        r'/exclusions/rule-001/candidates$',
        {
            'next_cursor': None,
            'total': 0,
            'total_capped': False,
            'total_unknown': False,
            'photos': [],
        },
    )
    page.get_by_role('button', name='Retry').click()
    expect(page.get_by_text('Nothing to review')).to_be_visible()


def test_a_decision_refused_by_the_server_shows_its_sentence_and_keeps_the_photo(
    stub, page, app_url
):
    serve_exclusions(stub)
    _open(page, app_url)
    stub.on(
        'POST',
        r'/candidates/decide$',
        (409, {'detail': 'This photo is in the frozen test set, so no rule can change it.'}),
    )
    page.get_by_test_id('review-yes').click()
    expect(
        page.get_by_text('This photo is in the frozen test set, so no rule can change it.')
    ).to_be_visible()
    expect(page.get_by_test_id('review-position')).to_have_text('Photo 1 of 6')


@pytest.mark.parametrize('width', [1440, 430])
def test_the_review_has_no_axe_violations_and_no_sideways_scroll(stub, page, app_url, width):
    serve_exclusions(stub)
    _open(page, app_url, viewport={'width': width, 'height': 900})
    page.wait_for_load_state('networkidle')
    page.add_script_tag(path=str(AXE_JS))
    result = page.evaluate("axe.run(document, { resultTypes: ['violations'] })")
    found = [
        {'rule': v['id'], 'impact': v['impact'], 'nodes': [n['target'] for n in v['nodes'][:5]]}
        for v in result['violations']
    ]
    assert found == [], json.dumps(found, indent=2)
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 0


@pytest.mark.parametrize('closer', ['escape', 'close-button'])
def test_closing_the_viewer_gives_focus_back_to_the_open_photo_link(stub, page, app_url, closer):
    # WAI-ARIA APG, Dialog (Modal) pattern: on close, focus returns to the element that opened it.
    serve_exclusions(stub)
    stub.on('GET', r'/library/photos/[^/]+(?:/neighbours)?$', (404, SERVER_FAILURE))
    _open(page, app_url)
    link = page.get_by_test_id('review-open-photo')
    image_id = link.get_attribute('data-image-id')
    link.focus()
    link.press('Enter')
    expect(page).to_have_url(re.compile(rf'{LIBRARY_URL}/photo/'), timeout=ACTION_TIMEOUT_MS)
    if closer == 'escape':
        page.keyboard.press('Escape')
    else:
        page.get_by_test_id('viewer-close').click()
    expect(page).to_have_url(re.compile(r'/exclusions/rule-001/review'))
    page.wait_for_function(
        """(id) => document.activeElement?.dataset.testid === 'review-open-photo'
          && document.activeElement.dataset.imageId === id""",
        arg=image_id,
        timeout=ACTION_TIMEOUT_MS,
    )
