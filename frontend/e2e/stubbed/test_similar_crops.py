"""`More like this`: a crop card's action and the review pane's link open the /clusters results
for `GET /search/similar`; a served refusal shows verbatim; the control is absent unless the
deployment serves semantic search.
"""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from fixtures.contract import embedding_space, embedding_spaces
from harness.constants import ACTION_TIMEOUT_MS, review_url
from harness.waits import wait_for_paint
from playwright.sync_api import expect
from test_cluster_discard import CLASSES, CLUSTERS, crop


SHOTS = Path(__file__).resolve().parents[2] / 'artifacts_local' / 'similar-crops'

SEMANTIC_ON = {
    'strategies': [
        {'id': 'semantic_search', 'axis': 'overlay', 'label': 'Semantic search', 'status': 'stable'}
    ],
    'flags': {},
}
SEMANTIC_OFF = {'strategies': [], 'flags': {}}


def neighbour(i: int, score: float) -> dict:
    return {**crop(i), 'semantic_score': score}


def serve_similar(stub, methods: dict = SEMANTIC_ON, similar=None) -> list[str]:
    """The /clusters stubs plus the methods list and `/search/similar`; returns the query
    strings the stub saw."""
    seen: list[str] = []
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': CLASSES})
    stub.on('GET', r'/clusters(\?|$)', CLUSTERS)
    stub.on(
        'GET',
        r'/crops(\?|$)',
        {'total': 3, 'next_cursor': None, 'limit': 60, 'crops': [crop(i) for i in range(3)]},
    )
    stub.on('GET', r'/methods(\?|$)', methods)

    def handler(request, match):
        seen.append(request.url.split('?', 1)[1] if '?' in request.url else '')
        if similar is not None:
            return similar
        return {
            'items': [neighbour(1, 0.91), neighbour(2, 0.84)],
            'total': 2,
            'next_cursor': None,
            'limit': 200,
            'unembedded_in_scope': 0,
        }

    stub.on('GET', r'/search/similar(\?|$)', handler)
    return seen


def shoot(page, name: str, frame=None) -> None:
    """Both widths; `frame` re-frames the page after each resize (hover, scroll)."""
    SHOTS.mkdir(parents=True, exist_ok=True)
    for width, height in ((1440, 900), (430, 932)):
        page.set_viewport_size({'width': width, 'height': height})
        if frame is not None:
            frame()
        wait_for_paint(page)
        page.screenshot(path=str(SHOTS / f'similar-{name}-{width}.png'), full_page=True)


def assert_results(page, seen: list[str]) -> None:
    page.wait_for_url(
        lambda url: url.endswith('/p/default/workspace?view=clusters&similar_to=crop-0'),
        timeout=ACTION_TIMEOUT_MS,
    )
    expect(page.get_by_test_id('search-summary')).to_contain_text('2', timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_text('91%').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert any('crop_id=crop-0' in q for q in seen), seen


def test_more_like_this_from_cluster_card(stub, page, app_url):
    seen = serve_similar(stub)
    page.goto(f'{app_url}/p/default/workspace?view=clusters&scope=cluster:1')
    page.wait_for_selector('img', timeout=ACTION_TIMEOUT_MS)
    card = page.locator('[data-testid="crop-similar"]').first
    page.get_by_test_id('card-hover-controls').first.hover()
    shoot(page, 'card')
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.get_by_test_id('card-hover-controls').first.hover()
    card.click()

    assert_results(page, seen)
    shoot(page, 'results', page.get_by_test_id('card-hover-controls').first.hover)
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.get_by_role('button', name='Back to clusters').click()
    page.wait_for_url(lambda url: 'similar_to' not in url, timeout=ACTION_TIMEOUT_MS)
    errors = [c for c in stub.console_errors if c.startswith('pageerror')]
    assert not errors, errors[:3]


def test_choosing_a_result_says_how_many_are_chosen_and_a_dialog_gives_focus_back(
    stub, page, app_url
):
    serve_similar(stub)
    page.set_viewport_size({'width': 1440, 'height': 900})
    page.goto(f'{app_url}/p/default/workspace?view=clusters&similar_to=crop-0')
    expect(page.get_by_test_id('search-summary')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('search-selected')).to_have_count(0)
    page.get_by_role('button', name='Select crop crop-1').click()
    expect(page.get_by_test_id('search-selected')).to_have_text('1 crop selected')
    expect(page.get_by_role('button', name='Select crop crop-1')).to_have_attribute(
        'aria-pressed', 'true'
    )
    opener = page.get_by_role('button', name='Show crop details').first
    opener.click()
    expect(page.get_by_role('dialog')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.keyboard.press('Escape')
    expect(page.get_by_role('dialog')).to_have_count(0)
    expect(opener).to_be_focused()


def test_more_like_this_from_review_pane(stub, page, app_url):
    from test_a11y_axe import serve_review  # imported here: that module imports this one

    serve_review(stub)
    seen = serve_similar(stub)
    page.goto(review_url(app_url, 'to_label'))
    link = page.get_by_test_id('review-similar')
    expect(link).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    shoot(page, 'review', link.scroll_into_view_if_needed)
    page.set_viewport_size({'width': 1440, 'height': 900})
    link.click()
    assert_results(page, seen)


def test_more_like_this_unembedded_shows_served_message(stub, page, app_url):
    message = 'crop crop-0 has no vector (deferred)'
    serve_similar(
        stub,
        similar=(409, {'detail': {'error': 'crop_not_embedded', 'message': message}}),
    )
    page.goto(f'{app_url}/p/default/workspace?view=clusters&similar_to=crop-0')
    expect(page.get_by_test_id('similar-error')).to_have_text(message, timeout=ACTION_TIMEOUT_MS)
    errors = [c for c in stub.console_errors if c.startswith('pageerror')]
    assert not errors, errors[:3]


def test_more_like_this_hidden_when_semantic_search_off(stub, page, app_url):
    serve_similar(stub, methods=SEMANTIC_OFF)
    page.goto(f'{app_url}/p/default/workspace?view=clusters&scope=cluster:1')
    page.wait_for_selector('img', timeout=ACTION_TIMEOUT_MS)
    assert page.get_by_test_id('crop-similar').count() == 0

    from test_a11y_axe import serve_review

    serve_review(stub)
    stub.on('GET', r'/methods(\?|$)', SEMANTIC_OFF)
    page.goto(review_url(app_url, 'to_label'))
    expect(page.locator('main')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert page.get_by_test_id('review-similar').count() == 0


def test_text_search_in_a_picked_embedding_space_sends_space_and_fuse(stub, page, app_url):
    """With two ready spaces the search box offers a space picker; the choice goes to
    `GET /search/text` as `space` (and `fuse` for "Fuse all spaces") and the served echo is shown."""
    seen: list[dict[str, list[str]]] = []
    serve_similar(stub)
    stub.on(
        'GET',
        r'/embedding/spaces(\?|$)',
        embedding_spaces(
            embedding_space('pe_core'),
            embedding_space('pe_alt', role='secondary', model_key='pe-alt'),
        ),
    )

    def text_search(request, _match):
        q = parse_qs(urlparse(request.url).query)
        seen.append(q)
        return {
            'items': [neighbour(1, 0.9)],
            'total': 1,
            'page': 1,
            'page_size': 200,
            'unembedded_in_scope': 0,
            'space': q.get('space', ['pe_core'])[0],
            'fuse': q.get('fuse', []),
        }

    stub.on('GET', r'/search/text(\?|$)', text_search)
    page.goto(f'{app_url}/p/default/workspace?view=clusters')
    box = page.get_by_placeholder(re.compile('^Search clusters and crops'))
    picker = page.get_by_test_id('search-space-picker')
    expect(picker).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    box.fill('red widget')
    box.press('Enter')
    expect(page.get_by_test_id('search-space-echo')).to_contain_text(
        'in pe_core', timeout=ACTION_TIMEOUT_MS
    )
    assert 'space' not in seen[-1] and 'fuse' not in seen[-1], seen[-1]

    page.get_by_test_id('search-space-select').select_option('pe_alt')
    expect(page.get_by_test_id('search-space-echo')).to_contain_text(
        'in pe_alt', timeout=ACTION_TIMEOUT_MS
    )
    assert seen[-1]['space'] == ['pe_alt'], seen[-1]

    page.get_by_test_id('search-space-fuse').check()
    expect(page.get_by_test_id('search-space-echo')).to_contain_text(
        '+ pe_core', timeout=ACTION_TIMEOUT_MS
    )
    assert seen[-1]['fuse'] == ['pe_core'], seen[-1]


def test_back_to_clusters_fits_at_430(stub, page, app_url):
    serve_similar(
        stub,
        similar={
            'items': [neighbour(1, 0.91)],
            'total': 1,
            'page': 1,
            'page_size': 200,
            'unembedded_in_scope': 7,
        },
    )
    page.set_viewport_size({'width': 430, 'height': 932})
    long_id = '0b9f3c1e-7a42-4d6b-9c58-2e1f6a7d3b90_crop_000123'
    page.goto(f'{app_url}/p/default/workspace?view=clusters&similar_to={long_id}')
    back = page.get_by_role('button', name='Back to clusters')
    expect(back).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    wait_for_paint(page)
    box = back.bounding_box()
    assert box is not None
    assert box['x'] >= 0 and box['x'] + box['width'] <= 430, box
    shoot(page, 'back-button')
