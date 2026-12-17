"""The Workspace filter bar draws the box and face filters the review tabs serve, and only those: a
project without the stage `face_traits` serves none and shows none; a project with it shows Eyes,
Smiling and the face sharpness, and a pick reaches the cluster list as the served key."""

from __future__ import annotations

from urllib.parse import parse_qs, urlparse

from fixtures.contract import cluster_card, cluster_list
from fixtures.wire import review_tab, review_tabs
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect


def _spec(param: str, kind: str, label: str, options: list[dict] | None = None) -> dict:
    return {
        'param': param,
        'kind': kind,
        'label': label,
        'options': options or [],
        'min': 0 if kind == 'number' else None,
        'max': None,
        'description': '',
        'default': None,
        'allows_unset': True,
    }


FACE_SPECS = [
    _spec(
        'face_eyes',
        'enum',
        'Eyes',
        [
            {'value': '', 'label': 'Any'},
            {'value': 'open', 'label': 'Open eyes'},
            {'value': 'closed', 'label': 'Closed eyes'},
        ],
    ),
    _spec(
        'face_smiling',
        'enum',
        'Smiling',
        [
            {'value': '', 'label': 'Any'},
            {'value': 'true', 'label': 'A smiling face'},
            {'value': 'false', 'label': 'No smiling face'},
        ],
    ),
    _spec('min_face_sharpness', 'number', 'Minimum face sharpness'),
]


def _stub(stub, specs: list[dict]) -> list:
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
    stub.on(
        'GET',
        r'/review/tabs(\?|$)',
        review_tabs(review_tab('to_label', 'To label', count=3, filter_specs=specs)),
    )
    seen: list = []

    def clusters(request, _match):
        seen.append(request)
        return 200, cluster_list(cluster_card('cl-1', size=3))

    stub.on('GET', r'/clusters(\?|$)', clusters)
    return seen


def test_served_face_filters_are_drawn_and_reach_the_cluster_list(stub, page, app_url):
    seen = _stub(stub, FACE_SPECS)
    page.set_viewport_size({'width': 1600, 'height': 900})
    page.goto(f'{app_url}/p/default/workspace?view=clusters')
    page.get_by_test_id('item-filter-more-toggle').click(timeout=ACTION_TIMEOUT_MS)
    eyes = page.get_by_test_id('served-filter-face_eyes').locator('select')
    expect(eyes.locator('option')).to_have_text(['Any', 'Open eyes', 'Closed eyes'])
    eyes.select_option('closed')
    # An enum control shows its own value and the toggle counts it; only the name-like filters
    # get a removable chip (`CHIP_PARAMS` in `ItemFilterBar.svelte`).
    expect(eyes).to_have_value('closed')
    expect(page.get_by_test_id('item-filter-more-toggle')).to_contain_text('More filters (1)')
    page.wait_for_timeout(300)
    assert parse_qs(urlparse(seen[-1].url).query)['face_eyes'] == ['closed']
    eyes.select_option('')
    page.wait_for_timeout(300)
    assert 'face_eyes' not in parse_qs(urlparse(seen[-1].url).query)


def test_no_face_filter_is_drawn_when_none_is_served(stub, page, app_url):
    _stub(stub, [])
    page.set_viewport_size({'width': 1600, 'height': 900})
    page.goto(f'{app_url}/p/default/workspace?view=clusters')
    page.get_by_test_id('item-filter-more-toggle').click(timeout=ACTION_TIMEOUT_MS)
    for param in ('face_eyes', 'face_smiling', 'min_face_sharpness'):
        expect(page.get_by_test_id(f'served-filter-{param}')).to_have_count(0)
