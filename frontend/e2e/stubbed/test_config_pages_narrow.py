"""Config pages (prompt packs, region profiles) at 430 and 800 px, from the chapter 5 gate's
route sweep: no sideways page scroll, axe `scrollable-region-focusable` clean, and the current
project's name in the switcher truncated with the full name kept. Measured in a real browser.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fixtures.wire import project, projects_response
from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import wait_for_paint
from test_prompt_packs import active as pack_active, serve_packs
from test_region_profiles import active as profile_active, serve_profiles


AXE_JS = Path(__file__).resolve().parents[2] / 'node_modules' / 'axe-core' / 'axe.min.js'
API_PREFIX = '/curation'
SLUG = 'gate-c5-mem-f1126-with-a-very-long-project-slug'

ROUTES = [
    ('prompt-packs', '/settings/prompt-packs', serve_packs, '[data-testid="packs-table"]'),
    (
        'prompt-pack',
        '/settings/prompt-packs/widget_tag',
        serve_packs,
        '[data-field="class_user_template"] textarea',
    ),
    (
        'region-profiles',
        '/settings/region-profiles',
        serve_profiles,
        '[data-testid="profiles-table"]',
    ),
    (
        'region-profile',
        '/settings/region-profiles/widget_tag',
        serve_profiles,
        '[data-field="max_regions_per_item"] input',
    ),
]


def _applied(state):
    """The served active state with a worker row whose host and process names are long."""
    row = {
        'process': 'curation-detection-worker',
        'host': 'worker-host-with-a-long-name-1',
        'applied_config_revision': 21,
        'profile': state['active'],
        'pack': state['active'],
        'applied_at': '2026-09-26T12:05:02Z',
        'lagging': True,
    }
    return {**state, 'applied': [row]}


def _open(stub, page, app_url, width, route):
    _, path, serve, ready = route
    page.set_viewport_size({'width': width, 'height': 900})
    serve(stub, _applied(pack_active() if serve is serve_packs else profile_active()))
    stub.on(
        'GET',
        rf'^{API_PREFIX}/projects$',
        projects_response(
            API_PREFIX,
            [project(API_PREFIX, SLUG, display_name=SLUG, is_default=True)],
            default_slug=SLUG,
        ),
    )
    page.goto(f'{app_url}/p/{SLUG}{path}')
    page.locator(ready).first.wait_for(timeout=ACTION_TIMEOUT_MS)
    page.locator('[data-testid="active-applied"]').first.wait_for(
        state='attached', timeout=ACTION_TIMEOUT_MS
    )
    page.wait_for_load_state('networkidle')
    wait_for_paint(page)


@pytest.mark.parametrize('width', [430, 800])
@pytest.mark.parametrize('route', ROUTES, ids=[r[0] for r in ROUTES])
def test_page_does_not_scroll_sideways(stub, page, app_url, route, width):
    _open(stub, page, app_url, width, route)
    sizes = page.evaluate(
        '() => ({sw: document.documentElement.scrollWidth, vw: window.innerWidth})'
    )
    assert sizes['sw'] <= sizes['vw'], f'page scrolls sideways: {sizes}'


@pytest.mark.parametrize('route', ROUTES, ids=[r[0] for r in ROUTES])
def test_scroll_regions_are_keyboard_reachable_at_430(stub, page, app_url, route):
    _open(stub, page, app_url, 430, route)
    page.add_script_tag(path=str(AXE_JS))
    result = page.evaluate(
        "axe.run(document, { runOnly: ['scrollable-region-focusable'], resultTypes: ['violations'] })"
    )
    found = [[n['target'] for n in v['nodes']] for v in result['violations']]
    assert found == [], json.dumps(found, indent=2)


@pytest.mark.parametrize('route', ROUTES[:1], ids=['prompt-packs'])
def test_switcher_truncates_a_long_project_name_and_keeps_it(stub, page, app_url, route):
    _open(stub, page, app_url, 430, route)
    cur = page.locator('[data-testid="project-switcher-current"]')
    box = page.evaluate(
        """() => {
          const el = document.querySelector('[data-testid="project-switcher-current"]');
          const cs = getComputedStyle(el);
          return {ellipsis: cs.textOverflow === 'ellipsis', title: el.title};
        }"""
    )
    assert box['ellipsis']
    assert SLUG in box['title']
    assert cur.inner_text() == SLUG
