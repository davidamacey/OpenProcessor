"""API status: a healthy API shows nothing in the top bar; a down or unreachable one shows a named
link to Settings, System status, which lists the services; checking again clears it on recovery."""

from __future__ import annotations

import re

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect


SYSTEM = '/p/default/settings/system'
DOWN = {'status': 'down', 'region_profile': None}
UP = {
    'status': 'ok',
    'region_profile': None,
    'version': '0.7.0',
    'triton': {'reachable': True},
    'vlm': {'reachable': False, 'detail': 'no VLM endpoint is configured'},
}


def test_a_healthy_api_shows_no_indicator_and_the_status_is_in_settings(stub, page, app_url):
    stub.on('GET', r'/health$', UP)
    page.goto(f'{app_url}{SYSTEM}')
    api = page.locator('[data-service="api"]')
    expect(api).to_contain_text('Online', timeout=ACTION_TIMEOUT_MS)
    expect(api).to_contain_text('Version 0.7.0')
    expect(page.locator('[data-service="inference"]')).to_contain_text('Online')
    expect(page.locator('[data-service="vlm"]')).to_contain_text('no VLM endpoint is configured')
    expect(page.get_by_test_id('health-notice')).to_have_count(0)
    expect(page.locator('header')).not_to_contain_text('API OK')


def test_a_down_api_shows_a_named_link_to_the_system_status(stub, page, app_url):
    stub.on('GET', r'/health$', DOWN)
    page.goto(f'{app_url}{SYSTEM}')
    notice = page.get_by_role('link', name='API down. Open system status')
    expect(notice).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(notice).to_have_attribute('href', SYSTEM)
    expect(page.locator('[data-service="api"]')).to_contain_text('Not reachable')


def test_an_unreachable_api_says_why_and_clears_when_it_returns(stub, page, app_url):
    state = {'up': False}

    def health(_request, _match):
        return (200, UP) if state['up'] else (400, {'detail': 'stub: health unavailable'})

    stub.on('GET', r'/health$', health)
    page.goto(f'{app_url}{SYSTEM}')
    notice = page.get_by_role('link', name='API unreachable. Open system status')
    expect(notice).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(notice).to_have_attribute('title', re.compile('stub: health unavailable'))
    expect(page.get_by_test_id('system-status-unreachable')).to_be_visible()
    state['up'] = True
    page.get_by_role('button', name='Check again').click()
    expect(page.get_by_test_id('health-notice')).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
    expect(page.locator('[data-service="api"]')).to_contain_text('Online')
