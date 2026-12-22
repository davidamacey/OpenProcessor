"""API status: a healthy API shows nothing in the top bar; a down or unreachable one shows a named
link to Settings, System status, which lists the services (the API and the VLM from the health
read, the rest from the served readiness rows); checking again clears it on recovery."""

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
    'frame_engine': {'reachable': True},
    'vlm': {'reachable': False, 'configured': False, 'detail': 'no VLM endpoint is configured'},
}


def _service(key, label, detail='ok', ok=True, level=None, level_label=None):
    return {
        'key': key,
        'label': label,
        'ok': ok,
        'level': level or ('ok' if ok else 'error'),
        'level_label': level_label or ('OK' if ok else 'Problem'),
        'detail': detail,
    }


SERVICES = {
    'status': 'ready',
    'version': '0.7.0',
    'services': [
        _service('api', 'API', 'Version 0.7.0'),
        _service('database', 'Database'),
        _service('queue', 'Task queue'),
        _service('inference', 'Inference server', 'is_server_live OK'),
        _service('library', 'Library store'),
        _service('models', 'Models', '6 required models READY'),
        _service('faces', 'Faces', 'Face recognition is on.'),
        _service('disk', 'Disk space', '62.0% of the data volume is free'),
        _service(
            'vlm',
            'Labeling model (VLM)',
            'Needed only for labeling in projects; turn on the vlm tier to use it.',
            level='off',
            level_label='Not set up',
        ),
    ],
}


def _serve(stub, health, services) -> None:
    """The health read, the served service rows and the classes the project layout loads on
    every page."""
    stub.on('GET', r'/health$', health)
    stub.on('GET', r'/system/status$', services)
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})


def test_a_healthy_api_shows_no_indicator_and_the_status_is_in_settings(stub, page, app_url):
    _serve(stub, UP, SERVICES)
    page.goto(f'{app_url}{SYSTEM}')
    for service in SERVICES['services']:
        row = page.locator(f'[data-service="{service["key"]}"]')
        expect(row).to_contain_text(service['label'], timeout=ACTION_TIMEOUT_MS)
        expect(row).to_contain_text(service['detail'])
        expect(row).to_contain_text(service['level_label'])
    expect(page.get_by_text('Online')).to_have_count(0)
    expect(page.get_by_test_id('health-notice')).to_have_count(0)
    expect(page.get_by_role('banner')).not_to_contain_text('API OK')


def test_a_service_that_is_down_is_a_row_but_not_a_top_bar_notice(stub, page, app_url):
    # the database row is down while the global health still says the API answers
    down = {
        **SERVICES,
        'status': 'not_ready',
        'services': [
            *SERVICES['services'][:1],
            _service('database', 'Database', 'timeout after 2.0s', ok=False),
            *SERVICES['services'][2:],
        ],
    }
    _serve(stub, UP, down)
    page.goto(f'{app_url}{SYSTEM}')
    database = page.locator('[data-service="database"]')
    expect(database).to_contain_text('Problem', timeout=ACTION_TIMEOUT_MS)
    expect(database).to_contain_text('timeout after 2.0s')
    expect(page.locator('[data-service="queue"]')).to_contain_text('OK')
    expect(page.get_by_test_id('health-notice')).to_have_count(0)


def test_a_failed_service_list_says_so_and_can_be_read_again(stub, page, app_url):
    state = {'up': False}

    def services(_request, _match):
        return (200, SERVICES) if state['up'] else (500, {'detail': 'stub: services unavailable'})

    _serve(stub, UP, services)
    page.goto(f'{app_url}{SYSTEM}')
    expect(page.get_by_test_id('system-services-failed')).to_contain_text(
        'stub: services unavailable', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.locator('[data-service]')).to_have_count(0)
    state['up'] = True
    page.get_by_test_id('system-services-failed').get_by_role('button', name='Retry').click()
    expect(page.locator('[data-service="disk"]')).to_contain_text('OK', timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('system-services-failed')).to_have_count(0)


def test_a_down_api_shows_a_named_link_to_the_system_status(stub, page, app_url):
    _serve(stub, DOWN, SERVICES)
    page.goto(f'{app_url}{SYSTEM}')
    notice = page.get_by_role('link', name='API down. Open system status')
    expect(notice).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(notice).to_have_attribute('href', SYSTEM)
    expect(page.locator('[data-service="database"]')).to_contain_text('OK')


def test_an_unreachable_api_says_why_and_clears_when_it_returns(stub, page, app_url):
    state = {'up': False}

    def health(_request, _match):
        return (200, UP) if state['up'] else (400, {'detail': 'stub: health unavailable'})

    _serve(stub, health, SERVICES)
    page.goto(f'{app_url}{SYSTEM}')
    notice = page.get_by_role('link', name='API unreachable. Open system status')
    expect(notice).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(notice).to_have_attribute('title', re.compile('stub: health unavailable'))
    expect(page.get_by_test_id('system-status-unreachable')).to_be_visible()
    state['up'] = True
    page.get_by_role('button', name='Refresh').click()
    expect(page.get_by_test_id('health-notice')).to_have_count(0, timeout=ACTION_TIMEOUT_MS)
    expect(page.locator('[data-service="api"]')).to_contain_text('OK')
    expect(page.locator('[data-service="database"]')).to_contain_text('OK')
