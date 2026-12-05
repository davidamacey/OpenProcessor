"""The page the phone app opens in the system browser, on stub data: the device and library the app
asked for, one Connect button that posts the device connect and opens the served address, and the
refused and incomplete states, at 1440 and 430 px."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from phones_stub import serve_phones
from playwright.sync_api import expect


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
VIEWPORTS = pytest.mark.parametrize('viewport', [DESKTOP, NARROW], ids=['1440', '430'])
CHALLENGE = 'c' * 43
QUERY = (
    f'device_name=Anna%27s%20iPhone&platform=ios&challenge={CHALLENGE}&state=k3j9x&library=holiday'
)
AXE_JS = Path(__file__).resolve().parents[3] / 'node_modules' / 'axe-core' / 'axe.min.js'


def _open(page, app_url, viewport=DESKTOP, query=QUERY, ready='connect-device'):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}/connect/phone?{query}')
    expect(page.get_by_test_id(ready)).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _axe(page):
    page.wait_for_load_state('networkidle')
    page.add_script_tag(path=str(AXE_JS))
    result = page.evaluate("axe.run(document, { resultTypes: ['violations'] })")
    found = [
        {'rule': v['id'], 'nodes': [n['target'] for n in v['nodes'][:5]]}
        for v in result['violations']
    ]
    assert found == [], json.dumps(found, indent=2)


@VIEWPORTS
def test_the_page_names_the_device_and_library_the_app_asked_for(stub, page, app_url, viewport):
    serve_phones(stub)
    _open(page, app_url, viewport)
    expect(page.get_by_role('heading', level=1)).to_have_text('Connect this iPhone')
    expect(page.get_by_test_id('connect-device-name')).to_have_text("Anna's iPhone")
    expect(page.get_by_test_id('connect-device-library')).to_have_text('holiday')
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    _axe(page)


def test_connect_posts_the_request_and_says_the_app_should_open(stub, page, app_url):
    data = serve_phones(stub)
    _open(page, app_url)
    page.get_by_test_id('connect-device').click()
    expect(page.get_by_test_id('connect-done')).to_be_visible()
    assert data.writes == [
        (
            'connect',
            {
                'device_name': "Anna's iPhone",
                'platform': 'ios',
                'challenge': CHALLENGE,
                'state': 'k3j9x',
                'project': 'holiday',
            },
        )
    ]


def test_a_refusal_is_shown_in_the_served_sentence_with_try_again(stub, page, app_url):
    serve_phones(stub)
    stub.on(
        'POST',
        r'/account/devices/connect$',
        (403, {'detail': 'Confirm it is you before connecting a phone'}),
    )
    _open(page, app_url)
    page.get_by_test_id('connect-device').click()
    expect(page.get_by_text('Confirm it is you before connecting a phone')).to_be_visible()
    expect(page.get_by_test_id('connect-device')).to_have_text('Try again')


def test_an_address_without_the_values_asks_to_start_again_from_the_app(stub, page, app_url):
    serve_phones(stub)
    _open(page, app_url, query='platform=ios', ready='empty-state')
    expect(page.get_by_text('This page needs the app')).to_be_visible()
    expect(page.get_by_test_id('connect-open-app')).to_have_text('Open the app')
    expect(page.get_by_test_id('connect-device')).to_have_count(0)
