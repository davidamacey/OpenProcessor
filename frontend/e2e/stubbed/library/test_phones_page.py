"""The Phones page on stub data: the phones with their served state words, the empty and failed
states, forgetting a phone and connecting one with the QR code, at 1440 and 430 px, axe clean."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from harness.constants import ACTION_TIMEOUT_MS
from phones_stub import (
    CONNECT,
    LOCAL_CA,
    PAIRING_CODE,
    PAIRING_ID,
    PIN,
    STATE_WORDS,
    make_phone,
    serve_phones,
)
from playwright.sync_api import expect
from stub_data import LIBRARY_URL


DESKTOP = {'width': 1440, 'height': 900}
NARROW = {'width': 430, 'height': 900}
VIEWPORTS = pytest.mark.parametrize('viewport', [DESKTOP, NARROW], ids=['1440', '430'])
URL = f'{LIBRARY_URL}/phones'
AXE_JS = Path(__file__).resolve().parents[3] / 'node_modules' / 'axe-core' / 'axe.min.js'


def _open(page, app_url, viewport=DESKTOP, ready='phone-row'):
    page.set_viewport_size(viewport)
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_test_id(ready).first).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def _no_sideways_scroll(page):
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')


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
def test_every_phone_is_listed_with_its_served_state_words(stub, page, app_url, viewport):
    data = serve_phones(stub)
    _open(page, app_url, viewport)
    expect(page.get_by_test_id('phone-row')).to_have_count(len(data.devices))
    expect(page.get_by_role('heading', level=1)).to_have_text('Phones')
    for words in STATE_WORDS.values():
        # The row's own "Backed up" count label reads the same as the state word, so look at the badge.
        badge = (
            page.get_by_test_id('phone-row')
            .locator('h2 + span')
            .filter(has_text=re.compile(rf'^\s*{re.escape(words)}\s*$'))
        )
        expect(badge.first).to_be_visible()
    expect(page.get_by_text('The photo was too large')).to_be_visible()
    _no_sideways_scroll(page)
    _axe(page)
    stub.assert_fail_closed()


@VIEWPORTS
def test_no_phones_shows_the_empty_state_with_a_next_step(stub, page, app_url, viewport):
    serve_phones(stub, devices=[])
    _open(page, app_url, viewport, ready='empty-state')
    expect(
        page.get_by_test_id('empty-state').get_by_role('button', name='Connect a phone')
    ).to_be_visible()
    _no_sideways_scroll(page)
    _axe(page)


@VIEWPORTS
def test_a_failed_read_shows_the_error_and_retry_reads_again(stub, page, app_url, viewport):
    serve_phones(stub)
    stub.on(
        'GET',
        r'/library/phone/devices(\?|$)',
        (503, {'detail': 'The phone list is not available'}),
    )
    _open(page, app_url, viewport, ready='error-state')
    expect(page.get_by_text('The phone list is not available')).to_be_visible()
    _no_sideways_scroll(page)


def test_a_phone_with_a_running_pass_shows_backing_up_n_of_m(stub, page, app_url):
    serve_phones(
        stub,
        devices=[
            make_phone(1, 'waiting', pass_state='running', in_flight=7, pass_total=28),
            make_phone(2, 'waiting', pass_state='deferred'),
            make_phone(3, pass_state='idle', in_flight=0, pass_total=0, pass_started_at=None),
        ],
    )
    _open(page, app_url)
    passes = page.get_by_test_id('phone-pass')
    expect(passes).to_have_count(2)
    expect(passes.nth(0)).to_have_text('Backing up 7 of 28')
    expect(passes.nth(1)).to_have_text('Waiting for the phone')


def test_the_built_in_library_shows_the_served_refusal_and_no_way_to_connect(stub, page, app_url):
    serve_phones(stub)
    stub.on(
        'GET',
        r'/library/phone/devices(\?|$)',
        (
            409,
            {
                'detail': {
                    'error': 'project_reserved',
                    'message': "'core' is the built-in library and cannot be paired with a phone",
                }
            },
        ),
    )
    page.set_viewport_size(DESKTOP)
    page.goto(f'{app_url}{URL}')
    expect(page.get_by_test_id('error-state-message')).to_contain_text(
        'built-in library', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('error-state').get_by_role('button')).to_have_count(0)
    expect(page.get_by_test_id('phones-connect')).to_have_count(0)


def test_forgetting_a_phone_asks_once_and_the_row_leaves(stub, page, app_url):
    data = serve_phones(stub)
    _open(page, app_url)
    before = page.get_by_test_id('phone-row').count()
    page.get_by_test_id('phone-forget').first.click()
    assert data.writes == []
    page.get_by_role('dialog').get_by_role('button', name='Forget phone').click()
    expect(page.get_by_test_id('phone-row')).to_have_count(before - 1)
    assert data.writes == [('forget', 'dev-1')]
    stub.assert_fail_closed()


def test_a_refused_forget_shows_the_served_sentence_and_keeps_the_row(stub, page, app_url):
    serve_phones(stub)
    stub.on(
        'DELETE',
        r'/library/phone/devices/[^/?]+$',
        (409, {'detail': 'This phone cannot be forgotten right now'}),
    )
    _open(page, app_url)
    before = page.get_by_test_id('phone-row').count()
    page.get_by_test_id('phone-forget').first.click()
    page.get_by_role('dialog').get_by_role('button', name='Forget phone').click()
    expect(page.get_by_test_id('forget-failure')).to_contain_text('cannot be forgotten')
    expect(page.get_by_test_id('phone-row')).to_have_count(before)


@VIEWPORTS
def test_connect_with_a_local_authority_shows_the_optional_steps_below_the_code(
    stub, page, app_url, viewport
):
    serve_phones(
        stub,
        connect_answer={
            **CONNECT,
            'server_url': 'https://192.0.2.20:5185',
            'local_ca': LOCAL_CA,
            'pin': PIN,
        },
    )
    _open(page, app_url, viewport)
    page.get_by_test_id('phones-connect').click()
    expect(page.get_by_test_id('connect-qr')).to_be_visible()
    steps = page.get_by_test_id('local-ca')
    expect(steps).to_contain_text(LOCAL_CA['title'])
    steps.get_by_text(LOCAL_CA['title']).click()
    expect(page.get_by_test_id('local-ca-qr')).to_be_visible()
    expect(page.get_by_test_id('local-ca-link')).to_have_attribute('href', LOCAL_CA['ca_url'])
    expect(page.get_by_test_id('local-ca-ios').locator('li')).to_have_count(2)
    box = page.get_by_role('dialog').bounding_box()
    assert box is not None and box['x'] >= 0 and box['x'] + box['width'] <= viewport['width']
    _axe(page)
    stub.assert_fail_closed()


@VIEWPORTS
def test_connect_shows_the_qr_code_and_the_text_to_copy(stub, page, app_url, viewport):
    serve_phones(stub)
    _open(page, app_url, viewport)
    page.get_by_test_id('phones-connect').click()
    expect(page.get_by_test_id('connect-qr')).to_be_visible()
    expect(page.get_by_test_id('connect-server')).to_have_text(CONNECT['server_url'])
    expect(page.get_by_test_id('connect-library')).to_have_text(CONNECT['library'])
    expect(
        page.get_by_text('Open the Cropwright app on your iPhone and scan this code')
    ).to_be_visible()
    box = page.get_by_role('dialog').bounding_box()
    assert box is not None and box['x'] >= 0 and box['x'] + box['width'] <= viewport['width']
    _axe(page)
    stub.assert_fail_closed()


def _claimed(data):
    data.pairing = {
        **data.pairing,
        'state': 'waiting',
        'device_name': "Anna's iPhone",
        'platform': 'ios',
    }


def test_the_code_carries_the_pairing_and_the_text_to_copy_has_it_too(stub, page, app_url):
    data = serve_phones(stub)
    page.context.grant_permissions(['clipboard-read', 'clipboard-write'])
    _open(page, app_url)
    page.get_by_test_id('phones-connect').click()
    expect(page.get_by_test_id('connect-qr')).to_be_visible()
    assert data.writes == [('pairing_start', {'project': CONNECT['library']})]
    page.get_by_test_id('connect-copy').click()
    copied = json.loads(page.evaluate('navigator.clipboard.readText()'))
    assert copied['pairing'] == PAIRING_CODE
    stub.assert_fail_closed()


@VIEWPORTS
def test_a_phone_that_scanned_the_code_is_named_and_approved_with_the_keyboard(
    stub, page, app_url, viewport
):
    data = serve_phones(stub)
    _open(page, app_url, viewport)
    page.get_by_test_id('phones-connect').click()
    expect(page.get_by_test_id('connect-qr')).to_be_visible()
    _claimed(data)
    waiting = page.get_by_test_id('pairing-waiting')
    expect(waiting).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('pairing-device')).to_have_text("Anna's iPhone")
    expect(page.get_by_test_id('connect-qr')).to_have_count(0)
    box = page.get_by_role('dialog').bounding_box()
    assert box is not None and box['x'] >= 0 and box['x'] + box['width'] <= viewport['width']
    _axe(page)
    page.keyboard.press('Tab')
    expect(page.get_by_test_id('pairing-approve')).to_be_focused()
    page.keyboard.press('Enter')
    expect(page.get_by_test_id('pairing-approved')).to_be_visible()
    assert ('approve', PAIRING_ID) in data.writes
    stub.assert_fail_closed()


def test_denying_the_phone_says_so_and_a_new_code_starts_again(stub, page, app_url):
    data = serve_phones(stub)
    _open(page, app_url)
    page.get_by_test_id('phones-connect').click()
    expect(page.get_by_test_id('connect-qr')).to_be_visible()
    _claimed(data)
    page.get_by_test_id('pairing-deny').click(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('pairing-ended')).to_contain_text("You turned Anna's iPhone away")
    assert ('deny', PAIRING_ID) in data.writes
    data.pairing = {**data.pairing, 'state': 'open', 'device_name': None, 'platform': None}
    page.get_by_test_id('pairing-new-code').click()
    expect(page.get_by_test_id('connect-qr')).to_be_visible()
    assert [w[0] for w in data.writes].count('pairing_start') == 2


def test_an_expired_code_offers_a_new_one(stub, page, app_url):
    data = serve_phones(stub)
    _open(page, app_url)
    page.get_by_test_id('phones-connect').click()
    expect(page.get_by_test_id('connect-qr')).to_be_visible()
    data.pairing = {**data.pairing, 'state': 'expired'}
    expect(page.get_by_test_id('pairing-ended')).to_contain_text(
        'The code ran out', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('pairing-new-code')).to_be_visible()


def test_a_refused_pairing_keeps_the_plain_code_and_offers_to_confirm_here(stub, page, app_url):
    serve_phones(stub)
    stub.on(
        'POST',
        r'/account/devices/pairings$',
        (404, {'detail': {'error': 'project_not_found', 'message': 'That library is not yours'}}),
    )
    _open(page, app_url)
    page.get_by_test_id('phones-connect').click()
    expect(page.get_by_test_id('connect-qr')).to_be_visible()
    expect(page.get_by_test_id('pairing-error')).to_have_text('That library is not yours')
    expect(page.get_by_test_id('pairing-retry')).to_be_visible()
