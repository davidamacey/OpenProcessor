"""The Models screen (`/admin/models`) in a real browser against the stub: the list, the card and
the served reasons at 1440 and 430 px with no sideways scroll, a switch that saves through the
server settings and one that is refused and put back, and "Use in processing", which ends in the
ingest profile editor with the detector chosen."""

from __future__ import annotations

import json

import pytest
from fixtures.model_catalog import LOCKED, PLATE, UPLOADED, catalog
from harness.constants import ACTION_TIMEOUT_MS
from harness.screens import shot
from harness.waits import expect_handled
from playwright.sync_api import expect
from test_ingest_policy import _stub_policy
from test_ingest_profile_editor import VOCAB, doc, stub_editor


WIDTHS = [pytest.param(1440, id='1440'), pytest.param(430, id='430')]


def _settings(turned_off):
    return {'revision': 7, 'models': {'turned_off': turned_off}}


def _serve(stub, *, plate_on=False):
    stub.on('GET', r'/models/catalog$', catalog(plate_on=plate_on))
    stub.on('GET', r'/admin/settings$', _settings(['plate_detector', 'plate_reader']))
    stub.on(
        'GET',
        r'/system/capabilities$',
        {'footprint': 'small', 'tiers': ['core'], 'gpu': None, 'features': []},
    )


def _serve_ingest_profiles(stub):
    """The policy page and the editor of the active profile `yolo-primary`, offered the upload."""
    state = {'doc': {**doc(), 'name': 'yolo-primary', 'active': True}}
    _stub_policy(stub, {})
    stub_editor(stub, state)
    stub.on(
        'GET',
        r'/ingest_profiles(\?|$)',
        {
            'profiles': [
                {
                    'name': 'yolo-primary',
                    'source': 'stored',
                    'read_only': False,
                    'revision': 3,
                    'etag': 'a',
                    'models': ['yolo11_small_trt'],
                    'models_heading': 'Detector',
                    'active': True,
                }
            ],
            'active': {'name': 'yolo-primary', 'revision': 3},
            'config_revision': 9,
        },
    )
    stub.on('GET', r'/ingest_profiles/yolo-primary(\?|$)', lambda _r, _m: state['doc'])
    stub.on(
        'GET',
        r'/ingest_profiles/yolo-primary/revisions(\?|$)',
        {'name': 'yolo-primary', 'revisions': []},
    )
    stub.on(
        'GET',
        r'/config/vocabulary(\?|$)',
        {
            'detectors': [
                *VOCAB['detectors'],
                {'name': UPLOADED, 'choice': {'id': UPLOADED, 'label': UPLOADED}},
            ]
        },
    )


def _no_sideways_scroll(page):
    assert page.evaluate('document.documentElement.scrollWidth - window.innerWidth') <= 1


@pytest.mark.parametrize('width', WIDTHS)
def test_the_list_the_card_and_the_form(stub, page, app_url, width):
    page.set_viewport_size({'width': width, 'height': 900})
    _serve(stub)
    page.goto(f'{app_url}/admin/models')
    expect(page.get_by_test_id(f'model-row-{UPLOADED}')).to_contain_text(
        'gadget', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('card-memory')).to_contain_text('12.0 GB')
    expect(page.get_by_test_id(f'model-switch-{LOCKED}')).to_be_disabled()
    expect(page.get_by_test_id(f'model-row-{PLATE}')).to_contain_text('not measured yet')
    expect(page.get_by_test_id('detector-form')).to_have_count(0)
    _no_sideways_scroll(page)
    shot(page, 'models_list', widths=(width,), height=2200 if width > 500 else 3000)
    page.get_by_test_id('add-detector-open').click()
    expect(page.get_by_test_id('detector-purpose')).to_be_visible()
    _no_sideways_scroll(page)
    shot(page, 'models_add_detector', widths=(width,), height=1400)


def test_a_switch_saves_and_reads_the_list_again(stub, page, app_url):
    _serve(stub)
    sent = []

    def patch(request, _match):
        sent.append(json.loads(request.post_data))
        stub.on('GET', r'/models/catalog$', catalog(plate_on=True, revision=8))
        return _settings(['plate_reader'])

    stub.on('PATCH', r'/admin/settings$', patch)
    page.goto(f'{app_url}/admin/models')
    switch = page.get_by_role('switch', name='Plate detector')
    expect(switch).not_to_be_checked(timeout=ACTION_TIMEOUT_MS)
    with expect_handled(page, lambda r: r.method == 'PATCH' and '/admin/settings' in r.url):
        switch.click()
    expect(switch).to_be_checked(timeout=ACTION_TIMEOUT_MS)
    expect(switch).to_be_enabled()
    assert sent == [{'expected_revision': 7, 'models': {'turned_off': ['plate_reader']}}]


@pytest.mark.parametrize('width', WIDTHS)
def test_a_refused_switch_is_put_back_with_the_servers_words(stub, page, app_url, width):
    page.set_viewport_size({'width': width, 'height': 900})
    _serve(stub, plate_on=True)
    stub.on(
        'PATCH',
        r'/admin/settings$',
        (
            409,
            {
                'detail': {
                    'error': 'in_use',
                    'message': 'plate_detector cannot be turned off. An active region profile '
                    'of the project default runs it.',
                    'model': 'plate_detector',
                }
            },
        ),
    )
    page.goto(f'{app_url}/admin/models')
    switch = page.get_by_role('switch', name='Plate detector')
    expect(switch).to_be_checked(timeout=ACTION_TIMEOUT_MS)
    switch.click()
    expect(page.get_by_test_id(f'model-answer-{PLATE}')).to_contain_text(
        'cannot be turned off', timeout=ACTION_TIMEOUT_MS
    )
    expect(switch).to_be_checked()
    _no_sideways_scroll(page)
    shot(page, 'models_refused', widths=(width,), height=2200 if width > 500 else 3000)


def test_use_in_processing_opens_the_editor_with_the_detector_chosen(stub, page, app_url):
    _serve(stub)
    _serve_ingest_profiles(stub)
    page.goto(f'{app_url}/admin/models')
    page.get_by_test_id(f'model-use-{UPLOADED}').click()
    expect(page.get_by_test_id('detector-choice')).to_have_value(
        UPLOADED, timeout=ACTION_TIMEOUT_MS
    )
    assert page.url.endswith(f'?detector={UPLOADED}')
    shot(page, 'models_use_in_processing', widths=(1440, 430), height=1400)
