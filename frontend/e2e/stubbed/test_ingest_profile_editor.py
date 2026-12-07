"""The ingest profile editor (`/settings/ingest-profiles/[name]`) against stubbed routes.

1. `test_add_choose_output_reorder_and_save` -- add a second detector from the served list,
   give it the raw output, save (the PUT carries the list and `expected_revision`), then move
   it first: it takes the main output and the first entry has no output choice.
2. `test_the_served_cost_and_main_change_sentences_follow_the_draft`.
3. `test_at_the_served_cap_add_is_disabled_and_says_why`.
4. `test_a_conflict_offers_reload_and_keep_my_edits`.
5. `test_every_state_at_two_widths` -- loading, empty, failed and full, each at 1440 and 430 px
   with no sideways scroll (screenshots when `OP_E2E_SHOT_DIR` is set).
6. `test_the_picker_edits_and_creates` -- the Edit link opens the editor; New profile creates
   and opens it.
"""

from __future__ import annotations

import copy
from typing import Any

from harness.constants import ACTION_TIMEOUT_MS
from harness.screens import shot
from harness.waits import expect_handled
from playwright.sync_api import expect
from test_ingest_policy import ACTIVE_PROFILE, POLICY, PREVIEW, _ingest_config


CLEAN = {'ok': True, 'errors': [], 'warnings': [], 'force_allowed': False}


def spec(model: str, output: str = 'fused') -> dict[str, Any]:
    return {
        'model': model,
        'version': '1',
        'input_size': None,
        'labels_path': '',
        'confidence_floor': None,
        'batch_limit': None,
        'output': output,
    }


def rows(scope: str) -> list[dict[str, Any]]:
    def row(field: str, **over: Any) -> dict[str, Any]:
        return {
            'scope': scope,
            'field': field,
            'label': field,
            'type': 'string',
            'default': None,
            'min': None,
            'max': None,
            'help': '',
            'choices': [],
            **over,
        }

    return [
        row('model'),
        row('version', default='1'),
        row(
            'output',
            default='fused',
            choices=['fused', 'raw'],
            help='The main detector serves fused boxes only.'
            if scope == 'main'
            else 'Fused: boxes ready to use. Raw: boxes that need suppression.',
        ),
        row('labels_path', default=''),
        row('input_size', type='int'),
        row('confidence_floor', type='float'),
        row('batch_limit', type='int'),
    ]


def schema(cap: int = 3) -> dict[str, Any]:
    return {'fields': rows('main') + rows('later'), 'max_detectors': cap}


def cost(body: dict[str, Any], main_change: str | None = None) -> dict[str, Any]:
    n = len(body['detectors'])
    return {
        'model_calls_per_photo': n,
        'cost_sentence': (
            'This profile runs one detector, so each photo costs one model call.'
            if n == 1
            else f'This profile runs {n} detectors, so each photo costs {n} model calls. '
            'Every added detector adds its own objects to the photo; none replaces another.'
        ),
        'main_change_sentence': main_change,
    }


def doc(revision: int = 3, detectors: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    body = {'detectors': detectors if detectors is not None else [spec('yolo11_small_trt')]}
    return {
        'name': 'street',
        'source': 'stored',
        'read_only': False,
        'revision': revision,
        'etag': f'street:{revision}',
        'description': '',
        'body': body,
        'created_at': '2026-11-17T10:00:00Z',
        'updated_at': '2026-11-17T10:00:00Z',
        'cloned_from': None,
        'active': False,
        'active_revision': None,
        'validation': CLEAN,
        **cost(body),
    }


VOCAB = {
    'detectors': [
        {'name': n, 'choice': {'id': n, 'label': n}}
        for n in ('yolo11_small_trt', 'face_scrfd', 'text_det', 'sign_det')
    ]
}


def stub_editor(stub, state: dict[str, Any], main_change: str | None = None, cap: int = 3) -> None:
    def validate(request, _m):
        body = request.post_data_json['body']
        return {**CLEAN, **cost(body, main_change)}

    def save(request, _m):
        payload = request.post_data_json
        state['doc'] = doc(state['doc']['revision'] + 1, payload['body']['detectors'])
        state['doc'].update(cost(payload['body'], main_change))
        return state['doc']

    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
    stub.on('GET', r'/ingest_profiles/schema(\?|$)', schema(cap))
    stub.on('GET', r'/ingest_profiles/street(\?|$)', lambda _r, _m: state['doc'])
    stub.on('GET', r'/ingest_profiles/street/revisions(\?|$)', {'name': 'street', 'revisions': []})
    stub.on('GET', r'/ingest_profiles/active(\?|$)', ACTIVE_PROFILE)
    stub.on('GET', r'/config/vocabulary(\?|$)', VOCAB)
    stub.on('POST', r'/ingest_profiles/validate(\?|$)', validate)
    stub.on('PUT', r'/ingest_profiles/street(\?|$)', save)


def open_editor(page, app_url):
    page.goto(f'{app_url}/p/default/settings/ingest-profiles/street')
    page.get_by_test_id('detector-row').first.wait_for(timeout=ACTION_TIMEOUT_MS)


def add(page, model: str) -> None:
    page.get_by_test_id('detector-choice').select_option(model)
    with expect_handled(page, lambda r: r.method == 'POST' and 'validate' in r.url):
        page.get_by_test_id('detector-add-button').click()


def test_add_choose_output_reorder_and_save(stub, page, app_url):
    state = {'doc': doc()}
    stub_editor(stub, state)
    open_editor(page, app_url)
    expect(page.get_by_test_id('detector-row')).to_have_count(1)
    expect(page.get_by_test_id('detector-output-fixed')).to_have_text('Fused')

    add(page, 'face_scrfd')
    expect(page.get_by_test_id('detector-row')).to_have_count(2)
    expect(
        page.get_by_test_id('detector-row').nth(1).get_by_test_id('detector-model')
    ).to_have_text('face_scrfd')
    second = page.get_by_test_id('detector-row').nth(1)
    second.get_by_test_id('detector-output').select_option('raw')

    with expect_handled(page, lambda r: r.method == 'PUT') as saved:
        page.get_by_test_id('config-save').click()
    assert saved.value.post_data_json == {
        'expected_revision': 3,
        'description': None,
        'body': {'detectors': [spec('yolo11_small_trt'), spec('face_scrfd', 'raw')]},
    }
    expect(page.get_by_test_id('detector-save-state')).to_have_text('Saved')

    second.locator('[data-move="up"]').click()
    first = page.get_by_test_id('detector-row').first
    expect(first.get_by_test_id('detector-model')).to_have_text('face_scrfd')
    expect(first.get_by_test_id('detector-output-fixed')).to_have_text('Fused')
    expect(first.locator('select')).to_have_count(0)
    # the moved row's own button keeps the focus, so a key press moves it on
    assert page.evaluate("document.activeElement.getAttribute('data-move')") == 'down'
    expect(page.get_by_test_id('detector-save-state')).to_have_text('Unsaved changes')


def test_the_served_cost_and_main_change_sentences_follow_the_draft(stub, page, app_url):
    sentence = 'The first detector keeps the object ids photos already have.'
    state = {'doc': doc()}
    stub_editor(stub, state, main_change=sentence)
    open_editor(page, app_url)
    expect(page.get_by_test_id('cost-sentence')).to_contain_text('one detector')
    add(page, 'text_det')
    expect(page.get_by_test_id('cost-sentence')).to_contain_text('2 detectors')
    expect(page.get_by_test_id('main-change-sentence')).to_contain_text(sentence)


def test_at_the_served_cap_add_is_disabled_and_says_why(stub, page, app_url):
    state = {'doc': doc(detectors=[spec('yolo11_small_trt'), spec('face_scrfd', 'raw')])}
    stub_editor(stub, state, cap=2)
    open_editor(page, app_url)
    expect(page.get_by_test_id('detector-add-button')).to_be_disabled()
    expect(page.get_by_test_id('detector-cap-help')).to_contain_text('at most 2 detectors')


def test_a_conflict_offers_reload_and_keep_my_edits(stub, page, app_url):
    state = {'doc': doc()}
    stub_editor(stub, state)
    stub.on(
        'PUT',
        r'/ingest_profiles/street(\?|$)',
        (
            409,
            {
                'detail': {
                    'error': 'revision_conflict',
                    'message': 'The profile was saved by someone else.',
                    'current_revision': 5,
                }
            },
        ),
    )
    open_editor(page, app_url)
    add(page, 'face_scrfd')
    page.get_by_test_id('config-save').click()
    expect(page.get_by_test_id('save-conflict')).to_contain_text('saved by someone else')
    page.get_by_test_id('keep-mine').click()
    expect(page.get_by_test_id('save-conflict')).to_have_count(0)
    expect(page.get_by_test_id('detector-row')).to_have_count(2)


def test_the_breadcrumb_and_the_sidebar_name_ingest_policy(stub, page, app_url):
    """The editor has no list page of its own: the middle crumb goes to Ingest policy (which
    lists the profiles) and the settings sidebar marks Ingest policy, not General; on a phone the
    sections list offers it."""
    state = {'doc': doc()}
    stub_editor(stub, state)
    open_editor(page, app_url)
    crumb = page.get_by_test_id('breadcrumb').get_by_role('link', name='Ingest policy')
    expect(crumb).to_have_attribute('href', '/p/default/settings/ingest-policy')
    current = page.get_by_test_id('sidebar-nav').locator('[aria-current="page"]')
    expect(current).to_have_text('Ingest policy')
    page.set_viewport_size({'width': 430, 'height': 1000})
    # Below 768 px the sections are a list the Settings control opens; Ingest policy is one of its rows.
    to_list = page.get_by_test_id('settings-to-list')
    expect(to_list).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    look(page, 'editor-breadcrumb')
    to_list.click()
    expect(
        page.get_by_test_id('settings-list').get_by_role('link', name='Ingest policy')
    ).to_have_attribute('href', '/p/default/settings/ingest-policy')


def no_sideways_scroll(page) -> bool:
    return page.evaluate(
        'document.documentElement.scrollWidth <= document.documentElement.clientWidth'
    )


def look(page, name: str) -> None:
    for width in (1440, 430):
        page.set_viewport_size({'width': width, 'height': 1000})
        page.wait_for_timeout(150)
        assert no_sideways_scroll(page), f'{name} scrolls sideways at {width}px'
    shot(page, name, widths=(1440, 430), height=1400)


def test_every_state_at_two_widths(stub, page, app_url):
    # full, with two detectors and a served main-change warning
    sentence = 'The first detector keeps the object ids photos already have.'
    state = {'doc': doc(detectors=[spec('yolo11_small_trt'), spec('face_scrfd', 'raw')])}
    state['doc'].update(cost(state['doc']['body'], sentence))
    stub_editor(stub, state, main_change=sentence)
    open_editor(page, app_url)
    expect(page.get_by_test_id('main-change-sentence')).to_contain_text(sentence)
    # a profile with no saved revisions says so in the Revisions card
    expect(page.get_by_test_id('revisions-empty')).to_contain_text('No revisions yet')
    look(page, 'editor-full')

    # loading: the document read is held
    held: list[Any] = []

    def hold(route: Any) -> None:
        held.append(route)

    page.route('**/ingest_profiles/street', hold)
    page.goto(f'{app_url}/p/default/settings/ingest-profiles/street')
    page.get_by_role('status', name='Loading').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    look(page, 'editor-loading')
    for route in held:
        route.fallback()
    page.unroute('**/ingest_profiles/street')

    # empty: a profile with no detectors
    state['doc'] = doc(detectors=[])
    page.goto(f'{app_url}/p/default/settings/ingest-profiles/street')
    page.get_by_test_id('empty-state').filter(has_text='no detectors').wait_for(
        timeout=ACTION_TIMEOUT_MS
    )
    look(page, 'editor-empty')

    # failed: the document read is refused with a served sentence
    stub.on(
        'GET',
        r'/ingest_profiles/street(\?|$)',
        (503, {'detail': 'The profile store is not reachable. Try again in a moment.'}),
    )
    page.goto(f'{app_url}/p/default/settings/ingest-profiles/street')
    page.get_by_test_id('error-state').wait_for(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('error-state-message')).to_contain_text('profile store')
    look(page, 'editor-failed')


LIST = {
    'profiles': [
        {
            'name': 'street',
            'source': 'stored',
            'read_only': False,
            'revision': 3,
            'etag': 'a',
            'models': ['yolo11_small_trt'],
            'active': True,
            'active_revision': 3,
        }
    ],
    'templates': [],
    'active': {'name': 'street', 'revision': 3},
    'config_revision': 9,
    'stale': False,
}


def stub_policy_page(stub) -> None:
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
    stub.on('GET', r'/ingest/config(\?|$)', _ingest_config(POLICY))
    stub.on('GET', r'/ingest/policy(\?|$)', POLICY)
    stub.on('POST', r'/ingest/policy/preview(\?|$)', PREVIEW)
    stub.on('GET', r'/ingest_profiles(\?|$)', LIST)
    stub.on('GET', r'/ingest_profiles/active(\?|$)', ACTIVE_PROFILE)


def test_the_picker_edits_and_creates(stub, page, app_url):
    state = {'doc': doc()}
    stub_policy_page(stub)
    stub_editor(stub, state)
    stub.on('GET', r'/config/vocabulary(\?|$)', VOCAB)
    created = copy.deepcopy(doc())
    created['name'] = 'fresh'
    stub.on('POST', r'/ingest_profiles(\?|$)', (201, created))
    stub.on('GET', r'/ingest_profiles/fresh(\?|$)', created)
    stub.on('GET', r'/ingest_profiles/fresh/revisions(\?|$)', {'name': 'fresh', 'revisions': []})

    page.goto(f'{app_url}/p/default/settings/ingest-policy')
    page.get_by_test_id('ingest-profile-picker').wait_for(timeout=ACTION_TIMEOUT_MS)
    shot(page, 'picker', widths=(1440, 430), height=1800)
    page.get_by_test_id('ingest-profile-edit').click()
    page.get_by_test_id('detector-row').first.wait_for(timeout=ACTION_TIMEOUT_MS)
    assert page.url.endswith('/settings/ingest-profiles/street')

    page.goto(f'{app_url}/p/default/settings/ingest-policy')
    page.get_by_test_id('ingest-profile-new').click()
    page.get_by_test_id('new-profile-name').fill('fresh')
    page.get_by_test_id('new-profile-model').select_option('face_scrfd')
    shot(page, 'picker-new-profile', widths=(1440, 430), height=1800)
    with expect_handled(
        page, lambda r: r.method == 'POST' and r.url.endswith('/ingest_profiles')
    ) as made:
        page.get_by_role('button', name='Create profile').click()
    assert made.value.post_data_json == {
        'name': 'fresh',
        'description': '',
        'body': {'detectors': [{'model': 'face_scrfd'}]},
    }
    page.wait_for_url('**/settings/ingest-profiles/fresh', timeout=ACTION_TIMEOUT_MS)
