"""OpenProcessor v0.4.0 ingest policy page (`/settings/ingest-policy`,
v0.4.0 backend deltas §7.2).

  1. `test_load_edit_preview_and_save_behind_a_confirm` -- the served policy
     loads, an edit triggers the cost preview (stored detections only),
     nothing is PUT until the confirm, the PUT carries `expected_revision`,
     and a served `unknown_names` list is shown as a warning.
  2. `test_a_409_offers_reload_and_keep_my_edits`.
  3. `test_settings_card_links_to_the_page`.
"""

from __future__ import annotations

import os

from harness.constants import ACTION_TIMEOUT_MS
from harness.screens import shot
from playwright.sync_api import expect


DETECTOR = {
    'model': 'widget_detector_v1',
    'display_name': 'Widget detector',
    'version': '2',
    'input_size': 640,
    'assigns_class': False,
    'confidence_floor_applies': False,
    'n_labels': 2,
    'labels': [
        {'class_id': 0, 'name': 'widget', 'slug': 'widget'},
        {'class_id': 1, 'name': 'tag label', 'slug': 'tag_label'},
    ],
}

POLICY = {
    'detect': {
        'min_confidence': None,
        'min_box_area_frac': None,
        'max_per_image': None,
        'classes': None,
        'exclude_classes': [],
        'class_resolution': 'proposal',
    },
    'embedding': {
        'min_confidence': None,
        'min_box_area_frac': None,
        'max_per_image': None,
        'mode': 'all',
        'classes': [],
    },
    'revision': 4,
}

ACTIVE_PROFILE = {
    'axis': 'ingest_profile',
    'active': {'name': 'yolo-primary', 'revision': 3},
    'source': 'stored',
    'activated_at': None,
    'previous': None,
    'config_revision': 9,
    'stale': False,
    'applied': [],
}

PREVIEW = {
    'total_items': 1000,
    'scanned': 800,
    'truncated': True,
    'would_embed': 400,
    'would_not_embed': 600,
    'estimated_vector_mb': 1.6,
    'by_class': [
        {'name': 'widget', 'display_name': 'Widget', 'would_embed': 300, 'would_not_embed': 100},
        {
            'name': 'tag label',
            'display_name': 'Tag label',
            'would_embed': 100,
            'would_not_embed': 500,
        },
    ],
}


def _ingest_config(policy):
    return {
        'upload': {
            'enabled': True,
            'max_images_per_request': 128,
            'max_bytes_per_request': 268435456,
            'accepted_extensions': ['.jpg'],
            'persists_bytes': True,
        },
        'batch': {'enabled': True, 'max_items': 256, 'source_roots': []},
        'region_drain': {'poll_interval_s': 10, 'stable_polls': 3},
        'detector': DETECTOR,
        'policy': policy,
    }


def _stub_policy(stub, put_handler):
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
    stub.on('GET', r'/ingest/config(\?|$)', _ingest_config(POLICY))
    stub.on('GET', r'/ingest/policy(\?|$)', POLICY)
    stub.on('GET', r'/ingest_profiles/active(\?|$)', ACTIVE_PROFILE)
    stub.on('POST', r'/ingest/policy/preview(\?|$)', PREVIEW)
    stub.on('PUT', r'/ingest/policy(\?|$)', put_handler)


def test_load_edit_preview_and_save_behind_a_confirm(stub, page, app_url):
    _stub_policy(
        stub,
        lambda _req, _m: {**POLICY, 'revision': 5, 'unknown_names': ['gizmo']},
    )
    page.goto(f'{app_url}/p/default/settings/ingest-policy')
    page.get_by_test_id('ingest-policy-form').wait_for(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('policy-mode')).to_have_value('all')
    expect(page.get_by_test_id('active-ingest-profile-name')).to_contain_text('yolo-primary')

    page.get_by_test_id('policy-mode').select_option('selected')
    expect(page.get_by_test_id('policy-preview-summary')).to_contain_text(
        '400 of 1000 stored detections would be embedded, about 1.6 MB',
        timeout=ACTION_TIMEOUT_MS,
    )
    expect(page.get_by_test_id('policy-preview-truncated')).to_contain_text(
        'Estimated from 800 detections'
    )
    expect(page.get_by_test_id('policy-preview')).to_contain_text('changes only future ingests')
    shot(page, 'ingest-policy-preview', widths=(1600, 800))

    puts = [c for c in stub.calls if c[0] == 'PUT']
    assert not puts, 'nothing may be saved before the confirm'

    page.get_by_test_id('policy-save').click()
    page.get_by_role('dialog').get_by_role('button', name='Save policy').click()
    expect(page.get_by_test_id('policy-unknown-names')).to_contain_text(
        'gizmo', timeout=ACTION_TIMEOUT_MS
    )
    shot(page, 'ingest-policy-unknown-names', widths=(1600, 800))

    puts = [c for c in stub.calls if c[0] == 'PUT']
    assert len(puts) == 1
    body = puts[0][2]
    assert body['expected_revision'] == 4
    assert body['embedding']['mode'] == 'selected'


def test_the_embedding_choice_has_the_two_served_modes_and_the_policy_no_clustering(
    stub, page, app_url
):
    # The lazy and none modes and the clustering switch were retired with the processing choice
    # (001d7a68fb): the form offers two modes and the saved body carries no clustering part.
    _stub_policy(stub, lambda _req, _m: {**POLICY, 'revision': 5, 'unknown_names': []})
    page.goto(f'{app_url}/p/default/settings/ingest-policy')
    page.get_by_test_id('ingest-policy-form').wait_for(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('policy-mode').locator('option')).to_have_text(
        ['Every detection', 'Only detections that match']
    )
    expect(page.get_by_test_id('policy-clustering-automatic')).to_have_count(0)

    page.get_by_test_id('policy-mode').select_option('selected')
    page.get_by_test_id('policy-save').click()
    page.get_by_role('dialog').get_by_role('button', name='Save policy').click()
    expect(page.get_by_test_id('policy-save')).to_be_disabled(
        timeout=ACTION_TIMEOUT_MS
    )  # saved: clean
    puts = [c for c in stub.calls if c[0] == 'PUT']
    assert len(puts) == 1
    body = puts[0][2]
    assert body['embedding']['mode'] == 'selected'
    assert 'clustering' not in body


def test_a_409_offers_reload_and_keep_my_edits(stub, page, app_url):
    _stub_policy(
        stub,
        lambda _req, _m: (
            409,
            {
                'detail': {
                    'error': 'revision_conflict',
                    'message': 'The ingest policy is at revision 6.',
                }
            },
        ),
    )
    page.goto(f'{app_url}/p/default/settings/ingest-policy')
    page.get_by_test_id('ingest-policy-form').wait_for(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('policy-mode').select_option('selected')
    page.get_by_test_id('policy-save').click()
    page.get_by_role('dialog').get_by_role('button', name='Save policy').click()
    conflict = page.get_by_test_id('policy-conflict')
    expect(conflict).to_contain_text(
        'The ingest policy is at revision 6.', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('policy-reload')).to_be_visible()
    expect(page.get_by_test_id('policy-keep')).to_be_visible()
    shot(page, 'ingest-policy-conflict', widths=(1600, 800))

    page.get_by_test_id('policy-reload').click()
    expect(page.get_by_test_id('policy-mode')).to_have_value('all')
    expect(conflict).to_have_count(0)


def test_settings_sidebar_links_to_the_page(stub, page, app_url):
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
    stub.on('GET', r'/ingest/policy(\?|$)', POLICY)
    stub.on('GET', r'/methods(\?|$)', {'strategies': [], 'flags': {}})
    stub.on('GET', r'/settings(\?|$)', {'defaults': {}, 'updated_at': None, 'updated_by': None})
    stub.on('GET', r'/scores/coverage(\?|$)', {'coverage': {}})
    stub.on('GET', r'/scores/status(\?|$)', {'status': 'idle'})
    page.goto(f'{app_url}/p/default/settings')
    link = page.get_by_test_id('sidebar-nav').get_by_role('link', name='Ingest policy')
    expect(link).to_have_attribute(
        'href', '/p/default/settings/ingest-policy', timeout=ACTION_TIMEOUT_MS
    )


def test_no_active_profile_says_the_installed_detector_is_used(stub, page, app_url):
    _stub_policy(stub, lambda _req, _m: POLICY)
    stub.on(
        'GET',
        r'/ingest_profiles/active(\?|$)',
        {**ACTIVE_PROFILE, 'active': {'name': None, 'revision': None}, 'source': 'env'},
    )
    page.goto(f'{app_url}/p/default/settings/ingest-policy')
    note = page.get_by_test_id('active-ingest-profile-none')
    expect(note).to_contain_text('this installation came with', timeout=ACTION_TIMEOUT_MS)
    expect(note).to_contain_text('Widget detector')
    expect(note).not_to_contain_text('refused')
    shot_dir = os.environ.get('OP_E2E_SHOT_DIR')
    if shot_dir:
        for width in (1440, 430):
            page.set_viewport_size({'width': width, 'height': 900})
            page.screenshot(path=f'{shot_dir}/ingest-profile-none-{width}.png', full_page=True)
