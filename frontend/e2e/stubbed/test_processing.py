"""Stubbed e2e coverage for `/settings/processing` and the "Skip for this run" list of the bulk dialog.

The backend serves every decision: these tests serve a view, and check that the page renders it,
asks for a preview on a toggle, shows a served refusal, and saves only after the confirm. With
`--screenshots-dir` the page is also photographed at desktop width and at 430 px.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect
from test_bulk_ingest import _base


if TYPE_CHECKING:
    from pathlib import Path


# Tall on purpose: the page scrolls inside its own pane, so a full-page picture needs the height.
NARROW = {'width': 430, 'height': 3200}
WIDE = {'width': 1440, 'height': 2000}
STAGES = [
    'detect',
    'region',
    'embed_crops',
    'embed_frame',
    'faces',
    'ocr',
    'near_duplicates',
    'signals',
    'clustering',
    'previews',
]
LABELS = {
    'detect': 'Find objects',
    'region': 'Find regions',
    'embed_crops': 'Vectors for objects',
    'embed_frame': 'Vectors for whole photos',
    'faces': 'Find faces',
    'ocr': 'Read text',
    'near_duplicates': 'Group duplicates',
    'signals': 'Measure colors and sharpness',
    'clustering': 'Cluster objects',
    'previews': 'Make previews',
}


def _stages(**off):
    return {s: s not in off for s in STAGES}


def _view(stages=None, *, preset='full', effects=None, revision=3):
    stages = stages or _stages()
    return {
        'kind': 'workspace',
        'preset': preset,
        'stages': stages,
        'revision': revision,
        'stage_rows': [
            {
                'stage': s,
                'label': LABELS[s],
                'description': f'What {LABELS[s].lower()} does for each new photo.',
                'on': stages[s],
                'available': True,
                'unavailable_reason': None,
                'needs': ['embed_frame'] if s == 'faces' else [],
                'needed_by': ['faces'] if s == 'embed_frame' else [],
                'note': None,
            }
            for s in STAGES
        ],
        'presets': [
            {
                'name': 'full',
                'label': 'Everything',
                'description': 'Every stage runs on every new photo.',
                'stages': _stages(),
                'available': True,
                'unavailable_reason': None,
            },
            {
                'name': 'detect_and_label',
                'label': 'Detect and label',
                'description': 'Find objects and let people label them. Nothing else.',
                'stages': _stages(
                    faces=1, ocr=1, near_duplicates=1, signals=1, clustering=1, embed_frame=1
                ),
                'available': True,
                'unavailable_reason': None,
            },
            {
                'name': 'like_immich',
                'label': 'Like Immich',
                'description': "The processing Immich does, run on this server's engine.",
                'stages': _stages(detect=1, region=1, embed_crops=1, clustering=1),
                'available': True,
                'unavailable_reason': None,
            },
            {
                'name': 'custom',
                'label': 'Custom',
                'description': 'Your own set of stages.',
                'stages': None,
                'available': True,
                'unavailable_reason': None,
            },
        ],
        'effects': effects or [],
        'linked': [
            {
                'key': 'identity_text',
                'on': False,
                'sentence': 'Text on objects is switched on in its own section.',
                'section': 'identity_text',
            },
            {
                'key': 'vlm',
                'on': True,
                'sentence': 'AI labeling is chosen under Models and VLM.',
                'section': 'vlm',
            },
        ],
        'always': [
            {'key': 'decode', 'label': 'Decode'},
            {'key': 'thumbnails', 'label': 'Thumbnails'},
            {'key': 'metadata', 'label': 'Metadata'},
        ],
        'staged': False,
    }


TEXT_LOST = {
    'feature': 'text_search',
    'label': 'Text in photos',
    'available': False,
    'sentence': 'Text in new photos is not read, so it cannot be searched.',
    'needs': ['ocr'],
}


def _open(stub, page, app_url):
    _base(stub)
    stub.on('GET', r'/processing$', _view())
    page.goto(f'{app_url}/p/default/settings/processing')
    page.get_by_test_id('processing-picker').wait_for(timeout=ACTION_TIMEOUT_MS)


def _shot(page, screenshots_dir: Path | None, name: str) -> None:
    if screenshots_dir is None:
        return
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(screenshots_dir / f'{name}.png'), full_page=True)


def test_renders_the_served_view_and_previews_a_toggle(stub, page, app_url, screenshots_dir):
    previews = []

    def preview(request, _m):
        body = json.loads(request.post_data)
        previews.append(body)
        return _view(body['stages'], preset='custom', effects=[TEXT_LOST])

    stub.on('POST', r'/processing/preview$', preview)
    page.set_viewport_size(WIDE)
    _open(stub, page, app_url)
    expect(page.get_by_test_id('preset-card-full')).to_be_visible()
    expect(page.get_by_test_id('processing-always-decode')).to_have_text('Decode')
    _shot(page, screenshots_dir, 'processing-desktop-saved')

    page.get_by_text('Stages', exact=True).click()
    page.get_by_test_id('stage-switch-ocr').uncheck()
    expect(page.get_by_test_id('processing-effect-text_search')).to_contain_text(
        'cannot be searched', timeout=ACTION_TIMEOUT_MS
    )
    assert previews[-1]['preset'] is None and previews[-1]['stages']['ocr'] is False
    _shot(page, screenshots_dir, 'processing-desktop-custom-warning')

    page.set_viewport_size(NARROW)
    page.wait_for_timeout(300)
    _shot(page, screenshots_dir, 'processing-430-custom-warning')


def test_a_refused_set_shows_the_served_sentence_and_blocks_save(
    stub, page, app_url, screenshots_dir
):
    def refuse(_request, _m):
        return (
            422,
            {
                'detail': {
                    'error': 'processing_invalid',
                    'message': 'Faces need whole-photo vectors.',
                    'reason': 'needs',
                    'stage': 'faces',
                }
            },
        )

    stub.on('POST', r'/processing/preview$', refuse)
    page.set_viewport_size(WIDE)
    _open(stub, page, app_url)
    page.get_by_text('Stages', exact=True).click()
    page.get_by_test_id('stage-switch-embed_frame').uncheck()
    expect(page.get_by_test_id('processing-refusal')).to_contain_text(
        'Faces need whole-photo vectors.', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_test_id('save-bar').get_by_role('button', name='Save')).to_have_attribute(
        'aria-disabled', 'true'
    )
    _shot(page, screenshots_dir, 'processing-desktop-refused')


def test_save_waits_for_the_confirm_and_sends_the_revision(stub, page, app_url, screenshots_dir):
    saved = []

    def preview(request, _m):
        body = json.loads(request.post_data)
        return _view(body['stages'] or _stages(), preset='custom', effects=[TEXT_LOST])

    def put(request, _m):
        saved.append(json.loads(request.post_data))
        return _view(_stages(ocr=1), preset='custom', revision=4)

    stub.on('POST', r'/processing/preview$', preview)
    stub.on('PUT', r'/processing$', put)
    page.set_viewport_size(WIDE)
    _open(stub, page, app_url)
    page.get_by_test_id('preset-pick-like_immich').click()
    expect(
        page.get_by_test_id('save-bar').get_by_role('button', name='Save')
    ).not_to_have_attribute('aria-disabled', 'true', timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('save-bar').get_by_role('button', name='Save').click()
    assert saved == []
    _shot(page, screenshots_dir, 'processing-desktop-confirm')
    page.get_by_role('dialog').get_by_role('button', name='Save').click()
    page.get_by_text('Processing saved').wait_for(timeout=ACTION_TIMEOUT_MS)
    assert saved == [{'preset': 'like_immich', 'stages': None, 'expected_revision': 3}]


def test_bulk_dialog_sends_the_stages_to_skip(stub, page, app_url, screenshots_dir):
    started = []

    def start(request, _m):
        started.append(json.loads(request.post_data))
        return (400, {'detail': 'stub: stop here'})

    _base(stub)
    stub.on('GET', r'/processing$', _view())
    stub.on('POST', r'/ingest/bulk$', start)
    page.set_viewport_size(NARROW)
    page.goto(f'{app_url}/p/default/ingest?tab=folder')
    page.get_by_test_id('bulk-path').fill('/data/archive/coco')
    page.get_by_test_id('skip-stages').get_by_text('Skip for this run').click()
    page.get_by_test_id('skip-stage-faces').check()
    expect(page.get_by_test_id('skip-stages')).to_contain_text('Skip for this run (1)')
    _shot(page, screenshots_dir, 'bulk-430-skip-stages')
    page.get_by_test_id('bulk-start').click()
    page.wait_for_timeout(500)
    assert started and started[0]['stages'] == {'faces': False}
