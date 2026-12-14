"""Stubbed e2e coverage for `/settings/processing` and the "Skip for this run" list of the bulk dialog.

The backend serves every decision: these tests serve a view, and check that the page renders it,
asks for a preview on a toggle, shows a served refusal, and saves only after the confirm. With
`--screenshots-dir` the page is also photographed at desktop width and at 430 px.
"""

from __future__ import annotations

import json
from pathlib import Path

from harness.constants import ACTION_TIMEOUT_MS
from harness.waits import expect_handled
from playwright.sync_api import expect
from test_bulk_ingest import _base


# Tall on purpose: the page scrolls inside its own pane, so a full-page picture needs the height.
NARROW = {'width': 430, 'height': 3200}
WIDE = {'width': 1440, 'height': 2000}
# The backend's own answers (`build_view`), the same file the vitest fixtures read.
SERVED = json.loads(
    (Path(__file__).parents[2] / 'src/lib/test/fixtures/processingServed.json').read_text()
)
VIDEO_SERVED = json.loads(
    (Path(__file__).parents[2] / 'src/lib/test/fixtures/processingVideoServed.json').read_text()
)
STAGES = [row['stage'] for row in SERVED['library_full']['stage_rows']]


def _stages(**off):
    return {s: s not in off for s in STAGES}


def _view(stages=None, *, served='library_full', preset=None, effects=None, revision=None):
    """A served view, with the stage set, preset, effects or revision a step asks for."""
    view = json.loads(json.dumps(SERVED[served]))
    if stages is not None:
        view['stages'] = stages
        for row in view['stage_rows']:
            row['on'] = stages[row['stage']]
    if preset is not None:
        view['preset'] = preset
    if effects is not None:
        view['effects'] = effects
    if revision is not None:
        view['revision'] = revision
    return view


TEXT_LOST = {
    'feature': 'text_search',
    'label': 'Text in photos',
    'available': False,
    'sentence': 'Text in new photos is not read, so it cannot be searched.',
    'needs': ['ocr'],
}


def _video_routes(stub):
    """The three video routes of a library: the served view for a read and a preview, 200 for a save."""
    stub.on('GET', r'/processing/video$', VIDEO_SERVED['full'])
    stub.on('POST', r'/processing/video/preview$', VIDEO_SERVED['full'])
    stub.on('PUT', r'/processing/video$', {**VIDEO_SERVED['full'], 'revision': 6})


def _open(stub, page, app_url):
    _base(stub)
    _video_routes(stub)
    stub.on('GET', r'/processing$', _view())
    page.goto(f'{app_url}/p/default/settings/processing')
    page.get_by_test_id('processing-picker').wait_for(timeout=ACTION_TIMEOUT_MS)


def _photo_section(page):
    """The photo choice; the video choice below it is the same picker with the same test ids."""
    return page.get_by_test_id('processing-picker').first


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
    expect(_photo_section(page).get_by_test_id('preset-card-full')).to_be_visible()
    expect(page.get_by_test_id('processing-always-decode')).to_have_text(
        'Decoding with the right orientation'
    )
    _shot(page, screenshots_dir, 'processing-desktop-saved')

    page.get_by_text('Stages', exact=True).click()
    _photo_section(page).get_by_test_id('stage-switch-ocr').uncheck()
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
    _photo_section(page).get_by_test_id('stage-switch-embed_frame').uncheck()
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
    page.get_by_test_id('preset-pick-photo_library').click()
    expect(
        page.get_by_test_id('save-bar').get_by_role('button', name='Save')
    ).not_to_have_attribute('aria-disabled', 'true', timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('save-bar').get_by_role('button', name='Save').click()
    assert saved == []
    _shot(page, screenshots_dir, 'processing-desktop-confirm')
    page.get_by_role('dialog').get_by_role('button', name='Save').click()
    page.get_by_text('Processing saved').wait_for(timeout=ACTION_TIMEOUT_MS)
    assert saved == [{'preset': 'photo_library', 'stages': None, 'expected_revision': 3}]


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
    with expect_handled(page, lambda r: r.url.endswith('/ingest/bulk')):
        page.get_by_test_id('bulk-start').click()
    assert started and started[0]['stages'] == {'faces': False}


def test_a_workspace_offers_its_presets_and_says_why_photo_library_is_not_one(
    stub, page, app_url, screenshots_dir
):
    _base(stub)
    stub.on('GET', r'/processing$', _view(served='workspace_detect_cluster_label'))
    page.set_viewport_size(WIDE)
    page.goto(f'{app_url}/p/default/settings/processing')
    page.get_by_test_id('processing-picker').wait_for(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('preset-card-detect_cluster_label')).to_contain_text(
        'Detect, cluster and label'
    )
    expect(page.get_by_test_id('preset-unavailable-photo_library')).to_contain_text(
        'This kind of project cannot use this preset.'
    )
    _shot(page, screenshots_dir, 'processing-desktop-workspace')
    page.set_viewport_size(NARROW)
    page.wait_for_timeout(300)
    _shot(page, screenshots_dir, 'processing-430-workspace')


def test_a_save_that_turns_stages_on_offers_the_served_backfill(
    stub, page, app_url, screenshots_dir
):
    reprocessed = []
    saved = _view(revision=4, served='library_saved_with_backfill')

    def preview(request, _m):
        body = json.loads(request.post_data)
        return _view(body['stages'] or _stages(), preset='custom')

    def reprocess(request, _m):
        reprocessed.append(json.loads(request.post_data))
        return {'dry_run': False, 'scopes': [], 'job': {'job_id': 'j1', 'status': 'queued'}}

    stub.on('POST', r'/processing/preview$', preview)
    stub.on('PUT', r'/processing$', saved)
    stub.on('POST', r'/reprocess$', reprocess)
    stub.on(
        'GET',
        r'/jobs/j1$',
        {'id': 'j1', 'kind': 'reprocess', 'status': 'completed', 'error_message': None},
    )
    page.set_viewport_size(WIDE)
    _open(stub, page, app_url)
    page.get_by_text('Stages', exact=True).click()
    _photo_section(page).get_by_test_id('stage-switch-ocr').uncheck()
    save = page.get_by_test_id('save-bar').get_by_role('button', name='Save')
    expect(save).not_to_have_attribute('aria-disabled', 'true', timeout=ACTION_TIMEOUT_MS)
    save.click()
    page.get_by_role('dialog').get_by_role('button', name='Save').click()
    detect = saved['backfill'][0]
    expect(page.get_by_test_id('backfill-step-detect')).to_contain_text(detect['sentence'])
    _shot(page, screenshots_dir, 'processing-desktop-backfill')
    page.get_by_test_id('backfill-run-detect').click()
    expect(page.get_by_test_id('backfill-status-detect')).to_contain_text(
        'completed', timeout=ACTION_TIMEOUT_MS
    )
    assert reprocessed == [detect['suggested_reprocess']]
    page.set_viewport_size(NARROW)
    page.wait_for_timeout(300)
    _shot(page, screenshots_dir, 'processing-430-backfill')


def test_a_library_shows_its_video_section(stub, page, app_url):
    previews = []

    def preview(request, _m):
        previews.append(json.loads(request.post_data))
        return VIDEO_SERVED['full']

    _open(stub, page, app_url)
    stub.on('POST', r'/processing/video/preview$', preview)
    page.get_by_test_id('video-processing-custom').wait_for(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('preset-card-find_in_videos')).to_be_visible()
    with expect_handled(page, lambda r: r.url.endswith('/processing/video/preview')):
        page.get_by_test_id('video-keep-stills').check()
    assert previews
    assert previews[-1]['keep_stills'] is True


def test_a_saved_video_choice_offers_its_backfill_and_runs_it(stub, page, app_url):
    analysed = []
    step = {
        'stage': 'ocr',
        'sentence': 'Read text in the videos analyzed while it was off.',
        'action': 'videos_reanalyse',
        'request': {'missing_stage': 'ocr'},
    }

    def analyse(request, _m):
        analysed.append(json.loads(request.post_data))
        return {
            'kind': 'library_video_analyse',
            'kind_label': 'Video analysis',
            'id': 'j2',
            'label': 'Video analysis',
            'started_at': None,
            'videos': 3,
            'skipped': [],
            'more_remain': False,
        }

    _open(stub, page, app_url)
    stub.on(
        'PUT', r'/processing/video$', {**VIDEO_SERVED['full'], 'revision': 6, 'backfill': [step]}
    )
    stub.on('POST', r'/library/videos/analyse$', analyse)
    stub.on(
        'GET',
        r'/jobs/j2$',
        {'id': 'j2', 'kind': 'library_video_analyse', 'status': 'completed', 'error_message': None},
    )
    page.get_by_test_id('video-processing-custom').wait_for(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('video-keep-stills').check()
    save = page.get_by_test_id('video-processing-actions').get_by_role(
        'button', name='Save video choice'
    )
    expect(save).not_to_have_attribute('aria-disabled', 'true', timeout=ACTION_TIMEOUT_MS)
    save.click()
    page.get_by_role('dialog').get_by_role('button', name='Save', exact=True).click()
    expect(page.get_by_test_id('video-backfill-step-ocr')).to_contain_text(step['sentence'])
    page.get_by_test_id('video-backfill-run-ocr').click()
    expect(page.get_by_test_id('video-backfill-status-ocr')).to_contain_text(
        'completed', timeout=ACTION_TIMEOUT_MS
    )
    assert analysed == [
        {'selection': None, 'missing_stage': 'ocr', 'choice': None, 'confirm_losses': False}
    ]
