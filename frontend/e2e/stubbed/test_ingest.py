"""Stubbed e2e coverage for `/ingest`
(Ingest UI plan §B.4).

Fixtures live under `e2e/fixtures/ingest/batch1/` — `a.jpg` at the root,
`sub/a.jpg` (a duplicate basename in a nested folder, proving the
identifier is the full relative path, not just the filename), and
`b.jpg`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from fixtures.contract import auto_label_job, fill
from fixtures.multipart import parse_multipart
from harness.constants import ACTION_TIMEOUT_MS
from harness.screens import shot
from harness.waits import expect_handled
from playwright.sync_api import expect


FIXTURES = Path(__file__).resolve().parents[1] / 'fixtures' / 'ingest' / 'batch1'

IDLE_JOB = auto_label_job()


BULK_CONFIG = {
    'source_roots': ['/data/archive'],
    'default_extensions': ['.jpg', '.jpeg', '.png'],
    'default_batch_size': 16,
    'default_concurrency': 8,
    'max_batch_size': 64,
    'max_concurrency': 32,
    'preview': {
        'max_files': 200000,
        'max_seconds': 60.0,
        'header_sample': 300,
        'gpu_min_megapixels': 3.0,
        'rates': [
            {
                'route': 'cpu_small',
                'images_per_s': 29.0,
                'measured_on': 'COCO frames (0.3 MP), CPU decode',
                'source_section': 'Decode once and the GPU decode (#217)',
            },
            {
                'route': 'gpu_large',
                'images_per_s': 35.0,
                'measured_on': 'Commons photos (12 to 24 MP), GPU decode',
                'source_section': 'Decode once and the GPU decode (#217)',
            },
        ],
        'embeddings_per_image': {
            'value': 7.4,
            'unit': 'embeddings per image',
            'measured_on': 'COCO, policy all',
            'source_section': '0.5.0 baseline (set A, public COCO, 2,000 images)',
        },
        'opensearch_bytes_per_image': {
            'value': 65298,
            'unit': 'bytes per image',
            'measured_on': 'COCO, policy all',
            'source_section': 'Storage per image and per vector',
        },
        'source_document': 'docs/PERFORMANCE.md',
    },
}


# The live default policy: nothing filtered, class from the proposal, embed every item. The page
# reads `detector` and `policy` from `/ingest/config` on mount, so a served config always has both.
DEFAULT_POLICY = {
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
    'detector': None,
    'revision': 0,
}


def _base_ingest_stubs(
    stub,
    *,
    status_total=0,
    drain_unfinished=0,
    drained=None,
    batch_source_roots=None,
    stall_reason=None,
    region_dependencies=None,
    upload_enabled=True,
) -> None:
    """Baseline: `/ingest/config` is always stubbed here (the page fetches
    it on mount), and the drain response always carries the served
    `drained` verdict.

    `drained` defaults to `drain_unfinished == 0` (the obvious case — a
    caller that wants to exercise "just reached zero, not yet stable"
    passes `drained=False` explicitly alongside `drain_unfinished=0`).
    """
    if drained is None:
        drained = drain_unfinished == 0
    # The root layout's classesStore.acquire() fires on every route.
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
    stub.on(
        'GET',
        r'/ingest/status(\?|$)',
        {'total': status_total, 'by_source': [], 'by_day': []},
    )
    stub.on(
        'GET',
        r'/ingest/config(\?|$)',
        {
            'upload': {
                'enabled': upload_enabled,
                'max_images_per_request': 128,
                'max_bytes_per_request': 268435456,
                'accepted_extensions': ['.jpg', '.jpeg', '.png'],
                'persists_bytes': True,
            },
            'batch': {
                'enabled': True,
                'max_items': 256,
                'source_roots': batch_source_roots or [],
            },
            'region_drain': {'poll_interval_s': 10, 'stable_polls': 3},
            'detector': None,
            'policy': DEFAULT_POLICY,
        },
    )
    stub.on(
        'GET',
        r'/ingest/region_drain(\?|$)',
        {
            'pending_detection': drain_unfinished,
            'pending_verification': 0,
            'total_unfinished': drain_unfinished,
            'drained': drained,
            'stable_for_s': 30 if drained else 0,
            'observed_at': '2026-09-25T00:00:00Z',
            # Always served.
            'region_dependencies': region_dependencies or [],
            'stall_reason': stall_reason,
        },
    )
    stub.on('GET', r'/pipeline/auto_label/status', IDLE_JOB)
    # The bulk-ingest panel mounts with the server-path panel (served source roots).
    stub.on('GET', r'/ingest/bulk/config(\?|$)', BULK_CONFIG)
    stub.on('GET', r'/ingest/bulk(\?|$)', {'items': [], 'total': 0, 'page': 1, 'page_size': 5})


def _select_folder(page, app_url) -> None:
    page.goto(f'{app_url}/p/default/ingest')
    page.wait_for_selector('h1:has-text("Ingest")')
    folder_input = page.locator('input[type=file]').nth(1)
    folder_input.set_input_files(str(FIXTURES))


def test_upload_folder_happy_path(stub, page, app_url):
    _base_ingest_stubs(stub)

    lookup_calls = []

    def lookup_handler(request, _match):
        parsed = json.loads(request.post_data)
        lookup_calls.append(parsed['image_paths'])
        # Mark the "sub/a.jpg" identifier as already known.
        known = {p: 'img-known' for p in parsed['image_paths'] if p.endswith('sub/a.jpg')}
        return {'known_paths': known}

    upload_calls = []

    def upload_handler(request, _match):
        parsed = parse_multipart(request.post_data)
        upload_calls.append(parsed)
        results = []
        for i, p in enumerate(parsed.image_paths):
            if p.endswith('b.jpg'):
                results.append(
                    {
                        'status': 'failed',
                        'image_id': '',
                        # BA-1: even a failed item's image_path is whatever the
                        # client sent (never persisted) -- source_identifier
                        # still echoes the client identifier either way.
                        'image_path': p,
                        'imohash': '',
                        'n_crops': 0,
                        'n_regions': 0,
                        'error': 'decode failed',
                        'error_kind': 'decode_failed',
                        'source_identifier': p,
                    }
                )
            else:
                results.append(
                    {
                        'status': 'success',
                        'image_id': f'img-{p}',
                        # BA-1: the server-persisted, content-addressed path --
                        # deliberately NOT the client identifier, to prove the
                        # controller maps back by source_identifier, not this.
                        'image_path': f'/data/uploads/ab/ab12{i}.jpg',
                        'imohash': f'ab12{i}',
                        'n_crops': 2,
                        'n_regions': 0,
                        'error': None,
                        'error_kind': None,
                        'source_identifier': p,
                    }
                )
        return {
            'status': 'partial',
            'summary': {
                'successful': sum(1 for r in results if r['status'] == 'success'),
                'duplicates': 0,
                'failed': sum(1 for r in results if r['status'] == 'failed'),
                'crops_indexed': 2,
            },
            'results': results,
        }

    stub.on('POST', r'/ingest/path_lookup', lookup_handler)
    stub.on('POST', r'/ingest/upload', upload_handler)

    _select_folder(page, app_url)
    page.wait_for_selector('text=3 files selected')

    page.get_by_role('button', name='Start', exact=True).click()

    page.wait_for_selector('text=Failed (1)')

    # The known identifier (sub/a.jpg) was never sent to /ingest/upload.
    sent_paths = [p for call in upload_calls for p in call.image_paths]
    assert not any(p.endswith('sub/a.jpg') for p in sent_paths)
    assert any(p.endswith('a.jpg') and not p.endswith('sub/a.jpg') for p in sent_paths)
    assert any(p.endswith('b.jpg') for p in sent_paths)

    assert 'decode failed' in page.locator('body').inner_text()
    assert 'skipped 1' in page.locator('body').inner_text()

    # BA-7: the Failed tab groups/filters by the served error_kind.
    page.wait_for_selector('text=decode_failed (1)')
    page.get_by_role('button', name='decode_failed (1)', exact=True).click()
    assert 'decode failed' in page.locator('body').inner_text()


def test_503_pauses_with_detail(stub, page, app_url):
    _base_ingest_stubs(stub)
    stub.on('POST', r'/ingest/path_lookup', {'known_paths': {}})
    stub.on(
        'POST',
        r'/ingest/upload',
        (503, {'detail': 'detector not configured'}, 'application/json'),
    )

    _select_folder(page, app_url)
    page.wait_for_selector('text=3 files selected')
    page.get_by_role('button', name='Start', exact=True).click()

    page.wait_for_selector('text=detector not configured')
    assert page.get_by_role('button', name='Resume', exact=True).is_visible()


def test_a_503_while_the_models_load_waits_calmly_and_then_finishes(stub, page, app_url):
    _base_ingest_stubs(stub)
    stub.on('POST', r'/ingest/path_lookup', {'known_paths': {}})
    tries = []

    def upload(request, match):
        tries.append(1)
        if len(tries) > 2:
            return _ingested(request, match)
        body = {
            'code': 'engine_unavailable',
            'detail': 'models still loading (4 of 5 READY): pe_image_encoder (LOADING)',
            'models': {'ready': 4, 'required': 5, 'not_ready': []},
        }
        return 503, body, 'application/json', {'Retry-After': '3'}

    stub.on('POST', r'/ingest/upload', upload)
    _select_folder(page, app_url)
    page.wait_for_selector('text=3 files selected')
    page.get_by_role('button', name='Start', exact=True).click()

    waiting = page.get_by_test_id('ingest-run-waiting')
    expect(waiting).to_contain_text('Your upload goes on by itself', timeout=ACTION_TIMEOUT_MS)
    assert 'LOADING' not in page.locator('body').inner_text()
    shot(page, 'ingest-waiting', widths=(1440, 430), height=1400)
    expect(page.get_by_text('successful 3')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(waiting).to_have_count(0)


def test_a_503_of_a_model_that_does_not_load_pauses_with_the_servers_reason(stub, page, app_url):
    _base_ingest_stubs(stub)
    stub.on('POST', r'/ingest/path_lookup', {'known_paths': {}})
    broken = [True]
    reason = 'The model my_det could not be loaded: a tensor is missing'

    def upload(request, match):
        if not broken:
            return _ingested(request, match)
        body = {
            'code': 'engine_unavailable',
            'detail': reason,
            'load_failed': {'model': 'my_det', 'card_full': False},
        }
        return 503, body, 'application/json', {'Retry-After': '1'}

    stub.on('POST', r'/ingest/upload', upload)
    _select_folder(page, app_url)
    page.wait_for_selector('text=3 files selected')
    page.get_by_role('button', name='Start', exact=True).click()

    resume = page.get_by_role('button', name='Resume', exact=True)
    expect(resume).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_text(f'Paused — {reason}', exact=True)).to_be_visible()
    expect(page.get_by_test_id('ingest-run-waiting')).to_have_count(0)
    shot(page, 'ingest-model-not-loaded', widths=(1440, 430), height=1400)
    broken.clear()
    resume.click()
    expect(page.get_by_text('successful 3')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def test_nginx_style_413_html_stops_run(stub, page, app_url):
    _base_ingest_stubs(stub)
    stub.on('POST', r'/ingest/path_lookup', {'known_paths': {}})
    stub.on(
        'POST',
        r'/ingest/upload',
        (413, '<html><body>413 Request Entity Too Large</body></html>', 'text/html'),
    )

    _select_folder(page, app_url)
    page.wait_for_selector('text=3 files selected')
    page.get_by_role('button', name='Start', exact=True).click()

    page.wait_for_selector('text=OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB')


def _ingested(request, _match):
    paths = parse_multipart(request.post_data).image_paths
    return fill(
        'CurationBatchIngestResponse',
        status='success',
        summary=fill('BatchIngestSummaryResponse', successful=len(paths), duplicates=0, failed=0),
        results=[
            fill(
                'IngestImageResponse',
                status='success',
                image_path=p,
                source_identifier=p,
                detector_errors=[],
            )
            for p in paths
        ],
    )


def test_a_dropped_connection_is_told_and_retried(stub, page, app_url):
    """The upload request never gets an answer: the run says how many files were not sent and why,
    lists them under Not sent, and Retry sends them. At 430 px the results row stays on screen."""
    _base_ingest_stubs(stub)
    stub.on('POST', r'/ingest/path_lookup', {'known_paths': {}})
    stub.on('POST', r'/ingest/upload', _ingested)
    cut = re.compile(r'/ingest/upload$')
    page.route(cut, lambda route: route.abort('internetdisconnected'))

    page.set_viewport_size({'width': 430, 'height': 900})
    _select_folder(page, app_url)
    page.wait_for_selector('text=3 files selected')
    page.get_by_role('button', name='Start', exact=True).click()

    error = page.get_by_test_id('ingest-run-error')
    expect(error).to_contain_text(
        '3 files were not sent: The server could not be reached', timeout=ACTION_TIMEOUT_MS
    )
    expect(page.get_by_role('button', name='Not sent (3)')).to_be_visible()
    csv = page.get_by_role('button', name='Download CSV').bounding_box()
    assert csv is not None and csv['x'] + csv['width'] <= 430, csv
    shot(page, 'ingest-not-sent', widths=(1440, 430), height=1400)

    page.unroute(cut)
    page.get_by_role('button', name='Retry', exact=True).click()
    expect(page.get_by_text('successful 3')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(error).to_have_count(0)
    expect(page.get_by_role('progressbar', name='Upload progress')).to_have_attribute(
        'aria-valuenow', '100'
    )


def _open_auto_label(page) -> None:
    """The auto-label run sits collapsed under 'Advanced: auto-label run'."""
    page.get_by_test_id('auto-label-advanced').locator('summary').click()


def test_drain_gate(stub, page, app_url):
    _base_ingest_stubs(stub, drain_unfinished=4)
    stub.on('POST', r'/ingest/path_lookup', {'known_paths': {}})

    start_calls = []
    stub.on(
        'POST',
        r'/pipeline/auto_label/start',
        lambda *_: start_calls.append(1) or (202, auto_label_job('queued')),
    )

    page.goto(f'{app_url}/p/default/ingest?tab=activity')
    page.wait_for_selector('h1:has-text("Ingest")')
    page.wait_for_selector('text=4')

    _open_auto_label(page)
    auto_label_btn = page.get_by_role('button', name='Auto-label now', exact=True)
    auto_label_btn.wait_for()
    assert auto_label_btn.is_disabled()

    # BA-3: total_unfinished reaching 0 is not enough on its own — the
    # gate reads the server's own `drained` verdict. Flip the drain stub
    # to zero counts but drained=False (just reached zero, still inside
    # the stable_polls window) and reload; the gate must stay blocked.
    stub.on(
        'GET',
        r'/ingest/region_drain(\?|$)',
        {
            'pending_detection': 0,
            'pending_verification': 0,
            'total_unfinished': 0,
            'drained': False,
            'stable_for_s': 1,
            'observed_at': '2026-09-25T00:00:01Z',
        },
    )
    page.goto(f'{app_url}/p/default/ingest?tab=activity')
    page.wait_for_selector('h1:has-text("Ingest")')
    _open_auto_label(page)
    auto_label_btn = page.get_by_role('button', name='Auto-label now', exact=True)
    auto_label_btn.wait_for()
    assert auto_label_btn.is_disabled()
    assert 'waiting for the served stability verdict' in page.locator('body').inner_text()

    # Now the server actually confirms drained=True — the gate lifts.
    stub.on(
        'GET',
        r'/ingest/region_drain(\?|$)',
        {
            'pending_detection': 0,
            'pending_verification': 0,
            'total_unfinished': 0,
            'drained': True,
            'stable_for_s': 30,
            'observed_at': '2026-09-25T00:00:30Z',
        },
    )
    page.goto(f'{app_url}/p/default/ingest?tab=activity')
    page.wait_for_selector('h1:has-text("Ingest")')

    _open_auto_label(page)
    auto_label_btn = page.get_by_role('button', name='Auto-label now', exact=True)
    expect(auto_label_btn).to_be_enabled()
    auto_label_btn.click()
    with expect_handled(
        page,
        lambda r: r.method == 'POST' and '/pipeline/auto_label/start' in r.url,
        timeout=ACTION_TIMEOUT_MS,
    ):
        page.get_by_role('dialog').get_by_role('button', name='Start', exact=True).click()
    assert start_calls


def test_server_path_batch_panel(stub, page, app_url):
    """Piece 11: the server-path panel is absent without served
    `batch.source_roots`, and renders/submits against `POST
    /ingest/batch` when the backend advertises at least one root."""
    _base_ingest_stubs(stub, batch_source_roots=['/data/archive'])
    stub.on('POST', r'/ingest/path_lookup', {'known_paths': {}})

    batch_calls = []

    def batch_handler(request, _match):
        parsed = json.loads(request.post_data)
        batch_calls.append(parsed)
        return fill(
            'CurationBatchIngestResponse',
            status='success',
            summary=fill(
                'BatchIngestSummaryResponse',
                successful=1,
                duplicates=0,
                failed=0,
                crops_indexed=3,
                detector_failures=0,
            ),
            results=[
                fill(
                    'IngestImageResponse',
                    status='success',
                    image_id='img-1',
                    image_path=parsed['items'][0]['path'],
                    imohash='h',
                    n_crops=3,
                    n_regions=0,
                    detector_errors=[],
                )
            ],
        )

    stub.on('POST', r'/ingest/batch', batch_handler)

    page.goto(f'{app_url}/p/default/ingest?tab=folder')
    page.wait_for_selector('h1:has-text("Ingest")')
    page.wait_for_selector('text=Server-path ingest')
    assert '/data/archive' in page.locator('body').inner_text()

    page.locator('textarea').first.fill('/data/archive/img001.jpg')
    page.get_by_role('button', name='Ingest 1 path', exact=True).click()

    page.wait_for_selector('text=successful 1')
    assert batch_calls
    assert batch_calls[0]['items'][0]['path'] == '/data/archive/img001.jpg'


def test_a_partial_batch_warns_and_the_tab_has_one_primary_button(stub, page, app_url):
    """The bulk ingest is the tab's one primary button; a partial batch answers with the warning
    style, and at 430 px the message does not cover the result chips."""
    _base_ingest_stubs(stub, batch_source_roots=['/data/archive'])
    stub.on('POST', r'/ingest/path_lookup', {'known_paths': {}})

    def partial(request, _match):
        paths = [i['path'] for i in json.loads(request.post_data)['items']]
        return fill(
            'CurationBatchIngestResponse',
            status='partial',
            summary=fill(
                'BatchIngestSummaryResponse',
                successful=2,
                duplicates=0,
                failed=1,
                crops_indexed=3,
                detector_failures=1,
            ),
            results=[
                fill('IngestImageResponse', status='success', image_path=p, detector_errors=[])
                for p in paths[:2]
            ]
            + [
                fill(
                    'IngestImageResponse',
                    status='failed',
                    image_path=paths[2],
                    error='not a servable path',
                    error_kind='unservable_path',
                    detector_errors=[],
                )
            ],
        )

    stub.on('POST', r'/ingest/batch', partial)
    page.goto(f'{app_url}/p/default/ingest?tab=folder')
    page.wait_for_selector('text=Server-path ingest')
    page.locator('textarea').first.fill(
        '/data/archive/a.jpg\n/data/archive/b.jpg\n/data/archive/c.jpg'
    )
    expect(page.locator('.btn-primary:visible')).to_have_count(1)
    expect(page.get_by_test_id('bulk-start')).to_have_class(re.compile('btn-primary'))
    page.set_viewport_size({'width': 430, 'height': 900})
    page.get_by_role('button', name='Ingest 3 paths', exact=True).click()
    toast = page.locator('[aria-live=polite] > div').first
    expect(toast).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert 'text-warn-text' in (toast.get_attribute('class') or '')
    assert 'text-success-text' not in (toast.get_attribute('class') or '')
    chips = page.get_by_text('successful 2')
    expect(chips).to_be_visible()
    t, c = toast.bounding_box(), chips.bounding_box()
    assert t is not None and c is not None
    assert t['y'] + t['height'] <= c['y'] or c['y'] + c['height'] <= t['y'], (t, c)
    shot(page, 'ingest-partial-batch', widths=(1440, 430), height=1400)


def test_server_path_batch_panel_absent_without_source_roots(stub, page, app_url):
    _base_ingest_stubs(stub)  # batch_source_roots defaults to []
    page.goto(f'{app_url}/p/default/ingest')
    page.wait_for_selector('h1:has-text("Ingest")')
    page.wait_for_selector('text=Upload')
    assert 'Server-path ingest' not in page.locator('body').inner_text()


def test_upload_disabled_shows_one_line_and_no_upload_panel(stub, page, app_url):
    """The served `upload.enabled: false`: no browser-upload panel, one line
    saying so, and no upload request can be made."""
    _base_ingest_stubs(stub, upload_enabled=False)
    page.goto(f'{app_url}/p/default/ingest')
    page.get_by_test_id('ingest-upload-disabled').wait_for(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('ingest-upload-disabled')).to_have_text(
        'Browser uploads are disabled on this deployment.'
    )
    expect(page.locator('input[type=file]')).to_have_count(0)
    expect(page.get_by_role('heading', name='Upload', exact=True)).to_have_count(0)
    # The rest of the page (status table, clustering handoff) still renders.
    page.get_by_role('heading', name='Pipeline').wait_for(timeout=ACTION_TIMEOUT_MS)
    assert not [c for c in stub.calls if '/ingest/upload' in c[1]]


def test_region_drain_shows_served_stall_reason(stub, page, app_url):
    """A stalled drain renders the served reason verbatim."""
    reason = 'segmenter seg_b unavailable since 2026-09-25T09:57:00Z'
    _base_ingest_stubs(
        stub,
        drain_unfinished=12,
        stall_reason=reason,
        region_dependencies=[
            {
                'role': 'segmenter',
                'model': 'seg_b',
                'ready': False,
                'detail': 'not loaded',
                'unavailable_since': '2026-09-25T09:57:00Z',
            }
        ],
    )
    page.goto(f'{app_url}/p/default/ingest?tab=activity')
    page.wait_for_selector('h1:has-text("Ingest")')
    expect(page.get_by_test_id('region-drain-stall-reason')).to_contain_text(reason)
    expect(page.get_by_test_id('region-drain-dependencies')).to_contain_text('seg_b')


def test_duplicate_only_reupload_reports_already_indexed(stub, page, app_url):
    """Re-selecting files the backend already has sends no upload and
    says so, instead of the result panel disappearing."""
    _base_ingest_stubs(stub)

    def lookup_handler(request, _match):
        parsed = json.loads(request.post_data)
        return {'known_paths': dict.fromkeys(parsed['image_paths'], 'img-known')}

    stub.on('POST', r'/ingest/path_lookup', lookup_handler)
    _select_folder(page, app_url)
    page.get_by_role('button', name='Start', exact=True).click()
    expect(page.get_by_test_id('ingest-all-skipped')).to_contain_text('3 already indexed')
    expect(page.get_by_text('Skipped (3)')).to_be_visible()


def test_detector_card_and_per_file_embedding_counts(stub, page, app_url):
    """v0.4.0: the served detector and policy summary on /ingest, and the
    served per-file and total embedding counts of an upload run."""
    _base_ingest_stubs(stub)
    config = {
        'upload': {
            'enabled': True,
            'max_images_per_request': 128,
            'max_bytes_per_request': 268435456,
            'accepted_extensions': ['.jpg', '.jpeg', '.png'],
            'persists_bytes': True,
        },
        'batch': {'enabled': True, 'max_items': 256, 'source_roots': []},
        'region_drain': {'poll_interval_s': 10, 'stable_polls': 3},
        'detector': {
            'model': 'widget_detector_v1',
            'display_name': 'Widget detector',
            'version': '2',
            'input_size': 640,
            'assigns_class': False,
            'confidence_floor_applies': False,
            'n_labels': 1,
            'labels': [{'class_id': 0, 'name': 'widget', 'slug': 'widget'}],
        },
        'policy': {
            'detect': {'class_resolution': 'proposal', 'classes': None, 'exclude_classes': []},
            'embedding': {'mode': 'lazy', 'classes': []},
            'detector': None,
            'revision': 2,
        },
    }
    stub.on('GET', r'/ingest/config(\?|$)', config)
    stub.on('POST', r'/ingest/path_lookup', {'known_paths': {}})

    def upload_handler(request, _match):
        parsed = parse_multipart(request.post_data)
        results = [
            {
                'status': 'success',
                'image_id': f'img-{i}',
                'image_path': f'/data/uploads/{i}.jpg',
                'imohash': f'h{i}',
                'n_crops': 3,
                'n_regions': 0,
                'n_embedded': 1,
                'n_not_embedded': 2,
                'n_embed_failed': 1,
                'n_filtered': 0,
                'error': None,
                'error_kind': None,
                'source_identifier': p,
            }
            for i, p in enumerate(parsed.image_paths)
        ]
        n = len(results)
        return {
            'status': 'success',
            'summary': {
                'successful': n,
                'duplicates': 0,
                'failed': 0,
                'crops_indexed': 3 * n,
                'n_embedded': n,
                'n_not_embedded': 2 * n,
                'n_embed_failed': n,
                'n_filtered': 0,
            },
            'results': results,
        }

    stub.on('POST', r'/ingest/upload', upload_handler)

    page.goto(f'{app_url}/p/default/ingest')
    page.get_by_test_id('ingest-detector-details').get_by_text('Detector details').click()
    card = page.get_by_test_id('ingest-detector-card')
    card.wait_for(timeout=ACTION_TIMEOUT_MS)
    expect(card).to_contain_text('Widget detector')
    expect(card).not_to_contain_text('widget_detector_v1')
    expect(page.get_by_test_id('detector-policy-summary')).to_contain_text('Embedding: lazy')

    page.locator('input[type=file]').nth(1).set_input_files(str(FIXTURES))
    page.wait_for_selector('text=3 files selected')
    page.get_by_role('button', name='Start', exact=True).click()
    totals = page.get_by_test_id('ingest-embedding-totals')
    expect(totals).to_contain_text('embedded 3', timeout=ACTION_TIMEOUT_MS)
    expect(totals).to_contain_text('not embedded 6')
    expect(totals).to_contain_text('encoder failed 3')
    page.get_by_role('button', name='Ingested (3)', exact=True).click()
    expect(page.get_by_test_id('ingest-not-embedded-chip')).to_contain_text('not embedded (3)')
    assert 'embedded 1 / not embedded 2' in page.locator('body').inner_text()
