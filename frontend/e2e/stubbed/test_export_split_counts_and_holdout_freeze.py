"""Export splits by source image, split-coverage preflight checks, honest
holdout freeze, validated augmentation presets, and one image + one label
file per source image with partial-frame policy and counts:

1. `GET {API_PREFIX}/export/status` now serves `image_count`/
   `class_count`/`split_counts`/`class_split_counts` and
   `object_count`/`split_object_counts`/`require_fully_labeled_images`/
   partial-frame counts on a successful export — the page must
   render them, with a 0-train/0-val class row highlighted using the
   served numbers only.
2. `POST {API_PREFIX}/test_holdout/freeze`'s request body is `{percent}`
   only — no `seed`. The freeze modal must not offer a Seed field, and
   the actual request fired must carry no `seed` key.
3. `POST {API_PREFIX}/export/yolo` accepts an opt-in
   `require_fully_labeled_images` — checking "Only images whose every
   object is labeled" must actually send it.
"""

from __future__ import annotations

from fixtures.contract import fill, job
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect


CLASSES = [
    {
        'class_id': 1,
        'class_name': 'bmw',
        'display_name': 'Bmw',
        'kind': 'item',
        'group': 'car',
        'hotkey_letter': 'b',
        'sample_count': 300,
        'validated_count': 200,
        'deprecated': False,
    },
    {
        'class_id': 2,
        'class_name': 'audi',
        'display_name': 'Audi',
        'kind': 'item',
        'group': 'car',
        'hotkey_letter': 'a',
        'sample_count': 100,
        'validated_count': 50,
        'deprecated': False,
    },
]

STATS_CLASSES = {
    'classes': [
        {
            'class_id': 1,
            'class_name': 'bmw',
            'display_name': 'Bmw',
            'count': 300,
            'validated_count': 200,
            'adequacy': 'ok',
            'adequacy_label': 'Enough',
            'aug_target': 500,
            'aug_gap': 300,
            'trainable': 200,
            'trainable_gap': 0,
        },
        {
            'class_id': 2,
            'class_name': 'audi',
            'display_name': 'Audi',
            'count': 100,
            'validated_count': 50,
            'adequacy': 'warn',
            'adequacy_label': 'Borderline',
            'aug_target': 500,
            'aug_gap': 450,
            'trainable': 50,
            'trainable_gap': 0,
        },
    ],
    'thresholds': {'block_below': 0, 'warn_below': 5, 'min_test': 5},
}

STATS_DATASET = {'total_crops': 400, 'validated': 250, 'test_holdout': 0, 'by_source': []}

HOLDOUT_STATS_EMPTY = {'total': 0, 'by_class': [], 'min_test_per_class': 5}

EXPORT_STATUS_SUCCESS = {
    'status': 'success',
    'last_run': '2026-09-24T21:00:00Z',
    'export_name': 'current_export',
    'version_tag': 'v1',
    'dataset_sha': 'abc123',
    'seed': None,
    'group_key': 'image_id',
    'image_count': 500,
    'object_count': 620,
    'class_count': 2,
    'split_counts': {'train': 400, 'val': 80, 'test': 20},
    'split_object_counts': {'train': 500, 'val': 100, 'test': 20},
    'require_fully_labeled_images': False,
    'unlabeled_items_on_exported_images': 12,
    'images_with_unlabeled_items': 9,
    'images_dropped_not_fully_labeled': 0,
    'class_split_counts': [
        {'class_id': 1, 'export_id': 0, 'class_name': 'bmw', 'train': 200, 'val': 40, 'test': 10},
        {'class_id': 2, 'export_id': 1, 'class_name': 'audi', 'train': 0, 'val': 40, 'test': 10},
    ],
}

EXPORT_YOLO_RESULT = {
    'status': 'success',
    'export_name': 'new_export',
    'image_count': 500,
    'object_count': 620,
    'split_counts': {'train': 400, 'val': 80, 'test': 20},
    'split_object_counts': {'train': 500, 'val': 100, 'test': 20},
    'require_fully_labeled_images': True,
    'unlabeled_items_on_exported_images': 0,
    'images_with_unlabeled_items': 0,
    'images_dropped_not_fully_labeled': 30,
    'started_at': '2026-09-24T21:00:00Z',
    'finished_at': '2026-09-24T21:00:05Z',
}

FREEZE_PREVIEW = {
    'n_frozen': 148,
    'moved_by_near_dup': 0,
    'n_photos_moved': 98,
    'n_photos_total': 217,
    'percent': 10,
    'min_per_class': 5,
}

FREEZE_RESPONSE = {
    'n_frozen': 25,
    'n_classes_covered': 2,
    'test_holdout_sha': 'deadbeef',
    'per_class_counts': {'1': 15, '2': 10},
    'selection': 'sha1_per_class',
    'percent': 10,
    'min_per_class': 5,
}


def register_export_mount(stub):
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': CLASSES})
    stub.on('GET', r'/stats/classes(\?|$)', STATS_CLASSES)
    stub.on('GET', r'/stats/dataset(\?|$)', STATS_DATASET)
    stub.on('GET', r'/test_holdout/stats(\?|$)', HOLDOUT_STATS_EMPTY)
    stub.on('GET', r'/test_holdout/freeze/preview(\?|$)', FREEZE_PREVIEW)
    stub.on('GET', r'/export/status(\?|$)', EXPORT_STATUS_SUCCESS)
    stub.on('GET', r'/export/datasets(\?|$)', {'datasets': []})
    stub.on(
        'POST',
        r'/export/yolo/preview(\?|$)',
        {
            'image_count': 0,
            'object_count': 0,
            'images_dropped_not_fully_labeled': 0,
            'images_with_unlabeled_items': 0,
            'unlabeled_items_on_exported_images': 0,
            'warning': None,
        },
    )


def test_export_status_renders_served_split_counts_and_highlights_zero_classes(stub, page, app_url):
    register_export_mount(stub)

    page.goto(f'{app_url}/p/default/export')
    page.get_by_text('620', exact=False).first.wait_for(timeout=ACTION_TIMEOUT_MS)

    assert page.get_by_text('objects in', exact=False).count() > 0
    assert page.get_by_text('images: train 400', exact=False).count() > 0
    assert page.get_by_text('objects: train 500', exact=False).count() > 0

    summary = page.get_by_text('Per-class object counts', exact=False)
    summary.wait_for(timeout=ACTION_TIMEOUT_MS)
    summary.click()

    details = page.locator('details', has_text='Per-class object counts')
    audi_row = details.locator('tr', has_text='audi')
    audi_row.wait_for(timeout=ACTION_TIMEOUT_MS)
    assert audi_row.locator('[data-missing]').count() > 0, (
        'audi has 0 train instances and must be highlighted'
    )

    bmw_row = details.locator('tr', has_text='bmw')
    assert bmw_row.locator('[data-missing]').count() == 0

    errors = [c for c in stub.console_errors if c.startswith('pageerror')]
    assert not errors, f'no pageerror expected: {errors[:3]}'


def test_the_freeze_modal_says_how_many_photos_move_before_it_can_be_confirmed(stub, page, app_url):
    register_export_mount(stub)
    asked: list[str] = []

    def preview(request, _match):
        asked.append(request.url)
        moved = 98 if 'percent=10' in request.url else 150
        return (200, {**FREEZE_PREVIEW, 'n_photos_moved': moved})

    stub.on('GET', r'/test_holdout/freeze/preview(\?|$)', preview)
    page.goto(f'{app_url}/p/default/export')
    page.get_by_role('button', name='Freeze test set', exact=True).click()
    shown = page.get_by_test_id('freeze-preview')
    expect(shown).to_contain_text(
        '98 of 217 photos will move to the test set.', timeout=ACTION_TIMEOUT_MS
    )
    expect(shown).to_contain_text('148 objects')
    expect(page.get_by_role('button', name='Freeze', exact=True)).to_be_enabled()

    page.get_by_label('Percent of validated objects').fill('30')
    expect(shown).to_contain_text('150 of 217 photos', timeout=ACTION_TIMEOUT_MS)
    assert 'percent=30' in asked[-1], asked


def test_freeze_modal_has_no_seed_field_and_posts_percent_only(stub, page, app_url):
    register_export_mount(stub)

    freeze_calls: list[dict] = []

    def freeze_handler(request, match):
        freeze_calls.append(request.post_data_json or {})
        return (200, FREEZE_RESPONSE)

    stub.on('POST', r'/test_holdout/freeze(\?|$)', freeze_handler)

    page.goto(f'{app_url}/p/default/export')
    freeze_button = page.get_by_role('button', name='Freeze test set', exact=True)
    freeze_button.wait_for(timeout=ACTION_TIMEOUT_MS)
    freeze_button.click()

    # No Seed field anywhere in the modal. Wait for the modal first, or the
    # absence check can pass before it has rendered.
    expect(page.get_by_role('dialog')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    assert page.get_by_text('Seed', exact=True).count() == 0, (
        'the freeze modal must not offer a Seed field — selection is deterministic (sha1 per class)'
    )

    page.get_by_role('button', name='Freeze', exact=True).click()

    page.wait_for_function(
        "() => document.body.innerText.includes('sha1_per_class')", timeout=ACTION_TIMEOUT_MS
    )

    assert len(freeze_calls) == 1, f'expected exactly one freeze POST: {freeze_calls}'
    assert freeze_calls[0] == {'percent': 10}, (
        f"freeze body must be exactly {{'percent': 10}}, got {freeze_calls[0]}"
    )

    errors = [c for c in stub.console_errors if c.startswith('pageerror')]
    assert not errors, f'no pageerror expected: {errors[:3]}'


def test_require_fully_labeled_images_checkbox_sends_the_flag(stub, page, app_url):
    register_export_mount(stub)

    export_calls: list[dict] = []

    def export_handler(request, match):
        export_calls.append(request.post_data_json or {})
        return (200, EXPORT_YOLO_RESULT)

    stub.on('POST', r'/export/yolo(\?|$)', export_handler)

    page.goto(f'{app_url}/p/default/export')
    checkbox = page.get_by_text('Only images whose every object is labeled', exact=False)
    checkbox.wait_for(timeout=ACTION_TIMEOUT_MS)
    checkbox.click()

    export_button = page.get_by_role('button', name='Re-export', exact=True)
    if export_button.count() == 0:
        export_button = page.get_by_role('button', name='Export', exact=True)
    export_button.click()

    page.get_by_text('Export complete.', exact=False).wait_for(timeout=ACTION_TIMEOUT_MS)

    assert len(export_calls) == 1, f'expected exactly one export POST: {export_calls}'
    assert export_calls[0].get('require_fully_labeled_images') is True, (
        f'checking the box must send require_fully_labeled_images: true, got {export_calls[0]}'
    )

    errors = [c for c in stub.console_errors if c.startswith('pageerror')]
    assert not errors, f'no pageerror expected: {errors[:3]}'


def test_export_shows_trainable_vs_held_out_and_classes_with_objects(stub, page, app_url):
    """Visual audit 2026-09-24 E1/E2: Validated included frozen test crops
    (so GAP was 5 too small) and "classes 84" counted the registry, not
    the classes that actually have exported objects."""
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': CLASSES})
    stub.on(
        'GET',
        r'/stats/classes(\?|$)',
        {
            'classes': [
                {
                    'class_id': 1,
                    'class_name': 'bmw',
                    'display_name': 'Bmw',
                    'count': 108,
                    'validated_count': 35,
                    'adequacy': 'warn',
                    'adequacy_label': 'Borderline',
                    'aug_target': 500,
                    'aug_gap': 465,
                    'trainable': 30,
                    'trainable_gap': 0,
                },
                {
                    'class_id': 2,
                    'class_name': 'audi',
                    'display_name': 'Audi',
                    'count': 10,
                    'validated_count': 0,
                    'adequacy': 'block',
                    'adequacy_label': 'Too few',
                    'aug_target': 500,
                    'aug_gap': 500,
                    'trainable': 0,
                    'trainable_gap': 20,
                },
            ],
            'thresholds': {'block_below': 20, 'warn_below': 500, 'min_test': 5},
        },
    )
    stub.on('GET', r'/stats/dataset(\?|$)', STATS_DATASET)
    stub.on(
        'GET',
        r'/test_holdout/stats(\?|$)',
        {
            'total': 5,
            'by_class': [{'key': 1, 'doc_count': 5, 'deficient': False}],
            'min_test_per_class': 5,
        },
    )
    status = dict(EXPORT_STATUS_SUCCESS)
    status['class_split_counts'] = [
        {'class_id': 1, 'export_id': 0, 'class_name': 'bmw', 'train': 24, 'val': 6, 'test': 5},
        {'class_id': 2, 'export_id': 1, 'class_name': 'audi', 'train': 0, 'val': 0, 'test': 0},
    ]
    stub.on('GET', r'/export/status(\?|$)', status)
    stub.on('GET', r'/export/datasets(\?|$)', {'datasets': []})
    stub.on(
        'POST',
        r'/export/yolo/preview(\?|$)',
        {
            'image_count': 0,
            'object_count': 0,
            'images_dropped_not_fully_labeled': 0,
            'images_with_unlabeled_items': 0,
            'unlabeled_items_on_exported_images': 0,
            'warning': None,
        },
    )

    page.goto(f'{app_url}/p/default/export')
    bmw = page.locator('table tr', has_text='Bmw').first
    bmw.wait_for(timeout=ACTION_TIMEOUT_MS)
    cells = [c.strip() for c in bmw.locator('td').all_inner_texts()]
    # Class, ID, Total, Validated, Trainable, Aug target, Gap, Test, Adequacy
    assert cells[2:7] == ['35', '30', '500', '0', '5'], cells

    chip = ' '.join(page.locator('[data-testid="export-class-count"]').inner_text().split())
    assert chip == '1 classes with objects (2 in registry)', chip

    page.get_by_text('Per-class object counts', exact=False).click()
    details = page.locator('details', has_text='Per-class object counts')
    # The footnote says the opened table is drawn; only then does the missing row say anything.
    expect(details).to_contain_text('1 class with no objects', timeout=ACTION_TIMEOUT_MS)
    expect(details.locator('tr', has_text='audi')).to_have_count(0)
    errors = [c for c in stub.console_errors if c.startswith('pageerror')]
    assert not errors, errors[:3]


def test_export_class_count_chip_prefers_served_classes_with_objects(stub, page, app_url):
    """OpenProcessor #36 item 6: `classes_with_objects` is now served
    directly on `GET {API_PREFIX}/export/status` — the chip must render
    that number, not recompute it from `class_split_counts`. Deliberately
    served a DIFFERENT value than what `class_split_counts` alone would
    produce (which would read "1 classes with objects" per the test
    above) to prove the served field, not client math, drives the chip."""
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': CLASSES})
    stub.on(
        'GET',
        r'/stats/classes(\?|$)',
        {
            'classes': [
                {
                    'class_id': 1,
                    'class_name': 'bmw',
                    'display_name': 'Bmw',
                    'count': 108,
                    'validated_count': 35,
                    'adequacy': 'warn',
                    'adequacy_label': 'Borderline',
                    'aug_target': 500,
                    'aug_gap': 465,
                    'trainable': 30,
                    'trainable_gap': 0,
                },
                {
                    'class_id': 2,
                    'class_name': 'audi',
                    'display_name': 'Audi',
                    'count': 10,
                    'validated_count': 0,
                    'adequacy': 'block',
                    'adequacy_label': 'Too few',
                    'aug_target': 500,
                    'aug_gap': 500,
                    'trainable': 0,
                    'trainable_gap': 20,
                },
            ],
            'thresholds': {'block_below': 20, 'warn_below': 500, 'min_test': 5},
        },
    )
    stub.on('GET', r'/stats/dataset(\?|$)', STATS_DATASET)
    stub.on(
        'GET',
        r'/test_holdout/stats(\?|$)',
        {
            'total': 5,
            'by_class': [{'key': 1, 'doc_count': 5, 'deficient': False}],
            'min_test_per_class': 5,
        },
    )
    status = dict(EXPORT_STATUS_SUCCESS)
    status['class_split_counts'] = [
        {'class_id': 1, 'export_id': 0, 'class_name': 'bmw', 'train': 24, 'val': 6, 'test': 5},
        {'class_id': 2, 'export_id': 1, 'class_name': 'audi', 'train': 0, 'val': 0, 'test': 0},
    ]
    status['classes_with_objects'] = 2
    stub.on('GET', r'/export/status(\?|$)', status)
    stub.on('GET', r'/export/datasets(\?|$)', {'datasets': []})
    stub.on(
        'POST',
        r'/export/yolo/preview(\?|$)',
        {
            'image_count': 0,
            'object_count': 0,
            'images_dropped_not_fully_labeled': 0,
            'images_with_unlabeled_items': 0,
            'unlabeled_items_on_exported_images': 0,
            'warning': None,
        },
    )

    page.goto(f'{app_url}/p/default/export')
    bmw = page.locator('table tr', has_text='Bmw').first
    bmw.wait_for(timeout=ACTION_TIMEOUT_MS)

    chip = ' '.join(page.locator('[data-testid="export-class-count"]').inner_text().split())
    assert chip == '2 classes with objects (2 in registry)', chip

    errors = [c for c in stub.console_errors if c.startswith('pageerror')]
    assert not errors, errors[:3]


def test_freeze_refused_as_near_dup_stale_shows_the_panel_and_updates_the_groups(
    stub, page, app_url
):
    """409 `near_dup_stale` (only once a holdout is frozen): the panel lists the
    served stale levels, "Update near-duplicate groups" starts one run per level
    with the mode its reasons call for and follows the job; the freeze itself is
    not retried."""
    register_export_mount(stub)
    freeze_calls: list[dict] = []
    run_bodies: list[dict] = []

    def freeze_handler(request, _match):
        freeze_calls.append(request.post_data_json or {})
        return (
            409,
            {
                'detail': {
                    'code': 'near_dup_stale',
                    'levels': [
                        {'level': 'image', 'stale_reasons': ['pending'], 'pending_count': 4},
                        {'level': 'item', 'stale_reasons': ['no_run'], 'pending_count': 0},
                    ],
                }
            },
        )

    def run_handler(request, _match):
        body = request.post_data_json or {}
        run_bodies.append(body)
        return (202, fill('NearDupRunStarted', job_id=f'job-{body["level"]}', kind='near_dup_run'))

    stub.on('POST', r'/test_holdout/freeze(\?|$)', freeze_handler)
    stub.on('POST', r'/near_duplicates/runs$', run_handler)
    for level in ('image', 'item'):
        stub.on('GET', rf'/jobs/job-{level}$', job(f'job-{level}', kind='near_dup_run'))

    page.goto(f'{app_url}/p/default/export')
    page.get_by_role('button', name='Freeze test set', exact=True).click()
    expect(page.get_by_role('dialog')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_role('button', name='Freeze', exact=True).click()

    panel = page.get_by_test_id('near-dup-stale')
    expect(panel).to_contain_text('Near-duplicate groups are stale', timeout=ACTION_TIMEOUT_MS)
    expect(panel).to_contain_text('image level: has items not yet grouped (4 pending)')
    expect(panel).to_contain_text('item level: has never been built')

    page.get_by_test_id('near-dup-refresh').click()
    expect(page.get_by_test_id('near-dup-message')).to_contain_text(
        'Near-duplicate groups are up to date', timeout=ACTION_TIMEOUT_MS
    )
    assert [(b['level'], b['mode']) for b in run_bodies] == [
        ('image', 'incremental'),
        ('item', 'full'),
    ]
    assert len(freeze_calls) == 1, 'the refused freeze is not retried by the refresh'


def test_collapse_near_duplicates_checkbox_sends_the_flag_not_a_threshold(stub, page, app_url):
    register_export_mount(stub)
    export_calls: list[dict] = []

    def export_handler(request, _match):
        export_calls.append(request.post_data_json or {})
        return (200, EXPORT_YOLO_RESULT)

    stub.on('POST', r'/export/yolo(\?|$)', export_handler)
    page.goto(f'{app_url}/p/default/export')
    page.get_by_test_id('export-collapse-near-dup').check(timeout=ACTION_TIMEOUT_MS)
    export_button = page.get_by_role('button', name='Re-export', exact=True)
    if export_button.count() == 0:
        export_button = page.get_by_role('button', name='Export', exact=True)
    export_button.click()
    page.get_by_text('Export complete.', exact=False).wait_for(timeout=ACTION_TIMEOUT_MS)

    assert len(export_calls) == 1, export_calls
    assert export_calls[0].get('collapse_near_duplicates') is True, export_calls[0]
    assert 'dedup_threshold' not in export_calls[0], export_calls[0]
