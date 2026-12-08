"""The Export class table sorts on the server (`GET /stats/classes?sort=`) and the Train
cohorts are one `GET /training_cohorts/summary` matrix, with no per-class or per-cohort query.
Stubbed screenshots at 1600 and 430 px."""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse

from fixtures.contract import fill
from harness.constants import ACTION_TIMEOUT_MS
from harness.screens import SCREENS, save_screens
from playwright.sync_api import expect
from test_train_gpus import CLASSES as TRAIN_CLASSES, register_train_mount


FIELDS = [
    ('class_name', 'Class'),
    ('class_id', 'ID'),
    ('count', 'Total'),
    ('validated_count', 'Validated'),
    ('trainable', 'Trainable'),
    ('aug_target', 'Aug target'),
    ('trainable_gap', 'Gap'),
    ('test_count', 'Test'),
]
OPTIONS = [
    {'id': f'{f}:{d}', 'label': f'{label} ({d})'} for f, label in FIELDS for d in ('asc', 'desc')
]
ROWS = [
    ('bmw', 1, 300, 200, 180, 20),
    ('audi', 2, 100, 50, 15, 0),
    ('fiat', 3, 80, 30, 12, 0),
]


def class_row(name, cid, count, validated, trainable, test):
    gap = max(0, 20 - trainable)
    return {
        'class_id': cid,
        'class_name': name,
        'display_name': name.capitalize(),
        'count': count,
        'validated_count': validated,
        'adequacy': 'ok',
        'adequacy_label': 'Enough',
        'aug_target': 500,
        'aug_gap': 500 - validated,
        'trainable': trainable,
        'trainable_gap': gap,
        'test_count': test,
        'test_deficient': test < 5,
    }


def serve_export(stub) -> list[str]:
    sorts: list[str] = []

    def classes(request, _match):
        sort = parse_qs(urlparse(request.url).query).get('sort', ['class_id:asc'])[0]
        field, _, direction = sort.partition(':')
        direction = direction or ('asc' if field in ('class_name', 'class_id') else 'desc')
        sorts.append(sort)
        rows = [class_row(*r) for r in ROWS]
        rows.sort(key=lambda r: r[field], reverse=direction == 'desc')
        return {
            'classes': rows,
            'thresholds': {'block_below': 20, 'warn_below': 500, 'min_test': 5},
            'sort_applied': f'{field}:{direction}',
            'sort_options': OPTIONS,
        }

    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
    stub.on('GET', r'/stats/classes(\?|$)', classes)
    stub.on(
        'GET',
        r'/stats/dataset(\?|$)',
        {'total_crops': 480, 'validated': 280, 'test_holdout': 20, 'by_source': []},
    )
    stub.on(
        'GET',
        r'/test_holdout/stats(\?|$)',
        {
            'total': 20,
            'by_class': [{'key': 1, 'doc_count': 20, 'deficient': False}],
            'min_test_per_class': 5,
        },
    )
    stub.on('GET', r'/export/status(\?|$)', {'status': 'idle', 'last_run': None})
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
    return sorts


def first_class(page):
    return page.locator('tbody tr td:first-child').first


def sort_requested(page, sort):
    def is_sort(response):
        url = urlparse(response.url)
        return url.path.endswith('/stats/classes') and parse_qs(url.query).get('sort') == [sort]

    return page.expect_response(is_sort)


def test_export_header_click_asks_the_server_to_sort(stub, page, app_url):
    sorts = serve_export(stub)
    page.goto(f'{app_url}/p/default/export')
    expect(page.locator('tbody tr').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(first_class(page)).to_have_text(re.compile('^Fiat'))
    assert sorts[0] == 'trainable_gap'
    with sort_requested(page, 'class_name'):
        page.get_by_role('button', name='Class', exact=True).click()
    expect(page.locator('th[aria-sort="ascending"]')).to_contain_text('Class')
    expect(first_class(page)).to_have_text(re.compile('^Audi'))
    with sort_requested(page, 'class_name:desc'):
        page.get_by_role('button', name='Class', exact=True).click()
    with sort_requested(page, 'test_count'):
        page.get_by_role('button', name='Test photos').click()
    expect(first_class(page)).to_have_text(re.compile('^Bmw'))


def test_export_screens(stub, page, app_url):
    serve_export(stub)
    out = SCREENS / 'workflow_g28'
    out.mkdir(parents=True, exist_ok=True)
    for width in (1600, 430):
        page.set_viewport_size({'width': width, 'height': 1000})
        page.goto(f'{app_url}/p/default/export')
        expect(page.locator('tbody tr').first).to_be_visible(timeout=ACTION_TIMEOUT_MS)
        page.screenshot(path=str(out / f'export-table-{width}.png'), full_page=True)


def _summary():
    cohorts = [
        fill(
            'CohortColumn',
            id=cid,
            label=label,
            description=f'{label} rows',
            endpoint='/crops',
            params={},
            row_kind='crop',
            total=total,
        )
        for cid, label, total in [
            ('validated', 'Validated', 120),
            ('needs_labeling', 'Needs labeling', 7),
            ('detector_proposals', 'Detector proposals not decided', 5),
        ]
    ]
    rows = [
        fill(
            'CohortRow',
            class_id=1,
            class_name='ducati',
            kind='class',
            counts={'validated': 120, 'needs_labeling': 7, 'detector_proposals': 2},
        ),
        fill(
            'CohortRow',
            class_id=2,
            class_name='unused',
            kind='class',
            counts={'validated': 0, 'needs_labeling': 0, 'detector_proposals': 0},
        ),
        fill(
            'CohortRow',
            class_id=None,
            class_name='tram',
            kind='detector',
            counts={'validated': 0, 'needs_labeling': 0, 'detector_proposals': 3},
        ),
    ]
    return fill('TrainingCohortSummary', cohorts=cohorts, rows=rows)


def test_train_cohorts_are_one_served_matrix(stub, page, app_url):
    register_train_mount(stub)
    reads = []

    def summary(_request, _match):
        reads.append(1)
        return _summary()

    stub.on('GET', r'/training_cohorts/summary(\?|$)', summary)
    stub.on('GET', r'/crops(\?|$)', {'total': 0, 'next_cursor': None, 'limit': 24, 'crops': []})
    assert TRAIN_CLASSES[0]['class_id'] == 1
    for width in (1600, 430):
        page.set_viewport_size({'width': width, 'height': 1000})
        page.goto(f'{app_url}/p/default/train')
        table = page.get_by_test_id('training-cohorts')
        expect(table.get_by_role('button', name='Preview 120 Validated for Ducati')).to_be_visible(
            timeout=ACTION_TIMEOUT_MS
        )
        # Empty classes are hidden by default; the detector-only label is a row of its own.
        expect(table.get_by_role('cell', name='unused')).to_have_count(0)
        expect(table.get_by_role('cell', name='tram detector label')).to_be_visible()
        table.scroll_into_view_if_needed()
    save_screens(page, 'workflow_ux-e', 'train-cohorts', desktop=1600)
    assert len(reads) == 2
    page.get_by_role('button', name='Preview 120 Validated for Ducati').click()
    expect(page.get_by_test_id('cohort-preview')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    save_screens(page, 'workflow_ux-e', 'train-cohort-drawer', desktop=1600)
