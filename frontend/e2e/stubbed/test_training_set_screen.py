"""The training set on /export: a switch per detector, the Detector control, the lists "In the
training set" and "Left out by you", and the one Undo.

The stub keeps the objects of each list, so a remove, a restore and an undo move them between the
lists the way the server does. What an export then holds is the live walk's; here the requests
are asserted: the saved ids, the list queries, the act bodies and that every undo goes to
`POST /label_ops/{op_id}/undo`, never back through batch_exclude or batch_unexclude.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlparse

from fixtures.contract import fill, job, label_op_accepted, undo_response
from fixtures.wire import make_item
from harness.constants import ACTION_TIMEOUT_MS
from playwright.sync_api import expect


if TYPE_CHECKING:
    import re

LEFT_OUT = 'left_out_of_training'
SENTENCE = 'It leaves the training set. You can put it back.'

DETECTORS = [
    {'id': 'yolo@1', 'name': 'yolo', 'version': '1', 'label': 'yolo 1', 'n_objects': 30},
    {'id': 'yolo@2', 'name': 'yolo', 'version': '2', 'label': 'yolo 2', 'n_objects': 10},
]

CLASSES = [
    {
        'class_id': 44,
        'class_name': 'mustang',
        'kind': 'item',
        'group': 'car',
        'hotkey_letter': 'm',
        'sample_count': 161,
        'validated_count': 34,
        'deprecated': False,
    },
]


def _item(crop_id: str) -> dict[str, Any]:
    return make_item(
        crop_id=crop_id,
        image_id=f'img-{crop_id}',
        thumbnail_url=f'/curation/crops/{crop_id}/thumbnail',
    )


class TrainingSetStub:
    """The server side of the screen: the saved choice, the two lists, the recorded operations."""

    def __init__(self) -> None:
        self.revision = 2
        self.excluded: list[str] = []
        self.in_set = ['crop-a', 'crop-b', 'crop-c']
        self.left_out: list[str] = []
        self.ops: dict[str, tuple[str, list[str]]] = {}
        self.puts: list[dict[str, Any]] = []
        self.crop_queries: list[dict[str, list[str]]] = []
        self.exclude_calls: list[dict[str, Any]] = []
        self.unexclude_calls: list[dict[str, Any]] = []
        self.undo_calls: list[tuple[str, dict[str, Any]]] = []

    # -- reads ---------------------------------------------------------------------------------
    def training_set(self, _request: Any, _match: re.Match[str]) -> Any:
        rows = [
            fill(
                'TrainingSetDetector',
                **{**d, 'in_training_set': d['id'] not in self.excluded, 'n_labelled': 4},
            )
            for d in DETECTORS
        ]
        return (200, fill('TrainingSetResponse', revision=self.revision, detectors=rows))

    def export_status(self, _request: Any, _match: re.Match[str]) -> Any:
        n = sum(d['n_objects'] for d in DETECTORS if d['id'] not in self.excluded)
        return (
            200,
            fill(
                'ExportStatusResponse',
                status='success',
                last_run='2026-11-21T10:00:00Z',
                n_objects=n,
                n_objects_capped=False,
                can_export=True,
                blocking_reasons=[],
            ),
        )

    def crops(self, request: Any, _match: re.Match[str]) -> Any:
        query = parse_qs(urlparse(request.url).query)
        self.crop_queries.append(query)
        ids = self.left_out if query.get('excluded_reason') == [LEFT_OUT] else self.in_set
        body = {
            'total': len(ids),
            'next_cursor': None,
            'limit': 200,
            'crops': [_item(i) for i in ids],
        }
        return (200, body)

    # -- acts ----------------------------------------------------------------------------------
    def save(self, request: Any, _match: re.Match[str]) -> Any:
        body = request.post_data_json or {}
        self.puts.append(body)
        self.excluded = list(body['excluded_detectors'])
        self.revision += 1
        return (
            200,
            fill('TrainingSetSaved', revision=self.revision, excluded_detectors=self.excluded),
        )

    def exclude(self, request: Any, _match: re.Match[str]) -> Any:
        body = request.post_data_json or {}
        self.exclude_calls.append(body)
        if body.get('dry_run'):
            return (200, {'dry_run': True, 'selected': len(self.in_set)})
        moved, self.in_set = self.in_set, []
        self.left_out += moved
        op_id = f'op-exclude-{len(self.exclude_calls)}'
        self.ops[op_id] = ('exclude', moved)
        return (
            200,
            fill('BatchExcludeResponse', excluded=len(moved), updated_ids=moved, op_id=op_id),
        )

    def unexclude(self, request: Any, _match: re.Match[str]) -> Any:
        body = request.post_data_json or {}
        self.unexclude_calls.append(body)
        if body.get('dry_run'):
            return (200, {'dry_run': True, 'selected': len(self.left_out)})
        moved, self.left_out = self.left_out, []
        self.in_set += moved
        op_id = f'op-restore-{len(self.unexclude_calls)}'
        self.ops[op_id] = ('unexclude', moved)
        return (
            200,
            fill('BatchUnexcludeResponse', unexcluded=len(moved), updated_ids=moved, op_id=op_id),
        )

    def undo(self, request: Any, match: re.Match[str]) -> Any:
        op_id = match.group(1)
        body = request.post_data_json or {}
        self.undo_calls.append((op_id, body))
        kind, ids = self.ops[op_id]
        if kind == 'exclude':
            self.in_set += [i for i in ids if i in self.left_out]
            self.left_out = [i for i in self.left_out if i not in ids]
        else:
            self.left_out += [i for i in ids if i in self.in_set]
            self.in_set = [i for i in self.in_set if i not in ids]
        return (202, label_op_accepted(op_id, f'job-undo-{op_id}'))

    def undo_job(self, _request: Any, match: re.Match[str]) -> Any:
        op_id = match.group(1)
        result = undo_response(op_id, restored=len(self.ops[op_id][1]), matched=2)
        return (200, job(f'job-undo-{op_id}', kind='label_undo', result=result))


def serve(stub) -> TrainingSetStub:
    """Register the export page and the training-set section; return the state the test reads."""
    ts = TrainingSetStub()
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': CLASSES})
    stub.on(
        'GET',
        r'/stats/classes(\?|$)',
        {
            'classes': [
                {
                    'class_id': 44,
                    'class_name': 'mustang',
                    'count': 161,
                    'validated_count': 34,
                    'adequacy': 'ok',
                    'aug_target': 500,
                    'aug_gap': 466,
                    'trainable': 29,
                    'trainable_gap': 0,
                }
            ],
            'thresholds': {'block_below': 0, 'warn_below': 5, 'min_test': 5},
        },
    )
    stub.on(
        'GET',
        r'/stats/dataset(\?|$)',
        {'total_crops': 200, 'validated': 34, 'test_holdout': 5, 'by_source': []},
    )
    stub.on(
        'GET',
        r'/test_holdout/stats(\?|$)',
        {
            'total': 5,
            'by_class': [{'key': 44, 'doc_count': 5, 'deficient': False}],
            'min_test_per_class': 5,
        },
    )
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
    stub.on('GET', r'/export/status(\?|$)', ts.export_status)
    stub.on('GET', r'/training_set(\?|$)', ts.training_set)
    stub.on('PUT', r'/training_set/detectors$', ts.save)
    stub.on('GET', r'/crops(\?|$)', ts.crops)
    stub.on(
        'GET',
        r'/exclude_reasons(\?|$)',
        {
            'reasons': [
                {'id': 'ignore', 'label': 'Ignore', 'confirm': None},
                {'id': LEFT_OUT, 'label': 'Left out of training', 'confirm': SENTENCE},
            ]
        },
    )
    stub.on('POST', r'/crops/batch_exclude$', ts.exclude)
    stub.on('POST', r'/crops/batch_unexclude$', ts.unexclude)
    stub.on('POST', r'/label_ops/([^/]+)/undo$', ts.undo)
    stub.on('GET', r'/jobs/job-undo-([^/]+)$', ts.undo_job)
    return ts


def real_op(ts: TrainingSetStub, kind: str) -> str:
    return next(op for op, (k, _) in ts.ops.items() if k == kind)


def _open(stub, page, app_url) -> TrainingSetStub:
    ts = serve(stub)
    page.goto(f'{app_url}/p/default/export')
    expect(
        page.get_by_test_id('training-set-list-in').get_by_test_id('training-set-total-in')
    ).to_contain_text('3', timeout=ACTION_TIMEOUT_MS)
    return ts


def _cards(page, mode: str):
    return page.get_by_test_id(f'training-set-grid-{mode}').locator('img')


def _apply_dialog(page) -> None:
    dialog = page.get_by_role('dialog')
    expect(dialog.get_by_test_id('selection-count')).to_contain_text(
        'This will change', timeout=ACTION_TIMEOUT_MS
    )
    dialog.get_by_role('button', name='Apply').click()
    expect(dialog).to_have_count(0, timeout=ACTION_TIMEOUT_MS)


def test_switching_a_detector_off_saves_its_id_and_the_count_line_follows(stub, page, app_url):
    ts = _open(stub, page, app_url)
    count = page.get_by_test_id('training-set-count')
    expect(count).to_have_text('40 objects would be written by an export')

    page.get_by_role('checkbox', name='yolo 1: in the training set').click()

    expect(count).to_have_text(
        '10 objects would be written by an export', timeout=ACTION_TIMEOUT_MS
    )
    assert ts.puts == [{'excluded_detectors': ['yolo@1'], 'expected_revision': 2}]
    expect(page.get_by_test_id('training-set-status')).to_contain_text('Saved')
    # The other version keeps its own row and its own switch.
    assert page.get_by_role('checkbox', name='yolo 2: in the training set').is_checked()

    options = page.get_by_test_id('training-set-detector').locator('option')
    expect(options).to_have_text(['Every detector in the training set', 'yolo 2'])


def test_the_detector_control_sends_the_served_id_to_both_lists(stub, page, app_url):
    ts = _open(stub, page, app_url)
    ts.crop_queries.clear()

    page.get_by_test_id('training-set-detector').select_option('yolo@2')

    expect(_cards(page, 'in')).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    assert len(ts.crop_queries) == 2, ts.crop_queries
    assert all(q.get('detector_id') == ['yolo@2'] for q in ts.crop_queries)
    in_query = next(q for q in ts.crop_queries if 'in_training_set' in q)
    out_query = next(q for q in ts.crop_queries if 'excluded_reason' in q)
    assert in_query['in_training_set'] == ['true']
    assert out_query['include_excluded'] == ['true']


def test_remove_then_undo_puts_the_objects_back_by_operation_id(stub, page, app_url):
    ts = _open(stub, page, app_url)
    undo = page.get_by_test_id('training-set-undo')
    expect(undo).to_be_disabled()

    page.get_by_test_id('training-set-act-in').click()
    expect(page.get_by_test_id('selection-confirm')).to_have_text(
        SENTENCE, timeout=ACTION_TIMEOUT_MS
    )
    _apply_dialog(page)

    expect(_cards(page, 'out')).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    expect(
        page.get_by_test_id('training-set-list-in').get_by_test_id('empty-state')
    ).to_be_visible()
    real = [c for c in ts.exclude_calls if not c.get('dry_run')]
    assert real[0]['reason'] == LEFT_OUT
    expect(undo).to_be_enabled()

    undo.click()

    expect(_cards(page, 'in')).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    assert ts.undo_calls == [(real_op(ts, 'exclude'), {'dry_run': False})]
    assert len([c for c in ts.exclude_calls if not c.get('dry_run')]) == 1, (
        'the undo never excludes'
    )
    assert ts.unexclude_calls == [], 'the undo never restores through batch_unexclude'
    expect(undo).to_be_disabled()


def test_restore_then_undo_leaves_them_out_again_with_no_new_exclude(stub, page, app_url):
    ts = _open(stub, page, app_url)
    page.get_by_test_id('training-set-act-in').click()
    _apply_dialog(page)
    expect(_cards(page, 'out')).to_have_count(3, timeout=ACTION_TIMEOUT_MS)

    page.get_by_test_id('training-set-act-out').click()
    _apply_dialog(page)
    expect(_cards(page, 'in')).to_have_count(3, timeout=ACTION_TIMEOUT_MS)

    page.get_by_test_id('training-set-undo').click()

    expect(_cards(page, 'out')).to_have_count(3, timeout=ACTION_TIMEOUT_MS)
    assert [c[0] for c in ts.undo_calls] == [real_op(ts, 'unexclude')]
    exclusions = [c for c in ts.exclude_calls if not c.get('dry_run')]
    assert len(exclusions) == 1, 'undoing a restore never re-sends ignore'


def test_the_section_has_no_sideways_scroll_at_430(stub, page, app_url):
    page.set_viewport_size({'width': 430, 'height': 900})
    _open(stub, page, app_url)
    widths = page.evaluate(
        '() => [document.scrollingElement.scrollWidth, document.scrollingElement.clientWidth]'
    )
    assert widths[0] <= widths[1], widths
    assert page.get_by_test_id('training-set-panel').bounding_box()['width'] <= 430
