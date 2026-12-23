"""Views of the chapter 2 screens: the export page, the training set on it, and the cluster list's
needs-review chip and filter.

Each is served from the stubbed test of that screen, on top of `baseline.serve_baseline`. The
export page has its held-out test set, no held-out set, nothing to export, a blocked export, the
freeze dialog, the stale near-duplicate panel and a finished export; the training set has its
detectors with objects, one detector switched off, objects left out, nothing in the set and no
detector at all; the cluster list is opened on the Needs review filter. `build()` is called by
`states.all_views()`; it imports `states` at call time because `states` imports this module.
"""

from __future__ import annotations

import importlib
from typing import Any


STEP_TIMEOUT_MS = 15_000
EXPORT_READY = '[data-testid=export-class-count]'
TRAINING_READY = '[data-testid=training-set-total-in]'
CLUSTER_READ = r'/clusters$'
CARD = '[data-testid=workspace-view] li button'
PANEL_READY = '[data-testid=training-set-panel] li, [data-testid=training-set-panel] [data-testid=empty-state]'


def build() -> list[Any]:
    states = importlib.import_module('states')
    split = states.load('test_export_split_counts_and_holdout_freeze')
    sync = states.load('test_export_yolo_synchronous')
    training = states.load('test_training_set_screen')
    filters = states.load('test_cluster_list_filters')
    fixtures = states.load('fixtures.contract')

    def status(stub: Any, body: dict[str, Any]) -> None:
        stub.on('GET', r'/export/status(\?|$)', body)

    def mount(stub: Any) -> None:
        """The export page's reads and the training-set section it always carries."""
        training.serve(stub)
        split.register_export_mount(stub)

    def export_full(stub: Any) -> None:
        """A finished export, split counts, and no held-out test set yet."""
        mount(stub)

    def export_held_out(stub: Any) -> None:
        """The same export with a frozen test set of five objects."""
        mount(stub)
        stub.on('GET', r'/test_holdout/stats(\?|$)', sync.HOLDOUT_STATS)
        stub.on(
            'GET',
            r'/test_holdout/freeze/preview(\?|$)',
            fixtures.fill(
                'TestHoldoutFreezePreview',
                n_frozen=148,
                n_photos_moved=98,
                n_photos_total=217,
                percent=10,
                min_per_class=5,
            ),
        )
        stub.on('GET', r'/stats/dataset(\?|$)', sync.STATS_DATASET)

    def export_empty(stub: Any) -> None:
        """A project with no classes and nothing exported."""
        mount(stub)
        no_detectors(stub)
        stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': []})
        stub.on('GET', r'/stats/classes(\?|$)', {'classes': [], 'thresholds': {}})
        stub.on('GET', r'/stats/dataset(\?|$)', {'total_crops': 0, 'validated': 0, 'by_source': []})
        status(stub, {'status': 'idle', 'last_run': None})

    def export_blocked(stub: Any) -> None:
        export_held_out(stub)
        status(
            stub,
            {
                'status': 'idle',
                'last_run': None,
                'can_export': False,
                'blocking_reasons': ['nothing to export: 0 items are class_validated'],
            },
        )

    def export_ready(stub: Any) -> None:
        """Idle and exportable: the page before the first export."""
        export_held_out(stub)
        status(stub, {'status': 'idle', 'last_run': None, 'can_export': True})

    def export_run(stub: Any) -> None:
        export_ready(stub)
        done = {
            'status': 'success',
            'last_run': sync.EXPORT_RESULT['finished_at'],
            'export_name': sync.EXPORT_RESULT['export_name'],
        }

        def run(_request: Any, _match: Any) -> Any:
            status(stub, done)
            return (200, sync.EXPORT_RESULT)

        stub.on('POST', r'/export/yolo$', run)

    def freeze_stale(stub: Any) -> None:
        mount(stub)
        stub.on(
            'POST',
            r'/test_holdout/freeze(\?|$)',
            (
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
            ),
        )

    def open_freeze(page: Any) -> None:
        page.get_by_role('button', name='Freeze test set', exact=True).click()
        page.get_by_role('dialog').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def freeze_refused(page: Any) -> None:
        open_freeze(page)
        page.get_by_role('button', name='Freeze', exact=True).click()
        page.get_by_test_id('near-dup-stale').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    def run_export(page: Any) -> None:
        page.get_by_role('button', name='Export', exact=True).click()
        page.get_by_text('Export complete.', exact=False).wait_for(
            state='visible', timeout=STEP_TIMEOUT_MS
        )

    def trained(adjust: Any = None) -> Any:
        def run(stub: Any) -> None:
            ts = training.serve(stub)
            if adjust:
                adjust(ts)

        return run

    def switched_off(ts: Any) -> None:
        ts.excluded = ['yolo@1']

    def with_left_out(ts: Any) -> None:
        ts.left_out = ['crop-x', 'crop-y']

    def nothing_in_set(ts: Any) -> None:
        ts.in_set = []

    def no_detectors(stub: Any) -> None:
        stub.on(
            'GET',
            r'/training_set(\?|$)',
            (200, fixtures.fill('TrainingSetResponse', revision=1, detectors=[])),
        )
        status(
            stub,
            fixtures.fill(
                'ExportStatusResponse',
                status='idle',
                can_export=False,
                blocking_reasons=['nothing to export: 0 items are class_validated'],
            ),
        )

    def no_detector(stub: Any) -> None:
        training.serve(stub)
        no_detectors(stub)

    def clusters_to_review(stub: Any) -> None:
        filters.serve(stub, [])

    def nothing_to_review(stub: Any) -> None:
        filters.serve(stub, [])
        stub.on(
            'GET',
            r'/clusters(\?|$)',
            fixtures.cluster_list(
                sort_options=filters.SORT_OPTIONS, flag_vocabulary=filters.FLAG_VOCAB
            ),
        )

    def open_refine(page: Any) -> None:
        page.get_by_role('button', name='Refine').click()
        page.get_by_label('Validation').wait_for(state='visible', timeout=STEP_TIMEOUT_MS)

    base = '/p/default'
    held = (
        states.State('held-out', export_held_out, EXPORT_READY),
        states.State('empty', export_empty, '[data-testid=empty-state]'),
        states.State('blocked', export_blocked, '[data-testid=export-blocking-reasons]'),
        states.State('ready', export_ready, PANEL_READY),
    )

    return [
        states.View(
            'export-page',
            f'{base}/export',
            (
                states.State('full', export_full, EXPORT_READY),
                *held,
                states.State('loading', states.degraded(export_full, fail=False)),
                states.State('failed', states.degraded(export_full, fail=True)),
            ),
        ),
        states.View(
            'export-freeze-dialog',
            f'{base}/export',
            (states.State('full', export_full, EXPORT_READY, open_freeze),),
        ),
        states.View(
            'export-freeze-stale',
            f'{base}/export',
            (states.State('full', freeze_stale, EXPORT_READY, freeze_refused, refusals=(409,)),),
        ),
        states.View(
            'export-run-complete',
            f'{base}/export',
            (states.State('full', export_run, PANEL_READY, run_export),),
        ),
        states.View(
            'export-training-set-states',
            f'{base}/export',
            (
                states.State('full', trained(), TRAINING_READY),
                states.State('detector-off', trained(switched_off), TRAINING_READY),
                states.State('left-out', trained(with_left_out), TRAINING_READY),
                states.State('empty', trained(nothing_in_set), '[data-testid=empty-state]'),
                states.State('no-detector', no_detector, '[data-testid=empty-state]'),
                states.State(
                    'loading',
                    states.degraded(trained(), fail=False, only=r'/training_set$'),
                ),
                states.State(
                    'failed',
                    states.degraded(
                        trained(),
                        fail=True,
                        only=r'/training_set$',
                        detail='The training set could not be read. Try again in a moment.',
                    ),
                    '[data-testid=error-state]',
                ),
            ),
        ),
        states.View(
            'clusters-needs-review',
            f'{base}/workspace?view=clusters&needs_review=true',
            (
                states.State('full', clusters_to_review, CARD),
                states.State('refine', clusters_to_review, CARD, open_refine),
                states.State('empty', nothing_to_review, '[data-testid=empty-state]'),
                states.State(
                    'loading', states.degraded(clusters_to_review, fail=False, only=CLUSTER_READ)
                ),
                states.State(
                    'failed', states.degraded(clusters_to_review, fail=True, only=CLUSTER_READ)
                ),
            ),
        ),
    ]
