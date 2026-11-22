"""Views of the project and deployment screens that no other family of `states.py` covers.

Bake-off, Models, Ingest and its import job, the ingest policy and profile, the model endpoints,
the research settings pages, Train and combine projects. Each is served from the stubbed test of
that screen, on top of `baseline.serve_baseline`. `build()` is called by `states.all_views()`; it
imports `states` at call time because `states` imports this module.
"""

from __future__ import annotations

import importlib
from typing import Any


def build() -> list[Any]:
    states = importlib.import_module('states')
    bake = states.load('test_bakeoff')
    ingest = states.load('test_ingest_import_tab')
    imports = states.load('test_dataset_import')
    policy = states.load('test_ingest_profile_editor')
    vlm = states.load('test_vlm_models')
    train = states.load('test_train_gpus')
    train_results = states.load('test_train_results')
    combine = states.load('test_combine_projects')
    models_page = states.load('test_models_page')

    def noop(_stub: Any) -> None:
        """The baseline already serves this screen's reads."""

    def with_loading_and_failed(
        serve: Any, ready: str | None, *extra: Any, **kw: Any
    ) -> tuple[Any, ...]:
        return (
            states.State('full', serve, ready, **kw),
            *extra,
            states.State('loading', states.degraded(serve, fail=False)),
            states.State('failed', states.degraded(serve, fail=True)),
        )

    def bakeoff_empty(stub: Any) -> None:
        bake.register_discovery(stub)
        stub.on(
            'GET',
            r'/bakeoff/profiles(\?|$)',
            {'profiles': [], 'count': 0, 'default_profile': None, 'default_error': None},
        )
        stub.on('GET', r'/bakeoff/eval_datasets(\?|$)', {'datasets': [], 'count': 0})
        stub.on('GET', r'/bakeoff/trained_models(\?|$)', {'models': [], 'count': 0})

    def models_served(stub: Any) -> None:
        stub.on('GET', r'/models/status(\?|$)', models_page.MODELS)

    def models_empty(stub: Any) -> None:
        stub.on('GET', r'/models/status(\?|$)', {'models': []})

    def ingest_served(stub: Any) -> None:
        ingest._serve(stub)
        stub.on('GET', r'/ingest/status(\?|$)', {'total': 4, 'by_source': [], 'by_day': []})

    def import_job(**over: Any) -> Any:
        def run(stub: Any) -> None:
            imports.serve_import_page(stub)
            imports.serve_ingest_page(stub)
            imports.serve_job_sequence(stub, [over.get('job') or imports.completed_job()])

        return run

    def import_failed(stub: Any) -> None:
        job = imports.job(status='failed', poll_after_s=None, error='6 consecutive chunks failed.')
        import_job(job=job)(stub)

    def policy_served(stub: Any) -> None:
        policy.stub_policy_page(stub)

    def profile_served(stub: Any) -> None:
        policy.stub_policy_page(stub)
        policy.stub_editor(stub, {'doc': policy.doc()})

    def endpoint_served(stub: Any) -> None:
        vlm.serve_registry(stub)
        stub.on('GET', r'/vlm/endpoints/local_vlm$', vlm.doc())
        stub.on(
            'GET',
            r'/vlm/endpoints/local_vlm/revisions$',
            {'name': 'local_vlm', 'revisions': []},
        )

    def registry_absent(stub: Any) -> None:
        vlm.serve_registry(stub)
        stub.on('GET', r'/vlm/endpoints(\?|$)', (404, {'detail': 'Not Found'}))

    def train_served(stub: Any) -> None:
        train.register_train_mount(stub)

    def train_with_run(stub: Any) -> None:
        train.register_train_mount(stub)
        stub.on('GET', r'/train/runs(\?|$)', {'items': [train_results.FINISHED_STATUS], 'total': 1})

    def combine_wizard(stub: Any) -> None:
        combine.serve_projects(stub)
        combine.serve_combine(stub)
        combine.serve_source_formats(stub)

    def combine_job(*jobs: dict[str, Any]) -> Any:
        def run(stub: Any) -> None:
            combine.serve_projects(stub)
            combine.serve_combine(stub, jobs=list(jobs))
            merged = {**combine.project(combine.API_PREFIX, 'merged'), 'resources': {}}
            stub.on('GET', r'/projects/merged$', merged)

        return run

    next_step = {
        'action': 'recluster',
        'method': 'POST',
        'path': '/clusters/runs',
        'body': {'target': 'item'},
        'reason': 'Group the combined items again.',
    }
    running = combine.job()
    completed = combine.job(status='completed', phase='done', done=20, next_steps=[next_step])
    failed = combine.job(status='failed', error='combine failed: disk full')
    base = '/p/default'

    return [
        states.View(
            'bakeoff',
            f'{base}/bakeoff',
            with_loading_and_failed(
                bake.register_discovery,
                '[data-dataset-id]',
                states.State('empty', bakeoff_empty),
            ),
        ),
        states.View(
            'models',
            f'{base}/models',
            with_loading_and_failed(
                models_served, 'li:has-text("Segmenter")', states.State('empty', models_empty)
            ),
        ),
        states.View(
            'ingest',
            f'{base}/ingest',
            with_loading_and_failed(ingest_served, '[data-testid=ingest-pipeline-rail]'),
        ),
        states.View(
            'ingest-activity',
            f'{base}/ingest?tab=activity',
            (states.State('full', ingest_served, '[data-testid=ingest-pipeline-rail]'),),
        ),
        states.View(
            'ingest-import',
            f'{base}/ingest?tab=import',
            (states.State('full', ingest_served, '[data-testid=ingest-pipeline-rail]'),),
        ),
        states.View(
            'ingest-import-job',
            f'{base}/ingest/imports/{imports.IMPORT_ID}',
            (
                states.State('full', import_job(), '[data-testid=job-status]'),
                states.State('running', import_job(job=imports.job()), '[data-testid=job-status]'),
                states.State('loading', states.degraded(import_job(), fail=False)),
                states.State('failed', import_failed, '[data-testid=job-error]'),
            ),
        ),
        states.View(
            'settings-ingest-policy',
            f'{base}/settings/ingest-policy',
            with_loading_and_failed(policy_served, '[data-testid=ingest-policy-form]'),
        ),
        states.View(
            'settings-ingest-profile',
            f'{base}/settings/ingest-profiles/street',
            with_loading_and_failed(profile_served, '[data-testid=detector-row]'),
        ),
        states.View(
            'settings-models',
            f'{base}/settings/models',
            with_loading_and_failed(
                vlm.serve_registry,
                'text=cloud_vlm',
                states.State(
                    'absent',
                    registry_absent,
                    '[data-testid=vlm-unavailable]',
                    expects_failures=True,
                ),
            ),
        ),
        states.View(
            'settings-models-endpoint',
            f'{base}/settings/models/vlm/local_vlm',
            with_loading_and_failed(endpoint_served, 'h1:has-text("local_vlm")'),
        ),
        states.View(
            'settings-models-new-endpoint',
            f'{base}/settings/models/new-endpoint',
            (
                states.State(
                    'full',
                    vlm.serve_registry,
                    '[data-testid=vlm-new-name]',
                ),
                states.State(
                    'absent',
                    registry_absent,
                    '[data-testid=vlm-unavailable]',
                    expects_failures=True,
                ),
            ),
        ),
        states.View(
            'settings-keyboard',
            f'{base}/settings/keyboard',
            with_loading_and_failed(noop, 'h1:has-text("Keyboard")'),
        ),
        states.View(
            'settings-scores',
            f'{base}/settings/scores',
            with_loading_and_failed(noop, 'h1:has-text("scores")'),
        ),
        states.View(
            'settings-region-profiles',
            f'{base}/settings/region-profiles',
            with_loading_and_failed(noop, 'h1:has-text("Region profiles")'),
        ),
        states.View(
            'settings-region-profile',
            f'{base}/settings/region-profiles/widget_tag',
            with_loading_and_failed(noop, 'h1:has-text("widget_tag")'),
        ),
        states.View(
            'settings-open-vocab-editor',
            f'{base}/settings/open-vocab/widgets',
            with_loading_and_failed(noop, '[data-testid=target-row]'),
        ),
        states.View(
            'settings-prompt-pack',
            f'{base}/settings/prompt-packs/widget_tag',
            with_loading_and_failed(noop, '[data-field="class_user_template"] textarea'),
        ),
        states.View(
            'train',
            f'{base}/train',
            with_loading_and_failed(
                train_served, 'text=GPUs', states.State('runs', train_with_run, 'text=GPUs')
            ),
        ),
        states.View(
            'combine',
            '/projects/combine',
            with_loading_and_failed(combine_wizard, '[data-testid=combine-add-source]'),
        ),
        states.View(
            'combine-job',
            f'/projects/combine/{combine.JOB_ID}',
            (
                states.State('full', combine_job(completed), '[data-testid=combine-job-status]'),
                states.State('running', combine_job(running), '[data-testid=combine-job-status]'),
                states.State(
                    'failed', combine_job(failed), '[data-testid=combine-job-served-error]'
                ),
                states.State('loading', states.degraded(combine_job(running), fail=False)),
            ),
        ),
    ]
