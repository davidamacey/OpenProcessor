"""OpenProcessor v0.4.0 selection writes from /clusters "Matching items":
every action runs the server's dry run first (`dry_run: true`, the dialog
states its `selected`), the real call repeats the same selection with
`dry_run: false` only after Apply, and the served `updated_ids` go to the
undo stack so Z reverts the write (a label by operation id through `/label_ops/{op_id}/undo`, an
ignore the same way: undo goes through the operation, never back through `batch_unexclude`).
"""

from __future__ import annotations

from fixtures.contract import job, label_op_accepted
from fixtures.wire import make_item
from harness.constants import ACTION_TIMEOUT_MS
from harness.label_ops import stub_label_op_undo
from harness.waits import expect_handled
from playwright.sync_api import expect
from test_item_filter import CLASSES, CLUSTERS


FILTER = {'class_names': ['widget']}


def item(i: int) -> dict:
    return make_item(crop_id=f'crop-{i}', image_id=f'img-{i}', class_id=1, class_name='widget')


def _setup(stub, page, app_url) -> None:
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': CLASSES})
    stub.on('GET', r'/clusters(\?|$)', CLUSTERS)
    stub.on(
        'GET',
        r'/crops(\?|$)',
        {'total': 2, 'next_cursor': None, 'limit': 48, 'crops': [item(0), item(1)]},
    )
    page.goto(f'{app_url}/p/default/workspace?view=clusters&class_name=widget&mode=matching')
    page.get_by_test_id('matching-total').wait_for(timeout=ACTION_TIMEOUT_MS)


def test_ignore_all_matching_dry_runs_first_then_applies_and_z_restores(stub, page, app_url):
    bodies: list[dict] = []

    def exclude_handler(request, _match):
        body = request.post_data_json or {}
        bodies.append(body)
        if body.get('dry_run'):
            return (200, {'dry_run': True, 'selected': 2})
        return (
            200,
            {'excluded': 2, 'updated_ids': ['crop-0', 'crop-1'], 'errors': 0, 'op_id': 'op-ign-1'},
        )

    undo_bodies: list[dict] = []
    stub.on('POST', r'/crops/batch_exclude$', exclude_handler)
    stub_label_op_undo(stub, 'op-ign-1', restored=2, calls=undo_bodies)
    _setup(stub, page, app_url)

    with expect_handled(
        page,
        lambda r: r.method == 'POST' and r.url.endswith('/crops/batch_exclude'),
        timeout=ACTION_TIMEOUT_MS,
    ):
        page.get_by_test_id('matching-action-exclude').click()
    page.get_by_test_id('selection-count').wait_for(timeout=ACTION_TIMEOUT_MS)
    page.wait_for_function(
        "() => document.querySelector('[data-testid=selection-count]')?.textContent.includes('2')",
        timeout=ACTION_TIMEOUT_MS,
    )
    # Only the dry run so far: the real write has not been sent.
    assert bodies == [{'selection': {'filter': FILTER}, 'reason': 'ignore', 'dry_run': True}]

    # Changing the limit re-runs the dry run with it.
    with expect_handled(
        page,
        lambda r: r.method == 'POST' and 'limit' in (r.post_data or ''),
        timeout=ACTION_TIMEOUT_MS,
    ):
        limit = page.get_by_test_id('selection-limit')
        limit.fill('5')
        limit.blur()
    assert bodies[-1]['selection'] == {'filter': FILTER, 'limit': 5}
    assert bodies[-1]['dry_run'] is True

    with expect_handled(
        page,
        lambda r: (
            r.method == 'POST'
            and r.url.endswith('/crops/batch_exclude')
            and '"dry_run":false' in (r.post_data or '').replace(' ', '')
        ),
        timeout=ACTION_TIMEOUT_MS,
    ):
        page.get_by_role('button', name='Apply').click()
    assert bodies[-1] == {
        'selection': {'filter': FILTER, 'limit': 5},
        'reason': 'ignore',
        'dry_run': False,
    }

    # The served op_id reached the undo stack: Z undoes that operation, so each object gets back
    # the reason it had.
    page.get_by_role('button', name='Apply').wait_for(state='detached', timeout=ACTION_TIMEOUT_MS)
    with expect_handled(
        page,
        lambda r: r.method == 'POST' and r.url.endswith('/label_ops/op-ign-1/undo'),
        timeout=ACTION_TIMEOUT_MS,
    ):
        page.keyboard.press('z')
    assert undo_bodies == [{'dry_run': False}]


def test_label_all_matching_needs_a_class_and_z_undoes_by_op_id(stub, page, app_url):
    bodies: list[dict] = []
    undo_bodies: list[dict] = []

    def label_handler(request, _match):
        body = request.post_data_json or {}
        bodies.append(body)
        if body.get('dry_run'):
            return (200, {'dry_run': True, 'selected': 2})
        return (202, label_op_accepted('op-sel-1', 'job-op-sel-1'))

    stub.on('PUT', r'/crops/batch_label$', label_handler)
    stub.on(
        'GET',
        r'/jobs/job-op-sel-1$',
        job(
            'job-op-sel-1',
            result={'op_id': 'op-sel-1', 'updated': 2, 'conflicts': 0, 'complete': True},
        ),
    )
    stub_label_op_undo(stub, 'op-sel-1', restored=2, calls=undo_bodies)
    _setup(stub, page, app_url)

    page.get_by_test_id('matching-action-label').click()
    page.get_by_test_id('selection-count').wait_for(timeout=ACTION_TIMEOUT_MS)
    # No class yet: nothing was asked of the server and Apply is disabled.
    assert bodies == []
    assert page.get_by_role('button', name='Apply').is_disabled()

    with expect_handled(
        page,
        lambda r: r.method == 'PUT' and r.url.endswith('/crops/batch_label'),
        timeout=ACTION_TIMEOUT_MS,
    ):
        page.get_by_test_id('selection-class').select_option('2')
    assert bodies[-1] == {
        'selection': {'filter': FILTER},
        'class_id': 2,
        'validated': True,
        'dry_run': True,
    }
    page.wait_for_function(
        "() => !document.querySelector('[role=dialog] button.btn-primary')?.disabled",
        timeout=ACTION_TIMEOUT_MS,
    )
    with expect_handled(
        page,
        lambda r: r.method == 'PUT' and '"dry_run":false' in (r.post_data or '').replace(' ', ''),
        timeout=ACTION_TIMEOUT_MS,
    ):
        page.get_by_role('button', name='Apply').click()
    page.get_by_role('button', name='Apply').wait_for(state='detached', timeout=ACTION_TIMEOUT_MS)

    # The 202 is followed through GET /jobs/{id}; the dialog is gone before the job ends, and the
    # undo is recorded when it does (the toast says so), so Z undoes the recorded op by id only then.
    expect(page.get_by_text('Labeled 2.')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    with expect_handled(
        page,
        lambda r: r.method == 'POST' and r.url.endswith('/label_ops/op-sel-1/undo'),
        timeout=ACTION_TIMEOUT_MS,
    ):
        page.keyboard.press('z')
    assert undo_bodies == [{'dry_run': False}]


def test_a_served_refusal_is_shown_verbatim_and_nothing_is_written(stub, page, app_url):
    bodies: list[dict] = []

    def exclude_handler(request, _match):
        bodies.append(request.post_data_json or {})
        return (
            422,
            {
                'detail': {
                    'error': 'selection_too_large',
                    'message': 'matches more than 20000 items',
                }
            },
        )

    stub.on('POST', r'/crops/batch_exclude$', exclude_handler)
    _setup(stub, page, app_url)

    page.get_by_test_id('matching-action-exclude').click()
    err = page.get_by_test_id('selection-error')
    err.wait_for(timeout=ACTION_TIMEOUT_MS)
    assert 'matches more than 20000 items' in err.inner_text()
    assert page.get_by_role('button', name='Apply').is_disabled()
    assert all(b.get('dry_run') is True for b in bodies)
