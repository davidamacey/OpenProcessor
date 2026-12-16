"""The auto-label loop panel on /clusters: it is absent without the backend
routes, shows the served dry run before a start, and follows a live loop."""

from __future__ import annotations

from fixtures.contract import auto_label_job
from harness.constants import ACTION_TIMEOUT_MS
from harness.vlm_menu import ACTIVE_VLM
from playwright.sync_api import expect
from test_cluster_discard import CLASSES, CLUSTERS, crop


REQUEST = {
    'scope': {'cluster_uids': None, 'min_root_size': 40},
    'vlm': None,
    'prompt_pack': None,
    'acknowledge_external': False,
    'seed': 0,
    'gate': {'theta': 0.9, 'alpha': 0.05, 'max_dissent': 1},
    'recursion': {'max_depth': 3, 'branching': 4, 'min_node_size': 40},
    'budget': {'max_vlm_crops': 2000, 'max_vlm_requests': None, 'max_wall_s': None},
    'audit': {
        'vlm': None,
        'acknowledge_external': False,
        'rate': 0.01,
        'min_per_batch': 30,
        'max_crops': 500,
        'floor': 0.85,
        'on_fail': 'pause',
    },
    'on_budget': 'pause',
    'vlm_concurrency': 16,
    'node_concurrency': 8,
    'dry_run': False,
}

PLAN = {
    'roots': 12,
    'eligible_items': 3400,
    'required_sample_table': [{'n_members': 300, 'required_by_dissent': [32, 49]}],
    'estimated_vlm_crops_root_level': 380,
    'estimated_vlm_requests_root_level': 95,
    'fits_budget': True,
}

POOL = {
    'max_crops': 2000,
    'max_requests': 600,
    'crops_spent': 500,
    'crops_reserved': 8,
    'requests_spent': 130,
    'requests_reserved': 2,
}


def loop_control(status: str) -> dict:
    """The served control block: what the buttons offer is decided by the server."""
    live = status in {'queued', 'running'}
    return {
        'state': status,
        'can_pause': live,
        'can_resume': status == 'paused',
        'can_cancel': live or status in {'paused', 'pausing'},
        'can_edit_budget': live or status == 'paused',
        'can_rollback': status in {'completed', 'completed_with_errors', 'cancelled'},
        'resume_blocked_reason': None,
    }


def loop_state(status: str, *, dry_run: bool = False) -> dict:
    started = not dry_run
    return {
        'control': loop_control(status) if started else None,
        'loop_id': 'loop_abc123' if started else None,
        'status': status,
        'stop_reason': None,
        'pause_reason': None,
        'created_at': '2026-10-29T10:00:00+00:00',
        'started_at': '2026-10-29T10:00:05+00:00' if started else None,
        'finished_at': None,
        'updated_at': None,
        'error': None,
        'request': {**REQUEST, 'dry_run': dry_run},
        'pinned': {
            'vlm': {'name': 'local_vlm', 'revision': 3, 'model': 'qwen3-vl-4b'},
            'prompt_pack': {'name': 'default', 'revision': 1},
            'audit_vlm': None,
        },
        'plan': PLAN,
        'partition': None,
        'budget': {'vlm': POOL, 'audit': None, 'wall_s': 75} if started else None,
        'levels': [
            {
                'level': 0,
                'nodes': 12,
                'passed': 7,
                'split': 5,
                'review_leaf': 0,
                'review_small': 0,
                'stale': 0,
                'unvisited': 0,
                'items_propagated': 2100,
                'items_direct': 224,
                'crops_spent': 400,
            }
        ]
        if started
        else [],
        'totals': {
            'items_propagated': 2100,
            'items_direct': 224,
            'clusters_left_for_review': 1,
            'items_left_for_review': 90,
            'skipped': {'dissent': 0, 'drifted': 3, 'locked': 12},
        }
        if started
        else None,
        'audit': {
            'status': 'off',
            'sampled': 0,
            'agreed': 0,
            'agreement': None,
            'lower_bound': None,
            'crops_spent': 0,
        }
        if started
        else None,
    }


NODE = {
    'path': 'r1',
    'level': 0,
    'parent': None,
    'n': 300,
    'sampled': 33,
    'answered': 33,
    'decision': 'pass',
    'reason': None,
    'class_name': 'widget_a',
    'agree': 33,
    'bound': 0.913,
    'distribution': [{'class_name': 'widget_a', 'votes': 33}],
    'new_class_proposals': [],
    'items_propagated': 267,
}


PENDING = {'verify': 12, 'blind_audit': 30}

METRICS = {
    'items_labeled': 2324,
    'labels_per_hour': 1840.0,
    'vlm_crops_per_labeled_item': 0.17,
    'audit_agreement': None,
    'precision_vs_human': {
        'n': 40,
        'agreed': 38,
        'estimate': 0.95,
        'wilson_low': 0.835,
        'wilson_high': 0.986,
    },
    'review_minutes_per_100_labels': None,
    'reviewed_items': 60,
}


def serve_clusters_page(stub) -> None:
    stub.on('GET', r'/pipeline/auto_label/status', auto_label_job())
    stub.on('GET', r'/vlm/endpoints/active(\?|$)', ACTIVE_VLM)
    stub.on('GET', r'(?<!/stats)/classes(\?|$)', {'classes': CLASSES})
    stub.on('GET', r'/clusters(\?|$)', CLUSTERS)
    stub.on(
        'GET',
        r'/crops(\?|$)',
        {'total': 3, 'next_cursor': None, 'limit': 60, 'crops': [crop(i) for i in range(3)]},
    )


def serve_loop(stub, status: str) -> None:
    serve_clusters_page(stub)
    stub.on('GET', r'/assist/loops(\?|$)', {'loops': [loop_state(status)]})
    stub.on('GET', r'/assist/loops/loop_abc123$', loop_state(status))
    stub.on('GET', r'/assist/loops/loop_abc123/nodes(\?|$)', {'nodes': [NODE], 'next_cursor': None})
    stub.on(
        'GET',
        r'/assist/loops/loop_abc123/nodes/r1/members(\?|$)',
        {'crop_ids': ['c1', 'c2'], 'next_cursor': None},
    )
    stub.on('GET', r'/crops/[^/]+/thumbnail', (200, b'', 'image/png'))
    stub.on('GET', r'/assist/loops/loop_abc123/metrics$', METRICS)
    stub.on(
        'GET',
        r'/assist/loops/loop_abc123/review(\?|$)',
        {'queue': 'verify', 'items': [], 'next_cursor': None, 'pending': PENDING},
    )


def serve_plan_form(stub) -> None:
    serve_clusters_page(stub)
    stub.on('POST', r'/assist/loops$', loop_state('dry_run', dry_run=True))


def open_panel(page) -> None:
    menu = page.get_by_test_id('vlm-menu-toggle')
    expect(menu).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    if menu.get_attribute('aria-expanded') != 'true':
        menu.click()
    toggle = page.get_by_test_id('loop-panel-toggle')
    expect(toggle).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    if toggle.get_attribute('aria-expanded') != 'true':
        toggle.click()


def show_finished_loop(page) -> None:
    open_panel(page)
    expect(page.get_by_test_id('loop-run')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    page.get_by_test_id('loop-node-toggle').first.click()
    expect(page.get_by_test_id('loop-node-detail')).to_be_visible(timeout=ACTION_TIMEOUT_MS)


def show_plan_form(page) -> None:
    open_panel(page)
    expect(page.get_by_test_id('loop-plan-roots')).to_have_text('12', timeout=ACTION_TIMEOUT_MS)


def test_panel_is_collapsed_until_opened_and_shows_the_served_plan(stub, page, app_url):
    serve_plan_form(stub)
    page.goto(f'{app_url}/p/default/workspace?view=clusters')
    toggle = page.get_by_test_id('loop-panel-toggle')
    expect(toggle).to_have_attribute('aria-expanded', 'false', timeout=ACTION_TIMEOUT_MS)
    show_plan_form(page)
    expect(page.get_by_test_id('loop-plan-items')).to_contain_text('3,400')
    expect(page.get_by_test_id('loop-start')).to_be_visible()


def test_finished_loop_shows_totals_and_node_members(stub, page, app_url):
    serve_loop(stub, 'completed')
    page.goto(f'{app_url}/p/default/workspace?view=clusters')
    show_finished_loop(page)
    expect(page.get_by_test_id('loop-propagated')).to_contain_text('2,100')
    expect(page.get_by_test_id('loop-members-count')).to_contain_text('2 member ids loaded')


def test_running_loop_offers_what_the_served_control_block_allows(stub, page, app_url):
    serve_loop(stub, 'running')
    pause_calls: list[str] = []

    def pause(_request, match):
        pause_calls.append(match.string)
        return loop_state('running')

    stub.on('POST', r'/assist/loops/loop_abc123/pause$', pause)
    page.goto(f'{app_url}/p/default/workspace?view=clusters')
    open_panel(page)
    expect(page.get_by_test_id('loop-pause')).to_be_visible(timeout=ACTION_TIMEOUT_MS)
    expect(page.get_by_test_id('loop-cancel')).to_be_visible()
    expect(page.get_by_test_id('loop-resume')).to_have_count(0)
    expect(page.get_by_test_id('loop-rollback-all')).to_be_disabled()
    expect(page.get_by_test_id('loop-rollback')).to_contain_text('Not available for this loop now.')
    with page.expect_response(
        lambda r: r.request.method == 'POST' and r.url.endswith('/pause'), timeout=ACTION_TIMEOUT_MS
    ):
        page.get_by_test_id('loop-pause').click()
    assert len(pause_calls) == 1
