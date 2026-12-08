"""The audit's views of the Backup page and the maintenance screen: every state of a target, the
runs, the restore dialog, the kept-database banner, the maintenance screen and the empty, loading
and failed page exist, and each state serves its own marker. No app: the real stub answers on a
fixture origin."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

from audit_support import SITE, serve_site


sys.path.insert(0, str(Path(__file__).resolve().parent))
states = importlib.import_module('states')

TARGET_STATES = {
    'never_run',
    'ok',
    'overdue',
    'not_verified',
    'failing',
    'wrong_password',
    'target_missing',
}
PAGE_STATES = TARGET_STATES | {
    'runs-partial-and-verified',
    'restore-points',
    'restore-points-none',
    'restore-points-many',
    'restore-dialog',
    'kept-database',
    'kept-undo',
    'kept-discard',
    'empty',
    'loading',
    'failed',
}


def view(view_id: str):
    return {v.id: v for v in states.all_views()}[view_id]


def served_read(page, view_id: str, state: str, path: str) -> tuple[int, dict]:
    serve_site(page, {'/': '<main>fixture</main>'})
    page.goto(f'{SITE}/')
    stub = states.load('harness.stub').Stub(page)
    view(view_id).state(state).serve(stub)
    status, body = page.evaluate(
        'async (p) => { const r = await fetch(p); return [r.status, await r.text()]; }',
        f'{stub.api_prefix}{path}',
    )
    return status, json.loads(body)


def test_the_backup_page_has_every_state():
    assert {s.name for s in view('library-backup').states} >= PAGE_STATES


def test_the_backup_route_is_covered():
    assert '/p/[project]/library/backup' not in states.uncovered_routes(states.all_views())


def test_maintenance_has_read_only_and_offline():
    names = {s.name for s in view('library-backup-maintenance').states}
    assert names == {'maintenance-read-only', 'maintenance-offline'}


def test_a_target_state_serves_its_own_sentence(page):
    status, body = served_read(page, 'library-backup', 'wrong_password', '/backup')
    assert status == 200
    assert body['targets'][0]['state'] == 'wrong_password'


def test_the_kept_database_state_serves_the_banner(page):
    _, body = served_read(page, 'library-backup', 'kept-database', '/backup')
    assert body['kept_database'] is not None


def test_the_empty_state_serves_no_target(page):
    _, body = served_read(page, 'library-backup', 'empty', '/backup')
    assert body['targets'] == []


def test_the_runs_state_serves_a_partial_and_a_checked_run(page):
    _, body = served_read(
        page, 'library-backup', 'runs-partial-and-verified', '/backup/targets/x/runs'
    )
    assert {r['status'] for r in body['runs']} == {'partial', 'succeeded'}


def test_the_offline_state_refuses_the_overview_and_serves_the_step(page):
    _, body = served_read(page, 'library-backup-maintenance', 'maintenance-offline', '/maintenance')
    assert (body['level'], body['step'], body['steps_total']) == ('offline', 6, 11)


def _points(page, state: str) -> dict:
    return served_read(page, 'library-backup', state, '/backup/targets/x/restore_points')[1]


def test_a_place_that_never_ran_lists_no_restore_point_and_no_run(page):
    assert _points(page, 'never_run')['points'] == []
    _, runs = served_read(page, 'library-backup', 'never_run', '/backup/targets/x/runs')
    assert runs['runs'] == []


def test_a_place_never_checked_shows_no_checked_copy(page):
    served = _points(page, 'not_verified')
    assert served['points']
    assert not any(p['verified'] or p['verified_at'] for p in served['points'])
    _, overview = served_read(page, 'library-backup', 'not_verified', '/backup')
    assert overview['targets'][0]['last_verified_at'] is None


def test_the_last_check_is_not_later_than_the_last_backup(page):
    _, overview = served_read(page, 'library-backup', 'ok', '/backup')
    target = overview['targets'][0]
    assert target['last_verified_at'] <= target['last_success_at']


def test_restore_points_are_titled_by_the_date_of_their_copy(page):
    points = _points(page, 'ok')['points']
    assert points[0]['label'] == 'Monday 30 November 2026, 03:09'
    assert all(p['confirm_phrase'] == 'restore' for p in points)
    assert not any('Day' in p['label'] for p in points)


def test_a_state_with_no_restore_point_and_one_with_many_exist(page):
    assert _points(page, 'restore-points-none')['points'] == []
    many = _points(page, 'restore-points-many')
    assert many['total'] >= 50
    assert many['next_cursor'] is not None


def test_a_target_serves_the_tone_of_its_state(page):
    _, overview = served_read(page, 'library-backup', 'failing', '/backup')
    assert overview['targets'][0]['tone'] == 'bad'


def test_a_place_that_cannot_be_read_serves_why_its_copies_cannot_be_used(page):
    for state in ('never_run', 'target_missing', 'wrong_password'):
        _, overview = served_read(page, 'library-backup', state, '/backup')
        assert overview['targets'][0]['copies_unavailable'], state
    _, overview = served_read(page, 'library-backup', 'ok', '/backup')
    assert overview['targets'][0]['copies_unavailable'] is None


def test_a_state_that_went_wrong_offers_the_runs_and_not_verified_asks_for_a_check(page):
    for state in ('failing', 'target_missing', 'target_full', 'wrong_password'):
        _, overview = served_read(page, 'library-backup', state, '/backup')
        assert overview['targets'][0]['see_runs_label'], state
    _, overview = served_read(page, 'library-backup', 'not_verified', '/backup')
    assert overview['targets'][0]['primary_act'] == 'check'
    assert overview['targets'][0]['see_runs_label'] is None
