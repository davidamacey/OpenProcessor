"""Views of the Backup page and of the maintenance screen, on `backup/backup_stub.py`: every state
of a target in the server's own words, the runs (partial and checked), the restore points and the
restore dialog with its confirm phrase, the kept-database banner with its undo and discard
questions, the empty, loading and failed page, and the maintenance screen for read-only and offline
with the journal step. `build()` is called by `states.all_views()`; it imports `states` at call time
because `states` imports this module.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    stub_mod = load('backup.backup_stub')
    wire = load('fixtures.wire')
    running = load('library.running_stub')
    url = stub_mod.URL
    timeout = states.STEP_TIMEOUT_MS
    card = '[data-testid=backup-target]'

    def served(**kw: Any) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            stub_mod.serve_backup(stub, **kw)

        return run

    def with_runs(runs: list[dict[str, Any]]) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            stub_mod.serve_backup(stub).runs[:] = runs

        return run

    def held(*, fail: bool) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            stub_mod.serve_backup(stub)
            running.hold_reads(
                stub,
                r'/backup$',
                fail=fail,
                detail='The backup page could not be read. Try again in a moment.',
            )

        return run

    def press(test_id: str, shows: str) -> Callable[[Any], None]:
        def run(page: Any) -> None:
            page.get_by_test_id(test_id).first.click()
            page.locator(shows).first.wait_for(state='visible', timeout=timeout)

        return run

    def open_runs(page: Any) -> None:
        page.get_by_text('Recent backups').click()
        page.locator('[data-testid=backup-run]').first.wait_for(state='visible', timeout=timeout)

    def open_settings(page: Any) -> None:
        page.get_by_text('Schedule and what is copied').click()
        page.locator('[data-testid=target-settings]').wait_for(state='visible', timeout=timeout)

    runs = [
        wire.backup_run(
            run_id='5c0e5a40-92d3-4b6f-8a1c-000000000001',
            status='partial',
            tone='warn',
            message='Backed up, but 3 files changed while it ran and were left for the next one.',
        ),
        wire.backup_run(
            run_id='5c0e5a40-92d3-4b6f-8a1c-000000000002',
            status='succeeded',
            tone='ok',
            message='Backed up and checked.',
            verified_at='2026-11-30T04:00:00Z',
        ),
    ]
    target_states = tuple(State(name, served(states=(name,)), card) for name in stub_mod.STATES)
    dialog = '[data-testid=restore-dialog]'
    kept = '[data-testid=kept-database]'
    kept_dialog = '[data-testid=kept-dialog]'
    page_states = (
        *target_states,
        State('settings-open', served(), card, open_settings),
        State('runs-partial-and-verified', with_runs(runs), card, open_runs),
        State('restore-points', served(n_points=3), '[data-testid=restore-point]'),
        State(
            'restore-points-none',
            served(n_points=0),
            '[data-testid=restore-points] [data-testid=empty-state]',
        ),
        State('restore-points-many', served(n_points=60), '[data-testid=restore-point]'),
        State(
            'restore-dialog',
            served(),
            '[data-testid=restore-point]',
            press('restore-open', dialog),
        ),
        State('kept-database', served(kept=True), kept),
        State('kept-undo', served(kept=True), kept, press('kept-undo', kept_dialog)),
        State('kept-discard', served(kept=True), kept, press('kept-discard', kept_dialog)),
        State('empty', served(states=()), '[data-testid=empty-state]'),
        State('loading', held(fail=False), '[data-testid=backup-loading]'),
        State('failed', held(fail=True), '[data-testid=error-state]', expects_failures=True),
    )

    since = '2026-11-30T03:12:00Z'
    read_only = wire.maintenance_state(
        'read_only', step=2, steps_total=11, since=since, **stub_mod.READ_ONLY_WORDS
    )
    offline = wire.maintenance_state(
        'offline', step=6, steps_total=11, since=since, **stub_mod.OFFLINE_WORDS
    )
    maintenance_states = (
        State(
            'maintenance-read-only',
            served(maintenance=read_only),
            '[data-testid=maintenance-banner]',
        ),
        State(
            'maintenance-offline',
            served(maintenance=offline),
            '[data-testid=maintenance-screen]',
            expects_failures=True,  # offline answers every read 503 on purpose; the screen is what shows
        ),
    )
    return [
        View('library-backup', url, page_states),
        View('library-backup-maintenance', url, maintenance_states),
    ]
