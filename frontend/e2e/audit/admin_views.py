"""Views of the administrator's users and audit log, on the stubs of `stubbed/test_admin_locked.py`
(`Users`, `Audit`): the list full, empty, loading and refused, every dialog and drawer a row opens
(add a person, the one-time setup link, delete with its counts, edit, sign out everywhere) and the
log full, empty, loading, failed and filtered by kind. `build()` is called by `states.all_views()`;
it imports `states` at call time because `states` imports this module.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any


LOADING = '[role=status][aria-label=Loading]'
ERROR = '[data-testid=error-state]'


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    admin = load('test_admin_locked')
    wire = load('fixtures.wire')
    running = load('library.running_stub')
    timeout = states.STEP_TIMEOUT_MS

    def users(stub: Any) -> None:
        admin.Users(stub)

    def no_users(stub: Any) -> None:
        stub.on('GET', r'/admin/users(\?|$)', wire.admin_users_page([]))

    def refused(stub: Any) -> None:
        stub.on(
            'GET',
            r'/admin/users(\?|$)',
            (
                403,
                {
                    'detail': {
                        'error': 'admin_required',
                        'message': 'Only an administrator can do that.',
                    }
                },
            ),
        )

    def held(serve: Callable[[Any], None], reads: str, *, fail: bool) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            serve(stub)
            running.hold_reads(stub, reads, fail=fail)

        return run

    def row_menu(page: Any, item: str) -> None:
        page.get_by_test_id('user-u2').get_by_test_id('user-more').click()
        page.get_by_test_id(item).click()

    def shows(page: Any, selector: str) -> None:
        page.locator(selector).first.wait_for(state='visible', timeout=timeout)

    def add_dialog(page: Any) -> None:
        page.get_by_test_id('user-add').click()
        page.get_by_role('dialog', name='Add a user').wait_for(state='visible', timeout=timeout)

    def add_a_user(page: Any) -> None:
        add_dialog(page)
        dialog = page.get_by_role('dialog', name='Add a user')
        dialog.get_by_label('Name').fill('Cleo')
        dialog.get_by_label('Email').fill('cleo@example.test')
        dialog.get_by_label('Space in GB').fill('100')
        dialog.get_by_role('button', name='Add user').click()
        page.get_by_role('dialog', name='Setup link for Cleo').wait_for(
            state='visible', timeout=timeout
        )

    def delete_ask(page: Any) -> None:
        row_menu(page, 'user-delete')
        shows(page, '[data-testid=delete-counts]')

    def edit(page: Any) -> None:
        page.get_by_test_id('user-u2').get_by_test_id('user-edit').click()
        shows(page, '[data-testid=drawer] [data-testid=user-root-work]')

    def end_sessions(page: Any) -> None:
        edit(page)
        page.get_by_test_id('user-sessions-end').click()
        page.get_by_role('dialog', name='Sign Ben out everywhere').wait_for(
            state='visible', timeout=timeout
        )

    ben = '[data-testid=user-u2]'
    user_states = (
        State('full', users, ben),
        State('empty', no_users, '[data-testid=empty-state]'),
        State('loading', held(users, r'/admin/users(\?|$)', fail=False), LOADING),
        State('failed', refused, '[data-testid=error-state-message]', expects_failures=True),
        State('add-dialog', users, ben, add_dialog),
        State('setup-link-shown', users, ben, add_a_user),
        State('delete-ask', users, ben, delete_ask),
        State('edit-drawer', users, ben, edit),
        State('end-sessions', users, ben, end_sessions),
    )

    def audit(stub: Any) -> None:
        admin.Audit(stub)

    def no_events(stub: Any) -> None:
        audit(stub)
        stub.on('GET', r'/admin/audit(\?|$)', wire.audit_page([], kind_options=admin.Audit.KINDS))

    def only_failed_sign_ins(page: Any) -> None:
        page.get_by_test_id('audit-kind').select_option('sign_in_failed')
        page.locator('[data-testid=audit-e1]').wait_for(state='detached', timeout=timeout)

    first = '[data-testid=audit-e1]'
    audit_states = (
        State('full', audit, first),
        State('empty', no_events, '[data-testid=empty-state]'),
        State('filtered', audit, first, only_failed_sign_ins),
        State('loading', held(audit, r'/admin/audit(\?|$)', fail=False), LOADING),
        State(
            'failed', held(audit, r'/admin/audit(\?|$)', fail=True), ERROR, expects_failures=True
        ),
    )

    return [
        View('admin-users', '/admin/users', user_states),
        View('admin-audit', '/admin/audit', audit_states),
    ]
