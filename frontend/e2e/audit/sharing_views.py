"""Views of the links and partners page, on `sharing/sharing_stub.py`: the links and the partners
full, empty, loading and failed (each list on its own read), the question before a link gets a new
address and the address shown once, stopping a link, adding a partner and stopping one.
`build()` is called by `states.all_views()`; it imports `states` at call time because `states`
imports this module.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any


ERROR = '[data-testid=error-state]'


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    sharing = load('sharing.sharing_stub')
    running = load('library.running_stub')
    url = load('library.stub_data').LIBRARY_URL
    timeout = states.STEP_TIMEOUT_MS

    def served(*, links: bool = True, partners: bool = True) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            data = sharing.serve_sharing(stub)
            if not links:
                data.links.clear()
            if not partners:
                data.partners.clear()

        return run

    def held(reads: str, *, fail: bool) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            sharing.serve_sharing(stub)
            running.hold_reads(stub, reads, fail=fail)

        return run

    def dialog(name: str) -> Callable[[Any], None]:
        return lambda page: page.get_by_role('dialog', name=name).wait_for(
            state='visible', timeout=timeout
        )

    def link_act(item: str, then: Callable[[Any], None]) -> Callable[[Any], None]:
        def run(page: Any) -> None:
            page.get_by_test_id('link-menu').first.click()
            page.get_by_role('menuitem', name=item).click()
            then(page)

        return run

    def new_address_shown(page: Any) -> None:
        page.get_by_role('dialog', name='Make a new address?').get_by_role(
            'button', name='Make a new address'
        ).click()
        page.locator('[data-testid=link-rotated-dialog]').wait_for(state='visible', timeout=timeout)

    def add_partner(page: Any) -> None:
        page.get_by_test_id('partner-add').click()
        page.locator('[data-testid=partner-form]').wait_for(state='visible', timeout=timeout)

    def stop_partner(page: Any) -> None:
        page.get_by_test_id('partner-revoke').first.click()
        dialog('Stop sharing the library?')(page)

    link = '[data-testid=link-row]'
    partner = '[data-testid=partner-row]'
    sharing_states = (
        State('full', served(), link),
        State('empty', served(links=False, partners=False), '[data-testid=links-to-albums]'),
        State('loading', held(r'/library/shares/links', fail=False), '[data-testid=links-loading]'),
        State('failed', held(r'/library/shares/links', fail=True), ERROR, expects_failures=True),
        State(
            'partners-loading',
            held(r'/library/partners', fail=False),
            '[data-testid=partners-loading]',
        ),
        State(
            'partners-failed',
            held(r'/library/partners', fail=True),
            ERROR,
            expects_failures=True,
        ),
        State(
            'new-address-dialog',
            served(),
            link,
            link_act('Make a new address', dialog('Make a new address?')),
        ),
        State(
            'new-address-shown',
            served(),
            link,
            link_act('Make a new address', new_address_shown),
        ),
        State(
            'stop-link-dialog',
            served(),
            link,
            link_act('Stop this link', dialog('Stop this link?')),
        ),
        State('add-partner', served(), partner, add_partner),
        State('stop-partner', served(), partner, stop_partner),
    )
    return [View('library-sharing', f'{url}/sharing', sharing_states)]
