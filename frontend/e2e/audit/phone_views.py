"""Views of the Phones page and of the page the phone app opens, on `library/phones_stub.py`: the
phones with their state words, empty, loading and failed, the connect dialog with its code, the
forget question and its refusal, and the connect page full, refused, connected and opened without
the values the app should have sent. `build()` is called by `states.all_views()`; it imports
`states` at call time because `states` imports this module.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any


LOADING = '[role=status][aria-label=Loading]'
ERROR = '[data-testid=error-state]'
CHALLENGE = 'c' * 43
ASKED = (
    f'device_name=Anna%27s%20iPhone&platform=ios&challenge={CHALLENGE}&state=k3j9x&library=holiday'
)


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    phones = load('library.phones_stub')
    running = load('library.running_stub')
    url = load('library.stub_data').LIBRARY_URL
    timeout = states.STEP_TIMEOUT_MS

    def served(devices: list[dict[str, Any]] | None = None) -> Callable[[Any], None]:
        return lambda stub: phones.serve_phones(stub, devices)

    def held(*, fail: bool) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            phones.serve_phones(stub)
            running.hold_reads(stub, r'/library/phone/devices', fail=fail)

        return run

    def refuse_forget(stub: Any) -> None:
        phones.serve_phones(stub)
        stub.on(
            'DELETE',
            r'/library/phone/devices/[^/?]+$',
            (409, {'detail': 'This phone cannot be forgotten right now'}),
        )

    def open_connect(page: Any) -> None:
        page.get_by_test_id('phones-connect').click()
        page.locator('[data-testid=connect-qr]').wait_for(state='visible', timeout=timeout)

    def ask_forget(page: Any) -> None:
        page.get_by_test_id('phone-forget').first.click()
        page.get_by_role('dialog').first.wait_for(state='visible', timeout=timeout)

    def forget(page: Any) -> None:
        ask_forget(page)
        page.get_by_role('dialog').get_by_role('button', name='Forget phone').click()
        page.locator('[data-testid=forget-failure]').wait_for(state='visible', timeout=timeout)

    row = '[data-testid=phone-row]'
    phone_states = (
        State('full', served(), row),
        State('empty', served([]), '[data-testid=empty-state]'),
        State('loading', held(fail=False), '[data-testid=phones-loading]'),
        State('failed', held(fail=True), ERROR, expects_failures=True),
        State('connect-dialog', served(), row, open_connect),
        State('forget-dialog', served(), row, ask_forget),
        State('forget-refused', refuse_forget, row, forget, refusals=(409,)),
    )

    def refuse_connect(stub: Any) -> None:
        phones.serve_phones(stub)
        stub.on(
            'POST',
            r'/account/devices/connect$',
            (403, {'detail': 'Confirm it is you before connecting a phone'}),
        )

    def connect(page: Any, shows: str) -> None:
        page.get_by_test_id('connect-device').click()
        page.locator(shows).first.wait_for(state='visible', timeout=timeout)

    asked = '[data-testid=connect-device]'
    connect_states = (
        State('full', served(), asked),
        State('refused', refuse_connect, asked, lambda p: connect(p, ERROR), refusals=(403,)),
        State('connected', served(), asked, lambda p: connect(p, '[data-testid=connect-done]')),
    )
    open_from_the_app = (State('incomplete', served(), '[data-testid=empty-state]'),)

    return [
        View('library-phones', f'{url}/phones', phone_states),
        View('connect-phone', f'/connect/phone?{ASKED}', connect_states),
        View('connect-phone-incomplete', '/connect/phone?platform=ios', open_from_the_app),
    ]
