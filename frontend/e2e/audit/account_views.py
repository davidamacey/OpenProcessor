"""Views of sign-in, the setup link and the account tabs, on the stubs of
`stubbed/test_signin_account.py` (the session, the sessions, the keys, the setup link): sign-in with
its ways off, its server not set up and a refused attempt, the setup link full, used, expired,
loading and failed, and each account tab full, empty, loading and failed with the dialogs it opens
(sign out a session and the fresh proof, create and revoke a key, set a PIN) and the signed-out
visit. `build()` is called by `states.all_views()`; it imports `states` at call time because
`states` imports this module.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any


SETUP_TOKEN = 'tok-abc'
LOADING = '[role=status][aria-label=Loading]'
ERROR = '[data-testid=error-state]'


def build() -> list[Any]:
    states = importlib.import_module('states')
    State, View, load = states.State, states.View, states.load
    signin = load('test_signin_account')
    wire = load('fixtures.wire')
    running = load('library.running_stub')
    timeout = states.STEP_TIMEOUT_MS

    def held(serve: Callable[[Any], None], reads: str, *, fail: bool) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            serve(stub)
            running.hold_reads(stub, reads, fail=fail)

        return run

    def held_states(serve: Callable[[Any], None], reads: str) -> tuple[Any, ...]:
        return (
            State('loading', held(serve, reads, fail=False), LOADING),
            State('failed', held(serve, reads, fail=True), ERROR, expects_failures=True),
        )

    def shown(selector: str) -> Callable[[Any], None]:
        return lambda page: page.locator(selector).first.wait_for(state='visible', timeout=timeout)

    # -- sign-in and the setup link ----------------------------------------------------------

    def sign_in_page(status: dict[str, Any] | None = None) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            signin.SignedIn(stub)
            stub.on('GET', r'/auth/status$', status or wire.auth_status())

        return run

    methods_off = wire.auth_status(
        methods=wire.auth_methods(
            password={
                'offered': False,
                'reason': 'Open this server over HTTPS to sign in with a password.',
            },
            oidc={'offered': False, 'reason': 'No provider is set up on this server.'},
        )
    )
    not_set_up = wire.auth_status(
        setup_required=True,
        setup_message='This server has no account yet. Run "openprocessor owner-link" on it.',
    )

    def too_many(stub: Any) -> None:
        sign_in_page()(stub)
        stub.on(
            'POST',
            r'/auth/login$',
            (
                429,
                {
                    'detail': {
                        'error': 'too_many_attempts',
                        'message': 'Too many attempts. Try again in 60 seconds.',
                    }
                },
            ),
        )

    def try_a_password(page: Any) -> None:
        page.get_by_label('Email').fill('sam@example.test')
        page.get_by_label('Password', exact=True).fill('not the password')
        page.get_by_role('button', name='Sign in', exact=True).click()
        page.locator('[data-testid=signin-error]').wait_for(state='visible', timeout=timeout)

    submit = '[data-testid=signin-submit]'
    login_states = (
        State('full', sign_in_page(), submit),
        State('methods-off', sign_in_page(methods_off), '[data-testid=signin-password-reason]'),
        State('setup-required', sign_in_page(not_set_up), '[data-testid=setup-required]'),
        State('refused', too_many, submit, try_a_password, refusals=(429,)),
        *held_states(sign_in_page(), r'/auth/status$'),
    )

    def setup_link(**refusal: str) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            sign_in_page()(stub)
            if refusal:
                stub.on(
                    'GET',
                    rf'/auth/setup/{SETUP_TOKEN}$',
                    (
                        410,
                        {'detail': {'error': 'setup_link_invalid', 'message': refusal['said']}},
                    ),
                )
            else:
                stub.on('GET', rf'/auth/setup/{SETUP_TOKEN}$', signin._setup_info())

        return run

    refused = '[data-testid=setup-link-refused]'
    setup_states = (
        State('full', setup_link(), '#setup-password'),
        State(
            'link-used',
            setup_link(said='This link has already been used.'),
            refused,
            refusals=(410,),
        ),
        State(
            'link-expired',
            setup_link(said='This link has expired. Ask for a new one.'),
            refused,
            refusals=(410,),
        ),
        *held_states(setup_link(), r'/auth/setup/'),
    )

    # -- the account tabs --------------------------------------------------------------------

    def person(**user: Any) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            signin.SignedIn(stub, signed_in=True)
            stub.on('GET', r'/account$', signin._account(user=user))
            stub.on('GET', r'/account/usage$', wire.usage_view())
            stub.on('GET', r'/auth/status$', wire.auth_status())

        return run

    def with_(serve: Callable[[Any], None], add: Callable[[Any], Any]) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            serve(stub)
            add(stub)

        return run

    def passkeys(stub: Any) -> None:
        stub.on(
            'GET',
            r'/account/passkeys(\?|$)',
            {
                'passkeys': [wire.library_model('PasskeyView', passkey_id='p1', name='Laptop')],
                'next_cursor': None,
            },
        )

    def signed_out(stub: Any) -> None:
        signin.SignedIn(stub)
        stub.on('GET', r'/auth/status$', wire.auth_status())

    account_states = (
        State('full', person(), '[data-testid=profile-form]'),
        State('signed-out', signed_out, submit, refusals=(401,)),
        *held_states(person(), r'/account$'),
    )
    sign_in_tab = with_(person(), passkeys)
    sign_in_states = (
        State('full', sign_in_tab, '[data-testid=passkey-p1]'),
        *held_states(sign_in_tab, r'/account/passkeys'),
    )

    def sessions(stub: Any) -> None:
        person()(stub)
        signin.Sessions(stub)

    def press_sign_out(page: Any) -> None:
        page.get_by_test_id('session-phone').get_by_role('button', name='Sign out').click()
        page.get_by_role('dialog').first.wait_for(state='visible', timeout=timeout)

    def confirm_sign_out(page: Any) -> None:
        press_sign_out(page)
        page.get_by_role('dialog').get_by_role('button', name='Sign out', exact=True).click()
        page.get_by_role('dialog', name='Confirm it is you').wait_for(
            state='visible', timeout=timeout
        )

    phone_row = '[data-testid=session-phone]'
    session_states = (
        State('full', sessions, phone_row),
        State('sign-out-dialog', sessions, phone_row, press_sign_out, refusals=(403,)),
        State('step-up-dialog', sessions, phone_row, confirm_sign_out, refusals=(403,)),
        *held_states(person(), r'/account/sessions'),
    )

    def keys(stub: Any) -> None:
        person()(stub)
        signin.Keys(stub)

    def no_keys(stub: Any) -> None:
        person()(stub)
        stub.on(
            'GET',
            r'/account/api_keys(\?|$)',
            wire.library_model('ApiKeyPage', keys=[], scope_options=[], library_options=[]),
        )

    def open_create(page: Any) -> None:
        page.get_by_role('button', name='Create a key').click()
        page.get_by_role('dialog', name='Create an API key').wait_for(
            state='visible', timeout=timeout
        )

    def create_key(page: Any) -> None:
        open_create(page)
        dialog = page.get_by_role('dialog', name='Create an API key')
        dialog.get_by_label('Name').fill('Phone uploader')
        dialog.get_by_label('Upload photos').check()
        dialog.get_by_test_id('api-key-library').select_option('lib-1')
        dialog.get_by_role('button', name='Create key').click()
        page.get_by_role('dialog', name='Your new API key').wait_for(
            state='visible', timeout=timeout
        )

    def revoke_key(page: Any) -> None:
        page.get_by_test_id('api-key-k1').get_by_role('button', name='Revoke').click()
        page.get_by_role('dialog').first.wait_for(state='visible', timeout=timeout)

    key_row = '[data-testid=api-key-k1]'
    key_states = (
        State('full', keys, key_row),
        State('empty', no_keys, '[data-testid=empty-state]'),
        State('create-dialog', keys, key_row, open_create),
        State('secret-shown', keys, key_row, create_key),
        State('revoke-dialog', keys, key_row, revoke_key),
        *held_states(person(), r'/account/api_keys'),
    )

    pin = '[data-testid=pin-status]'

    def set_pin(page: Any) -> None:
        page.get_by_role('button', name='Set a PIN').click()
        page.get_by_role('dialog', name='Set a PIN').wait_for(state='visible', timeout=timeout)

    locked_states = (
        State('no-pin', person(has_pin=False), pin),
        State('pin-set', person(has_pin=True), pin),
        State('set-pin-dialog', person(has_pin=False), pin, set_pin),
    )

    def event(i: int, **over: Any) -> dict[str, Any]:
        return wire.library_model(
            'AuditEventView',
            **{'event_id': f'e{i}', 'summary': f'You signed in with a password ({i}).', **over},
        )

    def activity(events: list[dict[str, Any]]) -> Callable[[Any], None]:
        def run(stub: Any) -> None:
            person()(stub)
            stub.on(
                'GET',
                r'/account/activity(\?|$)',
                {'events': events, 'next_cursor': None},
            )

        return run

    refused_event = event(
        2, outcome='refused', outcome_label='Refused', summary='A sign-in was refused.'
    )
    activity_states = (
        State('full', activity([event(1), refused_event]), '[data-testid=activity-e2]'),
        State('empty', activity([]), '[data-testid=empty-state]'),
        *held_states(person(), r'/account/activity'),
    )

    return [
        View('login', '/login?return_to=%2Faccount', login_states),
        View('setup', f'/setup/{SETUP_TOKEN}', setup_states),
        View('account', '/account', account_states),
        View('account-sign-in', '/account?tab=sign-in', sign_in_states),
        View('account-sessions', '/account?tab=sessions', session_states),
        View('account-api-keys', '/account?tab=api-keys', key_states),
        View('account-locked-folder', '/account?tab=locked-folder', locked_states),
        View('account-activity', '/account?tab=activity', activity_states),
    ]
