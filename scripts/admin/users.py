"""``python -m scripts.admin.users``: manage people on the server's terminal.

Run inside the API image (the database is reachable there, the host has no credentials);
``./openprocessor user <command>`` wires that. Every command goes through the product's own services
(``setup_links``, ``admin``), so each writes its audit row with the system actor and keeps the owner protected.

* ``setup-link``: the install owner's link, the only way to the owner's first one (a fresh install has an owner
  row that is waiting to set up, and no one to ask an administrator). An owner who has set up gets no link and
  is pointed to ``reset-link``.
* ``reset-link EMAIL``: a new link for any person, the owner included, who has lost their way to sign in.

Both go through ``src.services.accounts.setup_links``, which makes the link, ends the person's earlier unused
ones and writes the audit row. The link is shown once and never stored; it is valid for 72 hours.

* ``list [--state STATE]``: every person, newest first.
* ``disable EMAIL`` / ``enable EMAIL``: stop or restore a person's way in (disabling ends their sessions and keys).
* ``sessions-revoke EMAIL``: end every session of a person without disabling them.
* ``password-sign-in on|off``: the escape hatch for an administrator who locked everyone out. It needs the database
  only. ``on`` turns password sign-in back on; ``off`` meets the same check as the settings screen (a single
  sign-on provider that answers).

EMAIL is the whole address, in any case. The install owner cannot be disabled or have sessions ended here
(``owner_protected``): that is what keeps the owner from being locked out; ``setup-link`` and ``reset-link`` are
the owner's way back.

Exit status 0 when it worked, 1 when there is no such person or the service refused, 2 for a bad argument.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from src.config.accounts import is_loopback_address
from src.config.curation_accessors import base_curation_config
from src.config.env import env_optional_str
from src.config.phone import PUBLIC_URL_VAR, PhoneSettings
from src.db.engine import run_with_engine
from src.db.repos.config_base import RevisionConflictError
from src.domain.access import USER_STATES
from src.domain.account_words import ACCOUNT_REFUSALS
from src.services.accounts import AccountRefusalError, admin, audit, setup_links
from src.services.projects.script_binding import bind_script_actor
from src.services.server_settings import sign_in_guard


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

EXIT_REFUSED = 1
PAGE = 100


def setup_base_url(*, web_app: bool) -> str | None:
    """Where this install serves the setup page: ``OP_PUBLIC_URL``, else its own Cropwright on loopback.

    An install without the web app and without a public address serves no setup page; naming Cropwright's
    default port there would point at another install, so it has no address (``None``).
    """
    if not web_app and env_optional_str(PUBLIC_URL_VAR) is None:
        return None
    return PhoneSettings.from_env().server_url.rstrip('/')


def _refused(exc: AccountRefusalError, what: str) -> int:
    print(f'{what}: {ACCOUNT_REFUSALS[exc.code]} ({exc.code})', file=sys.stderr)
    return EXIT_REFUSED


def _api_redeem_steps(api_url: str, token: str) -> list[str]:
    """What to run to redeem ``token`` against the install's own API when no page serves the link.

    The setup routes are public (``GET`` and ``POST {api_prefix}/auth/setup/{token}``, ``/password``); the
    cross-site rule wants the API's own origin on a non-browser POST (``src/core/csrf.py``).
    """
    api = api_url.rstrip('/')
    route = f'{api}{base_curation_config().api_prefix.rstrip("/")}/auth/setup/{token}'
    body = '{"password": "CHOOSE_A_PASSWORD", "email": "you@example.test", "display_name": "Owner"}'
    beyond_here = not is_loopback_address(urlsplit(api).hostname or '')
    notes = (
        [
            (
                'The API is published beyond this computer and takes a password only over https, so these '
                'calls are refused until an https front is in front of it or OP_PUBLIC_URL names an https '
                'address.'
            )
        ]
        if beyond_here
        else []
    )
    return [
        'This install has no web app and no OP_PUBLIC_URL, so no page opens this link. The token is',
        f'  {token}',
        f"and it is redeemed at this install's own API ({api}) from this computer:",
        f"  curl -sS '{route}'",
        '    (shows who the link is for and the shortest password)',
        f"  curl -sS -X POST '{route}/password' -H 'Origin: {api}' \\",
        f"       -H 'Content-Type: application/json' --data '{body}'",
        '    (chooses the password; the owner gives an email too; the answer signs the owner in)',
        *notes,
        (
            'To get the page instead, add the web app (./setup-openprocessor.sh --tiers <your tiers>,'
            'cropwright) or set OP_PUBLIC_URL in .env to the address that serves it and restart the api '
            '(INSTALLATION.md, Sign-in, HTTPS and single sign-on).'
        ),
    ]


async def make_link(email: str | None, *, web_app: bool = True, api_url: str | None = None) -> int:
    base = setup_base_url(web_app=web_app)
    if base is None and api_url is None:
        print(
            'no link made: this install has no web app (cropwright tier) and no OP_PUBLIC_URL, and no API '
            'address was given (--api-url), so nothing can say where to redeem it. Run it as '
            './openprocessor user setup-link, which knows this install, or add the web app or set '
            'OP_PUBLIC_URL.',
            file=sys.stderr,
        )
        return EXIT_REFUSED
    try:
        made = await setup_links.issue_from_terminal(email)
    except setup_links.OwnerAlreadySetUpError:
        print(
            'no link made: the install owner has already set up. Lost the password or passkey? '
            'Make a new link for their email: ./openprocessor user reset-link EMAIL',
            file=sys.stderr,
        )
        return EXIT_REFUSED
    except AccountRefusalError as exc:
        return _refused(exc, 'no link made')
    if made is None:
        who = 'the install owner' if email is None else f'a person with the email {email}'
        print(f'no link made: there is no account for {who}.', file=sys.stderr)
        return EXIT_REFUSED
    user, link = made
    print(
        f'Setup link for {user.email or "the install owner"} (valid until {link.expires_at:%Y-%m-%d %H:%M} UTC):'
    )
    if base is not None:
        print(f'{base}/setup/{link.token}')
    elif api_url is not None:
        print('\n'.join(_api_redeem_steps(api_url, link.token)))
    return 0


async def list_people(state: str | None) -> int:
    cursor: str | None = None
    shown = 0
    while True:
        page = await admin.list_people(state=state, q=None, cursor=cursor, limit=PAGE)
        for person in page.rows:
            row = person.row
            last = f'{row.last_sign_in_at:%Y-%m-%d %H:%M}' if row.last_sign_in_at else 'never'
            print(
                f'{row.email or "(install owner)"}\t{row.display_name}\t{row.role}\t{row.state}\t{last}'
            )
            shown += 1
        if page.next_cursor is None:
            break
        cursor = page.next_cursor
    if not shown:
        print('no people')
    return 0


async def _person_id(email: str) -> uuid.UUID | None:
    """The public id of the person whose whole email is ``email`` (the list's search matches part of one)."""
    wanted = email.strip().casefold()
    page = await admin.list_people(state=None, q=wanted, cursor=None, limit=PAGE)
    return next((p.row.id for p in page.rows if (p.row.email or '').casefold() == wanted), None)


async def act_on(email: str, act: Callable[[uuid.UUID], Awaitable[str]]) -> int:
    person = await _person_id(email)
    if person is None:
        print(f'no account with the email {email}.', file=sys.stderr)
        return EXIT_REFUSED
    try:
        print(await act(person))
    except AccountRefusalError as exc:
        return _refused(exc, 'nothing changed')
    return 0


async def set_state(email: str, state: str) -> int:
    async def act(person: uuid.UUID) -> str:
        await admin.patch_person(person, {'state': state}, context=audit.AuditContext())
        return f'{email} is now {state}.'

    return await act_on(email, act)


async def revoke_sessions(email: str) -> int:
    async def act(person: uuid.UUID) -> str:
        ended = await admin.revoke_person_sessions(person, context=audit.AuditContext())
        return f'ended {ended} session{"" if ended == 1 else "s"} of {email}.'

    return await act_on(email, act)


async def set_password_sign_in(*, on: bool) -> int:
    try:
        await sign_in_guard.set_password_sign_in(on=on)
    except sign_in_guard.InvalidSectionError as exc:
        print(f'nothing changed: {exc}', file=sys.stderr)
        return EXIT_REFUSED
    except sign_in_guard.UnreadableServerSettingsError as exc:
        print(
            f'nothing changed: {exc}; repair the sign-in section in Settings, Server settings first.',
            file=sys.stderr,
        )
        return EXIT_REFUSED
    except RevisionConflictError:
        print(
            'nothing changed: the settings were saved by someone else just now; try again.',
            file=sys.stderr,
        )
        return EXIT_REFUSED
    print(f'Password sign-in is now {"on" if on else "off"}.')
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    commands = parser.add_subparsers(dest='command', required=True)
    setup = commands.add_parser('setup-link', help="the install owner's setup link")
    reset = commands.add_parser(
        'reset-link', help='a new setup link for the person with this email'
    )
    for link_parser in (setup, reset):
        link_parser.add_argument(
            '--no-web-app',
            action='store_true',
            help='this install has no cropwright tier: name only OP_PUBLIC_URL, never a Cropwright port',
        )
        link_parser.add_argument(
            '--api-url',
            help="this install's own API address: without a web app or OP_PUBLIC_URL the link is redeemed there",
        )
    reset.add_argument('email')
    people = commands.add_parser('list', help='every person, newest first')
    people.add_argument('--state', choices=USER_STATES, help='only people in this state')
    commands.add_parser('password-sign-in', help='turn password sign-in on or off').add_argument(
        'state', choices=('on', 'off')
    )
    for name, text in (
        ('disable', "stop a person's way in and end their sessions and keys"),
        ('enable', 'let a disabled person in again'),
        ('sessions-revoke', 'end every session of a person'),
    ):
        commands.add_parser(name, help=text).add_argument('email')
    args = parser.parse_args(argv)
    bind_script_actor('admin users')
    match args.command:
        case 'setup-link':
            run = make_link(None, web_app=not args.no_web_app, api_url=args.api_url)
        case 'reset-link':
            run = make_link(args.email, web_app=not args.no_web_app, api_url=args.api_url)
        case 'list':
            run = list_people(args.state)
        case 'disable':
            run = set_state(args.email, 'disabled')
        case 'enable':
            run = set_state(args.email, 'active')
        case 'password-sign-in':
            run = set_password_sign_in(on=args.state == 'on')
        case _:
            run = revoke_sessions(args.email)
    return asyncio.run(run_with_engine(run, 'op-admin-users', one_shot=True))


if __name__ == '__main__':
    raise SystemExit(main())
