"""``python -m scripts.admin.users``: make a one-time setup link on the server's terminal.

Run inside the API image (the database is reachable there, the host has no credentials);
``./openprocessor user setup-link`` and ``./openprocessor user reset-link EMAIL`` wire that.

* ``setup-link``: the install owner's link, the only way to the owner's first one (a fresh install has an owner
  row that is waiting to set up, and no one to ask an administrator).
* ``reset-link EMAIL``: a new link for any person, the owner included, who has lost their way to sign in.

Both go through ``src.services.accounts.setup_links``, which makes the link, ends the person's earlier unused
ones and writes the audit row. The link is shown once and never stored; it is valid for 72 hours.

Exit status 0 when a link was made, 1 when there is no such person or they are disabled, 2 for a bad argument.
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from src.config.phone import PhoneSettings
from src.services.accounts import AccountRefusalError, setup_links
from src.services.projects.script_binding import bind_script_actor


EXIT_REFUSED = 1


def link_url(token: str) -> str:
    """The page a person opens: the server's public address, else Cropwright on loopback."""
    return f'{PhoneSettings.from_env().server_url.rstrip("/")}/setup/{token}'


async def make_link(email: str | None) -> int:
    try:
        made = await setup_links.issue_from_terminal(email)
    except AccountRefusalError as exc:
        print(f'no link made: {exc.code}', file=sys.stderr)
        return EXIT_REFUSED
    if made is None:
        who = 'the install owner' if email is None else f'a person with the email {email}'
        print(f'no link made: there is no account for {who}.', file=sys.stderr)
        return EXIT_REFUSED
    user, link = made
    print(
        f'Setup link for {user.email or "the install owner"} (valid until {link.expires_at:%Y-%m-%d %H:%M} UTC):'
    )
    print(link_url(link.token))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('setup-link', help="the install owner's setup link")
    reset = commands.add_parser(
        'reset-link', help='a new setup link for the person with this email'
    )
    reset.add_argument('email')
    args = parser.parse_args(argv)
    bind_script_actor('admin users')
    return asyncio.run(make_link(None if args.command == 'setup-link' else args.email))


if __name__ == '__main__':
    raise SystemExit(main())
