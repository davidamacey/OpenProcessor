"""Video kit: the locked-folder check of the exclusion row.

The locked flag is served only to a session that unlocked the folder with the PIN (a key never can), so the
kit signs the library owner in like the accounts kit does (``_accounts_rows_data.row_locked``): step-up, PIN,
unlock, move one analysed video in, read ``annotations.locked`` through that session, then ask what a key sees.
The video goes back out in ``finally``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import httpx

from scripts.bench import _accounts_wire as wire
from scripts.bench._accounts_ctx import Person, sign_in
from scripts.bench._accounts_http import Client
from scripts.bench._accounts_rows_access import reauth
from scripts.bench._video_eval_names import ROUTE_VIDEO


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


PIN_DIGITS = 6


@dataclass
class OwnerSession:
    """The library owner signed in with a cookie session, and the person (the step-up needs the password)."""

    client: Client
    person: Person


@dataclass(frozen=True)
class LockedFacts:
    """What the check read: whether the owner's session served ``locked: true`` for the moved video, and the
    surfaces a key sees the video on (empty when none does)."""

    confirmed: bool
    leaked_on: list[str]
    surfaces: int


def owner_login(api_url: str, email: str, password_file: Path) -> Callable[[], OwnerSession]:
    """A sign-in of the library owner, made when the locked check runs: the password is read from its file then
    and goes only into the sign-in and step-up requests (never printed)."""

    def login() -> OwnerSession:
        person = Person('owner', email, password_file.read_text().strip())
        return OwnerSession(sign_in(Client(api_url, origin=api_url), person), person)

    return login


def _send(session: OwnerSession, method: str, path: str, **kwargs: Any) -> Any:
    reply = session.client.send(method, path, **kwargs)
    if reply.status >= 400:
        raise RuntimeError(f'{method} {path} answered {reply.status} {reply.error or ""}')
    return reply


def key_sees_detail(api: Any, image_id: str) -> bool:
    """Does the key's route still answer the video's detail? A 404 is the locked answer."""
    try:
        api.get(ROUTE_VIDEO.format(image_id))
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            return False
        raise
    return True


def check_locked_video(
    session: OwnerSession,
    project: str,
    api: Any,
    image_id: str,
    key_views: dict[str, Callable[[], set[str]]],
    name: str,
) -> LockedFacts:
    """Move the video in, read ``annotations.locked`` as the owner, then ask what the key still lists; the video is
    taken out again whatever happens. ``key_views`` are the key's surfaces (each returns the video names it shows)."""
    lib = wire.LIBRARY.format(project=project)
    pin = f'{random.SystemRandom().randrange(10**PIN_DIGITS):0{PIN_DIGITS}d}'  # a throwaway PIN of the gate stack
    body = {'selection': {'image_ids': [image_id]}}
    moved = False
    try:
        reauth(session.client, session.person)
        _send(session, 'PUT', wire.ACCOUNT_PIN, json={'pin': pin})
        _send(session, 'POST', wire.ACCOUNT_UNLOCK, json={'pin': pin})
        moved = True  # set first: a move_in that failed half way is taken out again too
        _send(session, 'POST', f'{lib}/locked/move_in', json=body)
        detail = _send(session, 'GET', f'{lib}/photos/{image_id}').json() or {}
        confirmed = (detail.get('annotations') or {}).get('locked') is True
        leaked = [surface for surface, view in key_views.items() if name in view()]
        if key_sees_detail(api, image_id):
            leaked.append('detail')
        return LockedFacts(confirmed, leaked, len(key_views) + 1)
    finally:
        if moved:
            _send(session, 'POST', wire.ACCOUNT_UNLOCK, json={'pin': pin})
            _send(session, 'POST', f'{lib}/locked/move_out', json=body)
            _send(session, 'POST', wire.ACCOUNT_LOCK)
