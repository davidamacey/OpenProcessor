"""Who calls a library route of the sweep: the install owner, a phone's key, or a session with the locked folder open.

Every route test is signed in as the install owner (``tests/_signed_in.py``): a browser session with no key and the
locked folder shut. Two groups of library routes cannot answer that caller by design, so the sweep names the actor
of each in ``LIBRARY_ACTORS`` and sends it in a header that :func:`as_actor` reads:

- the phone's own routes (a device reports, forgets itself, asks to check or verify its backup) need the key the
  phone connected with: a browser session reports no device (401 ``credential_refused``);
- the locked folder's list and its move out need a session that unlocked the folder with its PIN (403
  ``locked_folder_locked`` otherwise); a move in needs the person to hold a PIN.

The key of the phone is the ``credential_ref`` of the world's devices (``_library_running_rows.py``).

No ``from __future__ import annotations``: FastAPI reads ``request: Request`` from the real annotation (the
reason ``tests/_signed_in.py`` has none either).
"""

import dataclasses
import datetime as dt
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager

from _signed_in import OWNER, as_owner
from fastapi import FastAPI, Request

from src.core.auth import authenticate
from src.db.session import bind_user_actor, system_actor
from src.domain.account_records import SessionRecord
from src.services.accounts import locked_access


ACTOR_HEADER = 'x-sweep-actor'
PHONE_KEY_ID = uuid.UUID('5d1e7a42-9c3b-4f60-8e12-a47b0c9d3e58')
"""The ``api_keys.id`` the world's devices were registered with."""
PHONE = 'phone'
UNLOCKED = 'unlocked'
PERSON = 'person:'
"""The prefix of an actor that is a person of the database (``person:<user_key>``): a route that appends an
audit row reads it back, which only a bound person (never the system) may do."""


def _open_session() -> SessionRecord:
    now = dt.datetime.now(dt.UTC)
    return SessionRecord(
        session_key=OWNER.session_key or 1,
        id=uuid.uuid4(),
        user_key=OWNER.user_key or 1,
        auth_method='password',
        created_at=now,
        last_seen_at=now,
        idle_expires_at=now + dt.timedelta(days=1),
        expires_at=now + dt.timedelta(days=30),
        reauth_at=now,
        elevated_at=now,
        elevated_until=now + dt.timedelta(minutes=15),
        revoked_at=None,
        user_id=uuid.uuid4(),
        role='admin',
        is_owner=True,
        state='active',
    )


async def as_actor(request: Request) -> AsyncIterator[None]:
    """Replaces the owner sign-in of the route tests for the sweep: the actor the request's header names, else
    the owner."""
    actor = request.headers.get(ACTOR_HEADER)
    person = int(actor[len(PERSON) :]) if actor is not None and actor.startswith(PERSON) else None
    if actor == PHONE:
        principal = dataclasses.replace(
            OWNER, session_key=None, api_key_id=PHONE_KEY_ID, auth_method='key'
        )
    elif person is not None:
        principal = dataclasses.replace(OWNER, user_key=person, is_owner=False, role='user')
    else:
        principal = OWNER
    request.state.principal = principal
    request.state.session_record = None
    with bind_user_actor(person) if person is not None else system_actor('test: the library sweep'):
        if actor == UNLOCKED:
            with locked_access.bound(_open_session()):
                yield
        else:
            yield


@contextmanager
def acting_as_actors(app: FastAPI) -> Iterator[None]:
    """``as_actor`` signs in the requests of ``app`` in place of the owner sign-in, whichever way the app
    was built. ``src.main.app`` is imported once per process: when another module imported it first, its
    routes depend on the real ``authenticate`` (the autouse fixture overrides that with ``as_owner``) and an
    override keyed ``as_owner`` is never looked up; an app made after the fixture patched ``create_app``
    depends on ``as_owner`` itself. Both keys are overridden, and each is put back as it was."""
    keys = (authenticate, as_owner)
    before = {key: app.dependency_overrides[key] for key in keys if key in app.dependency_overrides}
    for key in keys:
        app.dependency_overrides[key] = as_actor
    try:
        yield
    finally:
        for key in keys:
            if key in before:
                app.dependency_overrides[key] = before[key]
            else:
                app.dependency_overrides.pop(key, None)
