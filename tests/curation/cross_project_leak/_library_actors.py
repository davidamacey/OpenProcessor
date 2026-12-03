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
from collections.abc import AsyncIterator

from _signed_in import OWNER
from fastapi import Request

from src.db.session import system_actor
from src.domain.account_records import SessionRecord
from src.services.accounts import locked_access


ACTOR_HEADER = 'x-sweep-actor'
PHONE_KEY_ID = uuid.UUID('5d1e7a42-9c3b-4f60-8e12-a47b0c9d3e58')
"""The ``api_keys.id`` the world's devices were registered with."""
PHONE = 'phone'
UNLOCKED = 'unlocked'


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
    principal = (
        dataclasses.replace(OWNER, session_key=None, api_key_id=PHONE_KEY_ID, auth_method='key')
        if actor == PHONE
        else OWNER
    )
    request.state.principal = principal
    request.state.session_record = None
    with system_actor('test: the library sweep'):
        if actor == UNLOCKED:
            with locked_access.bound(_open_session()):
                yield
        else:
            yield
