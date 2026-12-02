"""Whether the request being served may read the locked folder (chapter 13, INTERFACE section 10).

``authenticate`` binds the signed-in session's record for the length of the request (:func:`bound`), as it
binds the database actor: a context variable, so a service deep in the stack (the one that resolves a photo
before it sends a byte) asks :func:`is_open` without a principal in its signature, and a code path that
never bound anything (a worker, a script, a key) finds the folder shut. That is the fail-closed default: a
locked photo is reachable only where a person's session says it is open.

A read inside the folder calls :func:`extend`, which moves the end of the elevation
(:func:`src.services.accounts.pin.extend`).
"""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from typing import TYPE_CHECKING

from src.services.accounts import AccountRefusalError, pin, sessions


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Iterator

    from src.domain.account_records import SessionRecord

_record: contextvars.ContextVar[SessionRecord | None] = contextvars.ContextVar(
    'op_locked_session', default=None
)


@contextmanager
def bound(record: SessionRecord | None) -> Iterator[None]:
    """Serve the block as the session ``record`` (``None``: no session, the folder is shut)."""
    token = _record.set(record)
    try:
        yield
    finally:
        _record.reset(token)


def is_open() -> bool:
    """Whether this request's session has the folder open now."""
    record = _record.get()
    return record is not None and sessions.elevated(record, sessions.utc_now())


def require_open() -> SessionRecord:
    """The session of a request that reads the folder; 403 ``locked_folder_locked`` otherwise."""
    record = _record.get()
    if record is None or not sessions.elevated(record, sessions.utc_now()):
        raise AccountRefusalError(403, 'locked_folder_locked')
    return record


async def extend() -> dt.datetime | None:
    """Move the end of the elevation after a read inside the folder (best effort, throttled); answers the end
    after it, ``None`` when no session has the folder."""
    record = _record.get()
    return None if record is None else await pin.extend(record, sessions.utc_now())
