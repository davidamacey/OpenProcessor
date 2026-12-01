"""Credential lookups: the one module of the request path that reads other people's credential rows.

A sign-in, a session cookie or a key is looked up before anyone is known, so the lookup runs as
the system actor in a deployment-wide transaction (``op_actor_is_system()`` is what the account
tables' row-level policies require, INTERFACE section 3 fact 2 and section 7). Nothing else of a
request runs as the system. Every function takes the reason its transaction names in the log.

The actor helper is read from ``src.db.session`` when a transaction opens, in this module only,
so the chapter's one binding seam (``system_actor``) is named once here.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from src.db import session as db_session


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from sqlalchemy.ext.asyncio import AsyncSession


_HELPER = 'system_actor'


def _system_actor(reason: str) -> Any:
    """``system_actor(reason)`` of ``src.db.session``: L-RLS's first commit adds it; read by name so
    this module imports before it merges. The merge replaces this function by the direct call."""
    return getattr(db_session, _HELPER)(reason)


@asynccontextmanager
async def credential_tx(reason: str) -> AsyncIterator[AsyncSession]:
    """A session in a deployment-wide transaction under the system actor; commits on a clean exit."""
    async with db_session.async_session_factory()() as session:
        with _system_actor(f'accounts: {reason}'):
            async with db_session.deployment_tx(session, reason):
                yield session
