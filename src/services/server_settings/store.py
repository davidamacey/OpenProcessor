"""Reading the server settings: through a per-process cache under the ``server_settings`` counter.

A write bumps the counter in its own transaction (:mod:`src.db.repos.server_settings`), and the process reads the
counters at most once a second (:mod:`src.services.projects.counter_watch`), so another process's change shows within
about a second and the writer's own process at once. A counter that cannot be read serves nothing from the cache.

Three ways in, by who asks (plan 25 section 4.5): a route has :func:`read` on its own session (or ``Depends(current)``);
a worker without a request session calls :func:`current`; a Celery task reads once at its start with
:func:`read_sync` on its own session (a plain read: one indexed row per task). An unreadable row is an error, never
the defaults.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from cachetools import TTLCache

from src.db.repos import server_settings as repo
from src.db.session import async_session_factory, deployment_tx
from src.schemas.curation.admin_settings import SignInSettings
from src.services.accounts.credentials import credential_tx
from src.services.projects.counter_watch import get_counter_watch
from src.services.server_settings.model import ServerSettings, UnreadableServerSettingsError


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.orm import Session


class Loaded(NamedTuple):
    settings: ServerSettings
    revision: int
    """``0`` while no row exists."""


class SignInRead(NamedTuple):
    """Only the sign-in section and the revision of the document it came from (see :func:`current_sign_in`)."""

    sign_in: SignInSettings
    revision: int
    """``0`` while no row exists."""


CACHE_TTL_S = 300.0
"""The longest a read stays in the process cache; the counter decides in practice."""
_CACHE: TTLCache[int, Loaded] = TTLCache(maxsize=4, ttl=CACHE_TTL_S)
_SIGN_IN_CACHE: TTLCache[int, SignInRead] = TTLCache(maxsize=4, ttl=CACHE_TTL_S)


def _loaded(stored: repo.Stored | None) -> Loaded:
    if stored is None:
        return Loaded(ServerSettings(), repo.NO_ROW)
    try:
        return Loaded(ServerSettings.from_document(stored.value), stored.revision)
    except UnreadableServerSettingsError as exc:
        exc.revision = stored.revision
        raise


async def read_loaded(session: AsyncSession) -> Loaded:
    """The settings and their revision, on a session inside a deployment transaction."""
    counter = await get_counter_watch().revision(repo.COUNTER)
    if counter is not None and (kept := _CACHE.get(counter)) is not None:
        return kept
    loaded = _loaded(await repo.read(session))
    if counter is not None:
        _CACHE[counter] = loaded
    return loaded


async def read_committed(session: AsyncSession) -> ServerSettings:
    """The stored settings, past the process cache, for a write that is decided on them under a lock."""
    return _loaded(await repo.read(session)).settings


async def read(session: AsyncSession) -> ServerSettings:
    return (await read_loaded(session)).settings


def _sign_in_read(stored: repo.Stored | None) -> SignInRead:
    if stored is None:
        return SignInRead(SignInSettings(), repo.NO_ROW)
    try:
        return SignInRead(ServerSettings.sign_in_from_document(stored.value), stored.revision)
    except UnreadableServerSettingsError as exc:
        exc.revision = stored.revision
        raise


async def read_sign_in(session: AsyncSession) -> SignInRead:
    """The sign-in section alone: the other four sections are neither read nor validated, so one that does not
    validate never stops a sign-in, hides the passkey button or blocks the terminal's repair of this section.
    An unreadable sign-in section is still an error, never the defaults."""
    counter = await get_counter_watch().revision(repo.COUNTER)
    if counter is not None and (kept := _SIGN_IN_CACHE.get(counter)) is not None:
        return kept
    read = _sign_in_read(await repo.read(session))
    if counter is not None:
        _SIGN_IN_CACHE[counter] = read
    return read


async def current_sign_in() -> SignInRead:
    """The sign-in section for the routes that read it before anyone is known (``/auth/status``, sign-in,
    setup, single sign-on): a credential lookup's transaction, as the system, since no actor is bound yet and
    the database refuses a transaction with none (``actor_not_set``)."""
    async with credential_tx('sign-in settings') as session:
        return await read_sign_in(session)


async def current_loaded() -> Loaded:
    async with async_session_factory()() as session, deployment_tx(session, 'server settings'):
        return await read_loaded(session)


async def current() -> ServerSettings:
    """The settings, on a transaction of their own: a FastAPI dependency and the worker without a session."""
    return (await current_loaded()).settings


def read_sync(session: Session) -> ServerSettings:
    """The settings on a sync session inside a deployment transaction, never cached."""
    return _loaded(repo.read_sync(session)).settings
