"""The lookups a share request makes before any share is bound (chapter 15 INTERFACE sections 4 and 5).

A link by its key or its address, a visitor by the cookie's token, an album or a partner share by its wire id,
a person's shares and a person's role in one: each runs before anyone is bound to a library, so it runs as the
system actor in a deployment-wide transaction, as chapter 13's credential lookups do
(``src.services.accounts.credentials``). This module and the guard are the only code of a share request that
does; the library itself is read only after ``share_actor`` bound a live share, and the database's
``op_bind_scope`` re-checks that at every transaction. Nothing here caches: a revoke is read at the next
request by every API process.

A key or a token is looked up by its SHA-256 through a unique index (chapter 13's rule, OWASP Session
Management Cheat Sheet: a token of 256 random bits needs no slow hash); the database holds no usable secret.
The hash the database returns is compared again with ``hmac.compare_digest`` before a row is believed
(:func:`link_session`).
"""

from __future__ import annotations

import datetime as dt
import hmac
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from src.config.project_context import bind_project
from src.db.repos import partner_shares, phone_sync, share_directory as directory, share_links
from src.db.session import async_session_factory, deployment_tx, system_actor
from src.domain.share_words import LINK_TOUCH_SECONDS, MAX_PARTNER_LIBRARIES
from src.services.accounts import sessions


if TYPE_CHECKING:
    import uuid
    from collections.abc import AsyncIterator, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config.projects import ProjectRecord
    from src.services.projects.registry import ProjectRegistry

MAX_SECRET_LENGTH = 256
"""A key, an address or a token longer than this is no key: it is not hashed or looked up."""


@asynccontextmanager
async def _tx(reason: str) -> AsyncIterator[AsyncSession]:
    """A session in a deployment-wide transaction under the system actor; commits on a clean exit."""
    async with async_session_factory()() as session:
        with system_actor(f'sharing: {reason}'):
            async with deployment_tx(session, reason):
                yield session


def _readable(secret: str) -> bool:
    return 0 < len(secret) <= MAX_SECRET_LENGTH


async def lookup_library(registry: ProjectRegistry, slug: str) -> ProjectRecord | None:
    """The registry's record of a share's library. The registry reads its snapshot under the request's database
    actor, and a link visitor has none (a share actor may not open the deployment transaction either), so the
    read runs as the system, like every lookup of this module. It returns the process-wide snapshot of a
    project; the guard then checks that it is the share's own library."""
    with system_actor('sharing: library record'):
        return await registry.lookup(slug)


async def refresh_config(record: ProjectRecord) -> None:
    """Bring this worker's config snapshot of the share's library up to date, as ``bind_path_project`` does for
    an owner's route. It runs before the share is bound, so it binds the library for the snapshot's key and reads
    the config epoch as the system. Nothing of the library's rows is read."""
    from src.services.config_store import get_config_store

    with bind_project(record, read_only=True), system_actor('sharing: config snapshot'):
        await get_config_store().ensure_fresh()


async def link_by_key(key: str) -> directory.LinkRecord | None:
    """S1: the link a key opens."""
    if not _readable(key):
        return None
    async with _tx('link by key') as session:
        return await directory.link_by_key_hash(session, sessions.token_digest(key))


async def link_by_slug(slug: str) -> directory.LinkRecord | None:
    """S1: the link with this custom address."""
    if not _readable(slug):
        return None
    async with _tx('link by address') as session:
        return await directory.link_by_slug(session, slug)


async def link_session(token: str) -> directory.LinkSessionRecord | None:
    """S2: the visitor session of a cookie's token, with its link."""
    if not _readable(token):
        return None
    digest = sessions.token_digest(token)
    async with _tx('link session') as session:
        found = await directory.session_by_token_hash(session, digest)
    if found is None or not hmac.compare_digest(found.token_hash, digest):
        return None
    return found


async def album_share(share_id: uuid.UUID) -> directory.AlbumShareRecord | None:
    """S4: the album share with this wire id."""
    async with _tx('album share') as session:
        return await directory.album_share_by_id(session, share_id)


async def partner_share(partner_id: uuid.UUID) -> directory.PartnerRecord | None:
    """S14: the partner share with this wire id."""
    async with _tx('partner share') as session:
        return await directory.partner_by_id(session, partner_id)


async def role_of(share_key: int, user_key: int) -> str | None:
    """The person's role in an album share (the database's ``op_share_role``, the one grant rule), or ``None``."""
    async with _tx('share role') as session:
        return await directory.share_role(session, share_key, user_key)


async def shares_of_person(
    user_key: int, *, after: int | None = None, limit: int = 50
) -> list[directory.SharedWithPerson]:
    """S3: the album shares a person may open, newest first, one keyset page."""
    async with _tx('shares of a person') as session:
        return await directory.shares_of_person(session, user_key, after=after, limit=limit)


async def shared_marks(
    person: int, after: tuple[int, int, int], horizon: int, limit: int
) -> list[phone_sync.SharedMark]:
    """H6: the album and member marks of every album shared with the person, across libraries (the database's
    ``op_phone_shared_marks``, which answers only this actor and scope), one keyset page below ``horizon``."""
    async with _tx('phone shared marks') as session:
        return await phone_sync.shared_marks(session, person, after, horizon, limit)


async def partner_shares_of(user_key: int) -> list[directory.PartnerRecord]:
    """S14: the partner shares a person holds, newest first, at most ``MAX_PARTNER_LIBRARIES``. Whether each is
    live now is the guard's bind, not this read."""
    async with _tx('partner shares of a person') as session:
        return await partner_shares.partners_of_person(
            session, user_key, after=None, limit=MAX_PARTNER_LIBRARIES
        )


async def own_library(user_key: int) -> uuid.UUID | None:
    """The library a person owns, whose names a share's linked people carry."""
    async with _tx('own library') as session:
        return await directory.own_library(session, user_key)


async def display_names(user_keys: Sequence[int]) -> dict[int, str]:
    """The display names of the people (by key) a share answer names: who added a photo, who wrote a line of
    activity, who owns the album. A person who left has no name here and is served as "a person who left"."""
    if not user_keys:
        return {}
    async with _tx('display names') as session:
        return await directory.display_names(session, user_keys)


async def issue_session(
    link: directory.LinkRecord,
    *,
    token_hash: bytes,
    state: str,
    expires_at: dt.datetime,
    keep: int,
) -> int | None:
    """Add a visitor session to a link that is not revoked and keep the newest ``keep``; its key, or ``None``
    when the link was revoked meanwhile."""
    async with _tx('link session issue') as session:
        if not await directory.lock_open_link(session, link.link_key):
            return None
        key = await directory.insert_link_session(
            session,
            project_id=link.project_id,
            link_key=link.link_key,
            token_hash=token_hash,
            state=state,
            expires_at=expires_at,
        )
        await directory.trim_link_sessions(session, link.link_key, keep)
        return key


async def end_sessions(link_key: int) -> int:
    """End every session of a link; how many there were."""
    async with _tx('link sessions end') as session:
        return await directory.delete_link_sessions(session, link_key)


async def open_gate_session(
    session_key: int, *, token_hash: bytes, expires_at: dt.datetime
) -> bool:
    """Open a visitor session at the gate under a new token once its password was accepted (the statement
    refuses a session no longer at the gate and a link revoked or expired meanwhile)."""
    async with _tx('link session open') as session:
        return await share_links.open_link_session(
            session,
            session_key,
            token_hash=token_hash,
            expires_at=expires_at,
            now=dt.datetime.now(dt.UTC),
        )


async def link_title(link_key: int) -> str | None:
    """The link's title, shown to a visitor whose session is open."""
    async with _tx('link title') as session:
        return await share_links.title_of(session, link_key)


async def set_guest_name(session_key: int, name: str) -> bool:
    """Keep the guest's name on their session."""
    async with _tx('link guest name') as session:
        return await share_links.set_guest_name(session, session_key, name)


async def touch_link(link_key: int) -> None:
    """Write the link's ``last_opened_at`` unless it was written within the last minute."""
    async with _tx('link last opened') as session:
        await share_links.touch_link(
            session, link_key, dt.datetime.now(dt.UTC), dt.timedelta(seconds=LINK_TOUCH_SECONDS)
        )
