"""Which source folders a person may read: the roots an admin granted them (chapter 13, INTERFACE section 9).

An admin reads every configured root. Another person reads their own upload root and the roots granted in
``user_source_roots``, by the name the install gave each (``source_root`` for ``OP_SOURCE_ROOT``, and each
``OP_SOURCE_PATH_ALIASES`` name). The request's project binding calls :func:`limit_for`, which narrows the
roots of that request (``src.config.storage.allowed_source_roots``); a script or a worker has no person and no
limit. The admin's lists and writes read other people's rows, so they run as the system
(``src.db.scope_allowlist``): the route class ``admin`` is the permission.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from src.config import get_curation_config
from src.config.storage import grantable_source_roots, limit_source_roots
from src.db.repos import accounts, user_source_roots as repo
from src.db.session import async_session_factory, deployment_tx, system_actor
from src.services.accounts import audit
from src.services.rejections import rejection


if TYPE_CHECKING:
    from src.services.accounts.audit import AuditContext


async def limit_for(user_key: int | None, *, admin: bool) -> None:
    """Narrow the rest of this request to the person's granted roots. No person (a service key) and an
    admin lift the limit; any other person gets exactly their grants, read in their own transaction."""
    if user_key is None or admin:
        limit_source_roots(None)
        return
    async with async_session_factory()() as session, deployment_tx(session, 'own source roots'):
        names = await repo.granted_names(session, user_key)
    limit_source_roots(names)


async def options() -> list[tuple[str, int]]:
    """Every root the install offers, by name, with how many people hold it (the admin's list)."""
    names = sorted(grantable_source_roots(get_curation_config()))
    with system_actor('admin: source roots offered'):
        async with (
            async_session_factory()() as session,
            deployment_tx(session, 'source roots offered'),
        ):
            counts = await repo.grant_counts(session)
    return [(name, counts.get(name, 0)) for name in names]


async def set_grants(
    user_id: uuid.UUID, names: list[str], context: AuditContext
) -> tuple[list[str], list[str]]:
    """Make the person's source roots exactly ``names`` and write the audit row in the same transaction.

    Answers ``(added, removed)``. A name the install does not offer is 422; a person who does not exist is
    404 ``user_not_found``. An admin's reach is every root already, so granting one to an admin is allowed
    and changes nothing they can do."""
    offered = set(grantable_source_roots(get_curation_config()))
    unknown = sorted(set(names) - offered)
    if unknown:
        raise rejection(
            422, 'invalid_request', f'{unknown[0]!r} is not a source folder this server offers'
        )
    with system_actor('admin: set the source roots of a person'):
        async with (
            async_session_factory()() as session,
            deployment_tx(session, 'set source roots'),
        ):
            user_key = await accounts.user_key_of(session, user_id)
            if user_key is None:
                raise rejection(404, 'user_not_found', 'no such person')
            added, removed = await repo.replace_grants(
                session, user_key, names, context.actor_user_key
            )
            await audit.record_in(
                session,
                'source_roots_changed',
                'ok',
                context,
                subject_user_key=user_key,
                detail={'added': added, 'removed': removed, 'count': len(names)},
            )
    return added, removed
