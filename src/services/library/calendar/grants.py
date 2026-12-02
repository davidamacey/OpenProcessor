"""Whether a revoke at Google may be sent: never while another stored account holds the same person.

Google's revoke is per person and per OAuth client, not per refresh token: it removes every scope
the deployment's client holds for that person and invalidates all of that person's refresh tokens
for it ("Revoking a token", https://developers.google.com/identity/protocols/oauth2/native-app).
The same Google person can be connected in several libraries, or twice in one, so a revoke sent for
one connection (a disconnect, a refused sign-in, a failed store) would end the others. The person is
the OpenID ``sub`` (``accounts.provider_subject``). Before a revoke this module asks whether any
other account in a project the same person owns still holds a grant of that ``sub``: if one does,
nothing is sent and the caller only drops its own local secret.

The lookup crosses the projects of one person, so it runs in a ``deployment_tx`` (``src/db/scope_allowlist.py``). It
reads only the ``sub`` and the account status, never a token. It opens its own short session: a
sign-in that was cancelled mid-flight cannot use the request's session any more.
"""

from __future__ import annotations

import asyncio

from sqlalchemy.exc import SQLAlchemyError

from src.core.logging import get_logger
from src.db.repos import library_calendar as repo, project_members
from src.db.session import async_session_factory, deployment_tx
from src.services.library.calendar import google_api
from src.services.projects.membership import acting_person


logger = get_logger(__name__)


async def held_elsewhere(subject: str | None, account_key: int | None) -> bool:
    """Whether an account other than ``account_key`` holds a live grant of the person ``subject``
    (``account_key`` is ``None`` for a grant no account stores yet), in a project the acting person owns:
    another person's accounts are never read. The system, which acts for no person, looks at every project.

    Fails closed: with no ``subject``, or when the database cannot answer, the grant counts as held, so no
    revoke is sent (a grant left at Google ends by itself; one revoked wrongly ends another's).
    """
    if subject is None:
        return True
    person = acting_person()
    try:
        async with (
            async_session_factory()() as session,
            deployment_tx(session, 'calendar: does another account hold this Google person'),
        ):
            owned = (
                None if person is None else await project_members.owned_project_ids(session, person)
            )
            return await repo.subject_is_held(session, subject, account_key, in_projects=owned)
    except (SQLAlchemyError, OSError):
        logger.warning('calendar_grant_lookup_failed')
        return True


async def revoke_unless_held(
    subject: str | None, refresh_token: str, *, account_key: int | None = None
) -> bool:
    """Revoke the grant of ``refresh_token`` at Google unless another account holds the same person.

    Returns whether Google confirmed the revoke (``False`` when it was skipped, unreachable or refused).
    """
    if await held_elsewhere(subject, account_key):
        logger.info('calendar_revoke_skipped_grant_held')
        return False
    return await asyncio.to_thread(google_api.revoke, refresh_token)
