"""Deleting a person: the grace, the cancel and the hourly tick that carries it out (chapter 13).

An administrator schedules a deletion: the person's state becomes ``deleting`` with ``delete_after`` seven
days on, their sessions and keys end at once, and the grace can be cancelled (back to ``active``, or
``disabled`` if they were, or ``pending`` if they never set up). After the grace the tick deletes each
library the person owns through the existing project delete job (which removes the project row, and with it the
membership) and, once none remains, makes the row a
tombstone: email, name, hashes and provider subject cleared, passkeys, flows and source folder grants
removed, state ``deleted`` (one ``UPDATE`` of ``users.state``, so later chapters can hang their cleanup on it).
The row is never deleted: every claim, job and audit row that names the person stays valid.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.db.repos import account_deletion, account_usage, accounts
from src.db.session import async_session_factory, system_actor
from src.domain.access import DELETE_GRACE
from src.services.accounts import AccountRefusalError, admin, audit, sessions
from src.services.accounts.credentials import credential_tx
from src.services.projects import delete as project_delete
from src.services.sharing.forget import forget_user
from src.services.training import model_registry


if TYPE_CHECKING:
    import datetime as dt
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.account_usage import ProjectRef

logger = get_logger(__name__)

SCHEDULABLE_STATES = ('pending', 'active', 'disabled')
DUE_BATCH = 50
"""People a tick handles; the rest wait for the next tick."""
DELETABLE_PROJECT_STATUSES = frozenset({'active', 'archived', 'failed', 'deleting'})
"""Statuses the project delete takes (a ``deleting`` project is a retry of its finish); a ``building`` one waits."""


@dataclass
class DeleteReport:
    """What a tick did, by person."""

    started: dict[uuid.UUID, list[str]] = field(default_factory=dict)
    blocked: dict[uuid.UUID, list[str]] = field(default_factory=dict)
    tombstoned: list[uuid.UUID] = field(default_factory=list)
    skipped_busy: bool = False


async def schedule(public_id: uuid.UUID, *, context: audit.AuditContext) -> admin.Person:
    """Start the grace: state ``deleting``, sessions and keys ended, the day it is carried out answered.
    The install owner is protected; a person already being deleted is left as they are."""
    now = sessions.utc_now()
    async with credential_tx('admin schedule deletion') as session:
        user = await admin.load_by_public_id(session, public_id)
        if user.state == 'deleting':
            return await admin.person_in(session, public_id)
        if user.is_owner:
            raise AccountRefusalError(409, 'owner_protected')
        if user.state not in SCHEDULABLE_STATES:
            raise AccountRefusalError(409, 'user_not_active')
        delete_after = now + DELETE_GRACE
        await account_deletion.schedule_deletion(session, user.user_key, now, delete_after)
        ended = await accounts.revoke_user_sessions(session, user.user_key, 'user_deleted', now)
        keys = await accounts.revoke_user_keys(session, user.user_key, now)
        await audit.record_in(
            session,
            'user_delete_scheduled',
            'ok',
            context,
            subject_user_key=user.user_key,
            detail={
                'delete_after': delete_after.isoformat(),
                'sessions_revoked': ended,
                'keys_revoked': keys,
            },
        )
        return await admin.person_in(session, public_id)


async def cancel(public_id: uuid.UUID, *, context: audit.AuditContext) -> admin.Person:
    """End the grace: back to ``disabled`` for a person who was disabled, else ``active``, or ``pending`` for one
    who never set up a way to sign in. Only a person being deleted can be restored (409 ``user_not_active``),
    and only until the grace is over (409 ``delete_grace_over``). Decided with the person's row locked, the
    lock the tick takes before it asks for a delete; the tick asks none before the grace is over."""
    async with credential_tx('admin cancel deletion') as session:
        row = await accounts.person_by_id(session, public_id, lock=True)
        if row is None:
            raise admin.PersonNotFoundError(public_id)
        if row.state != 'deleting':
            raise AccountRefusalError(409, 'user_not_active')
        now = sessions.utc_now()  # read once the lock is held: a wait must not stretch the grace
        if row.delete_after is not None and row.delete_after <= now:
            raise AccountRefusalError(409, 'delete_grace_over')
        if row.disabled_at is not None:
            back = 'disabled'
        elif await accounts.has_sign_in_method(session, row.user_key):
            back = 'active'
        else:
            back = 'pending'
        await account_deletion.cancel_deletion(session, row.user_key, back, now)
        await audit.record_in(
            session,
            'user_delete_cancelled',
            'ok',
            context,
            subject_user_key=row.user_key,
            detail={'state': back},
        )
        return await admin.person_in(session, public_id)


async def _ask_delete(slug: str) -> None:
    """Queue the project delete job of ``slug`` (idempotent: a delete already queued or running is left to finish)."""
    with system_actor('account deletion'):
        await project_delete.delete_project(slug=slug, confirm=slug)
        async with async_session_factory()() as db:
            try:
                await project_delete.start_project_delete(db, slug)
            except RequestRejectedError as busy:
                if busy.detail.get('error') != 'job_busy':
                    raise


async def _still_due(session: AsyncSession, public_id: uuid.UUID, moment: dt.datetime) -> bool:
    """Whether the person is still to be deleted, read with their row locked."""
    row = await accounts.person_by_id(session, public_id, lock=True)
    return (
        row is not None
        and row.state == 'deleting'
        and row.delete_after is not None
        and row.delete_after <= moment
    )


async def _start_deletes(
    person: uuid.UUID, refs: list[ProjectRef], moment: dt.datetime, report: DeleteReport
) -> None:
    """Ask for the delete of each library the person still owns. A library the guard refuses (a shared model,
    a running job) is reported by name and left for a later tick; a ``building`` one is waited for.

    The guard refuses a library whose model is shared, so the shares among these libraries, which all go,
    are stopped first: two that share with each other would wait on each other for good.

    Each step runs with the person's row locked and read again, so a cancel comes either wholly
    before (nothing is done) or after (and is refused: the grace is over)."""
    async with credential_tx('stop shares between libraries') as session:
        if not await _still_due(session, person, moment):
            return
        await model_registry.stop_shares_among(session, {ref.id for ref in refs})
    for ref in refs:
        if ref.status not in DELETABLE_PROJECT_STATUSES:
            continue
        try:
            async with credential_tx('ask a library delete') as session:
                if not await _still_due(session, person, moment):
                    return
                await _ask_delete(ref.slug)
        except RequestRejectedError as refused:
            logger.warning(
                'user_delete_blocked',
                person=str(person),
                project=ref.slug,
                reason=refused.detail.get('error'),
                message=refused.detail.get('message'),
            )
            report.blocked.setdefault(person, []).append(ref.slug)
        else:
            report.started.setdefault(person, []).append(ref.slug)


async def _tombstone(user_key: int, public_id: uuid.UUID, report: DeleteReport) -> None:
    now = sessions.utc_now()
    async with credential_tx('account tombstone') as session:
        if not await account_deletion.tombstone_user(session, user_key, now):
            return
        await forget_user(session, user_key)
        await accounts.delete_sign_in_leftovers(session, user_key)
        await accounts.revoke_user_sessions(session, user_key, 'user_deleted', now)
        await accounts.revoke_user_keys(session, user_key, now)
        await audit.record_in(
            session,
            'user_deleted',
            'ok',
            audit.AuditContext(),
            subject_user_key=user_key,
            detail={},
        )
    report.tombstoned.append(public_id)


async def run_due(*, now: dt.datetime | None = None) -> DeleteReport:
    """One pass over the people whose grace has ended: start the deletes of their libraries, and make the
    row a tombstone for each whose libraries are all gone."""
    moment = now or sessions.utc_now()
    report = DeleteReport()
    async with credential_tx('people due for deletion') as session:
        due = await account_deletion.people_due_for_deletion(session, moment, DUE_BATCH)
    for user_key, public_id in due:
        async with credential_tx('owned libraries') as session:
            refs = await account_usage.owned_project_refs(session, user_key)
        if refs:
            await _start_deletes(public_id, refs, moment, report)
            continue
        await _tombstone(user_key, public_id, report)
    return report
