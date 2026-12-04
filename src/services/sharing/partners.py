"""Partner sharing: a library's owner gives one person a read-only view of the whole library (chapter 15
INTERFACE sections 4, 6 and 11, lane L-PA).

The owner makes, edits and ends the shares inside their own library (``project_tx`` under their actor), and only
the library's owner does: a person who is not its owner is told the library does not exist. A share holds the
details choice (what a viewer learns about a photo; the library's location policy narrows it) and whether
downloads are allowed. The partner reads the library through the guard (``guard.partner_binding``) and the one
share read path (``views``): every photo, count and month passes ``where_shared``, so nothing hidden, archived,
trashed, unprocessed, kept out by a rule or a video is ever served, and ending a share is the partner's next
request answering 404 (``op_bind_scope`` finds no row).

The partner's own list spans libraries, so it is read in a deployment transaction under the system actor
(``src.db.scope_allowlist``) with the person's own key; each library is then bound as the partner share and read
under it. A share that is not live (the owner disabled or deleting, the share just ended) is left out of the
list, never reported.
"""

from __future__ import annotations

import logging
import uuid
from typing import TYPE_CHECKING

from src.core.exceptions import RequestRejectedError
from src.db.repos import partner_shares as repo
from src.db.repos.project_members import owner_key_of
from src.db.session import async_session_factory, deployment_tx, project_tx, system_actor
from src.domain.export_words import allowed_values
from src.domain.share_words import (
    MAX_PARTNER_LIBRARIES,
    MAX_PARTNERS_PER_LIBRARY,
    NO_PARTNERS_WORDS,
    PARTNER_REFUSAL_WORDS,
)
from src.domain.video_track_time import iso_utc
from src.schemas.curation.sharing import PartnerCreate, PartnerEdit, PartnerShare, PartnerShares
from src.schemas.curation.sharing_reads import PartnerLibrary, SharedPartners
from src.services.accounts import audit
from src.services.curation.location_policy_store import read_location_policy
from src.services.rejections import rejection
from src.services.sharing import credentials, directory, guard, views
from src.services.sharing.email import outbox
from src.services.sharing.refusals import not_found


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.share_directory import PartnerRecord
    from src.schemas.curation.config_common import ErrorCode
    from src.services.accounts.audit import AuditContext

logger = logging.getLogger(__name__)

_REFUSALS: dict[str, tuple[int, ErrorCode]] = {
    'share_self': (422, 'share_self'),
    'share_unknown_user': (422, 'share_unknown_user'),
    'share_details_refused': (422, 'share_details_refused'),
    'partner_exists': (409, 'name_conflict'),
    'too_many_partners': (409, 'validation_failed'),
    'partner_not_found': (404, 'not_found'),
}


def _refused(code: str) -> RequestRejectedError:
    status, error = _REFUSALS[code]
    return rejection(
        status, error, PARTNER_REFUSAL_WORDS[code].format(partners=MAX_PARTNERS_PER_LIBRARY)
    )


def partner_base(api_prefix: str, partner_id: str) -> str:
    """The prefix of every picture URL of a partner share (the owner's own ``/images`` URLs never leave)."""
    return f'{api_prefix}/shared/partners/{uuid.UUID(partner_id)}'


# --- the owner's side --------------------------------------------------------------------------------


async def _require_owner(session: AsyncSession, project: uuid.UUID, user_key: int | None) -> int:
    """The acting person, when they own the library; anyone else is told the library does not exist."""
    if user_key is None or await owner_key_of(session, project) != user_key:
        raise rejection(404, 'project_not_found', 'no such project')
    return user_key


def _wire_id(raw: str, code: str) -> uuid.UUID:
    try:
        return uuid.UUID(raw)
    except ValueError:
        raise _refused(code) from None


async def _refuse_details(details: str) -> None:
    """The library's location policy narrows what a share may show: a choice it does not allow is refused.
    The policy is read fresh, never from the few-seconds cache: this is a privacy gate."""
    policy, _revision = await read_location_policy(fresh=True)
    if details not in allowed_values(policy):
        raise _refused('share_details_refused')


def _view(row: repo.LibraryPartner, picks: dict[int, directory.Pick]) -> PartnerShare:
    pick = picks.get(row.partner_user_key)
    return PartnerShare(
        partner_id=str(row.partner_id),
        user_id=str(pick.user_id) if pick else str(uuid.UUID(int=0)),
        display_name=pick.display_name if pick else '',
        details=row.details,
        allow_download=row.allow_download,
        created_at=iso_utc(row.created_at),
    )


async def list_partners(project: uuid.UUID, user_key: int | None) -> PartnerShares:
    """The library's partners, oldest first, with their names (owner only)."""
    async with async_session_factory()() as session, project_tx(session, project):
        await _require_owner(session, project, user_key)
        rows = await repo.partners_of_library(session, project, MAX_PARTNERS_PER_LIBRARY)
    picks = await directory.picks_of({r.partner_user_key for r in rows})
    return PartnerShares(partners=[_view(r, picks) for r in rows])


async def create_partner(
    project: uuid.UUID, user_key: int | None, body: PartnerCreate, context: AuditContext
) -> PartnerShare:
    """Share the library with one active person: ``share_self``, ``share_unknown_user`` (nobody, not yet set up,
    disabled or gone), ``share_details_refused``, ``partner_exists`` (one share per person) or
    ``too_many_partners``. The ``partner_added`` email row and the audit row are written with the share, so a
    refused or rolled-back share leaves neither."""
    wanted = _wire_id(body.user_id, 'share_unknown_user')
    active = await directory.active_keys({wanted})
    partner = active.get(wanted)
    if partner is None:
        raise _refused('share_unknown_user')
    await _refuse_details(body.details)
    picks = await directory.picks_of({k for k in (user_key, partner) if k is not None})
    async with async_session_factory()() as session, project_tx(session, project):
        owner = await _require_owner(session, project, user_key)
        if partner == owner:
            raise _refused('share_self')
        if await repo.count_of_library(session, project) >= MAX_PARTNERS_PER_LIBRARY:
            raise _refused('too_many_partners')
        made = await repo.insert_partner(
            session,
            project,
            owner_user_key=owner,
            partner_user_key=partner,
            details=body.details,
            allow_download=body.allow_download,
        )
        if made is None:
            raise _refused('partner_exists')
        await audit.record_in(
            session,
            'partner_added',
            'ok',
            context,
            subject_user_key=owner,
            project_id=project,
            detail={'partner_id': str(made.partner_id)},
        )
        await outbox.enqueue(
            session,
            partner,
            'partner_added',
            {'partner_id': str(made.partner_id), 'owner': str(picks[owner].user_id)},
            f'partner_added:{made.partner_id}',
        )
    return _view(made, picks)


async def edit_partner(
    project: uuid.UUID,
    user_key: int | None,
    partner_id: str,
    body: PartnerEdit,
) -> PartnerShare:
    """Change the details choice or the download switch of a share of this library (owner only); a field not
    sent stays. The partner's next request reads the new choice."""
    wanted = _wire_id(partner_id, 'partner_not_found')
    if body.details is not None:
        await _refuse_details(body.details)
    async with async_session_factory()() as session, project_tx(session, project):
        await _require_owner(session, project, user_key)
        found = await repo.partner_of_library(session, project, wanted)
        if found is None:
            raise _refused('partner_not_found')
        details = found.details if body.details is None else body.details
        allow = found.allow_download if body.allow_download is None else body.allow_download
        await repo.update_partner(session, found.partner_key, details=details, allow_download=allow)
    picks = await directory.picks_of({found.partner_user_key})
    return _view(found._replace(details=details, allow_download=allow), picks)


async def revoke_partner(
    project: uuid.UUID, user_key: int | None, partner_id: str, context: AuditContext
) -> None:
    """End a share (owner only): the partner's next request answers 404. The audit row (the owner's own log: the
    audit insert reads its row back, which only the subject's own scope may) is written with it."""
    wanted = _wire_id(partner_id, 'partner_not_found')
    async with async_session_factory()() as session, project_tx(session, project):
        owner = await _require_owner(session, project, user_key)
        found = await repo.partner_of_library(session, project, wanted)
        if found is None:
            raise _refused('partner_not_found')
        await repo.delete_partner(session, found.partner_key)
        await audit.record_in(
            session,
            'partner_revoked',
            'ok',
            context,
            subject_user_key=owner,
            project_id=project,
            detail={'partner_id': str(found.partner_id)},
        )


# --- the partner's side ------------------------------------------------------------------------------


async def library_view(scope: guard.ShareScope, record: PartnerRecord) -> PartnerLibrary:
    """The library page of a partner share: the library's title, the owner's name, the number of shared photos
    and the month counts, each counted under ``where_shared`` by the page's own predicate (never from the
    library's summary tables, which count hidden rule effects differently). The page holds no video."""
    count = await views.shared_count(scope)
    months, undated = await views.partner_months(scope)
    names = await credentials.display_names([record.owner_user_key])
    return PartnerLibrary(
        partner_id=str(record.partner_id),
        title=scope.project.display_name,
        owner_name=names.get(record.owner_user_key, ''),
        details=scope.details,
        allow_download=scope.allow_download,
        n_photos=count.n,
        months=months,
        undated=undated,
    )


async def library_of(scope: guard.ShareScope, partner_id: str) -> PartnerLibrary:
    """``GET {R}/partners/{partner_id}`` for a scope the guard bound."""
    record = await credentials.partner_share(uuid.UUID(partner_id))
    if record is None:
        raise not_found('partner_gone')
    return await library_view(scope, record)


async def _records_of(user_key: int) -> list[PartnerRecord]:
    with system_actor('partner shares of a person'):
        async with async_session_factory()() as session, deployment_tx(session, 'partner shares'):
            return await repo.partners_of_person(
                session, user_key, after=None, limit=MAX_PARTNER_LIBRARIES
            )


async def libraries_shared_with(user_key: int) -> SharedPartners:
    """The libraries shared as a partner with this person, newest share first. Each is bound as the partner
    share, one after the other, so a share that is not live is left out; with none, the served sentence."""
    found: list[PartnerLibrary] = []
    for record in await _records_of(user_key):
        try:
            async with guard.partner_binding(
                str(record.partner_id), user_key=user_key, method='GET'
            ) as scope:
                found.append(await library_view(scope, record))
        except RequestRejectedError as exc:
            if exc.status_code != 404:
                raise
            logger.info('partner_share_not_live')
    return SharedPartners(partners=found, sentence=None if found else NO_PARTNERS_WORDS)
