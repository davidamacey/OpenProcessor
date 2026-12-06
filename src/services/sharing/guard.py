"""The guard: every share request reaches exactly one library, through this module, or is refused (chapter 15
INTERFACE section 5).

A request names a share, never a library. The guard finds the share through the credentials module, binds the
share as the database actor (``share_actor``: ``op_bind_scope`` itself refuses a share that is not live, so a
revoked link, a removed member, a disabled owner or a library being deleted stops serving at the next
transaction whatever Python believed), binds the library record read-only with the registry's status
refusals, and reads the library's share rule once (:func:`~src.services.library.memories.eligibility.shared_eligibility`).
It answers a :class:`ShareScope` for the request, or refuses with **one** body, 404 ``share_not_found``, for
every "not yours", "not there", "revoked", "wrong library" and "not live in the database": nothing tells a
share that does not exist from one that is not yours. The one other refusal is 410 ``share_expired``, for an
expired link whose visitor holds a valid session (the visitor already knows the link).

Dependencies (``src/routers/curation/sharing/scopes.py``) wrap :func:`album_binding`, :func:`link_binding` and
:func:`partner_binding`; each route's least role is enforced here from ``ROUTE_ROLES``, so a handler cannot
forget it.
"""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from sqlalchemy.exc import DBAPIError

from src.config.project_context import bind_project
from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory, is_share_not_live, share_actor
from src.domain.share_roles import PARTNER, VISITOR, ScopeRole, least_role, role_allows
from src.domain.share_words import SHARE_ROLE_MISSING_WORDS
from src.domain.wire_ids import parse_dashed
from src.services.accounts import sessions
from src.services.library.memories.eligibility import SharedEligibility, shared_eligibility
from src.services.projects.registry import get_project_registry
from src.services.rejections import rejection
from src.services.sharing import credentials
from src.services.sharing.refusals import expired, not_found


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from src.config.projects import ProjectRecord
    from src.db.repos.share_directory import LinkRecord, LinkSessionRecord, PartnerRecord

logger = logging.getLogger(__name__)

SAFE_METHODS: Final = frozenset({'GET', 'HEAD', 'OPTIONS'})
_SERVED_STATUSES: Final = frozenset({'active', 'archived'})
"""A library that is being built, deleted or failed to build serves no share (the one 404)."""


# --- the scope a request holds -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AlbumSource:
    """A person reads an album shared with them."""

    share_key: int
    album_entity_key: int


@dataclass(frozen=True, slots=True)
class LinkPhotos:
    """A visitor reads the photos chosen for a link."""

    link_key: int


@dataclass(frozen=True, slots=True)
class LinkAlbum:
    """A visitor reads the album of an album link."""

    link_key: int
    share_key: int


@dataclass(frozen=True, slots=True)
class PartnerLibrary:
    """A partner reads the library shared with them."""

    partner_key: int


ShareSource = AlbumSource | LinkPhotos | LinkAlbum | PartnerLibrary


@dataclass(frozen=True, slots=True)
class ShareScope:
    """What a share request may read and do: the library, where its photos come from, the role and the share's
    settings, and the library's share rule as it stands now (read once per request)."""

    project: ProjectRecord
    source: ShareSource
    principal_kind: Literal['user', 'link']
    role: ScopeRole
    details: str
    allow_download: bool
    allow_upload: bool
    comments_enabled: bool
    recipient_project_id: uuid.UUID | None
    rule: SharedEligibility
    include_plate_text: bool = False

    @property
    def project_id(self) -> uuid.UUID:
        assert self.project.id is not None  # a registry record has its id
        return self.project.id


def require_role(scope: ShareScope, least: str) -> None:
    """403 ``share_role_missing`` unless the scope's role holds ``least`` (a viewer may not do a contributor's
    act). The person holds a live role, so the share is no secret from them; ``scope_missing`` is for keys."""
    if not role_allows(scope.role, least):
        raise rejection(403, 'share_role_missing', SHARE_ROLE_MISSING_WORDS)


def enforce_route_role(scope: ShareScope, method: str, path_template: str) -> None:
    """The route's least role (``ROUTE_ROLES``) against the scope's. A route with no entry is refused as
    not found: the walk test fails on it before it ships, and the app never serves it."""
    least = least_role(method, path_template)
    if least is None:
        logger.error('share_route_without_role method=%s path=%s', method, path_template)
        raise not_found('route_without_role')
    require_role(scope, least)


# --- binding -----------------------------------------------------------------------------------


def _parse(wire_id: str) -> uuid.UUID:
    parsed = parse_dashed(wire_id)
    if parsed is None:
        raise not_found('malformed_id')
    return parsed


async def _library(slug: str, project_id: uuid.UUID) -> tuple[ProjectRecord, bool]:
    """The library's registry record and whether it binds read-only (archived, or a stale registry)."""
    registry = get_project_registry()
    record = await credentials.lookup_library(registry, slug)
    if record is None or record.id != project_id or record.status not in _SERVED_STATUSES:
        raise not_found('library_not_served')
    await credentials.refresh_config(record)
    return record, record.status == 'archived' or registry.stale


@asynccontextmanager
async def _bound(
    slug: str,
    project_id: uuid.UUID,
    *,
    ref_kind: Literal['album', 'link', 'partner'],
    ref: int,
    user_key: int | None,
    method: str,
    visitor: bool,
) -> AsyncIterator[tuple[ProjectRecord, SharedEligibility]]:
    """The library bound read-only under the share actor, and the share rule read once. The first
    transaction is the database's check: ``share_not_live`` is the one 404."""
    record, read_only = await _library(slug, project_id)
    if read_only and method not in SAFE_METHODS:
        if visitor:
            raise not_found('library_read_only')
        raise rejection(409, 'project_read_only', 'This library is read-only right now.')
    with bind_project(record, read_only=True), share_actor(ref_kind, ref, user_key):
        try:
            async with async_session_factory()() as session:
                rule = await shared_eligibility(session, project_id)
        except DBAPIError as exc:
            if is_share_not_live(exc):
                raise not_found('not_live') from None
            raise
        yield record, rule


def _person(user_key: int | None) -> int:
    if user_key is None:
        raise not_found('no_person')
    return user_key


@asynccontextmanager
async def album_binding(
    share_id: str, *, user_key: int | None, method: str
) -> AsyncIterator[ShareScope]:
    """An album shared with the person ``user_key``: their role comes from ``op_share_role`` (direct and group
    grants, exit rows, an active person and owner), through :func:`credentials.role_of`."""
    person = _person(user_key)
    share = await credentials.album_share(_parse(share_id))
    if share is None:
        raise not_found('unknown_share')
    role = await credentials.role_of(share.share_key, person)
    if role is None:
        raise not_found('no_role')
    own = await credentials.own_library(person)
    async with _bound(
        share.project_slug,
        share.project_id,
        ref_kind='album',
        ref=share.share_key,
        user_key=person,
        method=method,
        visitor=False,
    ) as (record, rule):
        yield ShareScope(
            project=record,
            source=AlbumSource(share.share_key, share.album_entity_key),
            principal_kind='user',
            role=role,  # type: ignore[arg-type]  # op_share_role answers one of the three album roles
            details=share.details,
            allow_download=share.allow_download,
            allow_upload=False,
            comments_enabled=share.comments_enabled,
            recipient_project_id=own,
            rule=rule,
            include_plate_text=share.include_plate_text,
        )


@asynccontextmanager
async def partner_binding(
    partner_id: str, *, user_key: int | None, method: str
) -> AsyncIterator[ShareScope]:
    """A library shared whole with the person ``user_key`` (the partner of the share, nobody else)."""
    person = _person(user_key)
    share = await credentials.partner_share(_parse(partner_id))
    if share is None or share.partner_user_key != person:
        raise not_found('unknown_share')
    async with _bound(
        share.project_slug,
        share.project_id,
        ref_kind='partner',
        ref=share.partner_key,
        user_key=person,
        method=method,
        visitor=False,
    ) as (record, rule):
        yield ShareScope(
            project=record,
            source=PartnerLibrary(share.partner_key),
            principal_kind='user',
            role=PARTNER,
            details=share.details,
            allow_download=share.allow_download,
            allow_upload=False,
            comments_enabled=False,
            recipient_project_id=None,
            rule=rule,
            include_plate_text=share.include_plate_text,
        )


def _link_source(link: LinkRecord) -> ShareSource:
    if link.target == 'album' and link.share_key is not None:
        return LinkAlbum(link.link_key, link.share_key)
    return LinkPhotos(link.link_key)


def judge_link_session(found: LinkSessionRecord | None, link_id: str) -> LinkRecord:
    """The link of a visitor's session, or the refusal: a session of another link, a revoked link (checked
    first, so a revoked and expired link is 404), a session still at the ``gate`` or past its expiry (404),
    and an expired link under a valid session (410)."""
    wanted = _parse(link_id)
    if found is None or found.link.link_id != wanted:
        raise not_found('no_session')
    link = found.link
    now = sessions.utc_now()
    if link.revoked_at is not None:
        raise not_found('revoked')
    if found.state != 'open' or found.session_expires_at <= now:
        raise not_found('session_not_open')
    if link.expires_at <= now:
        raise expired()
    return link


async def each_live_partner[T](
    user_key: int, build: Callable[[ShareScope, PartnerRecord], Awaitable[T]]
) -> list[T]:
    """``build`` of each partner share of the person that is live now, newest share first. Each is bound as the
    partner share, one after the other, so a share that is not live is left out."""
    found: list[T] = []
    for record in await credentials.partner_shares_of(user_key):
        try:
            async with partner_binding(
                str(record.partner_id), user_key=user_key, method='GET'
            ) as scope:
                found.append(await build(scope, record))
        except RequestRejectedError as exc:
            if exc.status_code != 404:
                raise
            logger.info('partner_share_not_live')
    return found


async def _record_of(_scope: ShareScope, record: PartnerRecord) -> PartnerRecord:
    return record


async def live_partner_shares(user_key: int) -> list[PartnerRecord]:
    """The partner shares the person holds that are live now (the shared-people matching reads their libraries)."""
    return await each_live_partner(user_key, _record_of)


@asynccontextmanager
async def link_binding(
    link_id: str, found: LinkSessionRecord | None, *, method: str
) -> AsyncIterator[ShareScope]:
    """A link visitor: ``found`` is the session ``authenticate`` read from the path's cookie."""
    link = judge_link_session(found, link_id)
    assert found is not None  # judge_link_session refused None
    async with _bound(
        link.project_slug,
        link.project_id,
        ref_kind='link',
        ref=found.session_key,
        user_key=None,
        method=method,
        visitor=True,
    ) as (record, rule):
        yield ShareScope(
            project=record,
            source=_link_source(link),
            principal_kind='link',
            role=VISITOR,
            details=link.details,
            allow_download=link.allow_download,
            allow_upload=link.allow_upload,
            comments_enabled=False,
            recipient_project_id=None,
            rule=rule,
            include_plate_text=link.include_plate_text,
        )
