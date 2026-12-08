"""Album shares (chapter 15 INTERFACE sections 4, 6 and 11): the owner's dialog and what a recipient does.

**The owner** shares an album with people and groups as viewer, contributor or editor, sees what the share
leaves out and why, changes the settings, and ends a grant or the whole share at once. Every statement runs in
the library's ``project_tx`` under the owner's own actor; a grant, a role change and a stop are audit rows in the
same transaction, and a new grantee's email is one outbox row in it (a rolled-back grant leaves none).

**A recipient** finds their albums under "Shared with me" and does what their role allows. An editor's acts are
the library's own album functions (``albums.patch_album``, ``albums.reorder``, ``album_members.change_members``)
called under the share actor, so each is one operation with its claims, folds and undo, and every claim carries
the editor as its ``actor_user_key`` (the database stamps the person the transaction is bound to). Taking photos
out removes them from the album and never trashes them. Nothing here works out a role: the guard binds the
share (``op_share_role``) and the scope carries the answer.

Nothing is cached: a grant, a revoke, a group change and an exit are read at the next request.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Final
from urllib.parse import urlsplit

from src.config.accounts import account_settings
from src.config.curation_accessors import base_curation_config
from src.core.exceptions import RequestRejectedError
from src.db.repos import album_shares as repo, library_albums, user_groups
from src.db.session import async_session_factory, project_tx
from src.domain.export_words import NOT_ALLOWED_BY_POLICY, allowed_values
from src.domain.share_roles import role_allows
from src.domain.share_words import (
    DEFAULT_DETAILS_ORDER,
    DEFAULT_EXPIRY_DAYS,
    DETAILS_WORDS,
    EDITOR,
    EXPIRY_DAYS,
    GRANT_NOT_FOUND_WORDS,
    NOTHING_SHARED_WITH_ME_WORDS,
    PERSON_LEFT_NAME,
    PUBLIC_URL_MISSING_WORDS,
    PUBLIC_URL_NEEDS_HTTPS_WORDS,
    REMOVE_AT_A_TIME_WORDS,
    REMOVE_ONLY_OWN_WORDS,
    ROLE_WORDS,
    SHARE_DETAILS_REFUSED_WORDS,
    SHARE_FAVOURITES_WORDS,
    SHARE_SELF_WORDS,
    SHARE_TOO_MANY_GRANTS_WORDS,
    SHARE_UNKNOWN_GROUP_WORDS,
    SHARE_UNKNOWN_USER_WORDS,
    THIS_DEVICE_ONLY_WORDS,
    UPLOAD_BYTES_DEFAULT,
    UPLOAD_FILES_DEFAULT,
    expiry_label,
)
from src.domain.video_track_time import iso_utc
from src.domain.wire_ids import parse_dashed, to_uuid
from src.schemas.curation.library_browse import AlbumPatch
from src.schemas.curation.library_organise import LibrarySelection, TrashRequest
from src.schemas.curation.sharing import (
    LINK_UPLOAD_BYTES_MAX,
    LINK_UPLOAD_FILES_MAX,
    MAX_COMMENT,
    MAX_GRANTS,
    MAX_GROUP_MEMBERS,
    MAX_GROUP_NAME,
    MAX_GUEST_NAME,
    MAX_LINK_PHOTOS,
    SLUG_MAX,
    SLUG_MIN,
    AlbumShare,
    AlbumShareSettings,
    DetailsChoice,
    ExpiryChoice,
    Grant,
    GrantCreate,
    GrantEdit,
    PublicUrlState,
    RoleChoice,
    ShareChoices,
    ShareLimits,
)
from src.schemas.curation.sharing_reads import (
    SharedAlbum,
    SharedAlbumEdit,
    SharedOrder,
    SharedRemove,
    SharedWithMe,
)
from src.services.accounts import audit
from src.services.curation.location_policy_store import read_location_policy
from src.services.library import album_members, albums
from src.services.rejections import rejection
from src.services.sharing import credentials, directory, guard, views
from src.services.sharing.email import outbox
from src.services.sharing.refusals import not_found
from src.services.sharing.remote_access import host_of


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.library_albums import AlbumRow
    from src.services.accounts.audit import AuditContext

SHARED_PATH: Final = '/shared/albums/'
"""Where an album share's pictures are served, under the API prefix (the route lane's own prefix)."""


def album_base(share_id: uuid.UUID | str) -> str:
    """The prefix every picture URL of an album share is built from (``<api>/shared/albums/<share_id>``)."""
    return f'{base_curation_config().api_prefix}{SHARED_PATH}{share_id}'


# --- the owner: choices -------------------------------------------------------------------------------


def public_address() -> tuple[str | None, PublicUrlState, str | None]:
    """The address links are built from, its state and the sentence that goes with it: none set, a loopback
    address a link works on this computer only from, or a secure public one. A plain ``http`` address of any
    other host is refused as no address (a visitor's browser drops the link cookie over ``http``)."""
    origin = account_settings().public_origin
    if origin is None:
        return None, 'missing', PUBLIC_URL_MISSING_WORDS
    parts = urlsplit(origin)
    if parts.scheme == 'https':
        return origin, 'https', None
    if parts.scheme == 'http' and host_of(parts.hostname or '') == 'loopback':
        return origin, 'this_device_only', THIS_DEVICE_ONLY_WORDS
    return None, 'missing', PUBLIC_URL_NEEDS_HTTPS_WORDS


async def _policy() -> tuple[str, ...]:
    """The details choices the library's location policy allows (a policy nobody wrote fails closed: 503)."""
    policy, _revision = await read_location_policy(fresh=True)
    try:
        return allowed_values(policy)
    except ValueError:
        raise rejection(
            503, 'rules_unreadable', "the library's location policy could not be read"
        ) from None


def _default_details(allowed: Sequence[str]) -> str:
    for choice in DEFAULT_DETAILS_ORDER:
        if choice in allowed:
            return choice
    msg = 'no details choice is allowed'  # every policy allows strip
    raise RuntimeError(msg)


async def share_choices() -> ShareChoices:
    """``GET {L}/shares/choices``: every role, details choice, expiry and bound the share dialog offers here,
    each with its served words. A details choice the library's location policy refuses is listed with the
    reason, never left out."""
    allowed = await _policy()
    default = _default_details(allowed)
    address, state, sentence = public_address()
    return ShareChoices(
        roles=[RoleChoice(value=r.value, label=r.label, help=r.help) for r in ROLE_WORDS],
        details=[
            DetailsChoice(
                value=d.value,
                label=d.label,
                help=d.help,
                allowed=d.value in allowed,
                reason=None if d.value in allowed else NOT_ALLOWED_BY_POLICY,
                default=d.value == default,
            )
            for d in DETAILS_WORDS
        ],
        expiries=[
            ExpiryChoice(days=d, label=expiry_label(d), default=d == DEFAULT_EXPIRY_DAYS)
            for d in EXPIRY_DAYS
        ],
        limits=ShareLimits(
            grants_max=MAX_GRANTS,
            group_members_max=MAX_GROUP_MEMBERS,
            link_photos_max=MAX_LINK_PHOTOS,
            slug_min=SLUG_MIN,
            slug_max=SLUG_MAX,
            comment_max=MAX_COMMENT,
            guest_name_max=MAX_GUEST_NAME,
            group_name_max=MAX_GROUP_NAME,
            upload_files_default=UPLOAD_FILES_DEFAULT,
            upload_files_max=LINK_UPLOAD_FILES_MAX,
            upload_bytes_default=UPLOAD_BYTES_DEFAULT,
            upload_bytes_max=LINK_UPLOAD_BYTES_MAX,
        ),
        public_url=address,
        public_url_state=state,
        public_url_sentence=sentence,
    )


# --- the owner: the share of one album ------------------------------------------------------------------


def _owner(context: AuditContext) -> int:
    """The person acting. An audit row's subject is the actor too: the insert reads its row back through the
    select policy, which shows a person only the rows about themselves; the grantee is named in the detail."""
    if context.actor_user_key is None:
        raise not_found('no_person')
    return context.actor_user_key


async def _album(session: AsyncSession, project: uuid.UUID, album_id: str) -> AlbumRow:
    """The live album of the library; the Favourites album is not an album that can be shared."""
    if albums.is_favourites(project, album_id):
        raise rejection(409, 'read_only', SHARE_FAVOURITES_WORDS)
    return await albums.album_row(session, project, album_id)


def _wire_grant(row: repo.GrantRow, picks: dict[int, directory.Pick]) -> Grant:
    pick = None if row.grantee_user_key is None else picks.get(row.grantee_user_key)
    if row.group_id is not None:
        name, user_id, group_id = row.group_name or '', None, str(row.group_id)
    else:
        name = PERSON_LEFT_NAME if pick is None else pick.display_name
        user_id, group_id = (None if pick is None else str(pick.user_id)), None
    return Grant(
        grant_id=str(row.grant_id),
        user_id=user_id,
        group_id=group_id,
        name=name,
        role=row.role,
        n_members=row.n_members,
        created_at=iso_utc(row.created_at),
    )


async def _view(project: uuid.UUID, album_id: str) -> AlbumShare:
    """The share of an album as the dialog shows it: settings (the defaults when it is not shared), grants and
    what the share leaves out."""
    allowed = await _policy()
    async with async_session_factory()() as session, project_tx(session, project):
        album = await _album(session, project, album_id)
        share = await repo.share_of_album(session, project, album.entity_key)
        grants = [] if share is None else await repo.grants_of_share(session, share.share_key)
    picks = await directory.picks_of([g.grantee_user_key for g in grants if g.grantee_user_key])
    left_out = await views.not_shared(project, album.entity_key)
    settings = AlbumShareSettings(
        details=share.details if share else _default_details(allowed),
        allow_download=True if share is None else share.allow_download,
        comments_enabled=True if share is None else share.comments_enabled,
        include_plate_text=False if share is None else share.include_plate_text,
    )
    return AlbumShare(
        album_id=album.entity_id,
        shared=share is not None,
        share_id=None if share is None else str(share.share_id),
        settings=settings,
        grants=[_wire_grant(g, picks) for g in grants],
        not_shared=left_out,
    )


async def read_share(project: uuid.UUID, album_id: str) -> AlbumShare:
    """``GET {L}/albums/{album_id}/share``."""
    return await _view(project, album_id)


async def put_settings(
    project: uuid.UUID, album_id: str, body: AlbumShareSettings, context: AuditContext
) -> AlbumShare:
    """``PUT {L}/albums/{album_id}/share``: what every person of the share is allowed. The first call shares
    the album (with nobody yet). The details choice must be one the location policy allows (422)."""
    owner = _owner(context)
    if body.details not in await _policy():
        raise rejection(422, 'share_details_refused', SHARE_DETAILS_REFUSED_WORDS)
    async with async_session_factory()() as session, project_tx(session, project):
        album = await _album(session, project, album_id)
        share = await repo.ensure_share(
            session, project, album.entity_key, details=body.details, created_by=owner
        )
        await repo.update_settings(
            session,
            share.share_key,
            details=body.details,
            allow_download=body.allow_download,
            comments_enabled=body.comments_enabled,
            include_plate_text=body.include_plate_text,
        )
    return await _view(project, album_id)


# --- the owner: grants ---------------------------------------------------------------------------------


async def _grantee_keys(
    session: AsyncSession, owner: int, body: GrantCreate
) -> tuple[int | None, int | None, list[int]]:
    """``(user key, group key, the people who will be told)`` of a grant's grantee, or the 422."""
    if body.user_id is not None:
        wanted = parse_dashed(body.user_id)
        if wanted is None:
            raise rejection(422, 'share_unknown_user', SHARE_UNKNOWN_USER_WORDS)
        found = (await directory.active_keys([wanted])).get(wanted)
        if found is None:
            raise rejection(422, 'share_unknown_user', SHARE_UNKNOWN_USER_WORDS)
        if found == owner:
            raise rejection(422, 'share_self', SHARE_SELF_WORDS)
        return found, None, [found]
    assert body.group_id is not None  # the model names exactly one
    group_id = parse_dashed(body.group_id)
    if group_id is None:
        raise rejection(422, 'share_unknown_user', SHARE_UNKNOWN_GROUP_WORDS)
    group = await user_groups.owned_group(session, owner, group_id)
    if group is None:
        raise rejection(422, 'share_unknown_user', SHARE_UNKNOWN_GROUP_WORDS)
    members = (await user_groups.members_of_groups(session, [group.group_key]))[group.group_key]
    return None, group.group_key, [m for m in members if m != owner]


async def _tell(
    session: AsyncSession, share_id: uuid.UUID, owner_id: uuid.UUID, people: Sequence[int]
) -> None:
    """One ``album_shared`` row for each person: the key names the person and the share, so a person who
    already holds the album, or is added by a second grant, is told once."""
    for person in people:
        await outbox.enqueue(
            session,
            person,
            'album_shared',
            {'share_id': str(share_id), 'by': str(owner_id)},
            f'album_shared:{share_id}:{person}',
        )


async def add_grant(
    project: uuid.UUID, album_id: str, body: GrantCreate, context: AuditContext
) -> AlbumShare:
    """``POST {L}/albums/{album_id}/share/grants``: give a person or a group a role. A grantee who has one
    already gets the new role (no second grant, no second email). 422 ``share_self``, ``share_unknown_user``."""
    owner = _owner(context)
    owner_id = (await directory.picks_of([owner]))[owner].user_id
    default = _default_details(await _policy())
    async with async_session_factory()() as session, project_tx(session, project):
        album = await _album(session, project, album_id)
        user, group, told = await _grantee_keys(session, owner, body)
        share = await repo.ensure_share(
            session, project, album.entity_key, details=default, created_by=owner
        )
        if len(await repo.grants_of_share(session, share.share_key)) >= MAX_GRANTS:
            raise rejection(
                422,
                'validation_failed',
                SHARE_TOO_MANY_GRANTS_WORDS.format(grants=MAX_GRANTS),
            )
        wrote = await repo.put_grant(
            session,
            project,
            share.share_key,
            user_key=user,
            group_key=group,
            role=body.role,
            created_by=owner,
        )
        if wrote.created:
            await _tell(session, share.share_id, owner_id, told)
        await audit.record_in(
            session,
            'share_granted' if wrote.created else 'share_grant_changed',
            'ok',
            context,
            subject_user_key=owner,
            project_id=project,
            detail={
                'share_id': str(share.share_id),
                'grant_id': str(wrote.grant_id),
                'role': body.role,
                'grantee_user_id': body.user_id,
                'grantee_group_id': body.group_id,
            },
        )
    return await _view(project, album_id)


async def _share_and_grant(
    session: AsyncSession, project: uuid.UUID, album_id: str, grant_id: uuid.UUID
) -> tuple[repo.ShareRow, repo.GrantRow]:
    album = await _album(session, project, album_id)
    share = await repo.share_of_album(session, project, album.entity_key)
    found = None if share is None else await repo.grant_of_share(session, share.share_key, grant_id)
    if share is None or found is None:
        raise rejection(404, 'not_found', GRANT_NOT_FOUND_WORDS)
    return share, found


async def edit_grant(
    project: uuid.UUID, album_id: str, grant_id: uuid.UUID, body: GrantEdit, context: AuditContext
) -> AlbumShare:
    """``PATCH {L}/albums/{album_id}/share/grants/{grant_id}``: change a role; it holds at the person's next
    request."""
    async with async_session_factory()() as session, project_tx(session, project):
        share, _found = await _share_and_grant(session, project, album_id, grant_id)
        await repo.set_grant_role(session, share.share_key, grant_id, body.role)
        await audit.record_in(
            session,
            'share_grant_changed',
            'ok',
            context,
            subject_user_key=_owner(context),
            project_id=project,
            detail={'share_id': str(share.share_id), 'grant_id': str(grant_id), 'role': body.role},
        )
    return await _view(project, album_id)


async def remove_grant(
    project: uuid.UUID, album_id: str, grant_id: uuid.UUID, context: AuditContext
) -> AlbumShare:
    """``DELETE {L}/albums/{album_id}/share/grants/{grant_id}``: the person or group loses the album at once."""
    async with async_session_factory()() as session, project_tx(session, project):
        share, _found = await _share_and_grant(session, project, album_id, grant_id)
        await repo.delete_grant(session, share.share_key, grant_id)
        await audit.record_in(
            session,
            'share_revoked',
            'ok',
            context,
            subject_user_key=_owner(context),
            project_id=project,
            detail={'share_id': str(share.share_id), 'grant_id': str(grant_id)},
        )
    return await _view(project, album_id)


async def stop_sharing(project: uuid.UUID, album_id: str, context: AuditContext) -> None:
    """``DELETE {L}/albums/{album_id}/share``: the share row and everything under it (grants, links with their
    visitors, activity, who added what) go in one statement. An album that is not shared stays so."""
    async with async_session_factory()() as session, project_tx(session, project):
        album = await _album(session, project, album_id)
        share = await repo.share_of_album(session, project, album.entity_key)
        if share is None:
            return
        await repo.delete_share(session, share.share_key)
        await audit.record_in(
            session,
            'share_revoked',
            'ok',
            context,
            subject_user_key=_owner(context),
            project_id=project,
            detail={'share_id': str(share.share_id)},
        )


# --- the recipient: what is shared with me -----------------------------------------------------------------


async def _album_of(user_key: int, share_id: uuid.UUID) -> SharedAlbum | None:
    """The album of one share as its recipient sees it, or ``None`` when its library no longer serves it (the
    one 404 of the guard: a library being deleted, an owner who is disabled)."""
    try:
        async with guard.album_binding(str(share_id), user_key=user_key, method='GET') as scope:
            return await views.shared_album(scope, str(share_id), base=album_base(share_id))
    except RequestRejectedError as exc:
        if exc.status_code == 404:
            return None
        raise


async def shared_with_me(user_key: int) -> SharedWithMe:
    """``GET {R}``: the albums shared with the person, direct and by group, newest share first (S3). Each is
    read in its own library under the share's rule, so its count and cover are what the person may see."""
    found = await credentials.shares_of_person(user_key, limit=MAX_GRANTS)
    served = [await _album_of(user_key, row.share.share_id) for row in found]
    shown = [album for album in served if album is not None]
    return SharedWithMe(albums=shown, sentence=None if shown else NOTHING_SHARED_WITH_ME_WORDS)


# --- the recipient: what the role allows --------------------------------------------------------------------


def _source(scope: guard.ShareScope) -> guard.AlbumSource:
    """The album share of the scope: these acts are mounted on an album share only."""
    source = scope.source
    if not isinstance(source, guard.AlbumSource):
        raise not_found('not_an_album_share')
    return source


async def _album_wire_id(scope: guard.ShareScope) -> str:
    """The library's own id of the shared album, for the library's album functions."""
    key = _source(scope).album_entity_key
    async with views.share_read(scope) as session:
        rows = await library_albums.album_rows(
            session, [key], scope.rule.where_shared, scope.rule.params
        )
    row = rows.get(key)
    if row is None or not row.visible:
        raise not_found('album_gone')
    return row.entity_id


async def edit_album(scope: guard.ShareScope, share_id: str, body: SharedAlbumEdit) -> SharedAlbum:
    """``PATCH {R}/albums/{share_id}`` (an editor): the title, description and cover, as the library's own
    ``album_edit`` operation under the editor's name. A cover must be a photo the share shows.

    Raises:
        RevisionConflictError: ``expected_revision`` is not the album's (409).
    """
    if body.cover_image_id is not None:
        await views.photo_key_of(scope, body.cover_image_id)
    patch = AlbumPatch(
        title=body.title,
        description=body.description,
        cover_image_id=body.cover_image_id,
        expected_revision=body.expected_revision,
    )
    await albums.patch_album(scope.project_id, await _album_wire_id(scope), patch)
    return await views.shared_album(scope, share_id, base=album_base(share_id))


async def reorder_album(scope: guard.ShareScope, share_id: str, body: SharedOrder) -> SharedAlbum:
    """``PUT {R}/albums/{share_id}/order`` (an editor): move photos to just after another, as the library's own
    reorder (one operation the owner can undo).

    Raises:
        RevisionConflictError: ``expected_revision`` is not the album's (409).
    """
    await albums.reorder(
        scope.project_id,
        await _album_wire_id(scope),
        body.image_ids,
        body.after_image_id,
        body.expected_revision,
    )
    return await views.shared_album(scope, share_id, base=album_base(share_id))


async def remove_photos(
    scope: guard.ShareScope, share_id: str, user_key: int, body: SharedRemove
) -> SharedAlbum:
    """``DELETE {R}/albums/{share_id}/photos``: take photos out of the album, never into the trash. An editor
    may take any photo the share shows, a contributor only the photos they added. One refusal (422) for a
    photo that is not removable by this person, whatever the reason, so the answer tells nothing about the
    library; nothing is taken out when any one is refused.

    More than the library's inline limit would start a background job, which runs as the person who asked and
    a recipient is no member of the library: the request is refused instead (422).
    """
    asked = list(dict.fromkeys(body.image_ids))
    if len(asked) > album_members.INLINE_MAX:
        raise rejection(
            422, 'validation_failed', REMOVE_AT_A_TIME_WORDS.format(photos=album_members.INLINE_MAX)
        )
    source = _source(scope)
    wanted = [to_uuid(i) for i in asked]
    async with views.share_read(scope) as session:
        found = await repo.removable_photos(
            session,
            scope.project_id,
            album=source.album_entity_key,
            share_key=source.share_key,
            user_key=user_key,
            where_shared=scope.rule.where_shared,
            params=scope.rule.params,
            image_ids=wanted,
            only_mine=not role_allows(scope.role, EDITOR),
        )
    if len(found) != len(wanted):
        raise rejection(422, 'validation_failed', REMOVE_ONLY_OWN_WORDS)
    selection = LibrarySelection(image_ids=asked)
    await album_members.change_members(
        scope.project_id,
        await _album_wire_id(scope),
        'remove',
        TrashRequest(selection=selection),
    )
    async with async_session_factory()() as session, project_tx(session, scope.project_id):
        await repo.forget_contributions(session, source.share_key, list(found.values()))
    return await views.shared_album(scope, share_id, base=album_base(share_id))


async def leave(
    scope: guard.ShareScope, share_id: str, user_key: int, context: AuditContext
) -> None:
    """``DELETE {R}/albums/{share_id}/membership``: the person leaves the share. A direct grant is deleted; a
    grant held through a group is answered by an exit row (the person stays in the group and a grant made to
    them later still reaches them)."""
    source = _source(scope)
    async with async_session_factory()() as session, project_tx(session, scope.project_id):
        direct = await repo.delete_direct_grant(session, source.share_key, user_key)
        if await repo.holds_group_grant(session, source.share_key, user_key):
            await repo.put_exit(session, scope.project_id, source.share_key, user_key)
        elif not direct:
            return
        await audit.record_in(
            session,
            'share_left',
            'ok',
            context,
            subject_user_key=user_key,
            project_id=scope.project_id,
            detail={'share_id': str(share_id)},
        )
