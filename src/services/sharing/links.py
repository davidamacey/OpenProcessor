"""The owner's side of public links: make, list, edit, rotate and revoke (chapter 15 INTERFACE section 7,
items 1 and 2).

A link is the library owner's act, each with an audit row written in the same transaction as the change. The
key is ``secrets.token_urlsafe(32)`` (W3C capability URLs, https://www.w3.org/TR/capability-urls/: an
unguessable address is the credential); only its SHA-256 is stored, the answer carries the address once and
nothing keeps the key. A link with a custom address (``slug``) has no key and must have a password, because the
address is public. Every change that weakens access (a revoke, a rotated key, a changed or removed password) ends
the link's visitor sessions in the same transaction; a visitor's next request then finds no session and gets
the one 404.

Addresses are built from ``OP_PUBLIC_URL`` (chapter 13): never from the request, so a spoofed ``Host`` or
``X-Forwarded-Proto`` cannot put another site's name in a link. A non-loopback ``http`` address is refused
(a browser drops the ``Secure`` visitor cookie over plain ``http`` beyond ``localhost``); a loopback ``http``
address is accepted with the served warning that the link works on this computer only.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import re
import secrets
import uuid
from typing import TYPE_CHECKING, Any, Final

from src.config.accounts import account_settings
from src.db.repos import album_shares, library_albums, share_directory, share_links as repo
from src.db.repos.photos import photo_keys_by_image_id
from src.db.session import project_tx
from src.domain import export_words
from src.domain.share_words import (
    DEFAULT_EXPIRY_DAYS,
    LINK_COPY_ADDRESS_WORDS,
    LINK_COUNT_CAP,
    LINK_DETAILS_REFUSED_WORDS,
    LINK_KEY_BYTES,
    LINK_LEFT_OUT_WORDS,
    LINK_NEEDS_HTTPS_WORDS,
    LINK_NEEDS_PUBLIC_URL_WORDS,
    LINK_NOT_FOUND_WORDS,
    LINK_NOT_ROTATABLE_WORDS,
    LINK_PHOTOS_NONE_WORDS,
    LINK_SLUG_ADDRESS_FORM_WORDS,
    LINK_SLUG_ADDRESS_WORDS,
    LINK_SLUG_NEEDS_PASSWORD_WORDS,
    LINK_SLUG_TAKEN_WORDS,
    LINK_THIS_DEVICE_ONLY_WORDS,
    LINK_UPLOADS_ALBUM_ONLY_WORDS,
    UPLOAD_BYTES_DEFAULT,
    UPLOAD_FILES_DEFAULT,
)
from src.domain.wire_ids import WireIdError, parse_dashed
from src.schemas.curation.library_organise import LibrarySelection
from src.schemas.curation.sharing import (
    MAX_LINK_PHOTOS,
    SLUG_PATTERN,
    LinkCreate,
    LinkEdit,
    ShareLink,
    ShareLinkCreated,
    ShareLinks,
)
from src.services.accounts import audit, passwords, sessions
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.curation.location_policy_store import read_location_policy
from src.services.library import albums
from src.services.library.memories.eligibility import shared_eligibility
from src.services.library.send_to_project import resolve_photos_to_send
from src.services.rejections import rejection
from src.services.sharing import albums as share_albums


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.library_albums import AlbumRow
    from src.services.library.memories.eligibility import SharedEligibility

CURSOR_SORT: Final = 'share_links'
PAGE_DEFAULT: Final = 50
PAGE_MAX: Final = 100
_SLUG: Final = re.compile(SLUG_PATTERN)


@dataclasses.dataclass(frozen=True, slots=True)
class PublicAddress:
    """The address links are built from and how far it reaches."""

    origin: str
    this_device_only: bool


# --- the address and the key ------------------------------------------------------------------------


def public_address() -> PublicAddress:
    """The configured ``OP_PUBLIC_URL`` as links use it, classified by the one function the share dialog also
    reads (:func:`src.services.sharing.albums.public_address`).

    Raises:
        RequestRejectedError: 409 ``share_public_url_missing`` when none is set, 409 ``share_needs_https`` when
            it is plain ``http`` on any host but this computer.
    """
    origin, state, _sentence = share_albums.public_address()
    if origin is not None:
        return PublicAddress(origin, this_device_only=state == 'this_device_only')
    if account_settings().public_origin is None:
        raise rejection(409, 'share_public_url_missing', LINK_NEEDS_PUBLIC_URL_WORDS)
    raise rejection(409, 'share_needs_https', LINK_NEEDS_HTTPS_WORDS)


def make_key() -> str:
    """A new link key: 43 characters of base64url (256 random bits)."""
    return secrets.token_urlsafe(LINK_KEY_BYTES)


def key_hash(key: str) -> bytes:
    """What the database keeps of a key: its SHA-256 (one function for visitors and owners)."""
    return sessions.token_digest(key)


def link_url(origin: str, *, key: str | None, slug: str | None) -> str:
    """``<origin>/s/#<key>`` (the key stays in the fragment: a browser never sends it in a request line, so no
    server log holds it) or ``<origin>/s/<slug>``."""
    if slug is not None:
        return f'{origin}/s/{slug}'
    if key is None:
        msg = 'a link address needs a key or a slug'
        raise ValueError(msg)
    return f'{origin}/s/#{key}'


def valid_slug(slug: str) -> bool:
    """Whether ``slug`` is a custom address: the whole string matches (``fullmatch``, so a trailing newline
    that ``$`` would let through is refused)."""
    return _SLUG.fullmatch(slug) is not None


# --- reading a link as the owner ----------------------------------------------------------------------


def state_of(row: repo.LinkRow, now: dt.datetime) -> str:
    """``revoked`` first (also when the link has expired), then ``expired``, else ``active``."""
    if row.revoked_at is not None:
        return 'revoked'
    return 'expired' if row.expires_at <= now else 'active'


def _iso(moment: dt.datetime) -> str:
    return moment.astimezone(dt.UTC).isoformat().replace('+00:00', 'Z')


async def _wire(
    session: AsyncSession,
    project: uuid.UUID,
    rows: list[repo.LinkRow],
    rule: SharedEligibility,
    now: dt.datetime,
) -> list[ShareLink]:
    """The links as the owner sees them: the album's name, the photos each serves now (counted under the
    share rule, in two grouped reads for the whole page), the state."""
    album_keys = [r.album_entity_key for r in rows if r.album_entity_key is not None]
    named: dict[int, AlbumRow] = await library_albums.album_rows(session, album_keys)
    photo_links = [r.link_key for r in rows if r.target == 'photos']
    album_shares = [r.share_key for r in rows if r.share_key is not None]
    on_links = await repo.photo_counts(session, project, photo_links, rule.where_media, rule.params)
    on_albums = await repo.album_counts(
        session, project, album_shares, rule.where_media, rule.params, LINK_COUNT_CAP + 1
    )
    out = []
    for row in rows:
        album = named.get(row.album_entity_key) if row.album_entity_key is not None else None
        if row.target == 'photos':
            n: int | None = on_links.get(row.link_key, 0)
        else:
            n = on_albums.get(row.share_key or -1, 0)
            n = None if n > LINK_COUNT_CAP else n
        out.append(
            ShareLink(
                link_id=str(row.link_id),
                target=row.target,
                album_id=None if album is None else album.entity_id,
                album_title=None if album is None else (album.name or ''),
                title=row.title,
                state=state_of(row, now),
                has_password=row.has_password,
                slug=row.slug,
                expires_at=_iso(row.expires_at),
                details=row.details,
                allow_download=row.allow_download,
                include_plate_text=row.include_plate_text,
                allow_upload=row.allow_upload,
                upload_max_files=row.upload_max_files if row.allow_upload else None,
                upload_max_bytes=row.upload_max_bytes if row.allow_upload else None,
                uploaded_files=row.uploaded_files,
                uploaded_bytes=row.uploaded_bytes,
                n_photos=n,
                created_at=_iso(row.created_at),
                last_opened_at=None if row.last_opened_at is None else _iso(row.last_opened_at),
            )
        )
    return out


def _not_found() -> Exception:
    return rejection(404, 'not_found', LINK_NOT_FOUND_WORDS)


def _parse(link_id: str) -> uuid.UUID:
    parsed = parse_dashed(link_id)
    if parsed is None:
        raise _not_found()
    return parsed


async def _live_link(session: AsyncSession, project: uuid.UUID, link_id: str) -> repo.LinkRow:
    """The link of the library, 404 when it does not exist or is revoked (a revoked link is gone for the owner
    too: it cannot be changed again)."""
    row = await repo.link_by_id(session, project, _parse(link_id))
    if row is None or row.revoked_at is not None:
        raise _not_found()
    return row


async def list_links(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    share_id: str | None,
    after: str | None,
    limit: int,
) -> ShareLinks:
    """``GET {L}/shares/links``: a keyset page, newest first (S11), or the links of one album share (S12).

    Raises:
        RequestRejectedError: 422 ``cursor_invalid`` for a cursor this list did not serve; 404 for an unknown
            album share.
    """
    size = max(1, min(limit, PAGE_MAX))
    cursor = None
    if after is not None:
        try:
            (cursor,) = decode_cursor(after, sort_id=CURSOR_SORT)
        except (CursorError, ValueError):
            raise rejection(
                422, 'cursor_invalid', 'That page marker was not served by this list.'
            ) from None
        if isinstance(cursor, bool) or not isinstance(cursor, int):
            raise rejection(422, 'cursor_invalid', 'That page marker was not served by this list.')
    rule = await shared_eligibility(session, project)
    async with project_tx(session, project):
        share_key = None
        if share_id is not None:
            wanted = parse_dashed(share_id)
            if wanted is None:
                raise _not_found()
            share_key = await repo.share_key_by_id(session, project, wanted)
            if share_key is None:
                raise _not_found()
        rows = await repo.links_page(
            session, project, share_key=share_key, after=cursor, limit=size + 1
        )
        page = rows[:size]
        links = await _wire(session, project, page, rule, sessions.utc_now())
    more = len(rows) > size
    return ShareLinks(
        links=links,
        next_cursor=encode_cursor(CURSOR_SORT, [page[-1].link_key]) if more else None,
    )


# --- what a link is made of ---------------------------------------------------------------------------


async def _check_details(details: str) -> None:
    policy, _revision = await read_location_policy(fresh=True)
    try:
        allowed = export_words.allowed_values(policy)
    except ValueError:
        raise rejection(
            503, 'rules_unreadable', "the library's location policy could not be read"
        ) from None
    if details not in allowed:
        raise rejection(422, 'share_details_refused', LINK_DETAILS_REFUSED_WORDS)


@dataclasses.dataclass(frozen=True, slots=True)
class _Photos:
    keys: list[int]
    left_out: int


async def _chosen_photos(
    session: AsyncSession, project: uuid.UUID, image_ids: list[str]
) -> _Photos:
    """The photos and videos of a ``photos`` link in the order the owner chose them, resolved to keys now: one a
    rule keeps out of created outputs, one in the trash or locked and an unknown one are left out and counted.
    The session has no transaction open (the resolution opens its own)."""
    wanted = list(dict.fromkeys(image_ids))
    try:
        sendable = await resolve_photos_to_send(project, LibrarySelection(image_ids=wanted))
    except WireIdError:
        raise rejection(422, 'validation_failed', LINK_PHOTOS_NONE_WORDS) from None
    allowed = {*sendable.keys, *sendable.video_keys}
    async with project_tx(session, project):
        by_id = await photo_keys_by_image_id(session, project, wanted)
    keys = [by_id[i] for i in wanted if i in by_id and by_id[i] in allowed]
    if not keys:
        raise rejection(422, 'validation_failed', LINK_PHOTOS_NONE_WORDS)
    if len(keys) > MAX_LINK_PHOTOS:
        raise rejection(422, 'validation_failed', LINK_PHOTOS_NONE_WORDS)
    return _Photos(keys, len(wanted) - len(keys))


async def _password_hash(password: str | None, min_length: int) -> str | None:
    if password is None:
        return None
    return await passwords.hash_password(passwords.check_policy(password, min_length))


def _created_sentence(slug: str | None, left_out: int) -> str:
    base = LINK_SLUG_ADDRESS_WORDS if slug is not None else LINK_COPY_ADDRESS_WORDS
    return f'{base} {LINK_LEFT_OUT_WORDS.format(n=left_out)}' if left_out else base


async def create_link(
    session: AsyncSession,
    project: uuid.UUID,
    body: LinkCreate,
    context: audit.AuditContext,
    password_min_length: int,
) -> ShareLinkCreated:
    """``POST {L}/shares/links``: make a link and answer its address once.

    Raises:
        RequestRejectedError: 409 ``share_public_url_missing`` or ``share_needs_https``; 422
            ``share_slug_needs_password``, ``share_slug_taken``, ``share_details_refused`` or
            ``validation_failed`` (nothing of the chosen photos can be shared).
        AccountRefusalError: 422 for a password the policy refuses.
    """
    address = public_address()
    if body.slug is not None:
        if body.password is None:
            raise rejection(422, 'share_slug_needs_password', LINK_SLUG_NEEDS_PASSWORD_WORDS)
        if not valid_slug(body.slug):
            raise rejection(422, 'validation_failed', LINK_SLUG_ADDRESS_FORM_WORDS)
    await _check_details(body.details)
    password_hash = await _password_hash(body.password, password_min_length)
    photos = (
        None if body.image_ids is None else await _chosen_photos(session, project, body.image_ids)
    )
    key = None if body.slug is not None else make_key()
    now = sessions.utc_now()
    rule = await shared_eligibility(session, project)
    async with project_tx(session, project):
        share_key = None
        if body.target == 'album':
            assert body.album_id is not None  # LinkCreate's validator
            album = await albums.album_row(session, project, body.album_id)
            share = await album_shares.ensure_share(
                session,
                project,
                album.entity_key,
                details=body.details,
                allow_download=body.allow_download,
                created_by=context.actor_user_key,
            )
            share_key = share.share_key
        made = await repo.insert_link(
            session,
            {
                'project_id': project,
                'share_key': share_key,
                'target': body.target,
                'key_hash': None if key is None else key_hash(key),
                'slug': body.slug,
                'title': body.title,
                'password_hash': password_hash,
                'password_changed_at': None if password_hash is None else now,
                'expires_at': now + dt.timedelta(days=body.expires_in_days or DEFAULT_EXPIRY_DAYS),
                'details': body.details,
                'allow_download': body.allow_download,
                'include_plate_text': body.include_plate_text,
                'allow_upload': body.allow_upload,
                'upload_max_files': (body.upload_max_files or UPLOAD_FILES_DEFAULT)
                if body.allow_upload
                else 0,
                'upload_max_bytes': (body.upload_max_bytes or UPLOAD_BYTES_DEFAULT)
                if body.allow_upload
                else 0,
                'created_by_user_key': context.actor_user_key,
            },
        )
        if made is None:
            raise rejection(422, 'share_slug_taken', LINK_SLUG_TAKEN_WORDS)
        link_key, link_id = made
        if photos is not None:
            await repo.insert_link_photos(session, project, link_key, photos.keys)
        await audit.record_in(
            session,
            'share_link_created',
            'ok',
            context,
            subject_user_key=context.actor_user_key,
            project_id=project,
            detail={'link_id': str(link_id), 'target': body.target},
        )
        row = await repo.link_by_id(session, project, link_id)
        assert row is not None  # written above in this transaction
        (link,) = await _wire(session, project, [row], rule, now)
    return ShareLinkCreated(
        link=link,
        url=link_url(address.origin, key=key, slug=body.slug),
        warning=LINK_THIS_DEVICE_ONLY_WORDS if address.this_device_only else None,
        sentence=_created_sentence(body.slug, 0 if photos is None else photos.left_out),
    )


# --- change, rotate, revoke -------------------------------------------------------------------------


def _upload_values(body: LinkEdit, row: repo.LinkRow) -> dict[str, Any]:
    """The upload columns after an edit: off means zero limits; on takes the limits sent, else the ones kept,
    else the served defaults."""
    allow = row.allow_upload if body.allow_upload is None else body.allow_upload
    if allow and row.target != 'album':
        raise rejection(422, 'validation_failed', LINK_UPLOADS_ALBUM_ONLY_WORDS)
    if not allow:
        return {'allow_upload': False, 'upload_max_files': 0, 'upload_max_bytes': 0}
    return {
        'allow_upload': True,
        'upload_max_files': body.upload_max_files or row.upload_max_files or UPLOAD_FILES_DEFAULT,
        'upload_max_bytes': body.upload_max_bytes or row.upload_max_bytes or UPLOAD_BYTES_DEFAULT,
    }


async def _changes(
    body: LinkEdit, row: repo.LinkRow, now: dt.datetime, password_min_length: int
) -> tuple[dict[str, Any], list[str], bool]:
    """The columns to write, the names of the fields that change (for the audit row) and whether the link's
    visitor sessions end (a password set, changed or removed)."""
    values: dict[str, Any] = {}
    fields = body.model_fields_set
    if 'title' in fields:
        values['title'] = body.title
    if 'expires_in_days' in fields and body.expires_in_days is not None:
        values['expires_at'] = now + dt.timedelta(days=body.expires_in_days)
    if 'details' in fields and body.details is not None:
        await _check_details(body.details)
        values['details'] = body.details
    if 'allow_download' in fields and body.allow_download is not None:
        values['allow_download'] = body.allow_download
    if 'include_plate_text' in fields and body.include_plate_text is not None:
        values['include_plate_text'] = body.include_plate_text
    if fields & {'allow_upload', 'upload_max_files', 'upload_max_bytes'}:
        values.update(_upload_values(body, row))
    ends_sessions = False
    if body.remove_password:
        if row.slug is not None:
            raise rejection(422, 'share_slug_needs_password', LINK_SLUG_NEEDS_PASSWORD_WORDS)
        values.update(password_hash=None, password_changed_at=now)
        ends_sessions = True
    elif body.password is not None:
        values.update(
            password_hash=await _password_hash(body.password, password_min_length),
            password_changed_at=now,
        )
        ends_sessions = True
    names = sorted(
        name.replace('remove_password', 'password') for name in fields if name in _EDITABLE
    )
    return values, names, ends_sessions


_EDITABLE: Final = frozenset(LinkEdit.model_fields)


async def edit_link(
    session: AsyncSession,
    project: uuid.UUID,
    link_id: str,
    body: LinkEdit,
    context: audit.AuditContext,
    password_min_length: int,
) -> ShareLink:
    """``PATCH {L}/shares/links/{link_id}``: change the fields sent. A password set, changed or removed ends
    every session of the link in the same transaction.

    Raises:
        RequestRejectedError: 404 for an unknown or revoked link; 422 for a choice the location policy refuses,
            uploads on a link that is not an album's, or a custom-address link left with no password.
    """
    now = sessions.utc_now()
    rule = await shared_eligibility(session, project)
    async with project_tx(session, project):
        row = await _live_link(session, project, link_id)
    values, fields, ends_sessions = await _changes(body, row, now, password_min_length)
    async with project_tx(session, project):
        if values and not await repo.update_link(session, row.link_key, values):
            raise _not_found()
        if ends_sessions:
            await share_directory.delete_link_sessions(session, row.link_key)
        await audit.record_in(
            session,
            'share_link_changed',
            'ok',
            context,
            subject_user_key=context.actor_user_key,
            project_id=project,
            detail={'link_id': str(row.link_id), 'fields': fields},
        )
        changed = await repo.link_by_id(session, project, row.link_id)
        assert changed is not None
        (link,) = await _wire(session, project, [changed], rule, now)
    return link


async def rotate_link(
    session: AsyncSession, project: uuid.UUID, link_id: str, context: audit.AuditContext
) -> ShareLinkCreated:
    """``POST {L}/shares/links/{link_id}/rotate``: a new key; the old one is dead at once and every session of
    the link ends, in one transaction. The answer is the new address, once.

    Raises:
        RequestRejectedError: 404 for an unknown or revoked link; 422 for a custom-address link (it has no key).
    """
    address = public_address()
    now = sessions.utc_now()
    rule = await shared_eligibility(session, project)
    key = make_key()
    async with project_tx(session, project):
        row = await _live_link(session, project, link_id)
        if not row.is_key_link:
            raise rejection(422, 'validation_failed', LINK_NOT_ROTATABLE_WORDS)
        if not await repo.update_link(session, row.link_key, {'key_hash': key_hash(key)}):
            raise _not_found()
        await share_directory.delete_link_sessions(session, row.link_key)
        await audit.record_in(
            session,
            'share_link_changed',
            'ok',
            context,
            subject_user_key=context.actor_user_key,
            project_id=project,
            detail={'link_id': str(row.link_id), 'fields': ['key']},
        )
        changed = await repo.link_by_id(session, project, row.link_id)
        assert changed is not None
        (link,) = await _wire(session, project, [changed], rule, now)
    return ShareLinkCreated(
        link=link,
        url=link_url(address.origin, key=key, slug=None),
        warning=LINK_THIS_DEVICE_ONLY_WORDS if address.this_device_only else None,
        sentence=LINK_COPY_ADDRESS_WORDS,
    )


async def revoke_link(
    session: AsyncSession, project: uuid.UUID, link_id: str, context: audit.AuditContext
) -> None:
    """``DELETE {L}/shares/links/{link_id}``: revoke the link and end its sessions in one transaction; the next
    request of any visitor is the one 404. A link already revoked stays so (no second audit row).

    Raises:
        RequestRejectedError: 404 for a link that does not exist in this library.
    """
    now = sessions.utc_now()
    async with project_tx(session, project):
        row = await repo.link_by_id(session, project, _parse(link_id))
        if row is None:
            raise _not_found()
        if not await repo.revoke_link(session, row.link_key, now):
            return
        await share_directory.delete_link_sessions(session, row.link_key)
        await audit.record_in(
            session,
            'share_link_revoked',
            'ok',
            context,
            subject_user_key=context.actor_user_key,
            project_id=project,
            detail={'link_id': str(row.link_id)},
        )


__all__ = [
    'PublicAddress',
    'create_link',
    'edit_link',
    'key_hash',
    'link_url',
    'list_links',
    'make_key',
    'public_address',
    'revoke_link',
    'rotate_link',
    'state_of',
    'valid_slug',
]
