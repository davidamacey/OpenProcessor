"""Uploads into a shared album: a link's guests and an album's contributors (chapter 15 INTERFACE section 8).

The photos travel the product's one upload path. The Rust front lands them, then calls Python twice, and Python
runs the share guard both times (``src/routers/curation/sharing/scopes.py``: the visitor's cookie or the person's
session, the share's liveness in the database, the route's least role):

* :func:`target` before a byte of the body is read: the library's key and how much the share may still take (the
  smaller of the link's remaining files and bytes and the library owner's quota), or a refusal.
* :func:`commit` once the photos have landed: the library comes from the guard only (a body that names another
  library is the one 404), their places on the link are held before anything is kept so two uploads at once cannot
  pass the limit together, the photos go through the ordinary ingest
  (:func:`~src.services.curation.uploaded_ingest.ingest_uploaded`, which keeps the owner's quota check), what was
  stored is counted on the link, and the new photos are added to the album with who sent them. The places held by a
  server that dies in between are free again after :data:`~src.db.repos.share_uploads.RESERVATION_MAX_S`.

The ingest and the album writes run as the library's owner, as an upload by the owner would: the share actor is
the guard's proof that the request is allowed, it is not the writer of the library's rows. A link revoked while a
file is being ingested therefore does not strand the photos: they are in the album and the owner can remove them.

The answer to the sender has two outcomes per file, accepted or refused. A duplicate of a photo the library holds is
answered as accepted, and a duplicate that does not pass the share rule (hidden, archived, trashed, kept out) is not
added to the album: the answer never tells a sender what the owner's library holds. A duplicate is not recorded as
the sender's photo either, so "remove this link's uploads" never moves a photo the library already had to the
trash.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project_key
from src.db.repos import library_albums, share_links, share_uploads as repo
from src.db.repos.photo_reads import pin_image_ids
from src.db.repos.photos import photo_keys_by_image_id
from src.db.repos.project_members import owner_key_of
from src.db.session import async_session_factory, bind_user_actor, project_tx
from src.domain.share_words import (
    LINK_NOT_FOUND_WORDS,
    LINK_UPLOADS_GUESTS_MAX,
    LINK_UPLOADS_REMOVE_MAX,
    SHARE_UPLOAD_LIMIT_WORDS,
    link_uploads_sentence,
)
from src.domain.wire_ids import parse_dashed
from src.schemas.curation.internal_ingest import ShareTargetAnswer
from src.schemas.curation.library_organise import LibraryOpResponse, LibrarySelection, TrashRequest
from src.schemas.curation.sharing import LinkUploads, UploadGuest
from src.services.accounts import AccountRefusalError, quota
from src.services.curation.uploaded_ingest import ingest_uploaded
from src.services.library import album_members
from src.services.library.annotations import run_photo_act, trash_act
from src.services.rejections import rejection
from src.services.sharing import views
from src.services.sharing.email.outbox import tell_photos_added
from src.services.sharing.guard import AlbumSource, LinkAlbum, ShareScope
from src.services.sharing.refusals import not_found


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Awaitable, Callable

    from src.schemas.curation.internal_ingest import UploadedRequest
    from src.services.curation.ingest import CurationIngestService
    from src.services.curation.ingest_models import BatchIngestResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Uploader:
    """Who is sending and into which album: a link's guest (``link_key`` set, a name they may have typed) or a
    person with a contributor or editor grant (``contributor`` set)."""

    share_key: int
    share_id: uuid.UUID
    album_entity_key: int
    link_key: int | None
    contributor: int | None
    guest_name: str | None


# --- before the body ------------------------------------------------------------------------------------


def _limit() -> Exception:
    return rejection(413, 'share_upload_limit', SHARE_UPLOAD_LIMIT_WORDS)


def _smaller(a: int | None, b: int | None) -> int | None:
    """The smaller of two limits, ``None`` being no limit."""
    if a is None or b is None:
        return b if a is None else a
    return min(a, b)


def _link_key(scope: ShareScope) -> int:
    """The link of a visitor's scope; a link that takes no uploads is the one 404 (nothing says it exists)."""
    if not scope.allow_upload or not isinstance(scope.source, LinkAlbum):
        raise not_found('uploads_off')
    return scope.source.link_key


async def target(scope: ShareScope, *, declared_bytes: int | None) -> ShareTargetAnswer:
    """What the front may read of one upload to this share: the library's key, the files and bytes still free.

    Raises:
        RequestRejectedError: 404 ``share_not_found`` for a link that takes no uploads; 413
            ``share_upload_limit`` for a link with no file or byte left, or a body that would pass them.
        AccountRefusalError: 413 ``quota_exceeded`` for a body that would pass the owner's quota.
    """
    link_bytes: int | None = None
    files_left: int | None = None
    if scope.principal_kind == 'link':
        link_key = _link_key(scope)
        async with views.share_read(scope) as session:
            counts = await repo.counters(session, scope.project_id, link_key)
        if counts is None:
            raise not_found('link_gone')
        files_left = max(counts.max_files - counts.taken_files, 0)
        link_bytes = max(counts.max_bytes - counts.taken_bytes, 0)
        if files_left == 0 or link_bytes == 0:
            raise _limit()
    quota_left = await quota.project_bytes_left(scope.project_id)
    if declared_bytes is not None:
        if link_bytes is not None and declared_bytes > link_bytes:
            raise _limit()
        if quota_left is not None and declared_bytes > quota_left:
            raise AccountRefusalError(413, 'quota_exceeded')
    elif quota_left == 0:
        raise AccountRefusalError(413, 'quota_exceeded')
    return ShareTargetAnswer(
        project_key=current_project_key(),
        files_left=files_left,
        bytes_left=_smaller(link_bytes, quota_left),
    )


# --- the commit -----------------------------------------------------------------------------------------


async def uploader(
    scope: ShareScope, *, share_id: str | None, contributor: int | None, guest_name: str | None
) -> Uploader:
    """Who is sending and into which album, read from the guard's scope. ``share_id`` is the path's wire id of an
    album share; a link's album is found through the link."""
    source = scope.source
    if isinstance(source, AlbumSource) and contributor is not None and share_id is not None:
        return Uploader(
            source.share_key,
            uuid.UUID(share_id),
            source.album_entity_key,
            None,
            contributor,
            None,
        )
    link_key = _link_key(scope)
    async with views.share_read(scope) as session:
        album = await repo.album_of_link(session, scope.project_id, link_key)
    if album is None:
        raise not_found('link_without_album')
    return Uploader(
        album.share_key, album.share_id, album.album_entity_key, link_key, None, guest_name
    )


async def _owner(scope: ShareScope) -> int:
    async with views.share_read(scope) as session:
        owner = await owner_key_of(session, scope.project_id)
    if owner is None:
        raise not_found('no_owner')
    return owner


async def commit(
    scope: ShareScope,
    who: Uploader,
    body: UploadedRequest,
    *,
    registry: Any,
    service_factory: Callable[[], Awaitable[CurationIngestService]] | None = None,
) -> list[bool]:
    """Keep the landed photos in the album's library and add them to the album. The answer is one flag for
    each photo in the order sent: accepted (a new photo or a duplicate, which a sender cannot tell apart) or
    refused (the ingest did not take it). A caller that runs in a worker gives ``service_factory``, as the app's
    ingest service is built by the API's startup.

    Raises:
        RequestRejectedError: 404 for a body that names another library or carries a core option; 413
            ``share_upload_limit`` when the link's counts would pass its limits (nothing is kept).
        AccountRefusalError: 413 ``quota_exceeded`` from the ingest's quota check (nothing is kept).
    """
    if body.project_key != current_project_key() or body.options is not None:
        raise not_found('wrong_library')
    owner = await _owner(scope)
    files, nbytes = len(body.photos), sum(p.size for p in body.photos)
    with bind_user_actor(owner):
        hold = None  # (link key, reservation key) of the places held while the photos are ingested
        if who.link_key is not None:
            hold = (who.link_key, await _reserve(scope, who.link_key, files, nbytes))
        try:
            result = await ingest_uploaded(body, registry=registry, service_factory=service_factory)
        except BaseException:
            if hold is not None:
                await _settle(scope, *hold, files=0, nbytes=0)
            raise
        if hold is not None:
            stored = [
                p.size
                for p, r in zip(body.photos, result.results, strict=True)
                if r.status != 'failed'
            ]
            # a transaction of its own: what was stored stays counted whatever becomes of the album below
            await _settle(scope, *hold, files=len(stored), nbytes=sum(stored))
        await _record(scope, who, owner, result)
    return [r.status != 'failed' for r in result.results]


async def _reserve(scope: ShareScope, link_key: int, files: int, nbytes: int) -> int:
    async with async_session_factory()() as session, project_tx(session, scope.project_id):
        held = await repo.reserve(session, scope.project_id, link_key, files, nbytes)
    if held is None:
        raise _limit()
    return held


async def _settle(
    scope: ShareScope, link_key: int, reservation_key: int, files: int, nbytes: int
) -> None:
    async with async_session_factory()() as session, project_tx(session, scope.project_id):
        await repo.settle(session, scope.project_id, link_key, reservation_key, files, nbytes)


async def _record(scope: ShareScope, who: Uploader, owner: int, result: BatchIngestResult) -> None:
    """Record who sent the new photos, tell the owner, and add the photos to the album: the new ones, and the
    duplicates that pass the share rule now. The link's row is not written here: with the contributions that
    would be the other order of a share's delete."""
    new = [r.image_id for r in result.results if r.status == 'success' and r.image_id]
    repeats = [r.image_id for r in result.results if r.status == 'duplicate' and r.image_id]
    async with async_session_factory()() as session, project_tx(session, scope.project_id):
        keys = await photo_keys_by_image_id(session, scope.project_id, [*new, *repeats])
        shown = await repo.passing(
            session,
            scope.project_id,
            [keys[i] for i in repeats if i in keys],
            scope.rule.where_media,
            scope.rule.params,
        )
        added = [i for i in new if i in keys] + [i for i in repeats if keys.get(i) in shown]
        # before any row that names the share: a stop waits for this, or has won and there is nothing to name
        if not await repo.keep_share(session, scope.project_id, who.share_key):
            raise not_found('album_gone')
        await repo.add_contributions(
            session,
            scope.project_id,
            who.share_key,
            [keys[i] for i in new if i in keys],
            contributor=who.contributor,
            link_key=who.link_key,
            guest_name=who.guest_name,
        )
        await _tell_owner(session, who, owner, added)
        album = await _album_wire_id(session, scope, who)
    await _add_to_album(scope, album, added, who)


async def _tell_owner(session: Any, who: Uploader, owner: int, added: list[str]) -> None:
    """The owner's ``photos_added`` rows for the photos added: due at the end of the digest window, so the tick
    folds them into one email for the album."""
    await tell_photos_added(session, who.share_id, [owner], added)


async def _add_to_album(scope: ShareScope, album: str, image_ids: list[str], who: Uploader) -> None:
    """Add the photos to the album; the people it is shared with are told, but not the contributor who sent them."""
    if image_ids:
        selection = LibrarySelection(image_ids=image_ids)
        await album_members.change_members(
            scope.project_id,
            album,
            'add',
            TrashRequest(selection=selection),
            added_by=who.contributor,
        )


async def add_existing(scope: ShareScope, who: Uploader, image_ids: list[str]) -> int:
    """Add photos the library already holds to the album, those that pass the share rule now (a copy of a photo
    the library has needs no bytes). How many were added; the others are not told apart from one another.

    Raises:
        RequestRejectedError: 404 when the album is gone or hidden.
    """
    owner = await _owner(scope)
    with bind_user_actor(owner):
        async with async_session_factory()() as session, project_tx(session, scope.project_id):
            keys = await photo_keys_by_image_id(session, scope.project_id, image_ids)
            shown = await repo.passing(
                session,
                scope.project_id,
                list(keys.values()),
                scope.rule.where_media,
                scope.rule.params,
            )
            added = [i for i in image_ids if keys.get(i) in shown]
            await _tell_owner(session, who, owner, added)
            album = await _album_wire_id(session, scope, who)
        await _add_to_album(scope, album, added, who)
    return len(added)


async def _album_wire_id(session: Any, scope: ShareScope, who: Uploader) -> str:
    """The library's own id of the album, 404 when the album is gone or hidden."""
    rows = await library_albums.album_rows(
        session, [who.album_entity_key], scope.rule.where_shared, scope.rule.params
    )
    row = rows.get(who.album_entity_key)
    if row is None or not row.visible:
        raise not_found('album_gone')
    return str(row.entity_id)


# --- the owner's side ------------------------------------------------------------------------------------


def _iso(moment: dt.datetime) -> str:
    return moment.isoformat().replace('+00:00', 'Z')


def _link_gone() -> Exception:
    return rejection(404, 'not_found', LINK_NOT_FOUND_WORDS)


def _parse(link_id: str) -> uuid.UUID:
    parsed = parse_dashed(link_id)
    if parsed is None:
        raise _link_gone()
    return parsed


async def link_uploads(project: uuid.UUID, link_id: str) -> LinkUploads:
    """``GET {L}/shares/links/{link_id}/uploads``: the link's counts and, for each guest name, how many photos it
    added and when it last did. A revoked or expired link is listed too: its photos are still in the album.

    Raises:
        RequestRejectedError: 404 ``not_found`` for a link that is not in this library.
    """
    async with async_session_factory()() as session, project_tx(session, project):
        row = await share_links.link_by_id(session, project, _parse(link_id))
        if row is None:
            raise _link_gone()
        guests = await repo.guests_of_link(session, project, row.link_key, LINK_UPLOADS_GUESTS_MAX)
    return LinkUploads(
        link_id=str(row.link_id),
        uploaded_files=row.uploaded_files,
        uploaded_bytes=row.uploaded_bytes,
        upload_max_files=row.upload_max_files if row.allow_upload else None,
        upload_max_bytes=row.upload_max_bytes if row.allow_upload else None,
        guests=[
            UploadGuest(guest_name=g.guest_name, n_photos=g.n_photos, last_at=_iso(g.last_at))
            for g in guests
        ],
        sentence=link_uploads_sentence(sum(g.n_photos for g in guests)),
    )


async def remove_link_uploads(project: uuid.UUID, link_id: str) -> LibraryOpResponse:
    """``DELETE {L}/shares/links/{link_id}/uploads``: move every photo the link's guests added to the trash, as
    one operation the owner can undo. Photos already in the trash are left as they are.

    Raises:
        RequestRejectedError: 404 ``not_found`` for a link that is not in this library.
    """
    async with async_session_factory()() as session, project_tx(session, project):
        row = await share_links.link_by_id(session, project, _parse(link_id))
        if row is None:
            raise _link_gone()
        keys = await repo.photo_keys_of_link(
            session, project, row.link_key, 0, LINK_UPLOADS_REMOVE_MAX
        )
        ids = await pin_image_ids(session, keys)
    if not ids:
        return LibraryOpResponse(dry_run=False, n_photos=0, changes={}, op_id=None, job_id=None)
    return await run_photo_act(
        project, trash_act(), LibrarySelection(image_ids=list(ids.values())), dry=False
    )
