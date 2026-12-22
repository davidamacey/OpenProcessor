"""The zip of a link's photos (chapter 15 INTERFACE sections 7 item 5 and 9): ``share_zip``.

A visitor of a link that allows downloads asks for one zip of the link's photos. The job is the owner's zip
writer (:func:`~src.services.library.zip_job._write_zip` with ``share=True``: allow-list copies, no sidecar, entries
named ``photo-<n>.<ext>`` unless the choice is ``keep``, a manifest of counts only), never a second writer. What this
module adds is what makes it a visitor's: the photos are the link's under the share rule at the job's start (a photo
hidden, archived, trashed, kept out by a rule or not processed is not packed; a video is, as the download styles
and the details choice say, plan 15 section 4.12), the details choice is the
link's own, one zip runs at a time per link (the job kind's exclusive scope), five a day per link, at most
:data:`~src.domain.export_words.ZIP_MAX_PHOTOS` photos and :data:`~src.domain.export_words.ZIP_MAX_BYTES` bytes, and
the file lasts 24 hours.

The job result keeps the keys of the photos in the zip. Every read of the zip's status or file asks, in one set
statement, whether each of them is still shared now; a photo hidden, archived, trashed, erased or newly covered by a
rule since withdraws the whole file (410 ``share_zip_stale``) until a new zip is made. The file routes accept only a
zip of the link the visitor's session belongs to: the id of another link's zip, of the owner's own zips or of
anything else is the one 404.
"""

from __future__ import annotations

import asyncio
import dataclasses
import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any, Final

from src.clients.photo_path import get_photo_path_client
from src.clients.storage.roots import RootNotConfiguredError, build_rooted_store
from src.config.storage import storage_root_paths
from src.core.store_response import content_disposition
from src.db.repos import (
    jobs as jobs_repo,
    library_albums,
    library_zip as zip_repo,
    settings as settings_repo,
    share_links as repo,
    share_reads,
)
from src.db.repos.projects import get_by_id
from src.db.session import async_session_factory, project_tx
from src.domain import export_words as words, job_states
from src.domain.share_words import (
    LINK_ZIP_KEPT_WORDS,
    LINK_ZIP_LIMIT_WORDS,
    LINK_ZIP_LOCATION_WORDS,
    LINK_ZIP_STALE_WORDS,
    LINK_ZIP_STATES,
    LINK_ZIP_TOO_BIG_WORDS,
    LINK_ZIP_WINDOW,
    LINK_ZIPS_PER_DAY,
    SHARE_ZIP_KEEP_HOURS,
)
from src.domain.stored_file import StoredFile
from src.domain.wire_ids import parse_dashed
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.sharing_reads import ShareZip
from src.services.curation.location_policy_store import read_location_policy
from src.services.jobs.bound import bound_job_project
from src.services.jobs.service import start_job
from src.services.library import albums, query, zip_export, zip_job, zip_redaction
from src.services.library.memories.eligibility import SharedEligibility, shared_eligibility
from src.services.rejections import rejection
from src.services.sharing import views
from src.services.sharing.guard import LinkAlbum, LinkPhotos, ShareScope
from src.services.sharing.refusals import not_found


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.clients.storage.roots import RootedStore
    from src.tasks.runtime.context import JobContext, JobResult

JOB_KIND: Final = 'share_zip'
JOB_LABEL: Final = 'Zip of the shared photos'
PAGE: Final = 1_000
_MEDIA_TYPE: Final = 'application/zip'
_FINISHED: Final = frozenset({job_states.COMPLETED, job_states.COMPLETED_WITH_ERRORS})


class ShareZipRefusedError(RuntimeError):
    """The job may not run as it was asked (the link ended, the choice changed or the photos grew past the
    limits since the request): nothing is written."""


@dataclasses.dataclass(frozen=True, slots=True)
class LinkPhotoKeys:
    """The photos of a link that pass the share rule now, in the link's order, and how many bytes they hold."""

    keys: list[int]
    size_bytes: int
    capped: bool

    @property
    def too_big(self) -> bool:
        return (
            self.capped
            or len(self.keys) > words.ZIP_MAX_PHOTOS
            or self.size_bytes > words.ZIP_MAX_BYTES
        )


# --- which photos -----------------------------------------------------------------------------------


async def _walk_link(
    session: AsyncSession, project: uuid.UUID, link_key: int, rule: SharedEligibility
) -> tuple[list[int], bool]:
    """A ``photos`` link's photos by position (S7), a page at a time, up to the zip's photo limit."""
    keys: list[int] = []
    after: tuple[int, int] | None = None
    while len(keys) <= words.ZIP_MAX_PHOTOS:
        page = await share_reads.link_page(
            session, project, link_key, rule.where_media, rule.params, after, PAGE
        )
        keys.extend(k for k, _position in page)
        if len(page) < PAGE:
            return keys, False
        after = (page[-1][1], page[-1][0])
    return keys, True


async def _walk_album(
    session: AsyncSession, project: uuid.UUID, share_key: int, rule: SharedEligibility
) -> tuple[list[int], bool]:
    """An album link's photos in the album's own sort, through the one query builder with the share rule."""
    album = await share_reads.album_of_share(session, share_key)
    rows = (
        {}
        if album is None
        else await library_albums.album_rows(session, [album], rule.where_media, rule.params)
    )
    row = rows.get(album) if album is not None else None
    if row is None or not row.visible:
        return [], False
    lib = await query.library_scope(session, project)
    listed, _counted = (
        dataclasses.replace(spec, also=query.Also(rule.where_media, rule.params))
        for spec in albums.album_specs(row.entity_id, row, favourites=False)
    )
    keys: list[int] = []
    cursor: str | None = None
    while len(keys) <= words.ZIP_MAX_PHOTOS:
        page = await query.page_keys(session, lib, listed, cursor=cursor, limit=PAGE)
        keys.extend(page.photo_keys)
        if page.next_cursor is None:
            return keys, False
        cursor = page.next_cursor
    return keys, True


async def link_photos(
    session: AsyncSession,
    project: uuid.UUID,
    source: LinkPhotos | LinkAlbum,
    rule: SharedEligibility,
) -> LinkPhotoKeys:
    """The link's photos under the share rule now, with their bytes (inside the library's transaction)."""
    if isinstance(source, LinkPhotos):
        keys, capped = await _walk_link(session, project, source.link_key, rule)
    else:
        keys, capped = await _walk_album(session, project, source.share_key, rule)
    if capped:
        return LinkPhotoKeys([], 0, capped=True)
    found = await zip_repo.totals(session, project, keys)
    return LinkPhotoKeys(keys, found.size_bytes, capped=False)


def _link_source(scope: ShareScope) -> LinkPhotos | LinkAlbum:
    if not isinstance(scope.source, LinkPhotos | LinkAlbum):
        raise not_found('not_a_link')
    return scope.source


# --- the visitor's routes ---------------------------------------------------------------------------


async def start(scope: ShareScope, link_id: uuid.UUID) -> JobRefWire:
    """``POST {V}/{link_id}/zip``: start the zip of the link's photos.

    Raises:
        RequestRejectedError: 404 when the link allows no downloads; 429 ``share_zip_limit`` after five zips in
            24 hours; 422 ``share_zip_too_big`` over the photo or byte limit; 409 ``job_busy`` while this link's
            zip is being written; 409 ``zip_redaction_pending`` (``Retry-After``) while a video's covered copy is
            not ready.
    """
    if not scope.allow_download:
        raise not_found('download_off')
    source = _link_source(scope)
    now = dt.datetime.now(dt.UTC)
    async with views.share_read(scope) as session:
        made = await repo.zips_made(session, scope.project_id, link_id, now - LINK_ZIP_WINDOW)
        if made >= LINK_ZIPS_PER_DAY:
            raise rejection(
                429, 'share_zip_limit', LINK_ZIP_LIMIT_WORDS.format(n=LINK_ZIPS_PER_DAY)
            )
        chosen = await link_photos(session, scope.project_id, source, scope.rule)
    if chosen.too_big:
        raise rejection(422, 'share_zip_too_big', LINK_ZIP_TOO_BIG_WORDS)
    if not chosen.keys:
        raise rejection(422, 'zip_empty', words.estimate_sentence(0, 0))
    await zip_redaction.refuse_while_pending(
        scope.project_id, chosen.keys, 'share_file', original_video=scope.details == words.KEEP
    )
    async with async_session_factory()() as session:
        started = await start_job(
            session,
            JOB_KIND,
            scope.project_id,
            params={
                'link_id': str(link_id),
                'location': scope.details,
                'n_photos': len(chosen.keys),
            },
            requested_by='link',
        )
    return JobRefWire(kind=JOB_KIND, kind_label=JOB_LABEL, id=str(started.job.id), label=JOB_LABEL)


def _store() -> RootedStore:
    return build_rooted_store(storage_root_paths())


def _file_present(key: str) -> bool:
    try:
        return _store().exists(key)
    except RootNotConfiguredError:
        return False


def _iso(moment: dt.datetime) -> str:
    return moment.astimezone(dt.UTC).isoformat().replace('+00:00', 'Z')


async def _zip_of_link(
    session: AsyncSession, scope: ShareScope, link_id: uuid.UUID, export_id: str
) -> jobs_repo.JobRow:
    """The job of ``export_id`` when it is a ``share_zip`` of this very link, else the one 404."""
    wanted = parse_dashed(export_id)
    if wanted is None:
        raise not_found('malformed_export_id')
    row = await session.run_sync(lambda sync: jobs_repo.get(sync, wanted, scope.project_id))
    if row is None or row.kind != JOB_KIND or row.scope != str(link_id):
        raise not_found('zip_of_another_link')
    return row


async def _refuse_if_stale(session: AsyncSession, scope: ShareScope, row: jobs_repo.JobRow) -> None:
    """410 ``share_zip_stale`` when the library's location policy no longer allows what the zip was built
    with (one made or still being written before the policy was tightened may hold exact positions), or unless
    every photo packed still passes the share rule, asked in one statement."""
    policy = await settings_repo.location_policy_in(session, scope.project_id)
    if (row.params or {}).get('location') not in words.allowed_values(policy):
        raise rejection(410, 'share_zip_stale', LINK_ZIP_LOCATION_WORDS)
    packed = [int(k) for k in (row.result or {}).get('photo_keys', [])]
    if not packed:
        return
    still = await repo.still_shared(
        session, scope.project_id, packed, scope.rule.where_media, scope.rule.params
    )
    if still < len(set(packed)):
        raise rejection(410, 'share_zip_stale', LINK_ZIP_STALE_WORDS)


def _ready_key(row: jobs_repo.JobRow, now: dt.datetime) -> str | None:
    """The zip's key while the job is finished, the file is there and 24 hours have not passed."""
    if row.status not in _FINISHED or row.finished_at is None:
        return None
    key = (row.result or {}).get('key')
    if not isinstance(key, str):
        return None
    if now >= row.finished_at + dt.timedelta(hours=SHARE_ZIP_KEEP_HOURS):
        return None
    return key if _file_present(key) else None


def _sentence(ready: bool, state: str, result: dict[str, Any]) -> str:
    """What a visitor reads under the zip: the states' words, and while it is ready how long it is kept, after the
    videos it had to leave out."""
    if not ready:
        return LINK_ZIP_STATES.get(state, state)
    pending = int(result.get('video_redaction_pending', 0))
    if pending:
        return f'{words.videos_left_out_sentence(pending)} {LINK_ZIP_KEPT_WORDS}'
    return LINK_ZIP_KEPT_WORDS


async def read_zip(scope: ShareScope, link_id: uuid.UUID, export_id: str) -> ShareZip:
    """``GET {V}/{link_id}/zip/{export_id}``: the state, the photos written so far, the size and when it ends."""
    now = dt.datetime.now(dt.UTC)
    async with views.share_read(scope) as session:
        row = await _zip_of_link(session, scope, link_id, export_id)
        await _refuse_if_stale(session, scope, row)
    ready = await asyncio.to_thread(_ready_key, row, now)
    finished = row.status in _FINISHED
    state = 'expired' if finished and ready is None else row.status
    n_photos = int((row.params or {}).get('n_photos', 0))
    result = row.result or {}
    expires = (
        row.finished_at + dt.timedelta(hours=SHARE_ZIP_KEEP_HOURS)
        if finished and row.finished_at is not None
        else None
    )
    return ShareZip(
        export_id=str(row.id),
        state=state,
        state_label=LINK_ZIP_STATES.get(state, state),
        n_photos=n_photos,
        progress_photos=n_photos if finished else int((row.progress or {}).get('done', 0)),
        size_bytes=int(result['size_bytes'])
        if ready is not None and 'size_bytes' in result
        else None,
        expires_at=None if expires is None else _iso(expires),
        file_url=None if ready is None else f'/curation/s/{link_id}/zip/{row.id}/file',
        sentence=_sentence(ready is not None, state, result),
    )


async def zip_file(scope: ShareScope, link_id: uuid.UUID, export_id: str) -> StoredFile:
    """``GET {V}/{link_id}/zip/{export_id}/file``: the zip as a stored file the front sends; 404 while there is
    none yet or for a zip of another link, 410 once it is past its 24 hours or withdrawn."""
    if not scope.allow_download:
        raise not_found('download_off')
    now = dt.datetime.now(dt.UTC)
    async with views.share_read(scope) as session:
        row = await _zip_of_link(session, scope, link_id, export_id)
        await _refuse_if_stale(session, scope, row)
    ready = await asyncio.to_thread(_ready_key, row, now)
    if ready is not None:
        name = f'photos-{(row.finished_at or now).date().isoformat()}.zip'
        return StoredFile(
            ready,
            _MEDIA_TYPE,
            {'content-disposition': content_disposition(name), 'cache-control': 'no-store'},
        )
    if row.status in _FINISHED:
        raise rejection(410, 'zip_expired', LINK_ZIP_STATES['expired'])
    raise not_found('zip_not_written')


# --- the job ----------------------------------------------------------------------------------------


async def _job_photos(
    ctx: JobContext, project: uuid.UUID, link_id: uuid.UUID
) -> tuple[str, list[zip_repo.OrderedPhoto]]:
    """The link and its photos under the share rule as it stands now, at the job's start."""
    async with async_session_factory()() as session:
        rule = await shared_eligibility(session, project)
    async with ctx.session() as session:
        link = await repo.link_by_id(session, project, link_id)
        now = dt.datetime.now(dt.UTC)
        if link is None or link.revoked_at is not None or link.expires_at <= now:
            raise ShareZipRefusedError('the link has ended')
        if link.details != ctx.params['location']:
            raise ShareZipRefusedError('the details choice of the link changed')
        source: LinkPhotos | LinkAlbum = (
            LinkAlbum(link.link_key, link.share_key)
            if link.target == 'album' and link.share_key is not None
            else LinkPhotos(link.link_key)
        )
        chosen = await link_photos(session, project, source, rule)
        if chosen.too_big:
            raise ShareZipRefusedError(LINK_ZIP_TOO_BIG_WORDS)
        sizes = {
            o.photo_key: o for o in await zip_repo.capture_order(session, project, chosen.keys)
        }
    return link.details, [sizes[k] for k in chosen.keys if k in sizes]


async def run_share_zip(ctx: JobContext) -> JobResult:
    """``share_zip``: the zip of the link's photos, or ``{'cancelled': True}``. The result keeps the keys of the
    photos the zip holds (``photo_keys``, from the zip job itself): a photo that could not be copied is not in
    the zip, so it cannot withdraw it."""
    link_id = uuid.UUID(str(ctx.params['link_id']))
    async with bound_job_project(ctx) as project:
        policy, _revision = await read_location_policy(fresh=True)
        choice, order = await _job_photos(ctx, project, link_id)
        if choice not in words.allowed_values(policy):
            raise ShareZipRefusedError(words.NOT_ALLOWED_BY_POLICY)
        if not order:
            raise ShareZipRefusedError('no photo of the link is shared now')
        async with ctx.session() as session:
            record = await get_by_id(session, project)
        if record is None:
            raise LookupError(f'project {project} is gone')
        return await zip_job._write_zip(ctx, project, record.lock_key, order, choice, share=True)


# --- files ------------------------------------------------------------------------------------------


async def delete_files(
    project: uuid.UUID, project_key: int, *, before: dt.datetime | None = None
) -> int:
    """Remove the files of the library's share zips (all of them, or those finished before ``before``) through
    the Rust front, which owns every byte of the store; how many it removed. Removing a file twice is harmless.
    A photo's erasure calls it for the whole library: a zip made earlier may hold the erased photo."""
    async with async_session_factory()() as session, project_tx(session, project):
        found = await repo.share_zip_files(session, project, before=before)
    if not found:
        return 0
    return await get_photo_path_client().forget_derived(
        project_key, paths=zip_export.derived_paths(found)
    )
