"""A contributor's photos copied from their own library into a shared album (chapter 15 INTERFACE section 8, lane L-CP).

The person picks photos of their own library; the server copies the bytes into the album's library through the
front, ingests them there as any upload is, and adds them to the album, so nothing is downloaded and uploaded again.

* :func:`start` (``POST {R}/albums/{share_id}/copy``) checks that the library is the contributor's own and that its
  location policy lets the original carry its place (the copy is the original file), then queues ``share_copy``. The
  job starts as the album library's owner, who is a member of it: a contributor is no member, and the job's own work
  is the share guard's, run again at its start.
* :func:`run_share_copy` reads the photos in the contributor's own library (as the contributor, under the library's
  share rule, so a photo a block or hide rule keeps out is counted and never read), then in the album's library
  (bound as the share, the guard run again): a photo whose bytes the album's library holds is only added to the album,
  when it passes the share rule there; the rest are landed by the front (``land_copy``, which checks each file's
  SHA-256 against the photo's record) and committed by the upload commit of the shares (:func:`~src.services.sharing.uploads.commit`),
  in slices, so no session is held across a call to the front.

A video of the selection is copied as a photo is: its original file is landed and committed, and the album's library
registers it as a video through the ordinary upload ingest (the file's extension says it is one).

The result says how many photos were added and how many were not. It never says why a photo was not added, so a
contributor cannot learn what the owner's library holds, hid, trashed or erased; the photos the contributor's own rules
keep out are counted apart (``left_out_by_rules``), as the contributor's own library is no secret to them.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Final

from src.clients.photo_path import CopyItem, get_photo_path_client
from src.clients.photo_path_errors import PhotoPathError
from src.config.project_context import bind_project, current_project_key
from src.db.repos import (
    jobs_listing as listing,
    settings as settings_repo,
    share_uploads as share_repo,
)
from src.db.repos.photos import load_photos, photo_names, photos_by_sha256
from src.db.repos.project_members import owner_key_of
from src.db.session import async_session_factory, bind_user_actor, project_tx
from src.domain import export_words as words
from src.domain.location_policy import DEFAULT_LOCATION_POLICY
from src.domain.share_words import (
    CONTRIBUTOR,
    COPY_FAILED_WORDS,
    COPY_JOB_KIND_LABEL,
    COPY_NEEDS_KEEP_WORDS,
    COPY_SLICE,
    copy_job_label,
    copy_result_words,
)
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.internal_ingest import UploadedPhoto, UploadedRequest
from src.schemas.curation.library_organise import LibrarySelection
from src.schemas.curation.sharing_reads import SharedCopyResult, SharedCopyStatus
from src.services.accounts import AccountRefusalError
from src.services.classes.registry import get_class_registry
from src.services.jobs.service import start_job
from src.services.library.memories.eligibility import shared_eligibility
from src.services.library.send_to_project import resolve_photos_to_send
from src.services.projects.registry import get_project_registry
from src.services.rejections import rejection
from src.services.sharing import credentials, guard, uploads, views
from src.services.sharing.refusals import not_found


if TYPE_CHECKING:
    from collections.abc import Mapping

    from src.config.projects import ProjectRecord
    from src.schemas.curation.sharing_reads import SharedCopy
    from src.tasks.runtime.context import JobContext

logger = logging.getLogger(__name__)

JOB_KIND: Final = 'share_copy'
#: The job's client of the ingest service: a worker has no app, so the API's own ingest service is not there.
INGEST_CLIENT: Final = 'ingest'
_SERVED: Final = frozenset({'active', 'archived'})


@dataclass(frozen=True, slots=True)
class CopySource:
    """One photo of the contributor's own library that may leave it: where its file is and the hash its record holds."""

    image_id: str
    storage_key: str
    sha256: str
    identifier: str

    @property
    def extension(self) -> str:
        return PurePosixPath(self.identifier).suffix.lower()


@dataclass(frozen=True, slots=True)
class OwnPhotos:
    """What the contributor's own rules let leave: ``eligible`` photos (of which ``sources`` have a content hash) out
    of the ``asked`` ones."""

    asked: int
    eligible: int
    sources: list[CopySource]


# --- the request ------------------------------------------------------------------------------------------


async def _own_library(person: int, slug: str, *, album_library: uuid.UUID | None) -> ProjectRecord:
    """The registry record of ``slug`` when it is the library ``person`` owns (never the album's own library), else
    the one 404 of every share that is not yours."""
    record = await credentials.lookup_library(get_project_registry(), slug)
    mine = await credentials.own_library(person)
    if (
        record is None
        or record.id is None
        or record.status not in _SERVED
        or record.id != mine
        or record.id == album_library
    ):
        raise not_found('not_own_library')
    return record


async def _require_keep(record: ProjectRecord, person: int) -> None:
    """409 ``location_forbidden`` unless the library's location policy allows the ``keep`` choice: the copy is the
    original file, and a policy that removes or blurs places must not have them leave the library."""
    assert record.id is not None  # a registry record has its id
    with bind_user_actor(person):
        async with async_session_factory()() as session, project_tx(session, record.id):
            row = await settings_repo.get_settings(session, record.id)
    policy = DEFAULT_LOCATION_POLICY if row is None else row.location_policy
    if words.KEEP not in words.allowed_values(policy):
        raise rejection(409, 'location_forbidden', COPY_NEEDS_KEEP_WORDS)


async def start(
    scope: guard.ShareScope, share_id: str, person: int, body: SharedCopy
) -> JobRefWire:
    """``POST {R}/albums/{share_id}/copy``: queue the copy of photos of the person's own library into the album.

    Raises:
        RequestRejectedError: 404 ``share_not_found`` for a library that is not the person's own; 409
            ``location_forbidden`` with a sentence when the library's location policy keeps no place; 409 ``job_busy``
            while another copy into this album runs.
    """
    record = await _own_library(person, body.from_project, album_library=scope.project_id)
    await _require_keep(record, person)
    async with views.share_read(scope) as session:
        owner = await owner_key_of(session, scope.project_id)
    if owner is None:
        raise not_found('no_owner')
    image_ids = list(dict.fromkeys(body.image_ids))
    with bind_user_actor(owner):
        async with async_session_factory()() as session:
            started = await start_job(
                session,
                JOB_KIND,
                scope.project_id,
                params={
                    'share_id': share_id,
                    'contributor': person,
                    'from_project': body.from_project,
                    'image_ids': image_ids,
                },
                requested_by='api',
            )
    return JobRefWire(
        kind=JOB_KIND,
        kind_label=COPY_JOB_KIND_LABEL,
        id=str(started.job.id),
        label=copy_job_label(len(image_ids)),
    )


def _words(shown: SharedCopyResult | None, status: str) -> str | None:
    if shown is not None:
        return copy_result_words(
            shown.added, shown.not_added, shown.left_out_by_rules, cancelled=shown.cancelled
        )
    return COPY_FAILED_WORDS if status == 'failed' else None


async def status(
    scope: guard.ShareScope, share_id: str, person: int, job_id: uuid.UUID
) -> SharedCopyStatus:
    """``GET {R}/albums/{share_id}/copy/{job_id}``: one copy of this album, to the contributor who started it.
    The job runs as the album's owner, so the job routes do not show it to the contributor; the starter is the
    job's own ``contributor`` parameter. Another person, another album's job and an unknown id are the one 404."""
    flt = listing.JobFilter(scope.project_id, kinds=(JOB_KIND,))
    async with views.share_read(scope) as session:
        found = await session.run_sync(lambda sync: listing.get_one(sync, flt, job_id))
    params = {} if found is None else dict(found.row.params or {})
    if found is None or params.get('contributor') != person or params.get('share_id') != share_id:
        raise not_found('no_copy_job')
    row = found.row
    progress = dict(row.progress or {})
    result = dict(row.result) if row.result is not None else None
    shown = (
        None
        if result is None
        else SharedCopyResult(
            added=int(result.get('added', 0)),
            not_added=int(result.get('not_added', 0)),
            left_out_by_rules=int(result.get('left_out_by_rules', 0)),
            cancelled=bool(result.get('cancelled', False)),
        )
    )
    return SharedCopyStatus(
        id=str(row.id),
        status=row.status,
        done=progress.get('done'),
        total=progress.get('total'),
        result=shown,
        message=_words(shown, row.status),
        error_code=row.error_code if row.status == 'failed' else None,
    )


# --- the job: the contributor's own library ------------------------------------------------------------------


def _identifier(image_id: str, identifier: str | None, storage_key: str) -> str:
    """The file name the copy is recorded under: the name only, never a folder of the contributor's computer."""
    for text in (identifier, storage_key if storage_key.startswith('source/') else None):
        name = PurePosixPath(text.replace('\\', '/')).name if text else ''
        if name:
            return name
    return image_id


async def _own_photos(person: int, slug: str, image_ids: list[str]) -> OwnPhotos:
    """The named photos and videos of the person's own library that their own rules let leave it, as the person: the
    created clauses (the send's eligibility) and the share rule of that library (one eligibility function, the form
    that serves videos too: a video is copied as its original file, as a photo is), in set reads."""
    record = await _own_library(person, slug, album_library=None)
    await _require_keep(record, person)
    assert record.id is not None
    with bind_user_actor(person), bind_project(record):
        resolved = await resolve_photos_to_send(record.id, LibrarySelection(image_ids=image_ids))
        async with async_session_factory()() as session:
            rule = await shared_eligibility(session, record.id)
        async with async_session_factory()() as session, project_tx(session, record.id):
            shown = await share_repo.passing(
                session,
                record.id,
                [*resolved.keys, *resolved.video_keys],
                rule.where_media,
                rule.params,
            )
            rows = [r for r in await load_photos(session, record.id, shown) if r.content_sha256]
            names = await photo_names(session, record.id, [r.photo_key for r in rows])
    sources = [
        CopySource(
            r.image_id,
            r.storage_key,
            bytes(r.content_sha256 or b'').hex(),
            _identifier(r.image_id, names[r.photo_key][0], r.storage_key),
        )
        for r in rows
    ]
    return OwnPhotos(asked=len(image_ids), eligible=len(shown), sources=sources)


# --- the job: the album's library ----------------------------------------------------------------------------


async def _land_and_commit(
    ctx: JobContext, scope: guard.ShareScope, who: uploads.Uploader, batch: list[CopySource]
) -> int:
    """Land one slice through the front and commit what landed; how many photos were added. A file the front
    refuses (changed since it was recorded, gone) is not added."""
    project_key = current_project_key()
    landed = await get_photo_path_client().land_copy(
        project_key, [CopyItem(s.storage_key, s.sha256) for s in batch]
    )
    photos = [
        UploadedPhoto(
            index=0,
            key=out.landing_key,
            identifier=source.identifier,
            extension=source.extension,
            size=out.content.size,
            imohash=out.content.imohash,
            sha256=out.content.sha256,
        )
        for source, out in zip(batch, landed, strict=True)
        if not isinstance(out, PhotoPathError)
    ]
    if not photos:
        return 0
    body = UploadedRequest(
        project_key=project_key,
        photos=[p.model_copy(update={'index': i}) for i, p in enumerate(photos)],
    )

    async def service() -> Any:
        return await (await ctx.client(INGEST_CLIENT)).service()

    accepted = await uploads.commit(
        scope, who, body, registry=get_class_registry(), service_factory=service
    )
    return sum(accepted)


async def _held_by_album(scope: guard.ShareScope, sources: list[CopySource]) -> dict[str, str]:
    """The photos the album's library already holds: SHA-256 (hex) to the photo's image id."""
    async with views.share_read(scope) as session:
        held = await photos_by_sha256(
            session, scope.project_id, [bytes.fromhex(s.sha256) for s in sources]
        )
    return {sha.hex(): image_id for sha, (_key, image_id) in held.items()}


async def _copy_into(
    ctx: JobContext, scope: guard.ShareScope, who: uploads.Uploader, own: OwnPhotos
) -> tuple[int, bool]:
    """Copy ``own`` into the album: ``(photos added, cancelled)``."""
    held = await _held_by_album(scope, own.sources)
    already = [held[s.sha256] for s in own.sources if s.sha256 in held]
    added = await uploads.add_existing(scope, who, already) if already else 0
    fresh = [s for s in own.sources if s.sha256 not in held]
    total = len(own.sources)
    done = total - len(fresh)
    await ctx.progress(done, total, stage='copying', counters={'added': added})
    for start in range(0, len(fresh), COPY_SLICE):
        if ctx.cancelled():
            return added, True
        batch = fresh[start : start + COPY_SLICE]
        try:
            added += await _land_and_commit(ctx, scope, who, batch)
        except AccountRefusalError:
            # the owner's quota is full: nothing more is kept, and the rest is not added
            logger.info('share_copy_quota_full')
            break
        done += len(batch)
        await ctx.progress(done, total, stage='copying', counters={'added': added})
    return added, False


async def run_share_copy(ctx: JobContext) -> Mapping[str, Any]:
    """``share_copy``: the contributor's photos copied into the album. The result is ``added``, ``not_added`` (the
    photos their own rules let leave that were not added, whatever the reason) and ``left_out_by_rules``.

    Raises:
        RequestRejectedError: 404 when the share or the contributor's role is gone by the time the job runs, or the
            library is not the person's own; 409 ``location_forbidden`` when the library's policy changed.
    """
    params = ctx.params
    share_id = str(params['share_id'])
    person = int(params['contributor'])
    own = await _own_photos(
        person, str(params['from_project']), [str(i) for i in params['image_ids']]
    )
    async with guard.album_binding(share_id, user_key=person, method='POST') as scope:
        guard.require_role(scope, CONTRIBUTOR)
        who = await uploads.uploader(scope, share_id=share_id, contributor=person, guest_name=None)
        added, cancelled = await _copy_into(ctx, scope, who, own)
    result: dict[str, Any] = {
        'added': added,
        'not_added': own.eligible - added,
        'left_out_by_rules': own.asked - own.eligible,
    }
    if cancelled:
        result['cancelled'] = True
    return result
