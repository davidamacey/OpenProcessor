"""The erasure runner: one job removes a subject for good (15a section 8, ``INTERFACE.md`` 3.1, 4, 7).

A chunk of at most :data:`CHUNK` photos is one deployment-wide transaction, in the order of 15a
section 7: the guard ``op.erasure_job`` names the job's row of the project the chunk deletes in, the
photos are locked ``FOR UPDATE`` (rank 5), their items (rank 6), then the vectors, the catalogue's
explicit entries, the counted rows through ``store_states(delete_photos=...)`` (which also drops the
photos' ``photo_state`` and ``membership_state`` rows through lane GF's writers), and the root delete,
whose cascades take the rest. The chunk's file entries join the row's pending list in the same commit;
files are never removed inside a row transaction. The last transaction writes the counts-only audit
row and moves every row of the job to ``done`` with its subject columns nulled.

A killed job restarts from its rows: a trash is re-read from its start each chunk (erased photos are
gone), so the subject is never stored whole.

A person (step 4) is its entity and every person merged into it. Per chunk of faces of that set, in
the guard of the project's row: the ``assigned`` and ``confirmed`` faces go (vectors, claims, explicit
entries, rows; their cached crops after the commit), the others are detached from the set and
refolded by the ``face_state`` writer (with ``keep_faces`` every face is). The last transaction
deletes the person operations, rewrites the smart-album rules that name the set, and deletes the
entity rows (their state, edges, memberships and claims cascade). The photos stay.

A trained model is never deleted here. A library chunk is followed by the
erase of its photos' copies in other projects (``copies.py``), except those a trained model saw
(``kept.py``), and then by its files.

A run that fails settles its rows to ``failed`` (the files left stay listed on them); ``redrive.py``
finishes those, and the rows of a job that was killed, from the daily trash tick.
"""

from __future__ import annotations

import asyncio
import dataclasses
import datetime as dt
import logging
import socket
import uuid
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from src.clients.photo_path import get_photo_path_client
from src.clients.storage.roots import build_rooted_store
from src.config.job_kinds import KINDS
from src.config.storage import storage_root_paths
from src.core.exceptions import RequestRejectedError
from src.db.repos import (
    erased_originals,
    erasure as repo,
    erasure_kept,
    erasure_text,
    library_media_trash as media_rows,
    privacy_purges,
    storage_tree_links,
    video_transcripts,
)
from src.db.repos.entities import entity_keys_by_id
from src.db.repos.following_alerts import delete_memberless_alerts
from src.db.repos.gallery_state import store_face_states
from src.db.repos.items import item_keys_of_photos, lock_items
from src.db.repos.plate_text_purge import delete_text_alerts
from src.db.repos.projects import get_by_id
from src.db.repos.state import store_states
from src.db.session import async_session_factory, deployment_tx
from src.domain import video_words
from src.domain.storage_keys import is_quarantinable
from src.domain.wire_ids import parse_dashed, to_dashed
from src.schemas.curation.library_trash import KeptForModels, TrashEmptyJobResult
from src.services.erasure import catalogue, copies, files, kept, media, transcripts
from src.services.erasure.catalogue import (
    vector_delete_statement,
    video_frame_vector_delete_statement,
    video_track_vector_delete_statement,
)
from src.services.jobs.front_outage import through_front_outage
from src.services.jobs.service import start_job
from src.services.library.settings import read_values
from src.services.privacy_audit import record_purge
from src.services.sharing import share_zip
from src.tasks.runtime.context import TIME_LIMIT_CANCEL, JobResult


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.projects import ProjectRow
    from src.tasks.runtime.context import JobContext

logger = logging.getLogger(__name__)

CHUNK = 1_000
ACTOR = 'erasure_runner'
REASON = 'the erasure runner deletes a subject and, later, its copies in other projects'
PHOTO_COUNTS = ('photos', 'items', 'faces', 'files', 'videos', 'tracks', 'track_points')
"""``videos`` counts the videos among the ``photos`` (a video is a photo row); ``tracks`` are GPX tracks."""
PERSON_COUNTS = ('persons', 'faces', 'faces_unassigned', 'files', 'operations', 'smart_albums')
RENDER_SWEEP = 'library_render_sweep'
"""Chapter 5's job kind (lane L-C4b); started by name only when registered."""

type Progress = Callable[..., Awaitable[None]]
"""``JobContext.progress``: the items done, their total when known and the stage."""


class ErasureSettledError(RuntimeError):
    """The job's row of an earlier attempt was already settled ``failed``: what it was erasing is no
    longer known, so this attempt must not answer as if it had erased it."""


@dataclass(frozen=True)
class TrashedBefore:
    """The trash of a library up to a watermark: re-read per chunk, never stored whole."""

    watermark: dt.datetime


@dataclass(frozen=True)
class PhotoKeys:
    """An explicit set of photo keys, at most :data:`CHUNK` per call."""

    keys: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.keys) > CHUNK:
            msg = f'PhotoKeys takes at most {CHUNK} keys, got {len(self.keys)}'
            raise ValueError(msg)


@dataclass(frozen=True)
class ImportPhotos(PhotoKeys):
    """The photos an import undo picked in its page's transaction and erases after that commit.

    A person may label one in between: the chunk checks again, under its photo locks (the lock a
    human act takes first, ``photo_locks.lock_photos``), which of them the import still alone holds
    (``import_photos_to_erase``: no other import, no combine, no live human claim) and keeps the
    others."""

    import_id: uuid.UUID


@dataclass(frozen=True)
class ClipPhotos(PhotoKeys):
    """The photos of videos that were registered as library items and turned out to be the clip of a
    Live Photo (its still arrived after them): they go as items, with their derived files, and leave no
    tombstone. The file stays: it is a member of the still, and the member's row is written before this
    runs, so the file step finds a row that still names the file."""


@dataclass(frozen=True)
class SupersededPhotos(PhotoKeys):
    """The older photos at a folder file's key that the same-path repair removes: the file holds one photo
    now (the kept one), so these go as rows with their derived files, and leave no tombstone (the file is
    still in the library), no quarantine move and no sidecar entry (the exported sidecar is named by the
    key, which the kept photo holds too). The user's file is never touched."""


class WithdrawnPhotos(PhotoKeys):
    """Photos a send had just written into a project when the library's rules held their video
    back. No tombstone: a later send brings them."""


def _without_sidecars(entries: list[str]) -> list[str]:
    return [e for e in entries if not e.startswith(f'{files.SIDECAR}:')]


@dataclass(frozen=True)
class ErasureResult:
    """The served answer of a job, summed over its rows; ``TrashEmptyJobResult`` is built from it."""

    n_photos: int
    n_items: int
    n_faces: int
    n_files: int
    kept_for_models: KeptForModels
    n_videos: int = 0
    """The videos among ``n_photos`` (a video is a photo row); the served answer counts them apart."""
    n_tracks: int = 0
    n_track_points: int = 0
    transcripts_left: int = 0
    """The OpenTranscribe files of erased videos that are still there."""
    transcripts_accepted: int = 0
    """Those of them whose erasure OpenTranscribe has queued; any other ends the job with errors."""
    transcripts_refused: str | None = None
    """The code of a deletion OpenTranscribe refused (``video_words.LINK_CODE_WORDS``)."""


async def project_of(project_id: uuid.UUID) -> ProjectRow:
    async with async_session_factory()() as session, deployment_tx(session, REASON):
        row = await get_by_id(session, project_id)
    if row is None:
        msg = f'project {project_id} does not exist'
        raise LookupError(msg)
    return row


async def open_row(
    job_id: uuid.UUID, project_id: uuid.UUID, subject_kind: str, **subject: Any
) -> repo.JobRow:
    async with async_session_factory()() as session, deployment_tx(session, REASON):
        row = await repo.open_job(session, job_id, project_id, subject_kind, **subject)
    if row.state == 'failed':
        msg = f'erasure job row {row.id} of job {job_id} was settled as failed; ask again'
        raise ErasureSettledError(msg)
    return row


def _vector_delete(
    project: ProjectRow,
    target: str,
    space: str,
    rows: repo.ChunkRows,
    videos: media_rows.VideosOfChunk,
) -> tuple[str, tuple[int, ...]]:
    """The delete of one space's vectors for the chunk and the keys it takes: by the space's target, the
    chunk's item, box, face or photo keys; a ``video_frame`` or ``video_track`` space by the keys of the chunk's
    videos, whose frame or track keys the statement reads from ``video_frames`` or ``video_object_tracks``."""
    if target == 'video_frame':
        return video_frame_vector_delete_statement(project.lock_key, space), videos.photo_keys
    if target == 'video_track':
        return video_track_vector_delete_statement(project.lock_key, space), videos.photo_keys
    keys = {
        'item': rows.item_keys,
        'item_text': rows.item_keys,
        'box': rows.box_keys,
        'face': rows.face_keys,
        'frame': rows.photo_keys,
    }[target]
    return vector_delete_statement(project.lock_key, target, space), keys


async def _chunk_keys(
    session: AsyncSession, project_id: uuid.UUID, subject: TrashedBefore | PhotoKeys
) -> tuple[list[int], bool]:
    """Lock the chunk's photos; the keys to erase and whether another chunk may follow."""
    if isinstance(subject, PhotoKeys):
        locked = await repo.lock_photos_for_erase(session, project_id, subject.keys)
        if isinstance(subject, ImportPhotos):
            locked = await repo.import_photos_to_erase(
                session, project_id, subject.import_id, locked
            )
        return locked, False
    page = await repo.trashed_page(session, project_id, subject.watermark, CHUNK)
    locked = await repo.lock_photos_for_erase(session, project_id, page)
    return await repo.still_trashed(session, project_id, locked, subject.watermark), bool(page)


async def _erase_rows(
    session: AsyncSession,
    project: ProjectRow,
    keys: list[int],
    *,
    tombstone: bool = True,
    shares_key: bool = False,
) -> tuple[repo.ChunkRows, list[str], media_rows.VideosOfChunk]:
    """Steps (c) to (h) of a chunk whose photos are locked: the rows go, the file entries are
    returned for the pending list, and the videos among the photos with their embedded points. A photo whose original sits in a source folder leaves a tombstone
    (owner ruling M13) so a rescan does not bring it back; an import undo leaves none. With the
    library's ``quarantine`` setting on, such a photo's original is also moved aside, never deleted.
    ``shares_key``: the photos' storage keys are also held by a photo that stays, so no sidecar entry is made."""
    quarantine = tombstone and (await read_values(session, project.id)).quarantine
    if tombstone:
        await erased_originals.record(
            session,
            project.id,
            await erased_originals.photo_sources(
                session,
                project.id,
                keys,
                source_prefix=files.SOURCE,
                upload_prefix=files.upload_prefix(project.slug),
            ),
        )
    await lock_items(session, await item_keys_of_photos(session, keys))
    links = files.link_entries(await storage_tree_links.paths_of(session, project.id, keys))
    transcripts = await video_transcripts.speech_refs(session, project.id, keys)
    rows = await repo.chunk_rows(session, project.id, keys)
    videos = await media_rows.videos_among(session, project.id, rows.photo_keys)
    spaces = await repo.vector_spaces(session, project.id)
    await repo.delete_vectors(
        session, [_vector_delete(project, target, space, rows, videos) for target, space in spaces]
    )
    await repo.delete_explicit(session, project.id, rows)
    await store_states(session, project.id, delete_photos=keys)
    await repo.delete_photos(session, project.id, keys)
    await delete_memberless_alerts(session, project.id)
    held = await _held_elsewhere(session, project.id, rows) if quarantine else frozenset()
    entries = files.chunk_entries(
        rows.image_ids,
        rows.photo_storage_keys,
        rows.file_storage_keys,
        project_key=project.lock_key,
        project_slug=project.slug,
        photo_sha256s=rows.photo_sha256s,
        quarantine=quarantine,
        held_elsewhere=held,
        transcripts=transcripts,
    )
    return rows, [*links, *(_without_sidecars(entries) if shares_key else entries)], videos


async def _held_elsewhere(
    session: AsyncSession, project_id: uuid.UUID, rows: repo.ChunkRows
) -> frozenset[str]:
    """The folder originals of the chunk's (already deleted) photos that another photo row of the
    deployment still names: they are not moved into quarantine and their tombstone records them as left
    in place. A copy the erasure keeps whole (``kept.py``) holds the same key, and so does a second
    library on the same root; moving the file would take its original from under it."""
    keys = [k for k in rows.photo_storage_keys if is_quarantinable(k)]
    held = await erasure_kept.source_keys_held(session, keys)
    if held:
        await erased_originals.mark_refused(
            session,
            project_id,
            [
                (bytes.fromhex(sha), key)
                for key, sha in zip(rows.photo_storage_keys, rows.photo_sha256s, strict=False)
                if key in held and sha
            ],
        )
    return frozenset(held)


async def _photo_chunk(
    project: ProjectRow,
    row: repo.JobRow,
    subject: TrashedBefore | PhotoKeys,
    after_lock: copies.LockedStep | None = None,
) -> tuple[repo.JobRow, bool]:
    """One chunk in one transaction; the row with its new numbers, and whether to go on."""
    async with async_session_factory()() as session, deployment_tx(session, REASON):
        await repo.set_guard(session, row.id)
        keys, more = await _chunk_keys(session, project.id, subject)
        kept_n = 0
        if keys and after_lock is not None:
            keys, kept_n = await after_lock(session, project, keys)
        counts = dict(row.counts)
        if kept_n:
            counts['kept'] = counts.get('kept', 0) + kept_n
        if not keys:
            if kept_n:
                await repo.finish_chunk(session, project.id, row.id, counts, [])
            return dataclasses.replace(row, counts=counts), more
        rows, entries, videos = await _erase_rows(
            session,
            project,
            keys,
            tombstone=not isinstance(
                subject, ImportPhotos | ClipPhotos | SupersededPhotos | WithdrawnPhotos
            ),
            shares_key=isinstance(subject, SupersededPhotos),
        )
        for name, n in (
            ('photos', len(rows.photo_keys)),
            ('items', len(rows.item_keys)),
            ('faces', len(rows.face_keys)),
            ('videos', len(videos.photo_keys)),
            ('track_points', videos.n_track_points),
        ):
            counts[name] = counts.get(name, 0) + n
        await repo.finish_chunk(session, project.id, row.id, counts, entries)
    pending = (*row.pending_files, *entries)
    return repo.JobRow(row.id, row.project_id, row.state, counts, pending), more


async def finish(job_id: uuid.UUID, purge_kind: str, names: tuple[str, ...] = PHOTO_COUNTS) -> None:
    """The job's last transaction: the counts-only audit row of the rows it closes, then those rows
    to ``done`` (an earlier pass of the job is already ``done`` and audited)."""
    async with async_session_factory()() as session, deployment_tx(session, REASON):
        rows = await repo.job_rows(session, job_id)
        closing = [r for r in rows if r.state == repo.RUNNING]
        totals = sum_rows(closing, names)
        if n_kept := sum(int(r.counts.get('kept', 0)) for r in closing):
            totals['kept'] = n_kept
        await privacy_purges.record(
            session, purge_kind, totals, actor=ACTOR, host=socket.gethostname()
        )
        await repo.finish_job(session, job_id)


async def fail(job_id: uuid.UUID, purge_kind: str, names: tuple[str, ...] = PHOTO_COUNTS) -> None:
    """The last transaction of a run that stopped early (an error or a cancel): the counts-only audit
    row of what it removed so far, flagged ``failed``, then its rows to ``failed``. A purge removes in
    committed chunks, so the audit must say how far it got."""
    async with async_session_factory()() as session, deployment_tx(session, REASON):
        rows = await repo.job_rows(session, job_id)
        closing = [r for r in rows if r.state == repo.RUNNING]
        if not closing:
            return
        await privacy_purges.record(
            session,
            purge_kind,
            {**sum_rows(closing, names), 'failed': 1},
            actor=ACTOR,
            host=socket.gethostname(),
        )
        await repo.fail_job(session, job_id)


def sum_rows(rows: list[repo.JobRow], names: tuple[str, ...] = PHOTO_COUNTS) -> dict[str, int]:
    return {name: sum(int(r.counts.get(name, 0)) for r in rows) for name in names}


async def result_of(job_id: uuid.UUID) -> ErasureResult:
    """The served answer of the job, summed over its rows."""
    async with async_session_factory()() as session, deployment_tx(session, REASON):
        rows = await repo.job_rows(session, job_id)
        answer = await kept.kept_of_rows(session, rows)
    left = sum(len(transcripts.transcript_entries_of(r.pending_files)) for r in rows)
    return _answer(sum_rows(rows, (*PHOTO_COUNTS, *PERSON_COUNTS)), answer, left)


async def photos_erased(job_id: uuid.UUID) -> int:
    """The photos every pass of the job has erased so far."""
    return (await result_of(job_id)).n_photos


def _answer(
    totals: Mapping[str, int], kept_for_models: KeptForModels, transcripts_left: int = 0
) -> ErasureResult:
    return ErasureResult(
        n_photos=totals['photos'],
        n_items=totals['items'],
        n_faces=totals['faces'],
        n_files=totals['files'],
        kept_for_models=kept_for_models,
        n_videos=totals['videos'],
        n_tracks=totals['tracks'],
        n_track_points=totals['track_points'],
        transcripts_left=transcripts_left,
    )


async def erase_copy_chunk(
    project: ProjectRow,
    row: repo.JobRow,
    keys: tuple[int, ...],
    after_lock: copies.LockedStep | None,
) -> repo.JobRow:
    """A copy project's chunk and file steps: its pending files first, then ``keys`` (none: only the
    pending files), with the copy project's own job row and guard."""
    row = await files.remove_pending(project, row)
    if keys:
        row, _ = await _photo_chunk(project, row, PhotoKeys(keys), after_lock)
        row = await files.remove_pending(project, row)
    return row


async def erase_copies_of(
    job_id: uuid.UUID, library_id: uuid.UUID, image_ids: Sequence[uuid.UUID]
) -> None:
    """Erase the copies of erased library photos that job ``job_id`` was still writing when their
    erasure walked the copies (a send's stills): the same walk again, then the audit row."""
    library = await project_of(library_id)
    await copies.erase_copies(job_id, library, image_ids, erase_copy_chunk, own_pass=True)
    await finish(job_id, 'photos')


async def withdraw_photos(job_id: uuid.UUID, project_id: uuid.UUID, keys: Sequence[int]) -> None:
    """Remove from a project the photos job ``job_id`` has just written there and must not keep:
    one pass of the job, with its audit row."""
    project = await project_of(project_id)
    row = await open_row(job_id, project_id, 'photo', photo_keys=keys)
    ordered = sorted(keys)
    for start in range(0, len(ordered), CHUNK):
        chunk = WithdrawnPhotos(tuple(ordered[start : start + CHUNK]))
        row, _ = await _photo_chunk(project, row, chunk, None)
        row = await files.remove_pending(project, row)
    await finish(job_id, 'photos')


async def _settle(
    job_id: uuid.UUID,
    project: ProjectRow,
    row: repo.JobRow,
    *,
    reach_copies: bool,
) -> repo.JobRow:
    """The files of a library chunk's photos go last. Their copies in other projects go first, found
    from the pending ``derived:`` entries: the photos are already deleted, so nothing can restore one
    while its copies are erased, and a kill leaves the entries for the resumed job to find them.

    A share zip may hold an erased photo: the zips go first, while the row still lists files, so a run
    that fails here or later is finished by the sweep, which removes them again."""
    if row.pending_files:
        await through_front_outage(partial(share_zip.delete_files, project.id, project.lock_key))
    if reach_copies:
        ids = copies.pending_image_ids(row.pending_files)
        await copies.erase_copies(job_id, project, ids, erase_copy_chunk)
    return await files.remove_pending(project, row)


async def erase_photos(
    job_id: uuid.UUID,
    project_id: uuid.UUID,
    subject: TrashedBefore | PhotoKeys,
    *,
    reach_copies: bool,
    progress: Progress | None = None,
) -> ErasureResult:
    """Erase the subject's photos of ``project_id`` chunk by chunk; resumable from the job's rows.

    ``reach_copies`` is true only for a library: after each chunk its photos' copies in other projects
    are erased (``copies.erase_copies``), except those a trained model saw."""
    project = await project_of(project_id)
    keys = list(subject.keys) if isinstance(subject, PhotoKeys) else None
    row = await open_row(job_id, project_id, 'photo', photo_keys=keys, reach_copies=reach_copies)
    asked = transcripts.Removal(row)
    if row.state == repo.RUNNING:
        if reach_copies:
            await copies.finish_pending(job_id, project_id, erase_copy_chunk)
        if row.pending_files:  # an earlier attempt's: a photo added again since has no copy walked
            row = await files.drop_held_again(project, row)
        settle = partial(_settle, job_id, project, reach_copies=reach_copies)
        row = await settle(row)
        if isinstance(subject, TrashedBefore) and reach_copies:
            row = await media.erase_track_chunks(project, row, subject.watermark)
        more = True
        while more:
            row, more = await _photo_chunk(project, row, subject)
            row = await settle(row)
            if progress is not None:
                total = None if keys is None else len(keys)
                await progress(row.counts.get('photos', 0), total, 'photos')
        asked = await files.remove_transcript_files(
            project, await files.remove_pending(project, row)
        )
        await finish(job_id, 'photos')
        await sweep_renders(project_id, job_id)
        await share_zip.delete_files(project.id, project.lock_key)
    result = dataclasses.replace(
        await result_of(job_id),
        transcripts_accepted=asked.accepted,
        transcripts_refused=asked.refused,
    )
    if result.n_videos:
        await media.start_cache_reap(job_id)
    return result


def added(counts: Mapping[str, int], **moves: int) -> dict[str, int]:
    out = dict(counts)
    for name, n in moves.items():
        out[name] = int(out.get(name, 0)) + n
    return out


async def take_faces(
    session: AsyncSession,
    project: ProjectRow,
    faces: list[repo.PersonFace],
    person_keys: list[int],
    *,
    keep_faces: bool,
    every_operation: bool = False,
) -> tuple[dict[str, int], list[str]]:
    """Erase the locked faces that are the person's (with ``keep_faces``, none) and detach the
    others, which the ``face_state`` writer refolds; the numbers moved and the file entries.
    ``every_operation`` (the purge of every face) also deletes the person operations of every
    deleted claim, not only those that name ``person_keys``."""
    erased = [] if keep_faces else [f for f in faces if f.erased_with_the_person]
    detached = [f for f in faces if f not in erased]
    erased += await repo.lock_track_mates(session, [f.face_key for f in erased])
    operations = 0
    if erased:
        keys = tuple(sorted(f.face_key for f in erased))
        spaces = await repo.vector_spaces(session, project.id)
        await repo.delete_vectors(
            session,
            [
                (vector_delete_statement(project.lock_key, target, space), keys)
                for target, space in spaces
                if target == 'face'
            ],
        )
        operations = await repo.delete_faces(
            session, project.id, erased, person_keys, every_operation=every_operation
        )
    if detached:
        operations += await repo.detach_faces(session, project.id, detached, person_keys)
        await store_face_states(session, project.id, [f.face_key for f in detached])
    moved = {'faces': len(erased), 'faces_unassigned': len(detached), 'operations': operations}
    return moved, files.face_entries((f.image_id, f.bbox) for f in erased)


async def delete_person_rows(
    session: AsyncSession, project: ProjectRow, person_keys: list[int]
) -> dict[str, int]:
    """The set's own rows, once no face names it: its operations, the smart-album clauses that name
    it, then the entity rows (the cascades take their state, edges, memberships and claims)."""
    operations = await repo.delete_person_operations(session, project.id, person_keys)
    ids = await repo.entity_ids(session, project.id, person_keys)
    albums = await repo.forget_in_smart_albums(session, project.id, ids)
    persons = await repo.delete_entities(session, project.id, person_keys)
    return {'persons': persons, 'operations': operations, 'smart_albums': albums}


async def _person_chunk(
    project: ProjectRow,
    row: repo.JobRow,
    person_keys: list[int],
    *,
    keep_faces: bool,
    seen: set[int],
) -> tuple[repo.JobRow, bool]:
    """One chunk of the set's faces in one transaction; the row with its new numbers, and whether to
    go on. The chunk that leaves no face naming the set deletes the set in the same transaction.

    Locks, in the order every writer takes them (15a section 7): the project's people lock (an
    assignment run in flight finishes first; one that starts later reads the job's ``running`` row
    and leaves the set alone), the entities ``FOR UPDATE`` (rank 4: a writer that would name them
    waits on its foreign-key check until this commit, then finds them gone), then the faces (rank
    7). So no face can join the set between the last read and the delete."""
    async with async_session_factory()() as session, deployment_tx(session, REASON):
        await repo.set_guard(session, row.id)
        await repo.lock_people(session, project.lock_key)
        locked = await repo.lock_entities_for_erase(session, project.id, person_keys)
        if not locked:
            return row, False
        faces = await repo.lock_person_faces(session, project.id, locked, CHUNK)
        if faces and seen.issuperset(f.face_key for f in faces):
            msg = f'erasure job row {row.id}: the faces of the person set did not leave it'
            raise RuntimeError(msg)
        seen.update(f.face_key for f in faces)
        moved, entries = await take_faces(session, project, faces, locked, keep_faces=keep_faces)
        counts = added(row.counts, **moved)
        more = await repo.set_has_faces(session, project.id, locked)
        if not more:
            counts = added(counts, **await delete_person_rows(session, project, locked))
        await repo.finish_chunk(session, project.id, row.id, counts, entries)
    pending = (*row.pending_files, *entries)
    return repo.JobRow(row.id, row.project_id, row.state, counts, pending), more


async def erase_person(
    job_id: uuid.UUID,
    project_id: uuid.UUID,
    person_entity_key: int,
    *,
    keep_faces: bool,
    progress: Progress | None = None,
) -> ErasureResult:
    """Erase a person and every person merged into it; resumable from the job's row. The photos
    stay; with ``keep_faces`` the faces stay too and fold to ``unassigned``. A person never reaches
    copies in other projects (its ``kept_for_models`` is the empty answer).

    The job's ``running`` row (committed first) is the mark the people service reads: it assigns no
    face to a person under a forget."""
    project = await project_of(project_id)
    row = await open_row(job_id, project_id, 'person', entity_key=person_entity_key)
    if row.state == repo.RUNNING:
        async with async_session_factory()() as session, deployment_tx(session, REASON):
            person_keys = await repo.person_set(session, project_id, person_entity_key)
        row = await files.remove_pending(project, row)
        seen: set[int] = set()
        more = bool(person_keys)
        while more:
            row, more = await _person_chunk(
                project, row, person_keys, keep_faces=keep_faces, seen=seen
            )
            row = await files.remove_pending(project, row)
            if progress is not None:
                done = row.counts.get('faces', 0) + row.counts.get('faces_unassigned', 0)
                await progress(done, None, 'faces')
        await finish(job_id, 'person', PERSON_COUNTS)
    return await result_of(job_id)


async def _count_chunk(
    project_id: uuid.UUID,
    row: repo.JobRow,
    name: str,
    delete: Callable[[AsyncSession], Awaitable[int]],
) -> tuple[repo.JobRow, int]:
    """One chunk of a delete in one transaction, in the guard of the project's row; the row with the deleted rows added
    under ``name``, and their number."""
    async with async_session_factory()() as session, deployment_tx(session, REASON):
        await repo.set_guard(session, row.id)
        n = await delete(session)
        if not n:
            return row, 0
        counts = added(row.counts, **{name: n})
        await repo.finish_chunk(session, project_id, row.id, counts, [])
    return repo.JobRow(row.id, row.project_id, row.state, counts, row.pending_files), n


async def _text_chunk(
    project_id: uuid.UUID, row: repo.JobRow, entry: catalogue.Entry
) -> tuple[repo.JobRow, int]:
    """One chunk of a listed table."""
    return await _count_chunk(
        project_id,
        row,
        entry.table,
        lambda session: erasure_text.delete_text_chunk(
            session, project_id, entry.table, entry.column, CHUNK
        ),
    )


async def erase_plate_text(job_id: uuid.UUID, project_id: uuid.UUID) -> ErasureResult:
    """Purge the project's plate text: every row of the tables listed in ``catalogue.PLATE_TEXT_TABLES``, then its
    ``region`` still boxes (a video plate; their readings go with them) and its alerts found by plate text (their
    sightings go with them), each in chunks, then one counts-only audit row of kind ``plate_text`` (a name and its number
    per step). Resumable from the job's row."""
    row = await open_row(job_id, project_id, 'plate_text')
    entries = catalogue.PLATE_TEXT_TABLES
    steps: tuple[tuple[str, Callable[[AsyncSession], Awaitable[int]]], ...] = (
        (
            REGION_BOXES,
            lambda session: erasure_text.delete_region_boxes_chunk(session, project_id, CHUNK),
        ),
        (TEXT_ALERTS, lambda session: delete_text_alerts(session, project_id, CHUNK)),
    )
    if row.state == repo.RUNNING:
        for entry in entries:
            n = 1
            while n:
                row, n = await _text_chunk(project_id, row, entry)
        for name, delete in steps:
            n = 1
            while n:
                row, n = await _count_chunk(project_id, row, name, delete)
        await finish(job_id, 'plate_text', (*(e.table for e in entries), *(n for n, _ in steps)))
    return await result_of(job_id)


async def sweep_renders(project_id: uuid.UUID, job_id: uuid.UUID) -> None:
    """After a photo erase, start chapter 5's sweep of rendered text that may name an erased photo,
    only when its job kind is registered (chapter 4 has none); once per erase job.

    The erased rows are committed by now, so a refused start (a queue that is down answers 503
    ``queue_unavailable`` and fails the new row; a sweep already live answers 409 ``job_busy``) never
    fails the erase: the 10-minute ``op.periodic.library_render_sweep`` tick starts the sweep from the
    render files that are left, under its own slot key."""
    if RENDER_SWEEP not in KINDS:
        return
    async with async_session_factory()() as session:
        try:
            await start_job(
                session,
                RENDER_SWEEP,
                project_id,
                idempotency_key=f'library_erasure:{job_id}',
                requested_by=ACTOR,
                parent_job_id=job_id,
            )
        except RequestRejectedError as exc:
            logger.warning(
                'render_sweep_deferred_to_tick job_id=%s status=%s', job_id, exc.status_code
            )


async def erase_project_files(project_key: int, project_slug: str) -> None:
    """A project delete's files: the readable tree of links (first, while its slug is known), every kept original, then every derived file of the project (the
    front calls with no keys send ``all``), then the project's unfinished direct uploads in the
    bucket (``incoming/<slug>/``; none with a folder store). A failure rises for the caller to
    answer, and every step is repeatable."""
    client = get_photo_path_client()
    await client.remove_tree(project_key, project_slug)
    await client.forget_originals(project_key)
    await client.forget_derived(project_key)
    rooted = build_rooted_store(storage_root_paths())
    await asyncio.to_thread(rooted.delete_project_incoming, project_slug)


async def record_project_erased(totals: Mapping[str, int]) -> None:
    """The counts-only audit row of a project delete: the rows deleted per table."""
    await record_purge('project', dict(totals))


LIBRARY = 'library'
TRASH = 'trash'
PHOTO = 'photo'
PERSON = 'person'
PLATE_TEXT = 'plate_text'
REGION_BOXES = 'video_still_boxes'
TEXT_ALERTS = 'following_alerts'
FACES_ALL = 'faces_all'
WHILE_FACES_OFF = 'while_faces_off'
"""A ``faces_all`` job started for one library carries this param: it stops when the library's face
switch is on again (the deployment's purge, which has no library, does not carry it)."""
TEXT_ALL = 'text_all'
REDRIVE = 'redrive'
"""Finish what a stopped erasure of the project left (``redrive.py``)."""


class ErasureParamsError(ValueError):
    """Job parameters the runner cannot act on (refused, never guessed at)."""


def _watermark(params: Mapping[str, Any]) -> dt.datetime:
    try:
        watermark = dt.datetime.fromisoformat(str(params['watermark']))
    except (KeyError, ValueError) as exc:
        msg = f'library_erasure: the trash subject needs an ISO watermark ({exc})'
        raise ErasureParamsError(msg) from None
    if watermark.tzinfo is None:
        msg = 'library_erasure: the watermark needs a time zone'
        raise ErasureParamsError(msg)
    return watermark


def _photo_keys(params: Mapping[str, Any]) -> tuple[int, ...]:
    """The explicit photo keys of the ``photo`` subject: one chunk at most, whole numbers."""
    raw = params.get('photo_keys')
    if (
        not isinstance(raw, list)
        or not raw
        or len(raw) > CHUNK
        or not all(isinstance(k, int) and not isinstance(k, bool) for k in raw)
    ):
        msg = f'library_erasure: the photo subject needs 1 to {CHUNK} photo_keys (whole numbers)'
        raise ErasureParamsError(msg)
    return tuple(raw)


def job_result(result: ErasureResult) -> dict[str, Any]:
    """The stored ``result`` of the job (``TrashEmptyJobResult``)."""
    return TrashEmptyJobResult(
        n_photos=result.n_photos - result.n_videos,
        n_items=result.n_items,
        n_faces=result.n_faces,
        n_videos=result.n_videos,
        n_tracks=result.n_tracks,
        n_track_points=result.n_track_points,
        kept_for_models=result.kept_for_models,
    ).model_dump(mode='json')


def photo_answer(result: ErasureResult) -> dict[str, Any]:
    """The job's result; while OpenTranscribe still holds files of the erased videos it also says how many and why
    (the local erasure is complete: the sweep asks until they are gone)."""
    body = job_result(result)
    if result.transcripts_left:
        body['transcripts_left'] = result.transcripts_left
        body['transcripts_accepted'] = result.transcripts_accepted
        body['words'] = video_words.transcripts_left_words(
            result.transcripts_left,
            accepted=result.transcripts_accepted,
            refused=result.transcripts_refused,
        )
    return body


async def run(ctx: JobContext) -> dict[str, Any]:
    """The body of job kind ``library_erasure``; ``params['subject']`` names what goes."""
    if ctx.project_id is None:
        msg = f'library_erasure job {ctx.job_id} has no project'
        raise ErasureParamsError(msg)
    try:
        return await _run_subject(ctx, ctx.project_id)
    except ErasureParamsError:
        raise  # refused before a row was opened
    except asyncio.CancelledError as cancelled:
        # The time limit ends the job; any other cancel (a shutdown) interrupts it, and it resumes.
        if TIME_LIMIT_CANCEL in cancelled.args:
            await _settle_failed(ctx)
        raise
    except Exception:
        await _settle_failed(ctx)
        raise


async def _settle_failed(ctx: JobContext) -> None:
    """A lost lease means another attempt resumes from these rows: they are not ours to settle."""
    if not ctx.lost():
        from src.services.erasure import redrive

        await redrive.settle_job_logged(ctx.job_id)


async def _run_subject(ctx: JobContext, project_id: uuid.UUID) -> dict[str, Any]:
    subject = ctx.params.get('subject')
    if subject == TRASH:
        project = await project_of(project_id)
        result = await erase_photos(
            ctx.job_id,
            project_id,
            TrashedBefore(_watermark(ctx.params)),
            reach_copies=project.kind == LIBRARY,
            progress=ctx.progress,
        )
        return photo_answer(result)
    if subject == PHOTO:
        project = await project_of(project_id)
        result = await erase_photos(
            ctx.job_id,
            project_id,
            PhotoKeys(_photo_keys(ctx.params)),
            reach_copies=project.kind == LIBRARY,
            progress=ctx.progress,
        )
        return photo_answer(result)
    if subject in (FACES_ALL, TEXT_ALL):
        from src.services.erasure import purges

        if subject == FACES_ALL:
            guard = purges.library_faces_on if ctx.params.get(WHILE_FACES_OFF) else None
            return await purges.erase_all_faces(
                ctx.job_id, project_id, stop_if=guard, progress=ctx.progress
            )
        return await purges.erase_all_text(ctx.job_id, project_id, progress=ctx.progress)
    if subject == PLATE_TEXT:
        return job_result(await erase_plate_text(ctx.job_id, project_id))
    if subject == PERSON:
        key = await _person_key(ctx.job_id, project_id, ctx.params.get('person_entity_id'))
        keep = ctx.params.get('keep_faces', False)
        if not isinstance(keep, bool):
            msg = 'library_erasure: keep_faces is true or false'
            raise ErasureParamsError(msg)
        return job_result(
            await erase_person(ctx.job_id, project_id, key, keep_faces=keep, progress=ctx.progress)
        )
    if subject == REDRIVE:
        from src.services.erasure import redrive

        return job_result(await redrive.run(ctx.job_id, project_id, progress=ctx.progress))
    msg = f'library_erasure: unknown subject {subject!r}'
    raise ErasureParamsError(msg)


async def _person_key(job_id: uuid.UUID, project_id: uuid.UUID, person_entity_id: object) -> int:
    """The key of the person the job names; refused when the id is malformed or unknown. A resumed
    job reads the key from its running row: an earlier attempt may have deleted the entity already."""
    parsed = parse_dashed(str(person_entity_id))
    if parsed is None:
        msg = f'library_erasure: person_entity_id is not an id ({person_entity_id!r})'
        raise ErasureParamsError(msg)
    wanted = to_dashed(parsed)
    async with async_session_factory()() as session, deployment_tx(session, REASON):
        resumed = await repo.job_entity_key(session, job_id, project_id)
        if resumed is not None:
            return resumed
        found = await entity_keys_by_id(session, project_id, [wanted])
    if wanted not in found:
        msg = f'library_erasure: no person {wanted} in the project'
        raise ErasureParamsError(msg)
    return found[wanted]


async def run_job(ctx: JobContext) -> dict[str, Any] | JobResult:
    """The task of job kind ``library_erasure``: :func:`run`, ending with errors (``completed_with_errors``)
    when OpenTranscribe has not accepted the erasure of every transcript file."""
    body = await run(ctx)
    not_accepted = body.get('transcripts_left', 0) > body.get('transcripts_accepted', 0)
    return JobResult(body, with_errors=True) if not_accepted else body
