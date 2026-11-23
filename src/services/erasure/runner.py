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
gone), so the subject is never stored whole. A trained model is never deleted here
(``catalogue.NOT_ERASED``). A library chunk is followed by the erase of its photos' copies in other
projects (``copies.py``), except those a trained model saw (``kept.py``), and then by its files.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import socket
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.clients.photo_path import get_photo_path_client
from src.db.repos import erasure as repo, privacy_purges
from src.db.repos.items import item_keys_of_photos, lock_items
from src.db.repos.projects import get_by_id
from src.db.repos.state import store_states
from src.db.session import async_session_factory, deployment_tx
from src.schemas.curation.library_organise import KeptForModels, TrashEmptyJobResult
from src.services.erasure import copies, files, kept
from src.services.erasure.catalogue import vector_delete_statement
from src.services.privacy_audit import record_purge


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.projects import ProjectRow
    from src.tasks.runtime.context import JobContext

CHUNK = 1_000
ACTOR = 'erasure_runner'
_REASON = 'the erasure runner deletes a subject and, later, its copies in other projects'
PHOTO_COUNTS = ('photos', 'items', 'faces', 'files')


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
class ErasureResult:
    """The served answer of a job, summed over its rows; ``TrashEmptyJobResult`` is built from it."""

    n_photos: int
    n_items: int
    n_faces: int
    n_files: int
    kept_for_models: KeptForModels


async def _project(project_id: uuid.UUID) -> ProjectRow:
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        row = await get_by_id(session, project_id)
    if row is None:
        msg = f'project {project_id} does not exist'
        raise LookupError(msg)
    return row


async def _open(
    job_id: uuid.UUID, project_id: uuid.UUID, subject_kind: str, **subject: Any
) -> repo.JobRow:
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        return await repo.open_job(session, job_id, project_id, subject_kind, **subject)


def _vector_keys(target: str, rows: repo.ChunkRows) -> tuple[int, ...]:
    """The subject keys of a space's vectors among the chunk's rows, by the space's target."""
    return {
        'item': rows.item_keys,
        'item_text': rows.item_keys,
        'box': rows.box_keys,
        'face': rows.face_keys,
        'frame': rows.photo_keys,
    }[target]


async def _chunk_keys(
    session: AsyncSession, project_id: uuid.UUID, subject: TrashedBefore | PhotoKeys
) -> tuple[list[int], bool]:
    """Lock the chunk's photos; the keys to erase and whether another chunk may follow."""
    if isinstance(subject, PhotoKeys):
        return await repo.lock_photos_for_erase(session, project_id, subject.keys), False
    page = await repo.trashed_page(session, project_id, subject.watermark, CHUNK)
    locked = await repo.lock_photos_for_erase(session, project_id, page)
    return await repo.still_trashed(session, project_id, locked, subject.watermark), bool(page)


async def _erase_rows(
    session: AsyncSession, project: ProjectRow, keys: list[int]
) -> tuple[repo.ChunkRows, list[str]]:
    """Steps (c) to (h) of a chunk whose photos are locked: the rows go, the file entries are
    returned for the pending list."""
    await lock_items(session, await item_keys_of_photos(session, keys))
    rows = await repo.chunk_rows(session, project.id, keys)
    spaces = await repo.vector_spaces(session, project.id)
    await repo.delete_vectors(
        session,
        [
            (vector_delete_statement(project.lock_key, target, space), _vector_keys(target, rows))
            for target, space in spaces
        ],
    )
    await repo.delete_explicit(session, project.id, rows)
    await store_states(session, project.id, delete_photos=keys)
    await repo.delete_photos(session, project.id, keys)
    entries = files.chunk_entries(
        rows.image_ids,
        rows.photo_storage_keys,
        rows.file_storage_keys,
        project_key=project.lock_key,
        project_slug=project.slug,
    )
    return rows, entries


async def _photo_chunk(
    project: ProjectRow,
    row: repo.JobRow,
    subject: TrashedBefore | PhotoKeys,
    after_lock: copies.LockedStep | None = None,
) -> tuple[repo.JobRow, bool]:
    """One chunk in one transaction; the row with its new numbers, and whether to go on."""
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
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
        rows, entries = await _erase_rows(session, project, keys)
        for name, n in (
            ('photos', len(rows.photo_keys)),
            ('items', len(rows.item_keys)),
            ('faces', len(rows.face_keys)),
        ):
            counts[name] = counts.get(name, 0) + n
        await repo.finish_chunk(session, project.id, row.id, counts, entries)
    pending = (*row.pending_files, *entries)
    return repo.JobRow(row.id, row.project_id, row.state, counts, pending), more


async def _finish(job_id: uuid.UUID, purge_kind: str) -> None:
    """The job's last transaction: the counts-only audit row, then every row to ``done``."""
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        rows = await repo.job_rows(session, job_id)
        totals = _sum(rows)
        if n_kept := sum(int(r.counts.get('kept', 0)) for r in rows):
            totals['kept'] = n_kept
        await privacy_purges.record(
            session, purge_kind, totals, actor=ACTOR, host=socket.gethostname()
        )
        await repo.finish_job(session, job_id)


def _sum(rows: list[repo.JobRow]) -> dict[str, int]:
    return {name: sum(int(r.counts.get(name, 0)) for r in rows) for name in PHOTO_COUNTS}


async def _result(job_id: uuid.UUID) -> ErasureResult:
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        rows = await repo.job_rows(session, job_id)
        answer = await kept.kept_of_rows(session, rows)
    return _answer(_sum(rows), answer)


def _answer(totals: Mapping[str, int], kept_for_models: KeptForModels) -> ErasureResult:
    return ErasureResult(
        n_photos=totals['photos'],
        n_items=totals['items'],
        n_faces=totals['faces'],
        n_files=totals['files'],
        kept_for_models=kept_for_models,
    )


async def _erase_copy_chunk(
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


async def _settle(
    job_id: uuid.UUID, project: ProjectRow, row: repo.JobRow, *, reach_copies: bool
) -> repo.JobRow:
    """The files of a library chunk's photos go last. Their copies in other projects go first, found
    from the pending ``derived:`` entries: the photos are already deleted, so nothing can restore one
    while its copies are erased, and a kill leaves the entries for the resumed job to find them."""
    if reach_copies:
        ids = copies.pending_image_ids(row.pending_files)
        await copies.erase_copies(job_id, project, ids, _erase_copy_chunk)
    return await files.remove_pending(project, row)


async def erase_photos(
    job_id: uuid.UUID,
    project_id: uuid.UUID,
    subject: TrashedBefore | PhotoKeys,
    *,
    reach_copies: bool,
) -> ErasureResult:
    """Erase the subject's photos of ``project_id`` chunk by chunk; resumable from the job's rows.

    ``reach_copies`` is true only for a library: after each chunk its photos' copies in other projects
    are erased (``copies.erase_copies``), except those a trained model saw."""
    project = await _project(project_id)
    keys = list(subject.keys) if isinstance(subject, PhotoKeys) else None
    row = await _open(job_id, project_id, 'photo', photo_keys=keys)
    if row.state == repo.RUNNING:
        if reach_copies:
            await copies.finish_pending(job_id, project_id, _erase_copy_chunk)
        row = await _settle(job_id, project, row, reach_copies=reach_copies)
        more = True
        while more:
            row, more = await _photo_chunk(project, row, subject)
            row = await _settle(job_id, project, row, reach_copies=reach_copies)
        await _finish(job_id, 'photos')
    return await _result(job_id)


async def erase_project_files(project_key: int) -> None:
    """A project delete's files: every kept original, then every derived file of the project (the
    front calls with no keys send ``all``). A front failure rises for the caller to answer."""
    client = get_photo_path_client()
    await client.forget_originals(project_key)
    await client.forget_derived(project_key)


async def record_project_erased(totals: Mapping[str, int]) -> None:
    """The counts-only audit row of a project delete: the rows deleted per table."""
    await record_purge('project', dict(totals))


LIBRARY = 'library'
TRASH = 'trash'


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


def job_result(result: ErasureResult) -> dict[str, Any]:
    """The stored ``result`` of the job (``TrashEmptyJobResult``)."""
    return TrashEmptyJobResult(
        n_photos=result.n_photos,
        n_items=result.n_items,
        n_faces=result.n_faces,
        kept_for_models=result.kept_for_models,
    ).model_dump(mode='json')


async def run(ctx: JobContext) -> dict[str, Any]:
    """The body of job kind ``library_erasure``; ``params['subject']`` names what goes."""
    if ctx.project_id is None:
        msg = f'library_erasure job {ctx.job_id} has no project'
        raise ErasureParamsError(msg)
    subject = ctx.params.get('subject')
    if subject == TRASH:
        project = await _project(ctx.project_id)
        result = await erase_photos(
            ctx.job_id,
            ctx.project_id,
            TrashedBefore(_watermark(ctx.params)),
            reach_copies=project.kind == LIBRARY,
        )
        return job_result(result)
    msg = f'library_erasure: unknown subject {subject!r}'
    raise ErasureParamsError(msg)
