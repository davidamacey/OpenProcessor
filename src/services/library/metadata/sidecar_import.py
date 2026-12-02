"""Import what an OpenProcessor sidecar carried into the library that is ingesting its photo.

A sidecar OpenProcessor exported holds a person's edits (time, place, title, caption, keywords). The
capture reader returns them apart from the file's own values (``CaptureMetadata.exported_edits``);
this turns them into claims of the ``import`` actor in one operation (``sidecar_import``) and the
keywords into keyword tags (``keyword_tag``). Only the ingest of a *new* photo reads a sidecar, so a
library never re-reads the sidecar of a photo it already holds, and a sidecar that names this very
library (its own export, copied back beside a source) is ignored: edits travel to another library,
never back. Nothing is written to a source folder.

**Idempotent by operation id.** Each photo's operation has a deterministic id,
:func:`operation_id` (UUIDv5 over the project, the photo's public id and a digest of the edits).
:func:`human.open_operation` takes a caller's ``op_id`` and the operation row's primary key makes it
unique; :func:`human.write_gallery_act` called again on the same operation appends nothing twice
(``uq_claims_op_subject``, the act's documented resume). So a second import of the same photo and
payload finds its operation ``written`` and does nothing, and one killed or failed half way is
finished by the next call, never duplicated.

**Durable by retry.** The import runs after the ingest's group transaction (the keyword and
operation services open their own transactions). :func:`import_after_commit` retries a database
failure a few times and then raises it; the ingest reruns the group photo by photo on such a failure
and the rerun imports again, safely, because of the operation id.

**Durable by a mark.** A process killed between the group's commit and the import would leave the
photo stored with its edits unread, and a resend answers ``duplicate`` without reading the sidecar.
So the group transaction itself marks every photo that carries edits from another library
(:func:`pending_marks`: the ``sidecar_import`` row of the analysis ledger, ``pending``) and
:func:`import_exported_edits` clears the mark when the photo's edits are in. A request that meets a
stored photo whose mark is still open (:func:`finish_pending`) reads its sidecar again from the
photo's stored file and imports it, the same idempotent import. A read that failed for a reason of
its own (the reader or the front is down) leaves the mark for the next resend.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy.exc import SQLAlchemyError

from src.clients import photo_path, photo_path_errors
from src.core.logging import get_logger
from src.db.repos.analysers import (
    LedgerEntry,
    open_ledger_of_images,
    settle_ledger,
    sidecar_import_analyser,
)
from src.db.repos.photo_reads import pin_image_ids
from src.db.repos.records import get_label_operation
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders_sidecar_import import exported_edit_claims
from src.services.library.metadata import edits as edits_service, keywords
from src.services.record import human


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claims import ClaimDraft

logger = get_logger(__name__)

KIND = 'sidecar_import'
LEDGER_KIND: Final = 'sidecar_import'
"""The analysis-ledger kind of the mark: ``pending`` until the photo's edits are imported."""
NAMESPACE: Final = uuid.uuid5(uuid.NAMESPACE_URL, 'openprocessor:sidecar_import')
ATTEMPTS: Final = 3
"""Tries of :func:`import_after_commit` (the first and two retries)."""
PAUSE_S: Final = 0.5
"""The wait before the first retry; the second waits twice as long."""


@dataclass(frozen=True)
class ImportOutcome:
    """What an import did: photos whose edits were written now, photos whose operations were already
    written, and photos skipped as this library's own export."""

    imported: int
    own_export: int
    already: int = 0


def operation_id(
    project: uuid.UUID, image_id: str, edits: Mapping[str, Any], part: str = 'claims'
) -> uuid.UUID:
    """The id of the operation that imports ``edits`` into photo ``image_id`` of ``project``: the
    same photo and payload always give the same id (``part`` tells a photo's claims from its keywords)."""
    digest = hashlib.sha256(json.dumps(edits, sort_keys=True).encode()).hexdigest()
    name = f'{project}:{image_id}:{digest}'
    return uuid.uuid5(NAMESPACE, name if part == 'claims' else f'{name}:{part}')


def foreign_edits(
    project: uuid.UUID, edits: Mapping[int, Mapping[str, Any]]
) -> dict[int, Mapping[str, Any]]:
    """The edits of the sidecars another library exported: the ones that do not name ``project``."""
    return {key: found for key, found in edits.items() if found.get('origin') != str(project)}


def keyword_paths(edits: Mapping[str, Any]) -> tuple[str, ...]:
    """The keyword paths a sidecar carried."""
    return tuple(edits.get('keywords') or ())


def _claims(
    loaded: Mapping[int, Mapping[str, Any]], page: Sequence[int], op_id: str
) -> list[ClaimDraft]:
    return [
        draft
        for key in page
        if key in loaded
        for draft in exported_edit_claims(key, loaded[key], op_id=op_id)
    ]


async def _image_ids(project: uuid.UUID, keys: list[int]) -> dict[int, str]:
    async with async_session_factory()() as session, project_tx(session, project):
        return await pin_image_ids(session, keys)


async def _open_once(
    project: uuid.UUID, op_id: uuid.UUID, kind: str, params: Mapping[str, Any]
) -> bool:
    """Open the operation ``op_id`` unless its row exists; ``True`` when it is already ``written``.
    One photo is imported by one ingest (its content key is unique), so no two writers race here."""
    async with async_session_factory()() as session, project_tx(session, project):
        existing = await get_label_operation(session, project, op_id)
        if existing is None:
            await human.open_operation(
                session,
                project,
                kind=kind,
                created_by=human.LIBRARY_ONE_WRITER,
                params=dict(params),
                op_id=op_id,
            )
        return existing is not None and existing.status == 'written'


async def _write_claims(
    project: uuid.UUID, op_id: uuid.UUID, key: int, edits: Mapping[str, Any]
) -> None:
    async def load(_session: AsyncSession, _page: list[int]) -> Mapping[int, Mapping[str, Any]]:
        return {key: edits}

    await human.write_gallery_act(
        project,
        op_id,
        params={'n_photos': 1},
        photo_keys=[key],
        build_for=edits_service.paged_builder_for([key], load, _claims),
    )


async def _tag(project: uuid.UUID, op_id: uuid.UUID, key: int, paths: Sequence[str]) -> None:
    await keywords.tag_photos(project, [key], add=paths, remove=[], op_id=op_id)


async def _import_photo(
    project: uuid.UUID, key: int, image_id: str, edits: Mapping[str, Any]
) -> bool:
    """One photo's claims and keywords; ``True`` when anything was written now."""
    wrote = False
    if exported_edit_claims(key, edits, op_id=None):
        op_id = operation_id(project, image_id, edits)
        if not await _open_once(project, op_id, KIND, {'n_photos': 1}):
            await _write_claims(project, op_id, key, edits)
            wrote = True
    if paths := keyword_paths(edits):
        op_id = operation_id(project, image_id, edits, 'keywords')
        if not await _open_once(project, op_id, 'keyword_tag', {'add': list(paths), 'remove': []}):
            await _tag(project, op_id, key, paths)
            wrote = True
    return wrote


async def pending_marks(
    session: AsyncSession, project: uuid.UUID, edits: Mapping[int, Mapping[str, Any]]
) -> list[LedgerEntry]:
    """The ``pending`` ledger rows of the photos of ``edits`` that carry edits from another library,
    for the ingest to record in the transaction that stores the photos."""
    foreign = foreign_edits(project, edits)
    if not foreign:
        return []
    analyser = await sidecar_import_analyser(session)
    return [LedgerEntry(key, LEDGER_KIND, analyser, 'pending') for key in sorted(foreign)]


async def _settle(project: uuid.UUID, photo_keys: list[int]) -> None:
    async with async_session_factory()() as session, project_tx(session, project):
        await settle_ledger(session, project, LEDGER_KIND, photo_keys)


async def import_exported_edits(
    project: uuid.UUID, edits: Mapping[int, Mapping[str, Any]]
) -> ImportOutcome:
    """Write the claims and keyword tags of the photos of ``edits`` (photo key to the reader's block),
    each photo in its own operations. A photo whose operations are written is left alone, one whose
    operation was left open is finished: calling this again with the same edits is safe."""
    foreign = foreign_edits(project, edits)
    own = len(edits) - len(foreign)
    if not foreign:
        await _settle(project, sorted(edits))
        return ImportOutcome(0, own)
    image_ids = await _image_ids(project, sorted(foreign))
    imported = already = 0
    for key, found in sorted(foreign.items()):
        if key not in image_ids:  # the photo was erased meanwhile
            continue
        if await _import_photo(project, key, image_ids[key], found):
            imported += 1
        else:
            already += 1
    await _settle(project, sorted(edits))  # every photo is in, or has nothing to import
    return ImportOutcome(imported, own, already)


async def import_after_commit(
    project: uuid.UUID,
    edits: Mapping[int, Mapping[str, Any]],
    *,
    attempts: int = ATTEMPTS,
    pause: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> ImportOutcome:
    """:func:`import_exported_edits` for the photos an ingest just committed: a database failure is
    tried again (safe: the operation ids) and, when the last try fails too, raised; any other error
    is raised at once."""
    for attempt in range(1, attempts):
        try:
            return await import_exported_edits(project, edits)
        except SQLAlchemyError as exc:
            logger.warning('sidecar_import_retry', attempt=attempt, error=type(exc).__name__)
            await pause(PAUSE_S * attempt)
    return await import_exported_edits(project, edits)


async def _open_marks(project: uuid.UUID, image_ids: Sequence[str]) -> list[tuple[int, str]]:
    async with async_session_factory()() as session, project_tx(session, project):
        return await open_ledger_of_images(session, project, LEDGER_KIND, image_ids)


#: The front's item error for a read that failed for a reason of its own (ExifTool down), not the file's.
_READ_OUTAGE = 'failed'


async def finish_pending(project: uuid.UUID, image_ids: Sequence[str]) -> ImportOutcome:
    """Import the edits of the photos among the wire ``image_ids`` whose mark is still open: the photos
    an ingest stored and then died before their import. The sidecar is read again from the photo's
    stored file, as at its ingest, and imported by :func:`import_after_commit`, which clears the mark.
    A file that is gone, or whose sidecar no longer carries edits, has nothing to import and its mark
    is cleared; a read that failed for a reason of its own leaves the mark for the next resend."""
    marks = await _open_marks(project, image_ids)
    if not marks:
        return ImportOutcome(0, 0)
    try:
        answers = await photo_path.get_photo_path_client().capture([key for _, key in marks])
    except photo_path_errors.PhotoPathUnavailableError as exc:
        logger.warning('sidecar_resend_unavailable', n_photos=len(marks), error=str(exc))
        return ImportOutcome(0, 0)
    edits: dict[int, Mapping[str, Any]] = {}
    nothing: list[int] = []
    for (photo_key, _), answer in zip(marks, answers, strict=True):
        if isinstance(answer, photo_path_errors.PhotoPathError):
            if answer.kind != _READ_OUTAGE:
                nothing.append(photo_key)
        elif answer.parser is None:  # an unknown capture: the read failed, not the file
            continue
        elif answer.exported_edits:
            edits[photo_key] = answer.exported_edits
        else:
            nothing.append(photo_key)
    if nothing:
        await _settle(project, nothing)
    if not edits:
        return ImportOutcome(0, 0)
    return await import_after_commit(project, edits)
