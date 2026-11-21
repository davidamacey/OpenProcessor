"""``dataset_exports`` and ``dataset_export_photos``: the record of every finished export.

A model trained on an export saw its photos, so lane S8c never deletes a photo that an export a run
used holds. The exporter takes an id before it writes anything (``new_export_id``: the id goes into
the export's ``manifest.json``), then records the export and its photos in one transaction
(``insert_export``). Retention removes the row with the folder (``delete_export``; the member rows
follow by ``ON DELETE CASCADE``). Every function takes the caller's session and never commits.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING

from sqlalchemy import delete, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.training import DatasetExport
from src.domain.storage_keys import make_key


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Iterable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.orm import Session

MEMBER_BATCH = 10_000
"""Photo keys per ``INSERT`` statement; one statement per batch, never one per photo."""

_INSERT_MEMBERS = text(
    'INSERT INTO dataset_export_photos (export_id, project_id, photo_key) '
    'SELECT :export_id, :project_id, k FROM unnest(CAST(:keys AS bigint[])) AS k '
    'ON CONFLICT (export_id, photo_key) DO NOTHING'
)


async def new_export_id(session: AsyncSession) -> uuid.UUID:
    """A time-ordered id, taken before the row exists because the manifest carries it."""
    new_id: uuid.UUID = (await session.execute(text('SELECT uuidv7()'))).scalar_one()
    return new_id


@dataclass(frozen=True)
class ExportRecord:
    kind: str
    created_at: dt.datetime


async def get_export(
    session: AsyncSession, project_id: uuid.UUID, export_id: uuid.UUID
) -> ExportRecord | None:
    """The record of one export by its primary key; ``None`` when retention removed it."""
    row = (
        await session.execute(
            select(DatasetExport.kind, DatasetExport.created_at).where(
                DatasetExport.id == export_id, DatasetExport.project_id == project_id
            )
        )
    ).one_or_none()
    return None if row is None else ExportRecord(kind=row.kind, created_at=row.created_at)


async def insert_export(
    session: AsyncSession,
    project_id: uuid.UUID,
    export_id: uuid.UUID,
    *,
    kind: str,
    class_names: Sequence[str],
    manifest_sha256: str,
    artifact_prefix: str,
    split_seed: int,
    job_id: uuid.UUID | None,
    photo_keys: Iterable[int],
) -> int:
    """Write the export row and one member row per photo key; returns the members stored.

    ``kind`` is ``yolo`` or ``single_class``. A replay (same id, same keys) stores nothing new.
    """
    await session.execute(
        pg_insert(DatasetExport)
        .values(
            id=export_id,
            project_id=project_id,
            job_id=job_id,
            kind=kind,
            class_names=list(class_names),
            manifest_sha256=manifest_sha256,
            artifact_prefix=make_key(*artifact_prefix.split('/')),
            split_seed=split_seed,
        )
        .on_conflict_do_nothing(index_elements=[DatasetExport.id])
    )
    stored = 0
    keys = iter(sorted(set(photo_keys)))
    while batch := list(islice(keys, MEMBER_BATCH)):
        result = await session.execute(
            _INSERT_MEMBERS.execution_options(preserve_rowcount=True),
            {'export_id': export_id, 'project_id': project_id, 'keys': batch},
        )
        stored += result.rowcount  # type: ignore[attr-defined]
    return stored


def delete_export(session: Session, export_id: uuid.UUID) -> bool:
    """Delete one export row by its primary key (its members cascade); ``False`` when absent."""
    result = session.execute(delete(DatasetExport).where(DatasetExport.id == export_id))
    return bool(result.rowcount)  # type: ignore[attr-defined]
