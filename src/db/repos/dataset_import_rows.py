"""The statements of an import's rows: ``dataset_imports`` and the ``dataset_import_images`` ledger.

Functions take the caller's session inside the caller's project transaction and never commit.
The service (``src/services/curation/dataset_import/rows.py``) maps the rows to its records and
owns the ledger's flow; the SQL lives here.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import Integer, cast, func, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.datasets import DatasetImport, DatasetImportImage
from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy import ColumnElement
    from sqlalchemy.ext.asyncio import AsyncSession

ORD = cast(DatasetImportImage.detail['ord'].astext, Integer)  # a row's place in chunk order

LEGACY_STATUS = {'written': 'ok', 'pending': 'pending', 'skipped': 'skipped', 'failed': 'failed'}


async def insert_import(
    session: AsyncSession,
    *,
    import_id: uuid.UUID,
    project_id: uuid.UUID,
    job_id: uuid.UUID,
    source: str,
    source_format: str,
    mapping: dict[str, Any],
    request: dict[str, Any],
    scan: dict[str, Any],
) -> None:
    """The import row, in the transaction that inserts its job (``start_job`` ``with_rows``)."""
    session.add(
        DatasetImport(
            id=import_id,
            project_id=project_id,
            job_id=job_id,
            source_key=source,
            format=source_format,
            mapping=mapping,
            options=request,
            scan=scan,
        )
    )
    await session.flush()


async def get_import(session: AsyncSession, import_id: uuid.UUID) -> DatasetImport | None:
    return await session.get(DatasetImport, import_id)


async def list_newest_first(session: AsyncSession) -> list[DatasetImport]:
    return list(
        (
            await session.execute(select(DatasetImport).order_by(DatasetImport.created_at.desc()))
        ).scalars()
    )


async def import_of_job(session: AsyncSession, job_id: uuid.UUID) -> DatasetImport | None:
    """The import a job (its run or its undo) belongs to."""
    return (
        await session.execute(
            select(DatasetImport).where(
                (DatasetImport.job_id == job_id) | (DatasetImport.undo_job_id == job_id)
            )
        )
    ).scalar_one_or_none()


async def latest_with_key(session: AsyncSession, keys: Sequence[str]) -> DatasetImport | None:
    """The newest import whose ``import_key`` is one of ``keys``."""
    return (
        await session.execute(
            select(DatasetImport)
            .where(DatasetImport.scan['import_key'].astext.in_(list(keys)))
            .order_by(DatasetImport.created_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()


async def set_run_job(session: AsyncSession, import_id: uuid.UUID, job_id: uuid.UUID) -> None:
    """Point the import at a new run (a failed or cancelled run resumes as a new job)."""
    await session.execute(
        update(DatasetImport).where(DatasetImport.id == import_id).values(job_id=job_id)
    )


async def set_undo_job(session: AsyncSession, import_id: uuid.UUID, job_id: uuid.UUID) -> None:
    await session.execute(
        update(DatasetImport).where(DatasetImport.id == import_id).values(undo_job_id=job_id)
    )


async def set_mapping(session: AsyncSession, import_id: uuid.UUID, mapping: dict[str, Any]) -> None:
    await session.execute(
        update(DatasetImport).where(DatasetImport.id == import_id).values(mapping=mapping)
    )


async def merge_scan(session: AsyncSession, import_id: uuid.UUID, facts: dict[str, Any]) -> None:
    """Merge ``facts`` into the scan document (one atomic ``||``, no read-modify-write)."""
    await session.execute(
        update(DatasetImport)
        .where(DatasetImport.id == import_id)
        .values(scan=func.coalesce(DatasetImport.scan, text("'{}'::jsonb")).op('||')(facts))
    )


async def set_report(session: AsyncSession, import_id: uuid.UUID, report: dict[str, Any]) -> None:
    await session.execute(
        update(DatasetImport).where(DatasetImport.id == import_id).values(report=report)
    )


async def mark_undone(session: AsyncSession, import_id: uuid.UUID) -> None:
    """The import is undone: its ledger rows and the import row say so."""
    await session.execute(
        update(DatasetImportImage)
        .where(
            DatasetImportImage.import_id == import_id,
            DatasetImportImage.status.in_(('written', 'skipped')),
        )
        .values(status='undone')
    )
    await session.execute(
        update(DatasetImport)
        .where(DatasetImport.id == import_id)
        .values(undone_at=dt.datetime.now(dt.UTC))
    )


@dataclass(frozen=True)
class EntryFilter:
    """The entries route's filters; ``None`` leaves a field unfiltered."""

    split: str | None = None
    label_state: str | None = None
    status: str | None = None


def _entry_where(import_id: uuid.UUID, filters: EntryFilter) -> list[ColumnElement[bool]]:
    where = [DatasetImportImage.import_id == import_id]
    if filters.split is not None:
        where.append(DatasetImportImage.detail['split'].astext == filters.split)
    if filters.label_state is not None:
        where.append(DatasetImportImage.detail['label_state'].astext == filters.label_state)
    if filters.status is not None:
        wanted = [c for c, legacy in LEGACY_STATUS.items() if legacy == filters.status]
        where.append(DatasetImportImage.status.in_(wanted or [filters.status]))
    return where


async def entry_total(session: AsyncSession, import_id: uuid.UUID, filters: EntryFilter) -> int:
    """How many ledger rows of the import match ``filters``."""
    count = await session.execute(
        select(func.count())
        .select_from(DatasetImportImage)
        .where(*_entry_where(import_id, filters))
    )
    return int(count.scalar_one())


async def entry_rows(
    session: AsyncSession,
    import_id: uuid.UUID,
    filters: EntryFilter,
    *,
    after: Sequence[Any] | None,
    limit: int,
) -> list[dict[str, Any]]:
    """``limit`` ledger rows by image key after the keyset values ``after`` (the first page when
    ``None``); ``k0`` is the key a cursor is minted from."""
    query = select(
        DatasetImportImage.image_key.label('k0'),
        DatasetImportImage.image_key,
        DatasetImportImage.status,
        DatasetImportImage.photo_key,
        DatasetImportImage.error,
        DatasetImportImage.detail,
    ).where(*_entry_where(import_id, filters))
    if after is not None:
        query = query.where(DatasetImportImage.image_key > after[0])
    found = await session.execute(query.order_by(DatasetImportImage.image_key).limit(limit))
    return [dict(row) for row in found.mappings()]


async def seed_pending(session: AsyncSession, values: list[dict[str, Any]]) -> None:
    """The ``pending`` ledger rows ``values``; a row that exists already is left alone."""
    await session.execute(pg_insert(DatasetImportImage).values(values).on_conflict_do_nothing())


async def claim_pending(
    session: AsyncSession, import_id: uuid.UUID, limit: int, *, after: int
) -> list[tuple[str, dict[str, Any]]]:
    """The next ``limit`` pending ``(image_key, detail)`` past order ``after``. ``FOR UPDATE SKIP
    LOCKED``: a second runner on the same import skips what another transaction holds."""
    rows = (
        await session.execute(
            select(DatasetImportImage.image_key, DatasetImportImage.detail)
            .where(
                DatasetImportImage.import_id == import_id,
                DatasetImportImage.status == 'pending',
                after < ORD,
            )
            .order_by(ORD)
            .limit(limit)
            .with_for_update(skip_locked=True)
        )
    ).all()
    return [(k, d) for k, d in rows]


async def patch_row(
    session: AsyncSession,
    import_id: uuid.UUID,
    key: str,
    *,
    status: str,
    error: str | None,
    detail: dict[str, Any],
    photo_key: int | None,
) -> int:
    """Set the ledger row's status and error, merge ``detail`` into its document and set its
    photo when known; the rows changed (the caller checks it is one)."""
    values: dict[str, Any] = {
        'status': status,
        'error': error,
        'detail': DatasetImportImage.detail.op('||')(detail),
    }
    if photo_key is not None:  # the write-ahead row names a photo not stored yet
        values['photo_key'] = photo_key
    written = await session.execute(
        update(DatasetImportImage)
        .where(DatasetImportImage.import_id == import_id, DatasetImportImage.image_key == key)
        .values(**values)
    )
    return rows_affected(written)


async def ledger_page(
    session: AsyncSession,
    import_id: uuid.UUID,
    *,
    last: int,
    statuses: Sequence[str] | None,
    limit: int,
) -> list[Any]:
    """The ledger rows past order ``last`` in chunk order, ``limit`` of them."""
    query = (
        select(
            DatasetImportImage.image_key,
            DatasetImportImage.status,
            DatasetImportImage.photo_key,
            DatasetImportImage.error,
            DatasetImportImage.detail,
        )
        .where(DatasetImportImage.import_id == import_id, last < ORD)
        .order_by(ORD)
        .limit(limit)
    )
    if statuses is not None:
        query = query.where(DatasetImportImage.status.in_(list(statuses)))
    return list((await session.execute(query)).all())
