"""The one selection of an export, and the manifest it is written from.

An export, its readiness count and the training preflight all select the same items: validated,
not excluded, not review-dismissed (:func:`exportable_clause`), narrowed by the item filter
(:func:`export_cohort`). The export reads that selection once, in ONE short ``REPEATABLE READ
READ ONLY`` transaction, through a server-side cursor in ``item_key`` order into a JSON-lines file
(:func:`write_export_manifest`), and closes the transaction. The slow per-file work then reads the
file with no transaction open: a transaction held for a whole copy would hold the xmin horizon and
stop vacuum pruning ``item_state`` (15b section 10). Pages read separately are separate snapshots,
so there is no keyset page here.

A manifest row is one item: ``photo_key``, ``item_key``, ``image_id`` and ``crop_id`` (wire ids),
``storage_key``, ``bbox``, ``class_id``, ``class_name``, ``holdout``, ``dataset_split``,
``source_stem`` and ``photo_items`` (the items of its photo an export may not ignore: not excluded,
not dismissed; the rows an export keeps are subtracted from it to count the unlabeled objects).
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import func, literal_column, select, text, true
from sqlalchemy.orm import aliased

from src.db.models.classes import ProjectClass
from src.db.models.item_state import ItemStateRow
from src.db.models.photos import Photo, PhotoProvenance
from src.db.queries.item_filter import item_filter_sql
from src.db.repos.item_reads import resolve_scope
from src.domain.item_filter import ItemFilter
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Iterator
    from pathlib import Path

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession

EXPORT_ISOLATION: Final = 'REPEATABLE READ'
MANIFEST_CHUNK: Final = 1000
"""Rows fetched from the cursor and written to the file at a time."""

STATE: Final = 's'
"""The alias of ``item_state`` in :func:`exportable_clause` and in the filter's clauses."""

_NEGATIVE_FRAMES = text(
    'SELECT p.photo_key, p.image_id, p.storage_key, q.negative_for, q.dataset_split, '
    'q.source_stem, q.stratum, q.hard_negative '
    'FROM photo_provenance q JOIN photos p ON p.photo_key = q.photo_key '
    "WHERE q.project_id = :project AND q.kind = 'import' AND q.label_state = 'negative' "
    'ORDER BY p.image_id'
)


def exportable_clause(state: str = STATE) -> str:
    """The three conditions of an exportable item over the ``item_state`` alias ``state``."""
    return (
        f'{state}.class_validated AND NOT {state}.excluded AND {state}.review_dismissed_at IS NULL'
    )


async def export_cohort(
    session: AsyncSession, project_id: uuid.UUID, item_filter: ItemFilter | None = None
) -> Select[Any]:
    """The items an export selects, as ``(item_key, photo_key, project_id, crop_id, bbox, class_id,
    holdout)`` of ``item_state``, narrowed by ``item_filter``.

    The caller's session is inside its ``project_tx`` (the class families of the filter are read
    here); the statement is reusable in a later transaction.

    Raises:
        FilterNotMovedError: the filter sets a field of a family that has not moved.
    """
    f = item_filter or ItemFilter()
    where = item_filter_sql(f, await resolve_scope(session, project_id, f))
    s = aliased(ItemStateRow, name=STATE)
    columns: list[Any] = [
        s.item_key,
        s.photo_key,
        s.project_id,
        s.crop_id,
        s.bbox,
        s.class_id,
        s.holdout,
    ]
    statement: Select[Any] = select(*columns)
    statement = statement.where(s.project_id == project_id, text(exportable_clause()))
    if where.where:
        statement = statement.where(text(where.where).bindparams(**where.params))
    return statement


async def count_export_cohort(
    session: AsyncSession, cohort: Select[Any], cap: int
) -> tuple[int, bool]:
    """``(n, capped)``: the cohort's size up to ``cap``; ``capped`` says it holds more than ``cap``."""
    counted = (
        await session.execute(select(func.count()).select_from(cohort.limit(cap + 1).subquery()))
    ).scalar_one()
    return min(int(counted), cap), counted > cap


def last_item_change_statement(project_id: uuid.UUID) -> Select[Any]:
    """The newest item write of the project, read from the head of ``ix_item_state_updated``."""
    return (
        select(ItemStateRow.updated_at)
        .where(ItemStateRow.project_id == project_id)
        .order_by(ItemStateRow.updated_at.desc())
        .limit(1)
    )


async def last_item_change(session: AsyncSession, project_id: uuid.UUID) -> dt.datetime | None:
    """When an item of the project last changed (a label, a box, a detection); ``None`` for none.
    An export made before this time does not hold the project's current record."""
    changed: dt.datetime | None = (
        await session.execute(last_item_change_statement(project_id))
    ).scalar_one_or_none()
    return changed


def _manifest_statement(cohort: Select[Any]) -> Select[Any]:
    """The cohort with what a manifest row holds, in ``item_key`` order.

    The cohort is ordered alone, in a subquery the planner cannot pull up (narrow rows, before any
    join), and every other row is a lateral probe with ``LIMIT 1`` (``photos`` by primary key, the
    class by its key, the provenance and the photo's items by ``photo_key``). A lateral with a
    limit is not pulled up either, so the plan is a nested loop in the cohort's order and no joined
    set is ever sorted.
    """
    # OFFSET 0 is the documented fence (PostgreSQL docs, "Subquery expressions" / planner): without
    # it the planner pulls the subquery up and drops its ORDER BY to sort the joined set instead.
    # Accepted here (S6b ruling 9): one statement per export job, no LIMIT, and the sorted rows are
    # the cohort's narrow keys, never the wide joined rows.
    c = cohort.order_by(cohort.selected_columns.item_key).offset(literal_column('0')).subquery('c')
    o = aliased(ItemStateRow, name='o')
    photo_items = (
        select(func.count())
        .where(o.photo_key == c.c.photo_key, o.excluded.is_(False), o.review_dismissed_at.is_(None))
        .correlate(c)
        .scalar_subquery()
    )
    pv = (
        select(PhotoProvenance.dataset_split, PhotoProvenance.source_stem)
        .where(PhotoProvenance.photo_key == c.c.photo_key, PhotoProvenance.kind == 'import')
        .order_by(PhotoProvenance.provenance_key.desc())
        .limit(1)
        .correlate(c)
        .lateral('pv')
    )
    photo = (
        select(Photo.image_id, Photo.storage_key)
        .where(Photo.photo_key == c.c.photo_key)
        .limit(1)
        .correlate(c)
        .lateral('ph')
    )
    cls = (
        select(ProjectClass.name)
        .where(ProjectClass.project_id == c.c.project_id, ProjectClass.class_id == c.c.class_id)
        .limit(1)
        .correlate(c)
        .lateral('cl')
    )
    return (
        select(
            c.c.photo_key,
            c.c.item_key,
            photo.c.image_id,
            c.c.crop_id,
            photo.c.storage_key,
            c.c.bbox,
            c.c.class_id,
            cls.c.name.label('class_name'),
            c.c.holdout,
            pv.c.dataset_split,
            pv.c.source_stem,
            photo_items.label('photo_items'),
        )
        .select_from(c)
        .join(photo, true())
        .join(cls, true(), isouter=True)
        .join(pv, true(), isouter=True)
        .order_by(c.c.item_key)
    )


def _line(row: Any) -> str:
    return json.dumps(
        {
            'photo_key': row.photo_key,
            'item_key': row.item_key,
            'image_id': to_wire(row.image_id),
            'crop_id': to_wire(row.crop_id),
            'storage_key': row.storage_key,
            'bbox': [float(v) for v in row.bbox],
            'class_id': row.class_id,
            'class_name': row.class_name,
            'holdout': bool(row.holdout),
            'dataset_split': row.dataset_split,
            'source_stem': row.source_stem,
            'photo_items': int(row.photo_items),
        },
        separators=(',', ':'),
    )


def negatives_path(path: Path) -> Path:
    """The file beside the manifest ``path`` that holds the reviewed-negative frames."""
    return path.with_name(path.name + '.negatives')


async def write_export_manifest(
    session: AsyncSession,
    cohort: Select[Any],
    path: Path,
    *,
    negatives_project: uuid.UUID | None = None,
) -> int:
    """Write the cohort to ``path`` (JSON lines, ``item_key`` order); the number of rows written.

    ``session`` is inside its ``project_tx`` and has run no statement: the isolation level is
    chosen through ``Session.connection``, the one point where SQLAlchemy lets a transaction choose
    it. One ``REPEATABLE READ READ ONLY`` transaction reads through a server-side cursor
    (``Session.stream``) and is closed before this returns; the files are written whole or not at
    all. The cohort statement runs inside that snapshot, so the item list is one consistent cut
    whatever was committed after the filter was resolved. With ``negatives_project`` the project's
    reviewed-negative frames are read in the same snapshot into :func:`negatives_path`.
    """
    await session.connection(
        execution_options={'isolation_level': EXPORT_ISOLATION, 'postgresql_readonly': True}
    )
    statement = _manifest_statement(cohort)
    partial = path.with_name(path.name + '.part')
    negatives = negatives_path(path)
    negatives_partial = negatives.with_name(negatives.name + '.part')
    written = 0
    try:
        stream = await session.stream(statement)
        with partial.open('w', encoding='utf-8') as out:
            async for chunk in stream.partitions(MANIFEST_CHUNK):
                lines = ''.join(_line(row) + '\n' for row in chunk)
                await asyncio.to_thread(out.write, lines)
                written += len(chunk)
        if negatives_project is not None:
            frames = await _read_negative_frames(session, negatives_project)
            lines = ''.join(json.dumps(f, separators=(',', ':')) + '\n' for f in frames)
            await asyncio.to_thread(negatives_partial.write_text, lines, 'utf-8')
        await session.commit()
        await asyncio.to_thread(os.replace, partial, path)
        if negatives_project is not None:
            await asyncio.to_thread(os.replace, negatives_partial, negatives)
    except BaseException:
        if session.in_transaction():
            await session.rollback()
        await asyncio.to_thread(partial.unlink, True)
        await asyncio.to_thread(negatives_partial.unlink, True)
        raise
    return written


def read_manifest_rows(path: Path) -> Iterator[dict[str, Any]]:
    """The rows of a manifest file, in the order they were written (no transaction is open)."""
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            yield json.loads(line)


def read_negative_rows(path: Path) -> list[dict[str, Any]]:
    """The reviewed-negative frames written beside the manifest ``path``, in ``image_id`` order."""
    return list(read_manifest_rows(negatives_path(path)))


async def _read_negative_frames(
    session: AsyncSession, project_id: uuid.UUID
) -> list[dict[str, Any]]:
    """The photos a dataset import marked as reviewed negatives, in ``image_id`` order: ``photo_key``,
    ``image_id`` (wire), ``storage_key``, ``negative_for``, ``dataset_split``, ``source_stem``,
    ``stratum`` and ``hard_negative``; read inside the manifest's snapshot."""
    rows = (await session.execute(_NEGATIVE_FRAMES, {'project': project_id})).all()
    return [{**r._asdict(), 'image_id': to_wire(r.image_id)} for r in rows]
