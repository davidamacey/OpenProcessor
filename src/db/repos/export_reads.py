"""The one selection of an export, and the manifest it is written from.

An export, its readiness count and the training preflight all select the same items: validated,
not excluded, not review-dismissed (:func:`exportable_clause`), whose box is not from a detector
the person switched off (:func:`detector_in_clause`), narrowed by the item filter
(:func:`export_cohort`). The export reads that selection once, in ONE short ``REPEATABLE READ
READ ONLY`` transaction, through a server-side cursor in ``item_key`` order into a JSON-lines file
(:func:`write_export_manifest`), and closes the transaction. The slow per-file work then reads the
file with no transaction open: a transaction held for a whole copy would hold the xmin horizon and
stop vacuum pruning ``item_state`` (15b section 10). Pages read separately are separate snapshots,
so there is no keyset page here.

A manifest row is one item: ``photo_key``, ``item_key``, ``image_id`` and ``crop_id`` (wire ids),
``storage_key``, ``bbox``, ``class_id``, ``class_name``, ``holdout``, ``dataset_split``,
``source_stem`` and ``photo_items`` (the items of its photo an export may not ignore: not excluded,
not dismissed, not from a switched-off detector; the rows an export keeps are subtracted from it to
count the unlabeled objects).
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import BigInteger, func, literal, literal_column, select, text, true
from sqlalchemy.orm import aliased

from src.db.models.classes import ProjectClass
from src.db.models.item_state import ItemStateRow
from src.db.models.photos import Photo, PhotoProvenance
from src.db.queries.item_filter import Binder, item_filter_sql
from src.db.queries.item_filter.training_set import STATE, detector_in_clause, exportable_clause
from src.db.repos.item_reads import resolve_scope
from src.db.repos.item_records import load_item_records
from src.db.repos.region_cluster_reads import box_clusters, item_clusters, serving_partitions
from src.domain.item_filter import ItemFilter
from src.domain.text_consensus import agreement_of_choice
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
    from pathlib import Path
    from typing import TextIO

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.item_records import BoxRecord, ItemRecord

EXPORT_ISOLATION: Final = 'REPEATABLE READ'
MANIFEST_CHUNK: Final = 1000
"""Rows fetched from the cursor and written to the file at a time."""

_NEGATIVE_FRAMES = text(
    'SELECT p.photo_key, p.image_id, p.storage_key, q.negative_for, q.dataset_split, '
    'q.source_stem, q.stratum, q.hard_negative '
    'FROM photo_provenance q JOIN photos p ON p.photo_key = q.photo_key AND p.project_id = :project '
    "AND p.media_kind = 'photo' "
    "WHERE q.project_id = :project AND q.kind = 'import' AND q.label_state = 'negative' "
    'ORDER BY p.image_id'
)


def _detector_condition(state: str, ids: Sequence[int], prefix: str) -> Any:
    """:func:`detector_in_clause` over ``state`` with the switched-off analyser ids bound as one
    integer array (``prefix`` keeps the names of two conditions in one statement apart)."""
    binder = Binder(prefix=prefix)
    clause = detector_in_clause(state, binder.bind(list(ids), cast='integer[]'))
    return text(clause).bindparams(**binder.params)


async def export_cohort(
    session: AsyncSession,
    project_id: uuid.UUID,
    item_filter: ItemFilter | None = None,
    *,
    excluded_detector_ids: Sequence[int],
) -> Select[Any]:
    """The items an export selects, as ``(item_key, photo_key, project_id, crop_id, bbox, class_id,
    holdout)`` of ``item_state``, narrowed by ``item_filter`` and without the objects of the
    switched-off detectors ``excluded_detector_ids`` (required: a caller cannot forget the choice;
    an ``in_training_set`` filter inside ``item_filter`` uses the same ids).

    The caller's session is inside its ``project_tx`` (the class families of the filter are read
    here); the statement is reusable in a later transaction.

    Raises:
        FilterNotMovedError: the filter sets a field of a family that has not moved.
    """
    f = item_filter or ItemFilter()
    ids = tuple(excluded_detector_ids)
    scope = await resolve_scope(session, project_id, f, excluded_detector_ids=ids)
    where = item_filter_sql(f, scope)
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
    statement = statement.where(
        s.project_id == project_id,
        text(exportable_clause()),
        _detector_condition(STATE, ids, 'exp'),
    )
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


def region_cohort(
    project_id: uuid.UUID,
    *,
    statuses: Sequence[str],
    class_ids: Sequence[int] = (),
    excluded_detector_ids: Sequence[int],
) -> Select[Any]:
    """The items the single-class export reads for the region statuses ``statuses``, as the columns
    of :func:`export_cohort` and ``region_status``.

    Not the validated selection: a region is the detector's box and a person's verdict on it, so
    an item is read by its region status (the Python baseline's selection, parity kept), narrowed
    to the parent classes ``class_ids`` when given. The holdout travels in the row; the export pins
    a held-out item to its test split. The training-set choice applies here as everywhere an export
    is cut: an item whose box is from a switched-off detector is not read.
    """
    s = aliased(ItemStateRow, name=STATE)
    columns: list[Any] = [
        s.item_key,
        s.photo_key,
        s.project_id,
        s.crop_id,
        s.bbox,
        s.class_id,
        s.holdout,
        s.region_status,
    ]
    statement: Select[Any] = select(*columns).where(
        s.project_id == project_id,
        s.region_status.in_(list(statuses)),
        _detector_condition(STATE, excluded_detector_ids, 'exp'),
    )
    if class_ids:
        statement = statement.where(s.class_id.in_(list(class_ids)))
    return statement


def _manifest_statement(
    cohort: Select[Any],
    *,
    excluded_detector_ids: Sequence[int],
    sample_seed: int | None = None,
    limit: int | None = None,
) -> Select[Any]:
    """The cohort with what a manifest row holds, in ``item_key`` order.

    The cohort is ordered alone, in a subquery the planner cannot pull up (narrow rows, before any
    join), and every other row is a lateral probe with ``LIMIT 1`` (``photos`` by primary key, the
    class by its key, the provenance and the photo's items by ``photo_key``). A lateral with a
    limit is not pulled up either, so the plan is a nested loop in the cohort's order and no joined
    set is ever sorted.

    With ``sample_seed`` the cohort is ordered by ``hashint8extended(item_key, seed)`` instead (a
    fixed pseudo-random order that depends on the seed and the key alone, so the same seed picks
    the same items) and cut at ``limit``.
    """
    key = cohort.selected_columns.item_key
    if sample_seed is None:
        ordering: tuple[Any, ...] = (key,)
    else:
        # hashint8extended is the 64-bit seeded hash of the built-in hash operator class for bigint
        # (PostgreSQL docs, "Index Method Support Routines" / hash: support function 2, and the
        # hash-partitioning use of the extended hash functions), stable for a given major version.
        ordering = (func.hashint8extended(key, literal(sample_seed, BigInteger)), key)
    inner = cohort.order_by(*ordering)
    # OFFSET 0 is the documented fence (PostgreSQL docs, "Subquery expressions" / planner): without
    # it the planner pulls the subquery up and drops its ORDER BY to sort the joined set instead.
    # Accepted here (S6b ruling 9): one statement per export job, no LIMIT, and the sorted rows are
    # the cohort's narrow keys, never the wide joined rows. A sample has its LIMIT, which fences too.
    c = (inner.limit(limit) if limit is not None else inner.offset(literal_column('0'))).subquery(
        'c'
    )
    o = aliased(ItemStateRow, name='o')
    photo_items = (
        select(func.count())
        .where(
            o.photo_key == c.c.photo_key,
            o.excluded.is_(False),
            o.review_dismissed_at.is_(None),
            _detector_condition('o', excluded_detector_ids, 'acc'),
        )
        .correlate(c)
        .scalar_subquery()
    )
    pv = (
        select(
            PhotoProvenance.dataset_split,
            PhotoProvenance.source_stem,
            PhotoProvenance.stratum,
            PhotoProvenance.hard_negative,
        )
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
    extra = [c.c.region_status] if 'region_status' in cohort.selected_columns else []
    outer = (
        (func.hashint8extended(c.c.item_key, literal(sample_seed, BigInteger)), c.c.item_key)
        if sample_seed is not None
        else (c.c.item_key,)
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
            pv.c.stratum,
            pv.c.hard_negative,
            photo_items.label('photo_items'),
            *extra,
        )
        .select_from(c)
        .join(photo, true())
        .join(cls, true(), isouter=True)
        .join(pv, true(), isouter=True)
        .order_by(*outer)
    )


def _box_json(
    box: BoxRecord, cluster: uuid.UUID | None, with_identity_text: bool = False
) -> dict[str, Any]:
    """One box of a manifest line. ``reading`` (the box's text, tier, reader and the readers'
    agreement) is there only for ``with_identity_text``: the export option that asks for it."""
    out: dict[str, Any] = {
        'box_id': box.box_id,
        'bbox': [float(v) for v in box.bbox],
        'state': box.state,
        'score': box.score,
        'detector': box.detector,
        'rejection_reason': box.rejection_reason,
        'cluster_uid': None if cluster is None else str(cluster),
    }
    if with_identity_text:
        out['reading'] = {
            'text': box.text,
            'tier': box.text_tier,
            'reader': box.text_reader,
            'agreement': agreement_of_choice(box.text_choice),
        }
    return out


def _line(
    row: Any,
    region: ItemRecord | None = None,
    clusters: Mapping[int, uuid.UUID] | None = None,
    item_cluster: uuid.UUID | None = None,
    with_item_cluster: bool = False,
    with_identity_text: bool = False,
) -> str:
    """One manifest line; ``region`` adds the item's region status and boxes (with the cluster each
    box holds in the serving partition, ``None`` for a box with none). A box carries no reading of
    text on an object unless ``with_identity_text``, the export option that asks for it."""
    placed = clusters or {}
    line: dict[str, Any] = {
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
        'stratum': row.stratum,
        'hard_negative': bool(row.hard_negative),
        'photo_items': int(row.photo_items),
    }
    if region is not None:
        line['region_status'] = row.region_status
        if with_item_cluster:
            line['cluster_uid'] = None if item_cluster is None else str(item_cluster)
        line['boxes'] = [
            _box_json(b, placed.get(b.box_key) if b.box_key else None, with_identity_text)
            for b in region.boxes
        ]
    return json.dumps(line, separators=(',', ':'))


def negatives_path(path: Path) -> Path:
    """The file beside the manifest ``path`` that holds the reviewed-negative frames."""
    return path.with_name(path.name + '.negatives')


async def _write_rows(
    session: AsyncSession,
    statement: Select[Any],
    out: TextIO,
    *,
    with_boxes: bool,
    serving: Sequence[uuid.UUID] = (),
    item_cluster_project: uuid.UUID | None = None,
    with_identity_text: bool = False,
) -> tuple[int, int]:
    """Stream ``statement`` into ``out`` a chunk at a time: ``(rows written, rows with an accepted
    box)``. With ``with_boxes`` each chunk of items reads its records (boxes and their text) in
    the same transaction through :func:`load_item_records`, and the clusters of the chunk's boxes
    in the ``serving`` partitions in one more statement (a set read, never one per box). With
    ``item_cluster_project`` each line also carries the item's own cluster in the serving item
    partition (``cluster_uid``, one more set read per chunk): the background frames' stratum."""
    written = boxed = 0
    stream = await session.stream(statement)
    async for chunk in stream.partitions(MANIFEST_CHUNK):
        if with_boxes:
            records = {
                r.item_key: r
                for r in await load_item_records(session, [row.item_key for row in chunk])
            }
            clusters = await box_clusters(
                session,
                serving,
                [b.box_key for r in records.values() for b in r.boxes if b.box_key is not None],
            )
            with_item = item_cluster_project is not None
            placed = (
                await item_clusters(session, item_cluster_project, [row.item_key for row in chunk])
                if item_cluster_project is not None
                else {}
            )
            lines = ''.join(
                _line(
                    row,
                    records[row.item_key],
                    clusters,
                    placed.get(row.item_key),
                    with_item_cluster=with_item,
                    with_identity_text=with_identity_text,
                )
                + '\n'
                for row in chunk
            )
            boxed += sum(any(b.state == 'accepted' for b in r.boxes) for r in records.values())
        else:
            lines = ''.join(_line(row) + '\n' for row in chunk)
        await asyncio.to_thread(out.write, lines)
        written += len(chunk)
    return written, boxed


async def write_export_manifest(
    session: AsyncSession,
    cohort: Select[Any],
    path: Path,
    *,
    excluded_detector_ids: Sequence[int],
    negatives_project: uuid.UUID | None = None,
) -> int:
    """Write the cohort to ``path`` (JSON lines, ``item_key`` order); the number of rows written.
    ``excluded_detector_ids`` are the ones the cohort was built with: the photo accounting of each
    row ignores their objects too.

    ``session`` is inside its ``project_tx`` and has run no statement: the isolation level is
    chosen through ``Session.connection``, the one point where SQLAlchemy lets a transaction choose
    it. One ``REPEATABLE READ READ ONLY`` transaction reads through a server-side cursor
    (``Session.stream``) and is closed before this returns; the files are written whole or not at
    all. The cohort statement runs inside that snapshot, so the item list is one consistent cut
    whatever was committed after the filter was resolved. With ``negatives_project`` the project's
    reviewed-negative frames are read in the same snapshot into :func:`negatives_path`.
    """

    async def rows(out: TextIO) -> int:
        statement = _manifest_statement(cohort, excluded_detector_ids=excluded_detector_ids)
        return (await _write_rows(session, statement, out, with_boxes=False))[0]

    return await _in_snapshot(session, path, negatives_project, rows)


EMPTY_POOL_FACTOR: Final = 6
EMPTY_POOL_FLOOR: Final = 3000
"""The Python baseline's over-read of region-free items: an empty frame carries several items and
an export needs distinct frames, so the pool is ``max(wanted * 6, 3000)`` items."""


async def write_region_manifest(
    session: AsyncSession,
    project_id: uuid.UUID,
    path: Path,
    *,
    statuses: Sequence[str],
    empty_statuses: Sequence[str],
    class_ids: Sequence[int] = (),
    excluded_detector_ids: Sequence[int],
    empty_bg_ratio: float,
    sample_seed: int,
    negatives_project: uuid.UUID | None = None,
    with_identity_text: bool = False,
) -> int:
    """The single-class export's manifest: the items in ``statuses`` (every one, in ``item_key``
    order, with their boxes and texts), then a sample of the items in ``empty_statuses``; the number
    of rows written. Same transaction rules as :func:`write_export_manifest`.

    The sample is the first ``max(n * 6, 3000)`` empty items in ``hashint8extended(item_key,
    sample_seed)`` order, where ``n`` is ``round(boxed items * empty_bg_ratio)``: no stored random
    score, and the same seed gives the same sample while the items do not change. The exporter
    trims the pool to its own frame count. A box carries its reading of text on an object only with
    ``with_identity_text``; the caller has passed the mode's gate before it asks.
    """

    async def rows(out: TextIO) -> int:
        # The serving region-box partition is read once, inside the snapshot; each box's cluster
        # joins the manifest from it (a project that serves none has no cluster on any box).
        serving = await serving_partitions(session, project_id)
        main = region_cohort(
            project_id,
            statuses=statuses,
            class_ids=class_ids,
            excluded_detector_ids=excluded_detector_ids,
        )
        written, boxed = await _write_rows(
            session,
            _manifest_statement(main, excluded_detector_ids=excluded_detector_ids),
            out,
            with_boxes=True,
            serving=serving,
            with_identity_text=with_identity_text,
        )
        wanted = round(boxed * max(0.0, empty_bg_ratio))
        if wanted > 0:
            pool = region_cohort(
                project_id,
                statuses=empty_statuses,
                class_ids=class_ids,
                excluded_detector_ids=excluded_detector_ids,
            )
            sample = _manifest_statement(
                pool,
                excluded_detector_ids=excluded_detector_ids,
                sample_seed=sample_seed,
                limit=max(wanted * EMPTY_POOL_FACTOR, EMPTY_POOL_FLOOR),
            )
            written += (
                await _write_rows(
                    session,
                    sample,
                    out,
                    with_boxes=True,
                    serving=serving,
                    item_cluster_project=project_id,
                    with_identity_text=with_identity_text,
                )
            )[0]
        return written

    return await _in_snapshot(session, path, negatives_project, rows)


async def _in_snapshot(
    session: AsyncSession,
    path: Path,
    negatives_project: uuid.UUID | None,
    write: Callable[[TextIO], Awaitable[int]],
) -> int:
    """Run ``write`` into ``path`` inside one ``REPEATABLE READ READ ONLY`` transaction that is
    committed before the files are put in place; either both files exist or neither."""
    await session.connection(
        execution_options={'isolation_level': EXPORT_ISOLATION, 'postgresql_readonly': True}
    )
    partial = path.with_name(path.name + '.part')
    negatives = negatives_path(path)
    negatives_partial = negatives.with_name(negatives.name + '.part')
    written = 0
    try:
        with partial.open('w', encoding='utf-8') as out:
            written = await write(out)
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
