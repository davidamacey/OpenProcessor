"""What a combine reads of one project (a source's page, a target's duplicates and revisions).

Every function takes a session inside ``project_tx`` of the project it reads, and every statement
also names ``project_id`` beside the row security (15a section 7). A statement is built as a
``Select`` (or ``text``) so a plan test can explain it; each docstring names the index it uses.
A page is read by set (``= ANY(:keys)``, one parameter however many keys), never one query per
photo, and the photos are paged by keyset on ``photo_key`` (never ``OFFSET``).
https://www.postgresql.org/docs/18/functions-comparisons.html#FUNCTIONS-COMPARISONS-ANY-SOME
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import exists, select, text
from sqlalchemy.orm import aliased

from src.db.models.analysis import AnalysisLedger
from src.db.models.boxes import BoxText, RegionBox
from src.db.models.claims import Claim as ClaimRow
from src.db.models.gallery import PhotoDerivative, PhotoState
from src.db.models.item_state import ItemStateRow
from src.db.models.items import ClassOpinion, Detection, Item, ItemNote, ItemRegionResult
from src.db.models.photos import Photo, PhotoCapture
from src.db.models.scores import AssistAnswer, ItemProjection, ItemScore, ProbePrediction
from src.db.repos.upserts import any_of
from src.domain.item_geometry import crop_revision
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy import Select
    from sqlalchemy.ext.asyncio import AsyncSession

PHOTO_COLUMNS = (
    'photo_key',
    'image_id',
    'imohash',
    'content_sha256',
    'storage_key',
    'size_bytes',
    'width',
    'height',
    'frame',
    'decode_route',
    'source',
    'source_identifier',
    'source_state',
    'client_metadata',
)

ITEM_STATE_COLUMNS = (
    'item_key',
    'photo_key',
    'crop_id',
    'bbox',
    'class_id',
    'class_source',
    'label_source',
    'class_validated',
    'class_claim_id',
    'excluded',
    'holdout',
    'region_validated',
    'region_set_complete',
    'geometry_source',
    'geometry_revision',
    'region_revision',
)

EFFECTIVE_COLUMNS = (
    'photo_key',
    'taken_local',
    'taken_utc',
    'time_source',
    'lat',
    'lon',
    'location_source',
    'title',
    'caption',
)

# Per item: the result tables a combine copies as rows. ``box_texts`` is read by box key.
ITEM_RESULT_MODELS: dict[str, Any] = {
    'detections': Detection,
    'class_opinions': ClassOpinion,
    'item_region_results': ItemRegionResult,
    'region_boxes': RegionBox,
    'probe_predictions': ProbePrediction,
    'item_scores': ItemScore,
    'item_projections': ItemProjection,
    'assist_answers': AssistAnswer,
    'item_notes': ItemNote,
}
RESULT_TABLES = (*ITEM_RESULT_MODELS, 'box_texts')
_NOT_COPIED = frozenset({'project_id', 'note_key'})
"""Columns a result read leaves out: the project (the target's own) and the note key (renumbered).
``item_key`` and ``box_key`` are returned: they group the rows and join a box's texts; the writer
replaces them with the target's keys."""
_BOX_TEXT_NOT_COPIED = _NOT_COPIED | {'run_id', 'vote_id'}
"""A reading's run and vote name rows of the source project: a combined project gets none of them
(``assist_answers.run_id`` is a different column and is copied)."""


@dataclass(frozen=True)
class SourceItemKeys:
    """The ``items`` row of a source item (the counters a copy keeps in step)."""

    item_key: int
    crop_id: str
    photo_key: int
    box_seq: int
    geometry_seq: int
    region_seq: int


@dataclass(frozen=True)
class SourcePin:
    """What ``preview_sha`` pins of a project: three index top-1 or summary reads."""

    last_item_update: dt.datetime | None
    last_photo_key: int | None
    item_total: int


def source_photos_statement(
    project_id: uuid.UUID, after: int, limit: int
) -> Select[*tuple[Any, ...]]:
    """R1, the next page of a project's photos by ``photo_key``: ``ix_photos_project_photo``."""
    return (
        select(*(getattr(Photo, c) for c in PHOTO_COLUMNS))
        .where(Photo.project_id == project_id, Photo.media_kind == 'photo', Photo.photo_key > after)
        .order_by(Photo.photo_key)
        .limit(limit)
    )


def source_photos_of_keys_statement(
    project_id: uuid.UUID, photo_keys: Sequence[int]
) -> Select[*tuple[Any, ...]]:
    """R1 for a send: the named photos of a project, in ``photo_key`` order (the primary key)."""
    return (
        select(*(getattr(Photo, c) for c in PHOTO_COLUMNS))
        .where(
            Photo.project_id == project_id,
            Photo.media_kind == 'photo',
            any_of(Photo.photo_key, sorted(set(photo_keys))),
        )
        .order_by(Photo.photo_key)
    )


def items_of_photos_statement(
    project_id: uuid.UUID, photo_keys: Sequence[int]
) -> Select[*tuple[Any, ...]]:
    """R2, the items standing on the photos: ``ix_items_photo_key``."""
    return (
        select(
            Item.item_key,
            Item.crop_id,
            Item.photo_key,
            Item.box_seq,
            Item.geometry_seq,
            Item.region_seq,
        )
        .where(Item.project_id == project_id, any_of(Item.photo_key, sorted(set(photo_keys))))
        .order_by(Item.photo_key, Item.item_key)
    )


def item_states_of_photos_statement(
    project_id: uuid.UUID, photo_keys: Sequence[int]
) -> Select[*tuple[Any, ...]]:
    """R2s, the narrow folded state of the photos' items: ``ix_item_state_photo_rank``."""
    return (
        select(*(getattr(ItemStateRow, c) for c in ITEM_STATE_COLUMNS))
        .where(
            ItemStateRow.project_id == project_id,
            any_of(ItemStateRow.photo_key, sorted(set(photo_keys))),
        )
        .order_by(ItemStateRow.photo_key, ItemStateRow.item_key)
    )


def item_result_statement(
    table: str, project_id: uuid.UUID, item_keys: Sequence[int]
) -> Select[*tuple[Any, ...]]:
    """R6, the rows of one result table of the items, every column but those in
    :data:`_NOT_COPIED`: the table's primary or unique key that leads with ``item_key``."""
    model = ITEM_RESULT_MODELS[table]
    columns = [c for c in model.__table__.columns if c.name not in _NOT_COPIED]
    return (
        select(*columns)
        .where(model.project_id == project_id, any_of(model.item_key, sorted(set(item_keys))))
        .order_by(model.item_key)
    )


def box_text_statement(project_id: uuid.UUID, box_keys: Sequence[int]) -> Select[*tuple[Any, ...]]:
    """R6 for ``box_texts``, by box key: its primary key ``(box_key, reader)``."""
    columns = [c for c in BoxText.__table__.columns if c.name not in _BOX_TEXT_NOT_COPIED]
    return (
        select(*columns)
        .where(BoxText.project_id == project_id, any_of(BoxText.box_key, sorted(set(box_keys))))
        .order_by(BoxText.box_key, BoxText.reader)
    )


def capture_statement(project_id: uuid.UUID, photo_keys: Sequence[int]) -> Select[*tuple[Any, ...]]:
    """R7, the capture rows of the photos: the primary key ``photo_key``."""
    columns = [c for c in PhotoCapture.__table__.columns if c.name != 'project_id']
    return select(*columns).where(
        PhotoCapture.project_id == project_id,
        any_of(PhotoCapture.photo_key, sorted(set(photo_keys))),
    )


def derivative_statement(
    project_id: uuid.UUID, photo_keys: Sequence[int]
) -> Select[*tuple[Any, ...]]:
    """R8, the photos' derivative rows: the primary key ``photo_key``."""
    columns = [c for c in PhotoDerivative.__table__.columns if c.name != 'project_id']
    return select(*columns).where(
        PhotoDerivative.project_id == project_id,
        any_of(PhotoDerivative.photo_key, sorted(set(photo_keys))),
    )


def ledger_statement(project_id: uuid.UUID, photo_keys: Sequence[int]) -> Select[*tuple[Any, ...]]:
    """R8, the photos' analysis ledger rows: the primary key ``(photo_key, kind)``."""
    columns = [c for c in AnalysisLedger.__table__.columns if c.name != 'project_id']
    return select(*columns).where(
        AnalysisLedger.project_id == project_id,
        any_of(AnalysisLedger.photo_key, sorted(set(photo_keys))),
    )


def effective_statement(
    project_id: uuid.UUID, photo_keys: Sequence[int]
) -> Select[*tuple[Any, ...]]:
    """R8, a library's folded time, position, title and caption of the photos (what a person set is
    in it): the primary key ``photo_key`` of ``photo_state``. No row for a workspace's photo."""
    return select(*(getattr(PhotoState, c) for c in EFFECTIVE_COLUMNS)).where(
        PhotoState.project_id == project_id,
        any_of(PhotoState.photo_key, sorted(set(photo_keys))),
    )


def frozen_crop_ids_statement(op_ids: Sequence[uuid.UUID]) -> Select[*tuple[Any, ...]]:
    """R10, the crop ids the operations froze and no withdraw has taken back: ``uq_claims_op_subject``
    (``op_id, kind`` lead) and ``uq_claims_withdraws`` for the ``NOT EXISTS``."""
    withdraw = aliased(ClaimRow)
    return (
        select(ClaimRow.subject_crop_id)
        .where(
            any_of(ClaimRow.op_id, sorted(set(op_ids))),
            ClaimRow.op_id.is_not(None),
            ClaimRow.kind == 'holdout_frozen',
            ~exists().where(withdraw.withdraws_claim_id == ClaimRow.claim_id),
        )
        .order_by(ClaimRow.op_id, ClaimRow.subject_crop_id)
    )


def target_revisions_statement(item_keys: Sequence[int]) -> Select[*tuple[Any, ...]]:
    """R11, the target's own revisions of items: ``pk_item_state``."""
    return select(ItemStateRow.item_key, ItemStateRow.bbox, ItemStateRow.region_revision).where(
        any_of(ItemStateRow.item_key, sorted(set(item_keys)))
    )


PIN_UPDATED_SQL = text(
    'SELECT max(updated_at) FROM item_state WHERE project_id = :project'
)  # ix_item_state_updated (top 1 of the descending order)
PIN_PHOTO_SQL = text(
    'SELECT max(photo_key) FROM photos WHERE project_id = :project'
)  # ix_photos_project_photo (top 1 of the key order)
PIN_TOTAL_SQL = text(
    'SELECT coalesce(sum(n), 0)::bigint FROM sum_items_now WHERE project_id = :project'
)  # the summary view's primary-key range


async def source_photo_rows(
    session: AsyncSession, project_id: uuid.UUID, *, after: int, limit: int
) -> list[Any]:
    """The photo rows of one page (R1), in ``photo_key`` order."""
    return list(await session.execute(source_photos_statement(project_id, after, limit)))


async def source_photo_rows_of(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> list[Any]:
    """The photo rows of the named keys (R1 for a send), in ``photo_key`` order."""
    return list(await session.execute(source_photos_of_keys_statement(project_id, photo_keys)))


async def source_items(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> tuple[dict[int, SourceItemKeys], list[Any]]:
    """The page's items by ``item_key`` (R2) and their folded state rows (R2s)."""
    if not photo_keys:
        return {}, []
    items = {
        r.item_key: SourceItemKeys(
            r.item_key, to_wire(r.crop_id), r.photo_key, r.box_seq, r.geometry_seq, r.region_seq
        )
        for r in await session.execute(items_of_photos_statement(project_id, photo_keys))
    }
    states = list(await session.execute(item_states_of_photos_statement(project_id, photo_keys)))
    return items, states


async def result_rows(
    session: AsyncSession, project_id: uuid.UUID, item_keys: Sequence[int]
) -> dict[str, list[dict[str, Any]]]:
    """Every result table's rows of the items (R6), one statement per table, as column dicts. The
    ``box_texts`` rows are read by the keys of the ``region_boxes`` rows just read."""
    found: dict[str, list[dict[str, Any]]] = {t: [] for t in RESULT_TABLES}
    if not item_keys:
        return found
    for table in ITEM_RESULT_MODELS:
        rows = await session.execute(item_result_statement(table, project_id, item_keys))
        found[table] = [dict(r._mapping) for r in rows]
    box_keys = [r['box_key'] for r in found['region_boxes']]
    if box_keys:
        rows = await session.execute(box_text_statement(project_id, box_keys))
        found['box_texts'] = [dict(r._mapping) for r in rows]
    return found


async def photo_rows(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> dict[str, list[dict[str, Any]]]:
    """The capture (R7), derivative, ledger and folded state (R8) rows of the photos, as column
    dicts."""
    if not photo_keys:
        return {
            'photo_capture': [],
            'photo_derivatives': [],
            'analysis_ledger': [],
            'photo_state': [],
        }
    statements = {
        'photo_capture': capture_statement(project_id, photo_keys),
        'photo_derivatives': derivative_statement(project_id, photo_keys),
        'analysis_ledger': ledger_statement(project_id, photo_keys),
        'photo_state': effective_statement(project_id, photo_keys),
    }
    return {
        name: [dict(r._mapping) for r in await session.execute(statement)]
        for name, statement in statements.items()
    }


async def frozen_crop_ids(session: AsyncSession, op_ids: Sequence[uuid.UUID]) -> list[str]:
    """The wire ids of the items the job's operations froze (R10), in operation then crop order."""
    if not op_ids:
        return []
    rows = await session.execute(frozen_crop_ids_statement(op_ids))
    return [to_wire(r.subject_crop_id) for r in rows]


async def target_revisions(
    session: AsyncSession, item_keys: Sequence[int]
) -> dict[int, tuple[int, int]]:
    """``(crop revision of its box, region_revision)`` of each item (R11)."""
    if not item_keys:
        return {}
    rows = await session.execute(target_revisions_statement(item_keys))
    return {r.item_key: (crop_revision(r.bbox), r.region_revision) for r in rows}


async def source_pin(session: AsyncSession, project_id: uuid.UUID) -> SourcePin:
    """P3: what changed in a source since a preview, as three small reads."""
    bound = {'project': project_id}
    updated = (await session.execute(PIN_UPDATED_SQL, bound)).scalar_one()
    last_photo = (await session.execute(PIN_PHOTO_SQL, bound)).scalar_one()
    total = (await session.execute(PIN_TOTAL_SQL, bound)).scalar_one()
    return SourcePin(updated, last_photo, int(total))
