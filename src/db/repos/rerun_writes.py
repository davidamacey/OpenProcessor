"""The two writes a re-run makes besides the results it computes (15c, slice S8d).

Both take the caller's session and never commit. The caller holds the photo locks
(``lock_photos``, rank 5) for :func:`delete_detections` and the item locks for
:func:`reset_region_results`, and refolds the items afterwards through
:func:`src.services.record.apply.apply` (a deleted detection or a reset status changes what the
fold reads). A person's claims are never touched: they are separate rows, and ``attach`` finds
their subject again.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import BigInteger, Integer, Text, bindparam, func, text
from sqlalchemy.dialects.postgresql import ARRAY

from src.config.region_rejection import REJECT_REASON_HUMAN
from src.config.region_state import RegionStatus
from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncSession

_DELETE = text(
    """
    DELETE FROM detections
    WHERE photo_key = ANY(:keys) AND analyser_id = ANY(:ids)
      AND import_id IS NULL
      AND (prompt IS NULL OR NOT prompt = ANY(:keep))
    """
).bindparams(
    bindparam('keys', type_=ARRAY(BigInteger())),
    bindparam('ids', type_=ARRAY(Integer())),
    bindparam('keep', type_=ARRAY(Text())),
)

# upsert kept as written: resets reason to NULL on every write; INSERT ... SELECT over an array
_RESET = text(
    """
    INSERT INTO item_region_results (item_key, project_id, analyser_id, status)
    SELECT k, :project, :analyser, :status FROM unnest(:keys) AS t(k)
    ON CONFLICT (item_key) DO UPDATE
    SET analyser_id = EXCLUDED.analyser_id, status = EXCLUDED.status, reason = NULL
    RETURNING item_key
    """
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))


_BY_PAIRS = text(
    """
    SELECT a.analyser_id FROM analysers a
    WHERE a.kind = :kind AND (a.name, a.version) IN
      (SELECT n, v FROM unnest(CAST(:names AS text[]), CAST(:versions AS text[])) AS t(n, v))
    """
)
_BY_NAME = text('SELECT analyser_id FROM analysers WHERE kind = :kind AND name = :name')
_BY_KIND = text('SELECT analyser_id FROM analysers WHERE kind = :kind')


async def analyser_ids_of_pairs(
    session: AsyncSession, kind: str, pairs: Sequence[tuple[str, str]]
) -> list[int]:
    """Every analyser of ``kind`` named by one of the (name, version) ``pairs``, whatever its
    configuration (``uq_analysers_identity``): the rows an earlier run of that detector wrote."""
    if not pairs:
        return []
    rows = await session.execute(
        _BY_PAIRS,
        {'kind': kind, 'names': [n for n, _ in pairs], 'versions': [v for _, v in pairs]},
    )
    return sorted(int(r.analyser_id) for r in rows)


async def analyser_ids_named(session: AsyncSession, kind: str, name: str) -> list[int]:
    """Every analyser of ``kind`` called ``name``, of any version: an open-vocabulary set at each
    of its revisions."""
    rows = await session.execute(_BY_NAME, {'kind': kind, 'name': name})
    return sorted(int(r.analyser_id) for r in rows)


async def analyser_ids_of_kind(session: AsyncSession, kind: str) -> list[int]:
    """Every analyser of ``kind``, whatever its name, version or configuration (the objects the video engine found,
    by any detector model)."""
    rows = await session.execute(_BY_KIND, {'kind': kind})
    return sorted(int(r.analyser_id) for r in rows)


_DELETE_VLM = text(
    "DELETE FROM class_opinions WHERE item_key = ANY(:keys) AND source = 'vlm'"
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))


async def delete_vlm_opinions(session: AsyncSession, item_keys: Sequence[int]) -> int:
    """Delete the VLM's class opinion of the items (the primary key of ``class_opinions``): the fold
    then gives them the class they had without it, and the VLM stage selects them again. The caller
    holds the item locks and refolds the items."""
    if not item_keys:
        return 0
    result = await session.execute(_DELETE_VLM, {'keys': sorted(set(item_keys))})
    return rows_affected(result)


_HELD_OUT = text(
    'SELECT item_key FROM item_state WHERE item_key = ANY(:keys) AND holdout'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
_DELETE_CLASSIFIER = text(
    'DELETE FROM class_opinions o USING item_state s WHERE o.item_key = ANY(:keys) '
    "AND o.source = 'classifier' AND s.item_key = o.item_key RETURNING o.item_key, s.photo_key"
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
_OPINION_SOURCES = text(
    'SELECT item_key, source FROM class_opinions WHERE item_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))


async def held_out_among(session: AsyncSession, item_keys: Sequence[int]) -> set[int]:
    """The items among ``item_keys`` that are in the frozen test holdout (``item_state`` by its primary key). The
    caller holds the item locks, so no freeze lands between this read and its writes."""
    if not item_keys:
        return set()
    rows = await session.execute(_HELD_OUT, {'keys': sorted(set(item_keys))})
    return {int(r.item_key) for r in rows}


async def delete_classifier_opinions(
    session: AsyncSession, item_keys: Sequence[int]
) -> dict[int, int]:
    """Delete the classifier's class opinion of the items (the primary key of ``class_opinions``) and answer
    ``{item_key: photo_key}`` of the items that had one. The caller holds the item locks and refolds them."""
    if not item_keys:
        return {}
    rows = await session.execute(_DELETE_CLASSIFIER, {'keys': sorted(set(item_keys))})
    return {int(r.item_key): int(r.photo_key) for r in rows}


async def opinion_sources(session: AsyncSession, item_keys: Sequence[int]) -> set[tuple[int, str]]:
    """``(item_key, source)`` of each class opinion the items have (the primary key of ``class_opinions``). The
    caller holds the item locks."""
    if not item_keys:
        return set()
    rows = await session.execute(_OPINION_SOURCES, {'keys': sorted(set(item_keys))})
    return {(int(r.item_key), str(r.source)) for r in rows}


def dated_at_write(row: Mapping[str, Any]) -> dict[str, Any]:
    """``row`` with ``created_at`` read from the clock as it is inserted: the column's default is the start of the
    transaction, which a freeze this session waited for may have followed."""
    return {**row, 'created_at': func.clock_timestamp()}


_REPROPOSE = text(
    """
    UPDATE region_boxes SET state = 'proposed', rejection_reason = NULL
    WHERE item_key = ANY(:keys) AND state = 'rejected' AND import_id IS NULL
      AND source IS DISTINCT FROM 'human' AND rejection_reason IS DISTINCT FROM :human
    RETURNING item_key
    """
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
_RUN_ITEMS = text(
    """
    INSERT INTO job_items (job_id, position, item_id)
    SELECT :job, base.n + t.ord - 1, t.item_id
    FROM (SELECT coalesce(max(position), -1) + 1 AS n FROM job_items WHERE job_id = :job) AS base,
         unnest(CAST(:ids AS text[])) WITH ORDINALITY AS t(item_id, ord)
    ON CONFLICT ON CONSTRAINT uq_job_items_job_id_item_id DO NOTHING
    """
)
_RUN_VERIFY = text(
    "UPDATE jobs SET params = params || jsonb_build_object('verify', CAST(:verify AS text)) "
    'WHERE id = :job'
)


async def repropose_rejected_boxes(session: AsyncSession, item_keys: Sequence[int]) -> list[int]:
    """Turn the machine boxes a person did not reject back to ``proposed`` (the re-verify's start;
    ``uq_region_boxes_item_box`` leads with ``item_key``). A person's rejection or box and an
    import's boxes stay. Returns the items that had such a box, in key order: an item with nothing
    to re-verify is left as it is. The caller holds the item locks and refolds."""
    if not item_keys:
        return []
    rows = await session.execute(
        _REPROPOSE, {'keys': sorted(set(item_keys)), 'human': REJECT_REASON_HUMAN}
    )
    return sorted({int(r.item_key) for r in rows})


async def add_run_items(
    session: AsyncSession, job_id: uuid.UUID, item_ids: Sequence[str], verify: str
) -> None:
    """Name ``item_ids`` (wire hex ids) in the assist run's ``job_items`` (the ones it already holds
    stay) and set the job's ``verify`` param: what the region worker's poll reads to verify the
    run's boxes the way the run chose, until the item's next region write spends it."""
    if item_ids:
        await session.execute(_RUN_ITEMS, {'job': job_id, 'ids': list(item_ids)})
    await session.execute(_RUN_VERIFY, {'job': job_id, 'verify': verify})


async def delete_detections(
    session: AsyncSession,
    photo_keys: Sequence[int],
    analyser_ids: Sequence[int],
    *,
    keep_prompts: Sequence[str] = (),
) -> int:
    """Delete the detections the analysers ``analyser_ids`` wrote on ``photo_keys``: the earlier
    output of the run that is about to write again. One statement on ``ix_detections_photo_key``.
    An import's own boxes (``import_id`` set) stay: an undo of the import deletes them.
    ``keep_prompts`` leaves the rows of an open-vocabulary target the run did not look at."""
    if not photo_keys or not analyser_ids:
        return 0
    result = await session.execute(
        _DELETE,
        {
            'keys': sorted(set(photo_keys)),
            'ids': sorted(set(analyser_ids)),
            'keep': sorted(set(keep_prompts)),
        },
    )
    return rows_affected(result)


async def reset_region_results(
    session: AsyncSession,
    project_id: uuid.UUID,
    item_keys: Sequence[int],
    analyser_id: int,
    *,
    status: RegionStatus = RegionStatus.PENDING_DETECTION,
) -> int:
    """Put the items back to a pending region status under ``analyser_id`` (the requeue's own
    analyser), by the primary key of ``item_region_results``; an item with no result row gets one.
    ``detected_at`` is never written: an assist run's verify choice is spent when the item's region
    write is after the job's start. Returns the items reset."""
    if not item_keys:
        return 0
    rows = await session.execute(
        _RESET,
        {
            'keys': sorted(set(item_keys)),
            'project': project_id,
            'analyser': analyser_id,
            'status': status.value,
        },
    )
    return len(rows.all())


__all__ = [
    'add_run_items',
    'analyser_ids_named',
    'analyser_ids_of_pairs',
    'dated_at_write',
    'delete_classifier_opinions',
    'delete_detections',
    'delete_vlm_opinions',
    'held_out_among',
    'opinion_sources',
    'repropose_rejected_boxes',
    'reset_region_results',
]
