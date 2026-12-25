"""What the re-runs read from the record (slice S8d): the photos a run goes over and the items a
region requeue selects.

Every function takes a session inside ``project_tx`` and reads by set or by keyset, never one
statement per row. SQL over ``item_state s`` is the filter's own (``item_filter_sql``) with the
requeue selectors added here; the lock rule is :mod:`src.db.queries.rerun_locks`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import BigInteger, bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY

from src.config.region_state import RegionStatus
from src.db.queries.item_filter import FilterSql
from src.db.queries.item_filter.scope import Binder
from src.db.queries.rerun_locks import CLASS_LOCKED, ITEM_LOCKED, REGION_SET_LOCKED
from src.domain.staged_analysis import STAGE_OFF_REASON
from src.domain.wire_ids import to_uuid, to_wire


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

#: Bucket label of a box with no detector or no rejection reason (also accepted as a selector).
NONE_BUCKET = '(none)'

_KEYS = bindparam('keys', type_=ARRAY(BigInteger()))


@dataclass(frozen=True)
class StoredPhoto:
    photo_key: int
    image_id: str
    storage_key: str


async def photos_by_image_ids(
    session: AsyncSession, project_id: uuid.UUID, image_ids: Sequence[str]
) -> dict[str, StoredPhoto]:
    """The stored photos among ``image_ids`` (wire ids; one statement on ``uq_photos_image_id``),
    by wire id. An id that names no photo is absent."""
    wanted: list[uuid.UUID] = []
    for raw in image_ids:
        try:
            wanted.append(to_uuid(raw))
        except ValueError:
            continue
    if not wanted:
        return {}
    rows = await session.execute(
        text(
            'SELECT p.photo_key, p.image_id, p.storage_key FROM photos p '
            "WHERE p.project_id = :project AND p.media_kind = 'photo' "
            'AND p.image_id = ANY(CAST(:ids AS uuid[])) ORDER BY p.photo_key'
        ),
        {'project': project_id, 'ids': wanted},
    )
    return {
        to_wire(r.image_id): StoredPhoto(r.photo_key, to_wire(r.image_id), r.storage_key)
        for r in rows
    }


async def photos_of_items(session: AsyncSession, item_keys: Sequence[int]) -> list[StoredPhoto]:
    """The distinct photos of the items (``items`` primary key, then ``photos`` primary key), in key
    order."""
    if not item_keys:
        return []
    rows = await session.execute(
        text(
            'SELECT DISTINCT p.photo_key, p.image_id, p.storage_key FROM items i '
            'JOIN photos p ON p.photo_key = i.photo_key WHERE i.item_key = ANY(:keys) '
            'ORDER BY p.photo_key'
        ).bindparams(_KEYS),
        {'keys': sorted(set(item_keys))},
    )
    return [StoredPhoto(r.photo_key, to_wire(r.image_id), r.storage_key) for r in rows]


#: An item of a photo and its stored box (``bbox_norm``).
type ItemBox = tuple[int, tuple[float, float, float, float]]

# every item of the photos but those only the open-vocabulary pass found: a person's own boxes too
_ITEMS_TO_CLASSIFY = text(
    'SELECT s.photo_key, s.item_key, s.bbox FROM item_state s WHERE s.photo_key = ANY(:keys) '
    'AND (NOT EXISTS (SELECT 1 FROM detections d WHERE d.item_key = s.item_key) '
    'OR EXISTS (SELECT 1 FROM detections d JOIN analysers a ON a.analyser_id = d.analyser_id '
    "WHERE d.item_key = s.item_key AND a.kind <> 'open_vocab')) "
    'ORDER BY s.photo_key, s.item_key'
).bindparams(_KEYS)


async def items_to_classify(
    session: AsyncSession, photo_keys: Sequence[int]
) -> dict[int, list[ItemBox]]:
    """The items a classifier reads of the photos, by photo, in item order (``item_state`` by its photo index and
    ``detections`` by its item key; one statement)."""
    if not photo_keys:
        return {}
    out: dict[int, list[ItemBox]] = {}
    for r in await session.execute(_ITEMS_TO_CLASSIFY, {'keys': sorted(set(photo_keys))}):
        out.setdefault(r.photo_key, []).append((r.item_key, _box4(r.bbox)))
    return out


async def photos_page(
    session: AsyncSession, project_id: uuid.UUID, *, after: int, limit: int
) -> list[StoredPhoto]:
    """A keyset page of every photo of the project (``ix_photos_project_photo``)."""
    rows = await session.execute(
        text(
            'SELECT p.photo_key, p.image_id, p.storage_key FROM photos p '
            "WHERE p.project_id = :project AND p.media_kind = 'photo' AND p.photo_key > :after "
            'ORDER BY p.photo_key LIMIT :n'
        ),
        {'project': project_id, 'after': after, 'n': limit},
    )
    return [StoredPhoto(r.photo_key, to_wire(r.image_id), r.storage_key) for r in rows]


async def photos_in_ledger_states(
    session: AsyncSession,
    project_id: uuid.UUID,
    kind: str,
    states: Sequence[str],
    *,
    after: int,
    limit: int,
    except_reason: str | None = None,
) -> list[StoredPhoto]:
    """A keyset page of the photos whose ledger row of ``kind`` is in ``states``
    (``ix_analysis_ledger_open`` for the states other than ``done``), leaving out the rows that say
    ``except_reason`` when one is given (a row skipped for a stage that was off is not one skipped by a gate)."""
    rows = await session.execute(
        text(
            'SELECT p.photo_key, p.image_id, p.storage_key FROM analysis_ledger l '
            "JOIN photos p ON p.photo_key = l.photo_key AND p.media_kind = 'photo' "
            'WHERE l.project_id = :project AND l.kind = :kind AND l.state = ANY(:states) '
            # no reason to leave out (None) keeps every row: ``reason IS DISTINCT FROM NULL`` is false for a row with no reason
            'AND (l.reason IS DISTINCT FROM :except_reason OR CAST(:except_reason AS text) IS NULL) '
            'AND l.photo_key > :after ORDER BY l.photo_key LIMIT :n'
        ),
        {
            'project': project_id,
            'kind': kind,
            'states': list(states),
            'except_reason': except_reason,
            'after': after,
            'n': limit,
        },
    )
    return [StoredPhoto(r.photo_key, to_wire(r.image_id), r.storage_key) for r in rows]


NOT_RUN_PAGE = text(
    'SELECT p.photo_key, p.image_id, p.storage_key FROM photos p '
    "WHERE p.project_id = :project AND p.media_kind = 'photo' AND p.photo_key > :after "
    'AND NOT EXISTS (SELECT 1 FROM analysis_ledger l WHERE l.photo_key = p.photo_key '
    "AND l.kind = :kind AND NOT (l.state = 'skipped' AND l.reason = :stage_off)) "
    'ORDER BY p.photo_key LIMIT :n'
)


async def photos_not_run(
    session: AsyncSession, project_id: uuid.UUID, kind: str, *, after: int, limit: int
) -> list[StoredPhoto]:
    """A keyset page of the photos the pass ``kind`` has not run on: no ledger row of that kind at all, or one that
    is ``skipped`` for ``stage_off`` (``ix_photos_project_photo`` in photo order, the ledger's primary key
    ``(photo_key, kind)`` for the anti-join)."""
    rows = await session.execute(
        NOT_RUN_PAGE,
        {
            'project': project_id,
            'kind': kind,
            'stage_off': STAGE_OFF_REASON,
            'after': after,
            'n': limit,
        },
    )
    return [StoredPhoto(r.photo_key, to_wire(r.image_id), r.storage_key) for r in rows]


STAGE_OFF_PAGE = text(
    'SELECT p.photo_key, p.image_id, p.storage_key FROM analysis_ledger l '
    "JOIN photos p ON p.photo_key = l.photo_key AND p.media_kind = 'photo' "
    "WHERE l.project_id = :project AND l.kind = :kind AND l.state = 'skipped' "
    'AND l.reason = :stage_off AND l.photo_key > :after ORDER BY l.photo_key LIMIT :n'
)


async def photos_stage_off(
    session: AsyncSession, project_id: uuid.UUID, kind: str, *, after: int, limit: int
) -> list[StoredPhoto]:
    """A keyset page of the photos whose ledger row of ``kind`` is ``skipped`` for ``stage_off`` (the stage was
    left out of the project's processing choice when they were stored); a row skipped for any other reason is not
    selected (``ix_analysis_ledger_open``)."""
    rows = await session.execute(
        STAGE_OFF_PAGE,
        {
            'project': project_id,
            'kind': kind,
            'stage_off': STAGE_OFF_REASON,
            'after': after,
            'n': limit,
        },
    )
    return [StoredPhoto(r.photo_key, to_wire(r.image_id), r.storage_key) for r in rows]


async def photos_of_where(
    session: AsyncSession, project_id: uuid.UUID, where: FilterSql, *, after: int, limit: int
) -> list[StoredPhoto]:
    """A keyset page of the distinct photos holding an item ``where`` selects
    (``ix_item_state_photo_rank`` in photo order)."""
    rows = await session.execute(
        text(
            'SELECT p.photo_key, p.image_id, p.storage_key FROM photos p WHERE p.photo_key IN ('
            'SELECT s.photo_key FROM item_state s WHERE s.project_id = :flt_project '  # nosec B608
            f'AND s.photo_key > :after {_and(where.where)} ORDER BY s.photo_key LIMIT :n'
            ') ORDER BY p.photo_key'
        ),
        {**where.params, 'flt_project': project_id, 'after': after, 'n': limit},
    )
    return [StoredPhoto(r.photo_key, to_wire(r.image_id), r.storage_key) for r in rows]


def _and(where: str) -> str:
    return f'AND {where}' if where else ''


@dataclass(frozen=True)
class RegionCohort:
    """Which items a region requeue selects, in record form.

    ``status`` is the terminal ``item_state.region_status`` to requeue from, or ``None`` for the
    unseeded backfill (no result row yet); ``detectors`` and ``reasons`` select boxes by their
    ``box_state`` detector and rejection reason (both on the same box); ``profile_not`` and
    ``profile_revision_below`` read the profile and revision the region result's analyser names;
    ``parent_classes`` limits an unseeded cohort to the active profile's scope. ``needs_box`` (a
    re-verify) selects only items that still have a box."""

    status: RegionStatus | None
    target: RegionStatus
    detectors: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()
    missing_provenance: bool = False
    profile_not: str | None = None
    profile_revision_below: int | None = None
    parent_classes: tuple[str, ...] = ()
    allow_detected: bool = False


def _box_value(column: str, values: tuple[str, ...], b: Binder) -> str:
    named = [v for v in values if v != NONE_BUCKET]
    parts: list[str] = []
    if named:
        parts.append(f'b.{column} = ANY({b.bind(named, cast="text[]")})')
    if NONE_BUCKET in values:
        parts.append(f'b.{column} IS NULL')
    return '(' + ' OR '.join(parts) + ')'


def _boxes(cohort: RegionCohort, b: Binder) -> list[str]:
    selected = {
        column: values
        for column, values in (('detector', cohort.detectors), ('rejection_reason', cohort.reasons))
        if values
    }
    out: list[str] = []
    if selected:
        inner = ' AND '.join(_box_value(c, v, b) for c, v in selected.items())
        exists = f'EXISTS (SELECT 1 FROM box_state b WHERE b.item_key = s.item_key AND {inner})'  # nosec B608
        if all(NONE_BUCKET in v for v in selected.values()):
            exists = f'({exists} OR NOT EXISTS (SELECT 1 FROM box_state b WHERE b.item_key = s.item_key))'  # nosec B608
        out.append(exists)
    if cohort.target is RegionStatus.PENDING_VERIFICATION:
        out.append('EXISTS (SELECT 1 FROM box_state b WHERE b.item_key = s.item_key)')  # nosec B608
    return out


def _profile(cohort: RegionCohort, b: Binder) -> list[str]:
    stamp = (
        'SELECT 1 FROM item_region_results r JOIN analysers a ON a.analyser_id = r.analyser_id '
        "WHERE r.item_key = s.item_key AND a.kind = 'region_stage'"
    )
    not_it = None
    if cohort.profile_not is not None:
        not_it = f'NOT EXISTS ({stamp} AND a.name = {b.bind(cohort.profile_not)})'  # nosec B608
    if cohort.profile_revision_below is None:
        return [not_it] if not_it else []
    below = (
        f'EXISTS ({stamp} AND CAST(a.version AS integer) < {b.bind(cohort.profile_revision_below)}'  # nosec B608
    )
    if cohort.profile_not is None:
        return [below + ')']
    return [f'({not_it} OR {below} AND a.name = {b.bind(cohort.profile_not)}))']  # nosec B608


def cohort_where(
    cohort: RegionCohort, base: FilterSql, *, include_locked: bool = False
) -> FilterSql:
    """The cohort as conjuncts over ``item_state s`` after the item filter ``base``; a validated
    region set a person or an import set is left out unless ``include_locked`` (the dry run counts
    those as ``locked_skipped``)."""
    b = Binder(prefix='rr')
    parts = [base.where] if base.where else []
    if cohort.status is None:
        parts.append('s.region_status IS NULL')
        if cohort.parent_classes:
            names = b.bind(list(cohort.parent_classes), cast='text[]')
            parts.append(
                '(EXISTS (SELECT 1 FROM project_classes k WHERE k.project_id = s.project_id '  # nosec B608
                f'AND k.class_id = s.class_id AND lower(k.name) = ANY({names})) '
                'OR EXISTS (SELECT 1 FROM detections d WHERE d.item_key = s.item_key '
                f'AND lower(d.proposal_name) = ANY({names})))'
            )
    else:
        parts.append(f's.region_status = {b.bind(cohort.status.value)}')
    if not include_locked:
        parts.append(f'NOT {REGION_SET_LOCKED}')
    if cohort.missing_provenance:
        parts.append(
            'NOT EXISTS (SELECT 1 FROM item_region_results r WHERE r.item_key = s.item_key '  # nosec B608
            'AND cardinality(r.detector_chain) > 0)'
        )
    parts += _boxes(cohort, b) + _profile(cohort, b)
    return FilterSql(' AND '.join(parts), {**base.params, **b.params})


async def count_cohort(
    session: AsyncSession, project_id: uuid.UUID, where: FilterSql
) -> tuple[int, int]:
    """``(items selected, of them with no box at all)`` for the cohort's ``where``."""
    row = (
        await session.execute(
            text(
                'SELECT count(*) AS total, count(*) FILTER (WHERE NOT EXISTS ('  # nosec B608
                'SELECT 1 FROM box_state b WHERE b.item_key = s.item_key '
                'AND b.project_id = :flt_project)) AS no_box '
                f'FROM item_state s WHERE s.project_id = :flt_project {_and(where.where)}'
            ),
            {**where.params, 'flt_project': project_id},
        )
    ).one()
    return int(row.total), int(row.no_box)


async def cohort_breakdown(
    session: AsyncSession, project_id: uuid.UUID, where: FilterSql
) -> list[tuple[str, str, int]]:
    """``(detector, reason, boxes)`` of the cohort's boxes (a box is counted once per item that
    holds it, so the sum can exceed the item count, as the dry run always said)."""
    rows = await session.execute(
        text(
            f"SELECT coalesce(b.detector, '{NONE_BUCKET}') AS detector, "  # nosec B608
            f"coalesce(b.rejection_reason, '{NONE_BUCKET}') AS reason, count(*) AS n "
            'FROM item_state s JOIN box_state b ON b.item_key = s.item_key '
            'AND b.project_id = :flt_project '
            f'WHERE s.project_id = :flt_project {_and(where.where)} GROUP BY 1, 2 ORDER BY 1, 2'
        ),
        {**where.params, 'flt_project': project_id},
    )
    return [(r.detector, r.reason, int(r.n)) for r in rows]


async def cohort_keys_page(
    session: AsyncSession, project_id: uuid.UUID, where: FilterSql, *, after: int, limit: int
) -> list[int]:
    """A keyset page of the cohort's item keys (the primary key of ``item_state``)."""
    rows = await session.execute(
        text(
            'SELECT s.item_key FROM item_state s WHERE s.project_id = :flt_project '  # nosec B608
            f'AND s.item_key > :after {_and(where.where)} ORDER BY s.item_key LIMIT :n'
        ),
        {**where.params, 'flt_project': project_id, 'after': after, 'n': limit},
    )
    return [int(r.item_key) for r in rows]


async def region_state_of_items(
    session: AsyncSession, item_keys: Sequence[int]
) -> dict[int, tuple[str | None, bool]]:
    """Each item's ``region_status`` and whether its region set is locked (a person or an import
    validated it), by the primary key of ``item_state``."""
    if not item_keys:
        return {}
    rows = await session.execute(
        text(
            f'SELECT s.item_key, s.region_status, {REGION_SET_LOCKED} AS locked '  # nosec B608
            'FROM item_state s WHERE s.item_key = ANY(:keys)'
        ).bindparams(_KEYS),
        {'keys': sorted(set(item_keys))},
    )
    return {int(r.item_key): (r.region_status, bool(r.locked)) for r in rows}


@dataclass(frozen=True)
class ItemBoxes:
    """One item of a photo with its folded boxes, as the ``embed`` scope reads it."""

    item_key: int
    crop_id: str
    photo_key: int
    bbox: tuple[float, ...]
    boxes: tuple[dict[str, Any], ...]
    """Each box as ``box_id``, ``bbox_norm``, ``state`` (``box_state`` by item)."""


async def items_with_boxes(session: AsyncSession, photo_keys: Sequence[int]) -> list[ItemBoxes]:
    """The items of the photos with their boxes, two statements for any number of photos
    (``ix_item_state_photo_rank``, then ``uq_box_state_item_box`` by item)."""
    if not photo_keys:
        return []
    items = (
        await session.execute(
            text(
                'SELECT s.item_key, s.crop_id, s.photo_key, s.bbox FROM item_state s '
                'WHERE s.photo_key = ANY(:keys) ORDER BY s.photo_key, s.rank, s.crop_id'
            ).bindparams(_KEYS),
            {'keys': sorted(set(photo_keys))},
        )
    ).all()
    boxes: dict[int, list[dict[str, Any]]] = {}
    if items:
        rows = await session.execute(
            text(
                'SELECT bs.item_key, bs.box_id, bs.bbox, bs.state FROM box_state bs '
                'WHERE bs.item_key = ANY(:keys) ORDER BY bs.item_key, bs.box_id'
            ).bindparams(_KEYS),
            {'keys': [r.item_key for r in items]},
        )
        for r in rows:
            boxes.setdefault(r.item_key, []).append(
                {'box_id': r.box_id, 'bbox_norm': [float(v) for v in r.bbox], 'state': r.state}
            )
    return [
        ItemBoxes(
            r.item_key,
            to_wire(r.crop_id),
            r.photo_key,
            _box4(r.bbox),
            tuple(boxes.get(r.item_key, ())),
        )
        for r in items
    ]


async def keys_with_vector(session: AsyncSession, table: str, keys: Sequence[int]) -> set[int]:
    """The subjects among ``keys`` that have a vector in ``table`` (a validated vector table name, its
    primary key)."""
    if not keys:
        return set()
    rows = await session.execute(
        text(
            f'SELECT subject_key FROM {table} WHERE subject_key = ANY(:keys)'  # nosec B608  validated name
        ).bindparams(_KEYS),
        {'keys': sorted(set(keys))},
    )
    return {int(r.subject_key) for r in rows}


async def box_ids_with_current_vector(
    session: AsyncSession, table: str, item_keys: Sequence[int]
) -> dict[int, set[str]]:
    """Per item, the box ids whose vector in the box table stands at the item's region revision (the
    rule of ``box_revisions_sql``): the boxes an only-missing embed leaves alone."""
    out: dict[int, set[str]] = {}
    if not item_keys:
        return out
    rows = await session.execute(
        text(
            'SELECT bs.item_key, bs.box_id FROM box_state bs '  # nosec B608  validated name
            'JOIN item_state s ON s.item_key = bs.item_key '
            f'JOIN {table} v ON v.subject_key = bs.box_key AND v.input_rev = s.region_revision '
            'WHERE bs.item_key = ANY(:keys)'
        ).bindparams(_KEYS),
        {'keys': sorted(set(item_keys))},
    )
    for r in rows:
        out.setdefault(int(r.item_key), set()).add(r.box_id)
    return out


@dataclass(frozen=True)
class PhotoItem:
    """An item of a photo as an open-vocabulary pass reads it: its box, the class name it shows (the
    registry's, else the detector's proposal), whether the lock rule holds, the box its detector
    gave it, and, when only a run of the named set holds it up, that run's prompt."""

    crop_id: str
    bbox: tuple[float, float, float, float]
    class_name: str | None
    locked: bool
    detector_bbox: tuple[float, float, float, float] | None
    own_prompt: str | None


_ITEMS_OF_PHOTO = (
    'SELECT s.crop_id, s.bbox, coalesce(k.name_key, lower(prop.proposal_name)) AS class_name, '  # nosec B608
    f'{ITEM_LOCKED} AS locked, det.bbox AS detector_bbox, '
    'CASE WHEN NOT EXISTS (SELECT 1 FROM detections o JOIN analysers oa ON oa.analyser_id = o.analyser_id '
    "WHERE o.item_key = s.item_key AND oa.kind <> 'open_vocab') THEN ov.prompt END AS own_prompt "
    'FROM item_state s '
    'LEFT JOIN project_classes k ON k.project_id = s.project_id AND k.class_id = s.class_id '
    'LEFT JOIN LATERAL (SELECT d.proposal_name FROM detections d WHERE d.item_key = s.item_key '
    'AND d.proposal_name IS NOT NULL ORDER BY d.detection_key LIMIT 1) prop ON true '
    'LEFT JOIN LATERAL (SELECT d.bbox FROM detections d JOIN analysers a ON a.analyser_id = d.analyser_id '
    "WHERE d.item_key = s.item_key AND a.kind = 'detector' ORDER BY d.detection_key DESC LIMIT 1) det ON true "
    'LEFT JOIN LATERAL (SELECT d.prompt FROM detections d JOIN analysers a ON a.analyser_id = d.analyser_id '
    "WHERE d.item_key = s.item_key AND a.kind = 'open_vocab' AND a.name = :set LIMIT 1) ov ON true "
    'WHERE s.photo_key = :photo ORDER BY s.rank, s.crop_id'
)


def _box4(values: Sequence[float]) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = (float(v) for v in values)
    return x0, y0, x1, y1


async def photo_items(session: AsyncSession, photo_key: int, set_name: str) -> list[PhotoItem]:
    """The items of one photo for an open-vocabulary pass of the set ``set_name`` (the photo's items
    by ``ix_item_state_photo_rank``, each item's detections by ``uq_detections_item_analyser``)."""
    rows = await session.execute(text(_ITEMS_OF_PHOTO), {'photo': photo_key, 'set': set_name})
    return [
        PhotoItem(
            to_wire(r.crop_id),
            _box4(r.bbox),
            r.class_name,
            bool(r.locked),
            None if r.detector_bbox is None else _box4(r.detector_bbox),
            r.own_prompt,
        )
        for r in rows
    ]


_VLM_ELIGIBLE = (
    f'(s.class_source = ANY(:vlm_sources) AND NOT {CLASS_LOCKED} AND EXISTS ('  # nosec B608  fixed fragments
    "SELECT 1 FROM class_opinions o WHERE o.item_key = s.item_key AND o.source = 'vlm'))"
)


def _vlm_params(
    project_id: uuid.UUID, where: FilterSql, sources: Sequence[str]
) -> dict[str, object]:
    return {**where.params, 'flt_project': project_id, 'vlm_sources': sorted(sources)}


async def vlm_counts(
    session: AsyncSession, project_id: uuid.UUID, where: FilterSql, sources: Sequence[str]
) -> tuple[int, int, int]:
    """``(selected, class-locked, eligible)`` of the items ``where`` selects (``sources`` are the class sources a VLM reply writes), in one statement: an
    eligible item has a class a VLM reply decided, no person or holdout lock on it, and a VLM
    opinion row to clear."""
    row = (
        await session.execute(
            text(
                f'SELECT count(*) AS total, count(*) FILTER (WHERE {CLASS_LOCKED}) AS locked, '  # nosec B608
                f'count(*) FILTER (WHERE {_VLM_ELIGIBLE}) AS eligible '
                f'FROM item_state s WHERE s.project_id = :flt_project {_and(where.where)}'
            ),
            _vlm_params(project_id, where, sources),
        )
    ).one()
    return int(row.total), int(row.locked), int(row.eligible)


async def vlm_eligible_page(
    session: AsyncSession,
    project_id: uuid.UUID,
    where: FilterSql,
    sources: Sequence[str],
    *,
    after: int,
    limit: int,
) -> list[int]:
    """A keyset page of the eligible item keys (the primary key of ``item_state``)."""
    rows = await session.execute(
        text(
            f'SELECT s.item_key FROM item_state s WHERE s.project_id = :flt_project '  # nosec B608
            f'AND s.item_key > :after AND {_VLM_ELIGIBLE} {_and(where.where)} '
            'ORDER BY s.item_key LIMIT :n'
        ),
        {**_vlm_params(project_id, where, sources), 'after': after, 'n': limit},
    )
    return [int(r.item_key) for r in rows]


__all__ = [
    'NONE_BUCKET',
    'ItemBoxes',
    'PhotoItem',
    'RegionCohort',
    'StoredPhoto',
    'box_ids_with_current_vector',
    'cohort_breakdown',
    'cohort_keys_page',
    'cohort_where',
    'count_cohort',
    'items_with_boxes',
    'keys_with_vector',
    'photo_items',
    'photos_by_image_ids',
    'photos_in_ledger_states',
    'photos_not_run',
    'photos_of_items',
    'photos_of_where',
    'photos_page',
    'region_state_of_items',
    'vlm_counts',
    'vlm_eligible_page',
]
