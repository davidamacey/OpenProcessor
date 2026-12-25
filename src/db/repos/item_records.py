"""Items as the wire serves them: every family of an item read for a page by set (15b P2).

``load_item_records(session, item_keys)`` runs one statement per family, each ``WHERE item_key =
ANY(:keys)``, and returns one :class:`ItemRecord` per key in the order of ``item_keys``. The state
row is joined to ``items``, ``photos`` and the class registry, so a record carries the class name
and the photo's public id and never a storage path. The provenance the wire names (analyser names,
the class claim, the cluster) is read for the page by :mod:`src.db.repos.item_provenance`.

The session is already inside ``project_tx`` (row-level security adds the project). Nothing is
written or committed.
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING, Any

from sqlalchemy import and_, any_, column, literal, literal_column, null, select, table
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.types import BigInteger

from src.config.plate_text import effective_mode
from src.db.models.boxes import BoxText, TextLine
from src.db.models.item_state import BoxStateRow, ItemStateRow
from src.db.models.items import ClassOpinion, Detection, ItemNote, ItemRegionResult
from src.db.models.photos import PhotoCapture
from src.db.models.scores import AssistAnswer, ItemProjection, ItemScore, ProbePrediction
from src.db.queries.item_filter.review import PROBE_DISAGREES
from src.db.repos.claims import combine_origin_claims_statement
from src.db.repos.item_provenance import ItemProvenance, read_provenance
from src.db.repos.near_dup import item_groups
from src.db.repos.photo_provenance import item_wire_provenance_statement
from src.db.repos.privacy_policies import read_policy
from src.domain.derived_keys import cache_key
from src.domain.item_origin import CombineClaim, CombineSource, ItemOrigin, item_origin


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Iterable, Sequence

    from _typeshed import DataclassInstance
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config.plate_text import PlateTextMode
    from src.db.repos.near_dup import PhotoGroup


@dataclass(frozen=True)
class ItemStateRecord:
    """Every ``item_state`` column of the ``0011`` schema, as the fold wrote it."""

    photo_key: int
    crop_id: uuid.UUID
    bbox: list[float]
    area: float
    rank: int
    geometry_source: str
    geometry_revision: int
    class_id: int | None
    class_source: str | None
    label_source: str | None
    class_validated: bool
    class_unresolved: bool
    class_labeled_at: dt.datetime | None
    class_confidence: float | None
    class_claim_id: int | None
    class_op_id: uuid.UUID | None
    class_opinion_source: str | None
    vlm_suggestion_dismissed: bool
    needs_new_class: bool
    probe_dismissed_class: str | None
    excluded: bool
    excluded_reason: str | None
    excluded_at: dt.datetime | None
    holdout: bool
    review_dismissed_at: dt.datetime | None
    audit_sample: bool
    audit_outcome: str | None
    combine_conflict: bool
    import_ids: list[uuid.UUID] | None
    region_status: str | None
    region_validated: bool
    region_verifier: str | None
    region_label_source: str | None
    region_count: int
    region_rejected_count: int
    region_max_score: float | None
    region_revision: int
    region_set_complete: bool | None
    region_seen_seq: int
    geometry_pinned: bool
    moved_partition_id: uuid.UUID | None
    moved_cluster_uid: uuid.UUID | None
    created_at: dt.datetime
    updated_at: dt.datetime
    detector_class_name: str | None
    detector_confidence: float | None
    detector_analyser_id: int | None
    vlm_confidence: str | None
    vlm_class_empty: bool


@dataclass(frozen=True)
class DetectionRecord:
    analyser_id: int
    bbox: list[float]
    class_name: str | None
    class_id: int | None
    confidence: float | None
    proposal_name: str | None
    blur_lap_var: float | None
    blur_lap_ratio: float | None
    blur_full_var: float | None
    prompt: str | None
    mask_polygon: list[float] | None
    keypoints: list[float] | None
    import_id: uuid.UUID | None
    exposure_dark: float | None = None
    exposure_bright: float | None = None
    obb: list[float] | None = None


@dataclass(frozen=True)
class OpinionRecord:
    source: str
    analyser_id: int
    class_name: str | None
    class_id_hint: int | None
    outcome: str
    confidence: float | None
    confidence_cat: str | None
    raw_label: str | None
    raw_label_conf: float | None
    raw_class: str | None
    proposed_class: str | None
    empty_reason: str | None
    via: str | None
    op_id: uuid.UUID | None
    import_id: uuid.UUID | None
    created_at: dt.datetime


@dataclass(frozen=True)
class RegionResultRecord:
    analyser_id: int
    status: str
    reason: str | None
    verified: bool | None
    verified_at: dt.datetime | None
    verifier: str | None
    verifier_version: str | None
    auto_confirmed: bool | None
    visible: bool | None
    skip_verify: bool | None
    gate_skip: str | None
    detector_chain: list[str]
    set_complete: bool | None
    detected_at: dt.datetime


@dataclass(frozen=True)
class BoxTextRecord:
    reader: str
    analyser_id: int
    text: str | None
    text_raw: str | None
    text_frame: str | None
    invalid: str | None
    confidence: float | None
    conf_char_min: float | None
    jurisdiction: str | None
    jurisdiction_conf: float | None


@dataclass(frozen=True)
class BoxRecord:
    """One live box (``box_state``) with the readings of its text (``box_texts``)."""

    box_id: str
    box_key: int | None
    bbox: list[float]
    state: str
    score: float | None
    detector: str | None
    detector_version: str | None
    source: str | None
    bbox_correct: bool | None
    confidence: str | None
    rejection_reason: str | None
    text: str | None
    text_source: str | None
    text_choice: str | None
    text_disagreement: bool | None
    text_fold: str | None
    ordinal: int
    detected_at: dt.datetime | None
    text_frame: str | None = None
    text_tier: str | None = None
    text_reader: str | None = None
    text_reader_version: str | None = None
    text_conf_char_min: float | None = None
    text_frames: int | None = None
    text_frames_agree: int | None = None
    text_vote_id: uuid.UUID | None = None
    texts: tuple[BoxTextRecord, ...] = ()


@dataclass(frozen=True)
class ProbeRecord:
    analyser_id: int
    class_name: str | None
    class_id_hint: int | None
    entropy: float | None
    confidence: float | None
    margin: float | None
    scored_at: dt.datetime
    disagrees: bool
    """:data:`~src.db.queries.item_filter.review.PROBE_DISAGREES`: the database compares the
    probe's class with the item's."""


@dataclass(frozen=True)
class ScoreRecord:
    kind: str
    analyser_id: int
    score: float
    scored_at: dt.datetime


@dataclass(frozen=True)
class ProjectionRecord:
    analyser_id: int
    x: float
    y: float


@dataclass(frozen=True)
class AssistRecord:
    analyser_id: int
    run_id: uuid.UUID
    run_created_at: dt.datetime
    class_name: str | None
    class_confidence: str | None
    attributes: Any
    box_attributes: Any


@dataclass(frozen=True)
class NoteRecord:
    kind: str
    analyser_id: int
    import_id: uuid.UUID | None
    body: Any
    created_at: dt.datetime


@dataclass(frozen=True)
class TextLineRecord:
    analyser_id: int
    seq: int
    text: str
    text_raw: str | None
    box_norm: list[float]
    polygon: list[float] | None
    det_score: float | None
    rec_score: float | None
    rel_height: float | None
    language: str | None


@dataclass(frozen=True)
class CaptureRecord:
    analyser_id: int
    taken_local: dt.datetime | None
    taken_utc: dt.datetime | None
    offset_minutes: int | None
    time_source: str | None
    offset_source: str | None
    time_precision: str | None
    camera_make: str | None
    camera_model: str | None
    lens_model: str | None
    focal_length_mm: float | None
    focal_length_35mm: float | None
    orientation: int | None
    exif_status: str
    has_location: bool


@dataclass(frozen=True)
class ItemRecord:
    """One item with every family the wire serves. The wire serves ``crop_id`` and ``image_id``;
    ``item_key`` and ``photo_key`` stay inside."""

    item_key: int
    crop_id: uuid.UUID
    photo_key: int
    image_id: uuid.UUID
    cache_key: str
    """The content cache key of the item's photo (``c=`` of the urls of its crops)."""
    photo_source: str | None
    class_name: str | None
    state: ItemStateRecord
    detections: tuple[DetectionRecord, ...] = ()
    opinions: tuple[OpinionRecord, ...] = ()
    region_result: RegionResultRecord | None = None
    boxes: tuple[BoxRecord, ...] = ()
    probe: ProbeRecord | None = None
    scores: tuple[ScoreRecord, ...] = ()
    projection: ProjectionRecord | None = None
    assist: AssistRecord | None = None
    notes: tuple[NoteRecord, ...] = ()
    text_lines: tuple[TextLineRecord, ...] = ()
    capture: CaptureRecord | None = None
    near_dup: PhotoGroup | None = None
    """The item's dedup group in the current item run (:func:`near_dup.item_groups`)."""
    dataset_split: str | None = None
    """The split the photo's first import row that names one gave it."""
    on_negative_frame: bool = False
    """Some import or combine row of the photo says the frame was reviewed as a negative."""
    origin: ItemOrigin | None = None
    """Where a combine copied the item from and the conflicts and merges it holds; ``None`` for an
    item no combine touched."""
    provenance: ItemProvenance = field(default_factory=ItemProvenance)
    """The analysers, class claim, flag note, audit draw and serving cluster the wire names
    (:mod:`src.db.repos.item_provenance`)."""
    text_mode: PlateTextMode = 'off'
    """The effective mode of plate text in the item's project, read with the record: ``off``
    until it is read, so a record built by hand never serves a reading by default."""


_STATE_COLUMNS = tuple(f.name for f in fields(ItemStateRecord))
_S = table(
    'item_state', column('item_key'), column('project_id'), *map(column, _STATE_COLUMNS)
).alias('s')
_P = table(
    'photos',
    column('photo_key'),
    column('image_id'),
    column('content_sha256'),
    column('imohash'),
    column('source'),
).alias('p')
_C = table('project_classes', column('project_id'), column('class_id'), column('name')).alias('c')
_STATE_SELECT = select(
    _S.c.item_key,
    _S.c.project_id,
    _S.c.crop_id.label('item_crop_id'),
    _P.c.image_id,
    _P.c.content_sha256,
    _P.c.imohash,
    _P.c.source.label('photo_source'),
    _C.c.name.label('class_name'),
    *[_S.c[name] for name in _STATE_COLUMNS if name != 'crop_id'],
).select_from(
    _S.join(_P, _P.c.photo_key == _S.c.photo_key).outerjoin(
        _C, and_(_C.c.project_id == _S.c.project_id, _C.c.class_id == _S.c.class_id)
    )
)


def _any(column: Any, keys: Sequence[int]) -> Any:
    return column == any_(literal(list(keys), ARRAY(BigInteger)))


def _family(model: type[Any], record: type[Any], *, skip: Iterable[str] = ()) -> Any:
    """``SELECT item_key, <the record's columns> FROM <model>``."""
    skipped = set(skip)
    return select(
        model.item_key,
        *[getattr(model, f.name) for f in fields(record) if f.name not in skipped],
    )


def _build[T: DataclassInstance](record: type[T], row: dict[str, Any], **extra: Any) -> T:
    values = {f.name: row[f.name] for f in fields(record) if f.name not in extra}
    return record(**values, **extra)


async def _rows(session: AsyncSession, statement: Any) -> list[dict[str, Any]]:
    return [dict(r._mapping) for r in await session.execute(statement)]


def _grouped(
    rows: Iterable[dict[str, Any]], key: str = 'item_key'
) -> dict[int, list[dict[str, Any]]]:
    out: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        out[row[key]].append(row)
    return out


async def _boxes(session: AsyncSession, keys: Sequence[int]) -> dict[int, tuple[BoxRecord, ...]]:
    states = await _rows(
        session,
        _family(BoxStateRow, BoxRecord, skip=['texts'])
        .where(_any(BoxStateRow.item_key, keys))
        .order_by(BoxStateRow.item_key, BoxStateRow.ordinal, BoxStateRow.box_id),
    )
    box_keys = [r['box_key'] for r in states if r['box_key'] is not None]
    readings = (
        _grouped(
            await _rows(
                session,
                select(BoxText.box_key, *[getattr(BoxText, f.name) for f in fields(BoxTextRecord)])
                .where(_any(BoxText.box_key, box_keys))
                .order_by(BoxText.box_key, BoxText.reader),
            ),
            'box_key',
        )
        if box_keys
        else {}
    )
    out: dict[int, list[BoxRecord]] = defaultdict(list)
    for row in states:
        texts = tuple(_build(BoxTextRecord, t) for t in readings.get(row['box_key'], ()))
        out[row['item_key']].append(_build(BoxRecord, row, texts=texts))
    return {k: tuple(v) for k, v in out.items()}


async def _captures(session: AsyncSession, photo_keys: Sequence[int]) -> dict[int, CaptureRecord]:
    rows = await _rows(
        session,
        select(
            PhotoCapture.photo_key, *[getattr(PhotoCapture, f.name) for f in fields(CaptureRecord)]
        ).where(_any(PhotoCapture.photo_key, photo_keys)),
    )
    return {r['photo_key']: _build(CaptureRecord, r) for r in rows}


@dataclass
class _PhotoSources:
    """What a photo's provenance rows say: the first dataset split that names one, whether any row
    says negative (the same meaning the item filter and the image detail give the two), and the
    combine rows in order."""

    split: str | None = None
    negative: bool = False
    combine: list[CombineSource] | None = None


async def _sources(session: AsyncSession, photo_keys: Sequence[int]) -> dict[int, _PhotoSources]:
    out: dict[int, _PhotoSources] = defaultdict(_PhotoSources)
    for row in await _rows(session, item_wire_provenance_statement(photo_keys)):
        found = out[row['photo_key']]
        found.split = found.split or row['dataset_split']
        found.negative = found.negative or row['label_state'] == 'negative'
        if row['kind'] == 'combine':
            found.combine = [
                *(found.combine or ()),
                CombineSource(
                    row['origin_project_slug'],
                    row['origin_image_id'],
                    row['dataset_split'],
                    row['origin_t_s'],
                ),
            ]
    return out


async def _combine_claims(
    session: AsyncSession, photo_keys: Sequence[int]
) -> dict[tuple[int, uuid.UUID], list[CombineClaim]]:
    out: dict[tuple[int, uuid.UUID], list[CombineClaim]] = defaultdict(list)
    for row in await _rows(session, combine_origin_claims_statement(photo_keys)):
        out[row['photo_key'], row['subject_crop_id']].append(
            CombineClaim(row['kind'], row['actor'], row['payload'], row['withdrawn'])
        )
    return out


def _state_of(row: dict[str, Any]) -> ItemStateRecord:
    return _build(ItemStateRecord, row, crop_id=row['item_crop_id'])


@dataclass(frozen=True)
class _Families:
    """Rows of every family, grouped by item key (by photo key for the capture)."""

    detections: dict[int, list[dict[str, Any]]]
    opinions: dict[int, list[dict[str, Any]]]
    regions: dict[int, dict[str, Any]]
    boxes: dict[int, tuple[BoxRecord, ...]]
    probes: dict[int, dict[str, Any]]
    scores: dict[int, list[dict[str, Any]]]
    projections: dict[int, dict[str, Any]]
    assists: dict[int, dict[str, Any]]
    notes: dict[int, list[dict[str, Any]]]
    lines: dict[int, list[dict[str, Any]]]
    captures: dict[int, CaptureRecord]


def _one_each(rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    return {r['item_key']: r for r in rows}


async def _load_families(
    session: AsyncSession, keys: Sequence[int], photo_keys: Sequence[int], *, with_masks: bool
) -> _Families:
    outlines = ['mask_polygon', 'keypoints', 'obb']
    detection = _family(Detection, DetectionRecord, skip=outlines).add_columns(
        Detection.mask_polygon if with_masks else null().label('mask_polygon'),
        Detection.keypoints if with_masks else null().label('keypoints'),
        Detection.obb if with_masks else null().label('obb'),
    )

    def many(model: Any, record: type[Any], *order: Any) -> Any:
        return (
            _family(model, record)
            .where(_any(model.item_key, keys))
            .order_by(model.item_key, *order)
        )

    def one(model: Any, record: type[Any]) -> Any:
        return _family(model, record).where(_any(model.item_key, keys))

    return _Families(
        detections=_grouped(
            await _rows(
                session,
                detection.where(_any(Detection.item_key, keys)).order_by(
                    Detection.item_key, Detection.analyser_id
                ),
            )
        ),
        opinions=_grouped(
            await _rows(session, many(ClassOpinion, OpinionRecord, ClassOpinion.source))
        ),
        regions=_one_each(await _rows(session, one(ItemRegionResult, RegionResultRecord))),
        boxes=await _boxes(session, keys),
        probes=_one_each(await _rows(session, _probes(keys))),
        scores=_grouped(await _rows(session, many(ItemScore, ScoreRecord, ItemScore.kind))),
        projections=_one_each(await _rows(session, one(ItemProjection, ProjectionRecord))),
        assists=_one_each(await _rows(session, one(AssistAnswer, AssistRecord))),
        notes=_grouped(await _rows(session, many(ItemNote, NoteRecord, ItemNote.note_key))),
        lines=_grouped(await _rows(session, many(TextLine, TextLineRecord, TextLine.seq))),
        captures=await _captures(session, photo_keys),
    )


def _probes(keys: Sequence[int]) -> Any:
    """The items' probe rows, each with the database's answer on whether it disagrees."""
    s = ItemStateRow.__table__.alias('s')  # the name the fragment reads item_state by
    return (
        _family(ProbePrediction, ProbeRecord, skip=['disagrees'])
        .add_columns(literal_column(PROBE_DISAGREES).label('disagrees'))
        .join(s, s.c.item_key == ProbePrediction.item_key)
        .where(_any(ProbePrediction.item_key, keys))
    )


def _optional[T: DataclassInstance](record: type[T], row: dict[str, Any] | None) -> T | None:
    return None if row is None else _build(record, row)


def _record(
    state: dict[str, Any],
    fam: _Families,
    groups: dict[int, PhotoGroup],
    sources: dict[int, _PhotoSources],
    combined: dict[tuple[int, uuid.UUID], list[CombineClaim]],
) -> ItemRecord:
    key = state['item_key']
    source = sources.get(state['photo_key'], _PhotoSources())
    detections = (_build(DetectionRecord, r) for r in fam.detections.get(key, ()))
    region = fam.regions.get(key)
    return ItemRecord(
        item_key=key,
        crop_id=state['item_crop_id'],
        photo_key=state['photo_key'],
        image_id=state['image_id'],
        cache_key=cache_key(state['content_sha256'], state['imohash']),
        photo_source=state['photo_source'],
        class_name=state['class_name'],
        state=_state_of(state),
        detections=tuple(detections),
        opinions=tuple(_build(OpinionRecord, r) for r in fam.opinions.get(key, ())),
        region_result=None
        if region is None
        else _build(
            RegionResultRecord, region, detector_chain=list(region['detector_chain'] or ())
        ),
        boxes=fam.boxes.get(key, ()),
        probe=_optional(ProbeRecord, fam.probes.get(key)),
        scores=tuple(_build(ScoreRecord, r) for r in fam.scores.get(key, ())),
        projection=_optional(ProjectionRecord, fam.projections.get(key)),
        assist=_optional(AssistRecord, fam.assists.get(key)),
        notes=tuple(_build(NoteRecord, r) for r in fam.notes.get(key, ())),
        text_lines=tuple(_build(TextLineRecord, r) for r in fam.lines.get(key, ())),
        capture=fam.captures.get(state['photo_key']),
        near_dup=groups.get(key),
        dataset_split=source.split,
        on_negative_frame=source.negative,
        origin=item_origin(
            source.combine or (), combined.get((state['photo_key'], state['item_crop_id']), ())
        ),
    )


async def load_item_records(
    session: AsyncSession, item_keys: Sequence[int], *, with_masks: bool = False
) -> list[ItemRecord]:
    """One record per key of ``item_keys`` that exists, in the order given; a key with no state row
    (deleted since the page was read) is left out. ``with_masks`` reads the detections' outline
    polygons and key points, the heavy shapes a list never serves."""
    keys = list(dict.fromkeys(item_keys))
    if not keys:
        return []
    states = {
        r['item_key']: r
        for r in await _rows(session, _STATE_SELECT.where(_any(_S.c.item_key, keys)))
    }
    photo_keys = sorted({r['photo_key'] for r in states.values()})
    fam = await _load_families(session, list(states), photo_keys, with_masks=with_masks)
    # One project per session (row-level security); an empty page read nothing above.
    groups: dict[int, PhotoGroup] = {}
    for project in {r['project_id'] for r in states.values()}:
        groups.update(await item_groups(session, project, list(states)))
    sources = await _sources(session, photo_keys)
    combined = await _combine_claims(session, photo_keys)
    records = [
        _record(states[key], fam, groups, sources, combined) for key in keys if key in states
    ]
    provenance: dict[int, ItemProvenance] = {}
    modes: dict[uuid.UUID, PlateTextMode] = {}
    for project in {r['project_id'] for r in states.values()}:
        mine = [r for r in records if states[r.item_key]['project_id'] == project]
        provenance.update(await read_provenance(session, project, mine))
        policy = await read_policy(session, project)
        modes[project] = effective_mode(None if policy is None else policy.plate_mode)
    return [
        replace(
            r,
            provenance=provenance[r.item_key],
            text_mode=modes[states[r.item_key]['project_id']],
        )
        for r in records
    ]
