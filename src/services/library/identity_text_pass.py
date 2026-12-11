"""The library's plate pass, one page of photos at a time (``library_identity_text``, plan 2.2).

Two analysers, two ledger kinds, so a changed reader re-reads the stored boxes without finding them again:

* ``identity_text_boxes``: a photo with a vehicle is searched for plates by the plate detector (the engine's
  ``region`` branch, one call per photo) on the whole photo, letterboxed to the detector's input as research run
  R-DET measured it, and on a cut of each vehicle at least :data:`IDENTITY_TEXT_VEHICLE_MIN_PX` long. A whole-photo
  find that repeats a cut's find is dropped; the others go to the smallest vehicle holding most of them. At most
  :data:`BOXES_PER_VEHICLE` boxes per vehicle are stored as accepted machine boxes of the vehicle's item
  (``region_boxes``, no text); a plate in no vehicle is counted (a stored plate hangs on a vehicle item). A photo
  with no vehicle is settled with nothing found, without an engine call.
* ``identity_text_read``: the stored plate boxes at least :data:`IDENTITY_TEXT_READ_MIN_PX` high are read by both
  readers (the pair read the workspace's re-read uses, :func:`~src.services.curation.region_text_reread.read_item`)
  and the readings stored through ``apply``. A photo whose stored plates are all under that floor settles as
  ``below_read_floor`` (found, too small to read), one with no plate box left to read as ``no_plate``.

A photo settles as ``done`` with a reason (``no_vehicle``, ``no_plate``) rather than ``skipped``: the work list
(:func:`~src.db.repos.analysers.photos_needing`) lists every row that is not ``done``, so a skipped photo would be
offered again by every run. A photo whose file is gone is ``failed`` and offered again.

No transaction is open across an engine call. A page's writes are one transaction. An engine that is down raises
(the caller's job retries): finishing with nothing found would be a fail-open. A box a person rejected or typed on
is never recreated or replaced: the person's claim stays above a machine box and the typed readings are not read
(:mod:`src.db.repos.library_text_box_reads`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final

from src.config.library_identity_text import (
    BOXES_PER_VEHICLE,
    BOXES_READ_PER_PHOTO,
    IDENTITY_TEXT_DUPLICATE_IOU,
    IDENTITY_TEXT_IN_VEHICLE_MIN,
    IDENTITY_TEXT_READ_MIN_PX,
    IDENTITY_TEXT_VEHICLE_MIN_PX,
    LIBRARY_PLATE_PROFILE,
    VEHICLE_CLASSES,
    VEHICLES_PER_PHOTO,
)
from src.config.region_source import CANDIDATE_DETECTOR
from src.db.repos.analysers import (
    LedgerEntry,
    forget_ledger,
    get_or_create_analyser,
    photos_needing,
    record_ledger,
)
from src.db.repos.library_text_box_reads import Vehicle, text_boxes_of_photos, vehicles_of_photos
from src.db.repos.region_results import NewBox, RegionItemResult, prepare_region_write
from src.domain.box_overlap import iou
from src.services.curation.engine_detect import photo_file_for_key
from src.services.curation.region_text_reread import read_item, write_reads
from src.services.detection.cascade_detect.region_detector import RegionDetector
from src.services.detection.cascade_detect.sanity import crop_norm_to_source_norm
from src.services.detection.region_text_read import model_installed
from src.services.record.apply import apply
from src.services.record.context import fold_context


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config import DetectionProfile
    from src.db.repos.library_text_box_reads import PlatePhoto
    from src.db.repos.region_text_reread import Box4
    from src.services.detection.cascade_detect.candidate import RegionCandidate
    from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer
    from src.services.detection.region_text_rules import RegionTextRules
    from src.tasks.runtime.context import JobContext

BOXES_KIND: Final = 'identity_text_boxes'
READ_KIND: Final = 'identity_text_read'
READ_ANALYSER: Final = 'identity_text_read'
NO_VEHICLE: Final = 'no_vehicle'
NO_PLATE: Final = 'no_plate'
FILE_MISSING: Final = 'file_missing'
OUTSIDE_VEHICLE: Final = 'outside_vehicle'
BELOW_READ_FLOOR: Final = 'below_read_floor'
WHOLE_PHOTO: Final = (0.0, 0.0, 1.0, 1.0)
"""The whole photo as a region of the engine call: the detector letterboxes it to its input size."""

OWN_COUNTS: Final = (
    'photos',
    'vehicles',
    'boxes_found',
    'no_vehicle',
    'no_plate',
    'file_missing',
    'outside_vehicle',
    'boxes_asked',
    'below_read_floor',
)


@dataclass(frozen=True)
class Plan:
    """What one delivery of the job runs under."""

    profile: DetectionProfile
    rules: RegionTextRules
    boxes_analyser: int
    read_analyser: int


def boxes_params(profile: DetectionProfile) -> dict[str, Any]:
    """The parameters of the box analyser: the detector's serving numbers and the pass's bounds. A changed
    one is another analyser, so every photo is searched again."""
    return {
        'input_size': profile.input_size,
        'confidence_floor': profile.confidence_floor,
        'letterbox_fill': list(profile.letterbox_fill),
        'vehicle_min_px': IDENTITY_TEXT_VEHICLE_MIN_PX,
        'vehicle_classes': list(VEHICLE_CLASSES),
        'vehicles_per_photo': VEHICLES_PER_PHOTO,
        'boxes_per_vehicle': BOXES_PER_VEHICLE,
        'whole_photo': True,
        'duplicate_iou': IDENTITY_TEXT_DUPLICATE_IOU,
        'in_vehicle_min': IDENTITY_TEXT_IN_VEHICLE_MIN,
    }


def read_params(profile: DetectionProfile, *, line_reader_installed: bool) -> dict[str, Any]:
    """The parameters of the reading analyser: the reader set (the plate reader counts only while it is
    installed), the text rules and the pass's floor. A new reader, an installed or removed one, or another text
    rule re-reads the stored boxes and nothing else."""
    line = [profile.text_line_reader_model, profile.text_line_reader_version]
    return {
        'read_min_px': IDENTITY_TEXT_READ_MIN_PX,
        'boxes_per_photo': BOXES_READ_PER_PHOTO,
        'readers': {
            'line': line if line_reader_installed else None,
            'ocr': [profile.ocr_rec_model, profile.ocr_rec_version],
        },
        'rules': {
            k: sorted(v) if isinstance(v, frozenset) else v
            for k, v in vars(profile).items()
            if k.startswith('text_') and not k.startswith('text_line_reader')
        },
    }


async def make_plan(
    session: AsyncSession, profile: DetectionProfile = LIBRARY_PLATE_PROFILE
) -> Plan:
    """The two analysers the pass runs under now (created when absent) and the text rules."""
    from src.services.detection.region_text_rules import region_text_rules

    boxes = await get_or_create_analyser(
        session,
        kind=BOXES_KIND,
        name=profile.detector_model,
        version=profile.detector_version,
        params=boxes_params(profile),
    )
    read = await get_or_create_analyser(
        session,
        kind=READ_KIND,
        name=READ_ANALYSER,
        version='1',
        params=read_params(
            profile, line_reader_installed=await model_installed(profile.text_line_reader_model)
        ),
    )
    return Plan(profile, region_text_rules(profile), boxes, read)


def select_vehicles(vehicles: Sequence[Vehicle]) -> dict[int, list[Vehicle]]:
    """Per photo, its vehicles in the order given (largest first), at most :data:`VEHICLES_PER_PHOTO` of them:
    the ones a found plate may be stored on."""
    chosen: dict[int, list[Vehicle]] = {}
    for v in vehicles:
        found = chosen.setdefault(v.photo_key, [])
        if len(found) < VEHICLES_PER_PHOTO:
            found.append(v)
    return chosen


def cut_out(vehicle: Vehicle) -> bool:
    """Whether the vehicle is also searched on a cut of its own: at least :data:`IDENTITY_TEXT_VEHICLE_MIN_PX`
    long, so a plate on it is high enough to read at the cut's resolution."""
    return vehicle.long_side_px >= IDENTITY_TEXT_VEHICLE_MIN_PX


def keep_plates(found: Sequence[RegionCandidate]) -> list[RegionCandidate]:
    """The best :data:`BOXES_PER_VEHICLE` candidates of one vehicle, highest score first."""
    return sorted(found, key=lambda c: c.score, reverse=True)[:BOXES_PER_VEHICLE]


def _area(box: Sequence[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def clipped(plate: Sequence[float], vehicle: Box4) -> Box4:
    """``plate`` cut to the inside of ``vehicle`` (both in the photo's frame)."""
    return (
        max(plate[0], vehicle[0]),
        max(plate[1], vehicle[1]),
        min(plate[2], vehicle[2]),
        min(plate[3], vehicle[3]),
    )


def holder_of(plate: Sequence[float], vehicles: Sequence[Vehicle]) -> Vehicle | None:
    """The smallest vehicle holding at least :data:`IDENTITY_TEXT_IN_VEHICLE_MIN` of the plate's area, else ``None``."""
    area = _area(plate)
    if area <= 0.0:
        return None
    holding = [
        v for v in vehicles if _area(clipped(plate, v.bbox)) / area >= IDENTITY_TEXT_IN_VEHICLE_MIN
    ]
    return min(holding, key=lambda v: _area(v.bbox), default=None)


def _in_photo(plate: RegionCandidate, frame: Box4) -> RegionCandidate:
    return replace(plate, bbox_norm=crop_norm_to_source_norm(plate.bbox_norm, frame))


def merge_finds(
    vehicles: Sequence[Vehicle],
    cut_finds: dict[int, list[RegionCandidate]],
    whole_finds: Sequence[RegionCandidate],
) -> tuple[dict[int, list[RegionCandidate]], int]:
    """The plates of each vehicle (by item key, photo frame) and how many whole-photo plates lie in no vehicle.

    ``cut_finds`` are a vehicle cut's plates already in the photo's frame. A whole-photo plate overlapping one of
    them by :data:`IDENTITY_TEXT_DUPLICATE_IOU` is that plate; any other goes, clipped, to :func:`holder_of`."""
    merged = {v.item_key: list(cut_finds.get(v.item_key, [])) for v in vehicles}
    seen = [p.bbox_norm for found in cut_finds.values() for p in found]
    outside = 0
    for plate in whole_finds:
        if any(iou(plate.bbox_norm, other) >= IDENTITY_TEXT_DUPLICATE_IOU for other in seen):
            continue
        holder = holder_of(plate.bbox_norm, vehicles)
        if holder is None:
            outside += 1
            continue
        merged[holder.item_key].append(
            replace(plate, bbox_norm=clipped(plate.bbox_norm, holder.bbox))
        )
    return merged, outside


def _new_box(plate: RegionCandidate, profile: DetectionProfile) -> NewBox:
    """A found plate as a machine box, in the photo's frame."""
    return NewBox(
        bbox=plate.bbox_norm,
        state='accepted',
        score=plate.score,
        detector=profile.detector_model,
        detector_version=profile.detector_version,
        source=CANDIDATE_DETECTOR,
    )


@dataclass
class _BoxesPage:
    """What one page of photos found, to write in one transaction."""

    items: list[RegionItemResult]
    ledger: list[LedgerEntry]
    reopen: list[int]
    """Photos whose stored boxes were written: their reading is open again."""


async def _search_photo(
    photo_key: int,
    vehicles: Sequence[Vehicle],
    plan: Plan,
    detector: RegionDetector,
    counts: dict[str, int],
    page: _BoxesPage,
) -> None:
    photo = await photo_file_for_key(vehicles[0].storage_key)
    if photo is None:
        counts['file_missing'] += 1
        page.ledger.append(
            LedgerEntry(photo_key, BOXES_KIND, plan.boxes_analyser, 'failed', FILE_MISSING)
        )
        return
    cuts = [v for v in vehicles if cut_out(v)]
    *found, whole = await detector.detect_batch_multi(photo, [*(v.bbox for v in cuts), WHOLE_PHOTO])
    cut_finds = {
        v.item_key: [_in_photo(p, v.bbox) for p in candidates]
        for v, candidates in zip(cuts, found, strict=True)
    }
    merged, outside = merge_finds(vehicles, cut_finds, whole)
    counts[OUTSIDE_VEHICLE] += outside
    n_found = 0
    for vehicle in vehicles:
        plates = keep_plates(merged[vehicle.item_key])
        n_found += len(plates)
        page.items.append(
            RegionItemResult(
                vehicle.item_key, plan.boxes_analyser, [_new_box(p, plan.profile) for p in plates]
            )
        )
    counts['vehicles'] += len(vehicles)
    counts['boxes_found'] += n_found
    if n_found:
        page.ledger.append(LedgerEntry(photo_key, BOXES_KIND, plan.boxes_analyser, 'done'))
        page.reopen.append(photo_key)
        return
    counts[NO_PLATE] += 1
    page.ledger += _settled(photo_key, plan, NO_PLATE, boxes=True)


def _settled(photo_key: int, plan: Plan, reason: str, *, boxes: bool) -> list[LedgerEntry]:
    """The ledger rows of a photo with nothing to find or read: both kinds ``done`` with ``reason`` (the
    box row only when ``boxes``)."""
    rows = [LedgerEntry(photo_key, READ_KIND, plan.read_analyser, 'done', reason)]
    if boxes:
        rows.append(LedgerEntry(photo_key, BOXES_KIND, plan.boxes_analyser, 'done', reason))
    return rows


async def find_plates(
    ctx: JobContext,
    project: uuid.UUID,
    photo_keys: Sequence[int],
    plan: Plan,
    counts: dict[str, int],
) -> None:
    """Pass A for a page of photos: search the vehicles for plates and store the boxes (see the module doc).

    Raises:
        EngineUnavailableError: the engine is down; nothing of the page is written.
    """
    async with ctx.session() as session:
        vehicles = await vehicles_of_photos(session, project, photo_keys, VEHICLE_CLASSES)
    chosen = select_vehicles(vehicles)
    detector = RegionDetector(plan.profile)
    page = _BoxesPage([], [], [])
    for photo_key in photo_keys:
        counts['photos'] += 1
        if photo_key not in chosen:
            counts[NO_VEHICLE] += 1
            page.ledger += _settled(photo_key, plan, NO_VEHICLE, boxes=True)
            continue
        await _search_photo(photo_key, chosen[photo_key], plan, detector, counts, page)
    async with ctx.session() as session:
        if page.items:
            prepared = await prepare_region_write(session, page.items)
            if prepared.writes:
                await apply(
                    session,
                    project,
                    results=prepared.writes,
                    item_keys=prepared.item_keys,
                    context=await fold_context(session, project),
                )
        await record_ledger(session, project, page.ledger)
        await forget_ledger(session, project, page.reopen, READ_KIND)


async def read_plates(
    ctx: JobContext,
    project: uuid.UUID,
    photo_keys: Sequence[int],
    plan: Plan,
    ocr: PaddleOcrTextRecognizer,
    run_id: uuid.UUID,
    counts: dict[str, int],
) -> None:
    """Pass B for a page of photos: read the stored plate boxes with both readers and store the readings.

    Raises:
        OcrUnavailableError: the engine or Triton is down; nothing of the page is written.
        DerivedBusyError: the engine is busy; the page is retried, not judged on a missing picture.
    """
    async with ctx.session() as session:
        photos = await text_boxes_of_photos(
            session,
            project,
            photo_keys,
            detector=plan.profile.detector_model,
            min_height_px=IDENTITY_TEXT_READ_MIN_PX,
            per_photo=BOXES_READ_PER_PHOTO,
        )
    reads = []
    for photo in photos:
        reads += await _read_photo(photo, plan, ocr, run_id)
    counts['photos'] += len(photo_keys)
    counts['boxes_asked'] += len(reads)
    with_plates = {p.photo_key for p in photos}
    reasons = await _unread_reasons(
        ctx, project, [k for k in photo_keys if k not in with_plates], plan
    )
    counts[BELOW_READ_FLOOR] += sum(r == BELOW_READ_FLOOR for r in reasons.values())
    counts[NO_PLATE] += sum(r == NO_PLATE for r in reasons.values())
    ledger = [
        LedgerEntry(k, READ_KIND, plan.read_analyser, 'done', reasons.get(k)) for k in photo_keys
    ]
    async with ctx.session() as session:
        await write_reads(session, project, reads, counts)
        await record_ledger(session, project, ledger)


async def _unread_reasons(
    ctx: JobContext, project: uuid.UUID, photo_keys: Sequence[int], plan: Plan
) -> dict[int, str]:
    """Why each of ``photo_keys`` (photos with no plate box to read) has nothing read: ``below_read_floor``
    when it holds a stored plate box under :data:`IDENTITY_TEXT_READ_MIN_PX` (found, too small to read), else
    ``no_plate``. A found plate the readers cannot read is not a photo without a plate."""
    if not photo_keys:
        return {}
    async with ctx.session() as session:
        small = await text_boxes_of_photos(
            session,
            project,
            photo_keys,
            detector=plan.profile.detector_model,
            min_height_px=0.0,
            per_photo=1,
        )
    found = {p.photo_key for p in small}
    return {k: BELOW_READ_FLOOR if k in found else NO_PLATE for k in photo_keys}


async def _read_photo(
    photo: PlatePhoto, plan: Plan, ocr: PaddleOcrTextRecognizer, run_id: uuid.UUID
) -> list[Any]:
    reads: list[Any] = []
    for item in photo.items:
        reads += await read_item(item, plan.profile, plan.rules, ocr, run_id)
    return reads


async def waiting(session: AsyncSession, project: uuid.UUID, plan: Plan) -> bool:
    """Whether either work list has a photo (a new analyser, a photo with no row or one that is not ``done``)."""
    for kind, analyser in ((BOXES_KIND, plan.boxes_analyser), (READ_KIND, plan.read_analyser)):
        if await photos_needing(
            session, project, kind=kind, analyser_id=analyser, limit=1, detected_only=True
        ):
            return True
    return False


__all__ = [
    'BOXES_KIND',
    'OWN_COUNTS',
    'READ_KIND',
    'WHOLE_PHOTO',
    'Plan',
    'clipped',
    'cut_out',
    'find_plates',
    'holder_of',
    'keep_plates',
    'make_plan',
    'merge_finds',
    'read_plates',
    'select_vehicles',
    'waiting',
]
