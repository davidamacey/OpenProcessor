"""Step 2 of the video follow-up pass: read the plates of one video's vehicle tracks on their best stills (plan 15
section 4.4).

While a video was analysed under a choice that runs ``plates``, every vehicle track kept the still where its box is
tallest (``video_object_tracks.best_still_box_key``). This step takes those stills from the store, groups the tracks
that share a still, and does what the photo pass does on a photo: the plate detector searches the whole still and each
vehicle cut long enough (:mod:`src.domain.plate_finds`, one detector call per still), the best plates of each vehicle
become ``region`` still boxes under the vehicle's ``object`` box, and the plates at least
:data:`~src.config.library_plates.PLATE_READ_MIN_PX` high are read by both readers from cuts of the still (a kept
still is a photo to the readers) and stored in ``still_box_texts``, folded onto the box with the two-reader rule of
photos.

No transaction is open across an engine call: the stills are searched and read first, then one transaction locks the
video's row, the privacy row and the vehicle boxes ``FOR SHARE``, replaces the video's plates and readings and
settles the ledger row ``video_object_reads``. A video whose analysis was rewound, a vehicle box that is gone or a
plate mode that turned ``off`` while the engine worked is written as nothing, and its row stays open. An engine that is
down raises, so the job retries: finishing with nothing found would be a fail-open. Counts and codes only: no reading
is logged or put in a job row.
"""

from __future__ import annotations

import asyncio
import io
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from PIL import Image

from src.config.library_plates import (
    BOXES_READ_PER_PHOTO,
    PLATE_READ_MIN_PX,
    REGION_PLATE_CLASS,
    VEHICLES_PER_PHOTO,
)
from src.db.repos import (
    still_box_texts as texts,
    video_plate_reads as repo,
    video_track_places as places,
)
from src.db.repos.analysers import LedgerEntry, get_or_create_analyser, record_ledger
from src.db.repos.fold_load import BoxReading
from src.db.repos.region_text_reread import ReadableBox, ReadableItem
from src.db.repos.video_still_boxes import PlateWrite, replace_region_boxes
from src.domain.plate_finds import VehicleBox, cut_out, keep_plates, merge_finds
from src.domain.wire_ids import to_wire
from src.services.curation.plate_text_mode import text_admitted
from src.services.curation.region_text_reread import Read, read_item
from src.services.detection.region_text_read import model_installed
from src.services.detection.region_text_rules import region_text_rules
from src.services.library.plate_pass import (
    BELOW_READ_FLOOR,
    FILE_MISSING,
    NO_PLATE,
    NO_VEHICLE,
    OUTSIDE_VEHICLE,
    WHOLE_PHOTO,
    boxes_params,
    in_photo,
    read_params,
)
from src.services.record.context import fold_context


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config import DetectionProfile
    from src.services.detection.cascade_detect.candidate import RegionCandidate
    from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer
    from src.services.detection.cascade_detect.region_detector import RegionDetector
    from src.services.detection.region_text_rules import RegionTextRules

ANALYSER_NAME: Final = 'video_object_reads'
ANALYSER_VERSION: Final = '1'
MODE_OFF: Final = 'mode_off'
CHANGED: Final = 'changed_skipped'
NOT_ANALYSED: Final = 'not_analysed'
OWN_COUNTS: Final = (
    'videos',
    'vehicles',
    'stills',
    'boxes_found',
    'boxes_asked',
    NO_VEHICLE,
    NO_PLATE,
    BELOW_READ_FLOOR,
    FILE_MISSING,
    OUTSIDE_VEHICLE,
    MODE_OFF,
    CHANGED,
    NOT_ANALYSED,
    'unreadable',
)
ReadStill = Callable[[str], Awaitable[bytes]]
"""Reads a kept still's bytes from the store by its key; raises ``FileNotFoundError`` for a file that is gone."""


@dataclass(frozen=True)
class ReadPlan:
    """What one delivery of the pass reads under: the plate profile, its text rules and the analyser of the step."""

    profile: DetectionProfile
    rules: RegionTextRules
    analyser: int


def params_of(profile: DetectionProfile, *, line_reader_installed: bool) -> dict[str, Any]:
    """The parameters of the step's analyser: the photo pass's finding and reading parameters together. A changed
    detector, floor, reader set or text rule is another analyser, so every video is read again."""
    return {
        'boxes': boxes_params(profile),
        'read': read_params(profile, line_reader_installed=line_reader_installed),
    }


async def make_plan(session: AsyncSession, profile: DetectionProfile) -> ReadPlan:
    """The analyser the step runs under now (created when absent) and the text rules."""
    analyser = await get_or_create_analyser(
        session,
        kind=repo.KIND,
        name=ANALYSER_NAME,
        version=ANALYSER_VERSION,
        params=params_of(
            profile, line_reader_installed=await model_installed(profile.text_line_reader_model)
        ),
    )
    return ReadPlan(profile, region_text_rules(profile), analyser)


@dataclass(frozen=True)
class PageWork:
    """What reading a page of videos runs under: the plan, the store read, the detector, the readers and the counts."""

    plan: ReadPlan
    read_still: ReadStill
    detector: RegionDetector
    ocr: PaddleOcrTextRecognizer
    counts: dict[str, int]


@dataclass(frozen=True)
class _Still:
    """One kept still and the vehicle boxes that are read on it, largest first, at most ``VEHICLES_PER_PHOTO``."""

    key: str
    vehicles: tuple[repo.VehicleStill, ...]


def _area(box: Sequence[float]) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def group_stills(vehicles: Sequence[repo.VehicleStill]) -> list[_Still]:
    """The vehicle tracks grouped by the still they are read on (several tracks share one), in still order."""
    by_still: dict[str, list[repo.VehicleStill]] = {}
    for v in vehicles:
        by_still.setdefault(v.still_key, []).append(v)
    return [
        _Still(
            key, tuple(sorted(found, key=lambda v: _area(v.box), reverse=True)[:VEHICLES_PER_PHOTO])
        )
        for key, found in by_still.items()
    ]


def _long_side_px(box: Sequence[float], size: tuple[int, int]) -> float:
    return max((box[2] - box[0]) * size[0], (box[3] - box[1]) * size[1])


def _still_size(jpeg: bytes) -> tuple[int, int]:
    """The picture's size in pixels, from its header."""
    with Image.open(io.BytesIO(jpeg)) as picture:
        return picture.size


@dataclass
class _Found:
    """What the stills of one video gave, to write in one transaction."""

    parents: set[int] = field(default_factory=set)
    plates: list[PlateWrite] = field(default_factory=list)
    reads: list[tuple[int, int, Read]] = field(default_factory=list)
    """``(vehicle box key, plate ordinal, reading)`` of each plate that was read."""
    below_floor: int = 0


async def _search_still(
    still: _Still, jpeg: bytes, detector: RegionDetector, size: tuple[int, int]
) -> tuple[dict[int, list[RegionCandidate]], int]:
    """The plates of each vehicle of the still by vehicle box key (the still's frame) and how many the whole still
    showed in no vehicle: one detector call over the whole still and each vehicle cut long enough."""
    boxes = [VehicleBox(v.parent_key, v.box, _long_side_px(v.box, size)) for v in still.vehicles]
    cuts = [v for v in boxes if cut_out(v)]
    *found, whole = await detector.detect_batch_multi(jpeg, [*(v.bbox for v in cuts), WHOLE_PHOTO])
    cut_finds = {
        v.key: [in_photo(p, v.bbox) for p in candidates]
        for v, candidates in zip(cuts, found, strict=True)
    }
    merged, outside = merge_finds(boxes, cut_finds, whole)
    return {key: keep_plates(plates) for key, plates in merged.items()}, outside


def number_plates(
    plates: dict[int, list[RegionCandidate]],
) -> dict[int, list[tuple[int, RegionCandidate]]]:
    """The plates of a still numbered through the still: the ordinal of a ``region`` still box is unique among the
    region boxes of its frame, so the vehicles' plates continue each other's numbers."""
    numbered: dict[int, list[tuple[int, RegionCandidate]]] = {}
    ordinal = 0
    for parent_key, candidates in plates.items():
        numbered[parent_key] = []
        for candidate in candidates:
            numbered[parent_key].append((ordinal, candidate))
            ordinal += 1
    return numbered


async def _read_plates(
    still: _Still,
    image_id: uuid.UUID,
    plates: dict[int, list[tuple[int, RegionCandidate]]],
    size: tuple[int, int],
    plan: ReadPlan,
    ocr: PaddleOcrTextRecognizer,
    run_id: uuid.UUID,
    found: _Found,
) -> int:
    """Read the plates at least :data:`PLATE_READ_MIN_PX` high, at most :data:`BOXES_READ_PER_PHOTO` of the still
    (the best scores first); how many were asked of the readers."""
    asked = 0
    budget = BOXES_READ_PER_PHOTO
    by_key = {v.parent_key: v for v in still.vehicles}
    for parent_key, candidates in plates.items():
        readable = [
            (ordinal, p)
            for ordinal, p in candidates
            if (p.bbox_norm[3] - p.bbox_norm[1]) * size[1] >= PLATE_READ_MIN_PX
        ]
        found.below_floor += len(candidates) - len(readable)
        readable = readable[:budget]
        if not readable:
            continue
        budget -= len(readable)
        vehicle = by_key[parent_key]
        item = ReadableItem(
            parent_key,
            to_wire(image_id),
            still.key,
            vehicle.box,
            tuple(ReadableBox(parent_key, str(ordinal), 0, p.bbox_norm) for ordinal, p in readable),
        )
        for read in await read_item(item, plan.profile, plan.rules, ocr, run_id):
            found.reads.append((parent_key, int(read.box.box_id), read))
        asked += len(readable)
    return asked


def _consensus_inputs(reads: Sequence[Read]) -> list[BoxReading]:
    """The readings of one plate in the shape the fold takes (a ``box_texts`` row's twin)."""
    rows = [row for read in reads for row in read.rows]
    return [
        BoxReading(
            reader=row['reader'],
            analyser_name=row['analyser'][1],
            analyser_version=row['analyser'][2],
            text=row['text'],
            text_raw=row['text_raw'],
            text_frame=row['text_frame'],
            invalid=None,
            confidence=row['confidence'],
            conf_char_min=row['conf_char_min'],
            jurisdiction=None,
            jurisdiction_conf=None,
            tier=row['tier'],
        )
        for row in rows
    ]


async def _store_readings(
    session: AsyncSession,
    project: uuid.UUID,
    keys: dict[tuple[int, int], int],
    reads: Sequence[tuple[int, int, Read]],
    counts: dict[str, int],
) -> None:
    """The readings of the plates just written, and each plate's folded reading, under the library's fold."""
    consensus = (await fold_context(session, project)).text_consensus
    analysers: dict[tuple[str, str], int] = {}
    rows: list[texts.ReadingRow] = []
    folded: list[texts.FoldedReading] = []
    for parent_key, ordinal, read in reads:
        key = keys[parent_key, ordinal]
        counts['boxes_asked'] += 1
        if read.tier is None:
            counts['unreadable'] += 1
            continue
        if not read.rows:
            continue  # the readers answered and found no valid text: the box keeps no reading
        for row in read.rows:
            _, name, version = row['analyser']
            if (name, version) not in analysers:
                analysers[name, version] = await get_or_create_analyser(
                    session, kind='text_reader', name=name, version=version, params={}
                )
            rows.append(
                texts.ReadingRow(
                    key,
                    row['reader'],
                    analysers[name, version],
                    row['text'],
                    row['text_raw'],
                    row['confidence'],
                    row['conf_char_min'],
                    row['tier'],
                )
            )
        machine = consensus(_consensus_inputs([read]))
        if machine is not None and machine.text and machine.fold:
            folded.append(
                texts.FoldedReading(
                    key,
                    machine.text,
                    machine.fold,
                    machine.tier,
                    machine.choice,
                    machine.disagreement,
                    machine.reader,
                    machine.conf_char_min,
                )
            )
    await texts.store_readings(session, project, rows)
    await texts.fold_readings(session, folded)


def _reason(vehicles: int, found: _Found, asked: int) -> str | None:
    """Why a video has nothing read, in the words of photos: no vehicle, no plate, or plates all below the floor."""
    if not vehicles:
        return NO_VEHICLE
    if not found.plates:
        return NO_PLATE
    return BELOW_READ_FLOOR if not asked and found.below_floor else None


async def _write(
    session: AsyncSession,
    project: uuid.UUID,
    photo_key: int,
    plan: ReadPlan,
    found: _Found,
    reason: str | None,
    counts: dict[str, int],
) -> bool:
    """The video's plates, readings and ledger row in the caller's transaction; ``False`` (nothing written) when the
    video's analysis was rewound, the plate mode is ``off`` or a vehicle box is gone."""
    if await places.lock_analysed_video(session, project, photo_key) is None:
        counts[NOT_ANALYSED] += 1
        return False
    mode = await repo.plate_mode_for_share(session, project)
    if not text_admitted(mode, marked=True):
        counts[MODE_OFF] += 1
        return False
    if await repo.lock_parents(session, sorted(found.parents)) != found.parents:
        counts[CHANGED] += 1
        return False
    keys = await replace_region_boxes(
        session, project, photo_key, found.parents, found.plates, plan.analyser, REGION_PLATE_CLASS
    )
    await _store_readings(session, project, keys, found.reads, counts)
    await record_ledger(
        session, project, [LedgerEntry(photo_key, repo.KIND, plan.analyser, 'done', reason)]
    )
    return True


async def read_video(
    ctx: Any,
    project: uuid.UUID,
    video: places.WaitingVideo,
    plan: ReadPlan,
    read_still: ReadStill,
    detector: RegionDetector,
    ocr: PaddleOcrTextRecognizer,
    counts: dict[str, int],
) -> bool | None:
    """Find and read the plates of one video; ``True`` when it was settled, ``False`` when nothing was written (see the
    module doc), ``None`` when the job was asked to stop first (nothing written, the video stays open).

    Raises:
        EngineUnavailableError: the engine is down.
        OcrUnavailableError: the reader's engine or Triton is down.
        DerivedBusyError: the engine is busy.
    """
    async with ctx.session() as session:
        image_id, vehicles = await repo.vehicle_stills(session, video.photo_key)
    found = _Found()
    asked = 0
    missing = False
    for still in group_stills(vehicles):
        if ctx.cancelled() or ctx.paused():
            return None
        try:
            jpeg = await read_still(still.key)
        except FileNotFoundError:
            counts[FILE_MISSING] += 1
            missing = True
            continue
        size = await asyncio.to_thread(_still_size, jpeg)
        plates, outside = await _search_still(still, jpeg, detector, size)
        counts['stills'] += 1
        counts[OUTSIDE_VEHICLE] += outside
        numbered = number_plates(plates)
        for parent_key, candidates in numbered.items():
            found.parents.add(parent_key)
            vehicle = next(v for v in still.vehicles if v.parent_key == parent_key)
            found.plates += [
                PlateWrite(
                    parent_key, vehicle.frame_key, vehicle.track_no, ordinal, c.bbox_norm, c.score
                )
                for ordinal, c in candidates
            ]
        assert image_id is not None  # a track was found
        asked += await _read_plates(
            still, image_id, numbered, size, plan, ocr, uuid.UUID(int=0), found
        )
    counts['vehicles'] += len(found.parents)
    counts['boxes_found'] += len(found.plates)
    reason = FILE_MISSING if missing else _reason(len(found.parents), found, asked)
    if reason == NO_VEHICLE:
        counts[NO_VEHICLE] += 1
    elif reason == NO_PLATE:
        counts[NO_PLATE] += 1
    elif reason == BELOW_READ_FLOOR:
        counts[BELOW_READ_FLOOR] += 1
    async with ctx.session() as session:
        written = await _write(session, project, video.photo_key, plan, found, reason, counts)
    counts['videos'] += int(written)
    return written
