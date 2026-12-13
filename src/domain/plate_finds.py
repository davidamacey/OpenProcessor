"""The pure steps of finding plates on vehicles, shared by the photo pass and the video pass (plan 15 section 4.4).

A picture (a photo, or the kept still of a video) is searched for plates by the plate detector on the whole picture
and on a cut of each vehicle that is long enough. These steps decide which vehicle is cut out, how many plates a
vehicle keeps, which vehicle holds a plate the whole picture showed and how the finds of the cuts and of the whole
picture merge. They know a vehicle only as a key, a box and a native long side, so a photo's item and a video's still
box are the same thing to them, and a find only as anything with a box and a score (the detector's candidates).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar, Protocol

from src.config.library_plates import (
    BOXES_PER_VEHICLE,
    PLATE_DUPLICATE_IOU,
    PLATE_IN_VEHICLE_MIN,
    PLATE_VEHICLE_MIN_PX,
)
from src.domain.box_overlap import iou


if TYPE_CHECKING:
    from collections.abc import Sequence
    from dataclasses import Field
    from typing import Any

Box4 = tuple[float, float, float, float]


@dataclass(frozen=True)
class VehicleBox:
    """A vehicle of a picture: its key (the photo's item, the video's object box), its box in the picture's frame and
    its longer side in native pixels."""

    key: int
    bbox: Box4
    long_side_px: float


class Found(Protocol):
    """A plate the detector found: a dataclass with a box and a score (``RegionCandidate``)."""

    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]

    @property
    def bbox_norm(self) -> Box4: ...

    @property
    def score(self) -> float: ...


def cut_out(vehicle: VehicleBox) -> bool:
    """Whether the vehicle is also searched on a cut of its own: at least :data:`PLATE_VEHICLE_MIN_PX`
    long, so a plate on it is high enough to read at the cut's resolution."""
    return vehicle.long_side_px >= PLATE_VEHICLE_MIN_PX


def keep_plates[C: Found](found: Sequence[C]) -> list[C]:
    """The best :data:`BOXES_PER_VEHICLE` candidates of one vehicle, highest score first."""
    return sorted(found, key=lambda c: c.score, reverse=True)[:BOXES_PER_VEHICLE]


def _area(box: Sequence[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def clipped(plate: Sequence[float], vehicle: Box4) -> Box4:
    """``plate`` cut to the inside of ``vehicle`` (both in the picture's frame)."""
    return (
        max(plate[0], vehicle[0]),
        max(plate[1], vehicle[1]),
        min(plate[2], vehicle[2]),
        min(plate[3], vehicle[3]),
    )


def holder_of(plate: Sequence[float], vehicles: Sequence[VehicleBox]) -> VehicleBox | None:
    """The smallest vehicle holding at least :data:`PLATE_IN_VEHICLE_MIN` of the plate's area, else ``None``."""
    area = _area(plate)
    if area <= 0.0:
        return None
    holding = [v for v in vehicles if _area(clipped(plate, v.bbox)) / area >= PLATE_IN_VEHICLE_MIN]
    return min(holding, key=lambda v: _area(v.bbox), default=None)


def merge_finds[C: Found](
    vehicles: Sequence[VehicleBox],
    cut_finds: dict[int, list[C]],
    whole_finds: Sequence[C],
) -> tuple[dict[int, list[C]], int]:
    """The plates of each vehicle (by vehicle key, picture frame) and how many whole-picture plates lie in no vehicle.

    ``cut_finds`` are a vehicle cut's plates already in the picture's frame. A whole-picture plate overlapping one of
    them by :data:`PLATE_DUPLICATE_IOU` is that plate; any other goes, clipped, to :func:`holder_of`."""
    merged = {v.key: list(cut_finds.get(v.key, [])) for v in vehicles}
    seen = [p.bbox_norm for found in cut_finds.values() for p in found]
    outside = 0
    for plate in whole_finds:
        if any(iou(plate.bbox_norm, other) >= PLATE_DUPLICATE_IOU for other in seen):
            continue
        holder = holder_of(plate.bbox_norm, vehicles)
        if holder is None:
            outside += 1
            continue
        merged[holder.key].append(replace(plate, bbox_norm=clipped(plate.bbox_norm, holder.bbox)))
    return merged, outside
