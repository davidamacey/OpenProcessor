"""The face branches' part of the engine plan (:mod:`src.domain.frame_engine_wire` re-exports it):
:class:`FaceSpec` and the check of the boxes a person drew (``faces.regions``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


MAX_FACE_REGIONS = 8
"""The most ``faces.regions`` a plan names."""

type Region = tuple[float, float, float, float]


@dataclass(frozen=True)
class FaceSpec:
    """The ``faces`` and ``face_embed`` branches: a SCRFD build (uint8 input ``images``, the nine
    stride outputs) at ``input_size``, an ArcFace build (uint8 input ``images``) called in chunks
    of ``batch`` aligned faces. ``coarse`` adds a pass of the whole frame in that square (0: none);
    ``tile_side`` adds tiles of the frame scaled to that longer side with ``overlap`` input pixels
    shared (0: none). ``score_min`` and ``nms`` are the detector thresholds; ``max_faces`` caps the
    faces kept per photo (the rest are counted in ``face_overflow``). ``regions`` are boxes a person
    drew (``x1, y1, x2, y2``, fractions of the oriented frame, at most :data:`MAX_FACE_REGIONS`):
    each adds a detector pass over itself grown by 0.4 of its side a side, and the faces end with
    one template face per region in order (score 0, five points placed in the box), so a drawn
    box always has a face to embed (``engine/crates/frame_engine/src/branches/faces/region.rs``)."""

    detector: str
    input_size: int
    recogniser: str
    batch: int
    score_min: float
    nms: float
    max_faces: int
    coarse: int = 0
    tile_side: int = 0
    overlap: int = 0
    regions: tuple[Region, ...] = ()


def _fraction(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and 0.0 <= value <= 1.0


def face_regions(raw: Any) -> tuple[Region, ...] | None:
    """``faces.regions`` as the plan states it: at most :data:`MAX_FACE_REGIONS` boxes of four fractions
    with ``x1 < x2`` and ``y1 < y2``; ``None`` when the field is refused."""
    if not isinstance(raw, list) or len(raw) > MAX_FACE_REGIONS:
        return None
    out: list[Region] = []
    for item in raw:
        if not isinstance(item, list) or len(item) != 4 or not all(_fraction(v) for v in item):
            return None
        x1, y1, x2, y2 = (float(v) for v in item)
        if x2 <= x1 or y2 <= y1:
            return None
        out.append((x1, y1, x2, y2))
    return tuple(out)
