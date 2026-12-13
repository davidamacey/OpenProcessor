"""The face branches' part of the engine plan (:mod:`src.domain.frame_engine_wire` re-exports it):
:class:`FaceSpec` and the check of the boxes a person drew (``faces.regions``), and
:class:`ExpressionSpec` with the check of its stored faces (``expressions.given``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


MAX_FACE_REGIONS = 8
"""The most ``faces.regions`` a plan names."""

MAX_GIVEN_FACES = 512
"""The most ``expressions.given`` faces a plan names."""

MAX_GIVEN_PIXEL = 1_000_000.0
"""The largest coordinate of a given face, photo pixels."""

DEFAULT_EXPRESSION_BATCH = 16
"""Face crops per landmarker call when the plan names none."""

DEFAULT_MIN_SIDE_PX = 64
"""The smallest face judged when the plan names none: R5's smallest face (plan 17 section 3.1)."""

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


@dataclass(frozen=True)
class GivenFace:
    """A stored face the ``expressions`` branch judges again with no detector run: its box and, when
    the detector found it, its five points (``x, y`` each), in the photo's pixels (the units of
    ``face_boxes`` and ``face_landmarks``). A face with no points (a person drew it) is not judged."""

    box: tuple[float, float, float, float]
    landmarks: tuple[float, ...] | None = None

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {'box': list(self.box)}
        if self.landmarks is not None:
            out['landmarks'] = list(self.landmarks)
        return out


@dataclass(frozen=True)
class ExpressionSpec:
    """The ``expressions`` branch: the face landmarker (``facemesh_v2``) on MediaPipe's crop of each
    face, ``batch`` crops a call, and the blendshape model (``blendshape_v2``) on 146 of its points; a
    face narrower or lower than ``min_side_px`` (photo pixels) is not judged. In ingest mode the faces
    are the ``faces`` branch's; with ``given`` (backfill mode) they are these stored faces, in order, and
    the plan runs no ``faces`` (``engine/crates/frame_engine/src/branches/expressions.rs``)."""

    landmarker: str
    blendshapes: str
    batch: int = DEFAULT_EXPRESSION_BATCH
    min_side_px: int = DEFAULT_MIN_SIDE_PX
    given: tuple[GivenFace, ...] | None = None

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            'landmarker': self.landmarker,
            'blendshapes': self.blendshapes,
            'batch': self.batch,
            'min_side_px': self.min_side_px,
        }
        if self.given is not None:
            out['given'] = [g.to_json() for g in self.given]
        return out


def _pixels(raw: Any, count: int) -> tuple[float, ...] | None:
    if not isinstance(raw, list) or len(raw) != count:
        return None
    if not all(
        not isinstance(v, bool) and isinstance(v, (int, float)) and 0.0 <= v <= MAX_GIVEN_PIXEL
        for v in raw
    ):
        return None
    return tuple(float(v) for v in raw)


def _given_face(raw: Any) -> GivenFace | None:
    if not isinstance(raw, dict) or set(raw) - {'box', 'landmarks'} or 'box' not in raw:
        return None
    box = _pixels(raw['box'], 4)
    if box is None or box[2] <= box[0] or box[3] <= box[1]:
        return None
    landmarks = None
    if 'landmarks' in raw:
        landmarks = _pixels(raw['landmarks'], 10)
        if landmarks is None:
            return None
    x1, y1, x2, y2 = box
    return GivenFace(box=(x1, y1, x2, y2), landmarks=landmarks)


def given_faces(raw: Any) -> tuple[GivenFace, ...] | None:
    """``expressions.given`` as the plan states it: at most :data:`MAX_GIVEN_FACES` objects, each a
    ``box`` of four pixels (0 to :data:`MAX_GIVEN_PIXEL`) with ``x1 < x2`` and ``y1 < y2`` and an
    optional ``landmarks`` of ten; ``None`` when the field is refused."""
    if not isinstance(raw, list) or len(raw) > MAX_GIVEN_FACES:
        return None
    out: list[GivenFace] = []
    for item in raw:
        face = _given_face(item)
        if face is None:
            return None
        out.append(face)
    return tuple(out)
