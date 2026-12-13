"""The faces of an engine answer: the plan's face spec and the reader of the face outputs.

:func:`face_spec` is the plan the core routes and a library ingest ask the ``faces`` and ``face_embed`` branches at;
:func:`face_result` reads the engine's face outputs (:mod:`src.domain.frame_engine_outputs`) back as the answer the
routes and the library write take: boxes and landmarks as fractions of the frame, scores, quality, sharpness and unit
vectors. The mapping from tensor to field is the one in the module docstring of :mod:`src.services.engine_inference`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from src.config.faces import (
    FRAME_ENGINE_FACE_BLENDSHAPES,
    FRAME_ENGINE_FACE_DETECTOR,
    FRAME_ENGINE_FACE_LANDMARKER,
    FRAME_ENGINE_FACE_RECOGNISER,
)
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.quality_signals import face_sharpness
from src.services.near_duplicates.candidates import unit_rows
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.services.engine_inference import Engine

#: ``POST /faces`` and the search routes: the confidence of a face the route does not take as a query.
FACE_CONFIDENCE = 0.5
FACE_NMS = 0.4
MAX_FACES = 128
#: Faces per recogniser call the plan asks for; ``fit_batches`` cuts it to the loaded model's limit.
FACE_BATCH = 32
FACE_INPUT_SIZE = 640


def face_spec(confidence: float, regions: Sequence[Sequence[float]] = ()) -> wire.FaceSpec:
    """One whole-frame SCRFD pass (the old route's), ArcFace on the aligned faces; with ``regions``
    (boxes a person drew) a pass over each and its template face (:class:`wire.FaceSpec`)."""
    return wire.FaceSpec(
        detector=FRAME_ENGINE_FACE_DETECTOR,
        input_size=FACE_INPUT_SIZE,
        recogniser=FRAME_ENGINE_FACE_RECOGNISER,
        batch=FACE_BATCH,
        score_min=confidence,
        nms=FACE_NMS,
        max_faces=MAX_FACES,
        regions=tuple((r[0], r[1], r[2], r[3]) for r in regions),
    )


def _quality(boxes: np.ndarray, height: int, width: int) -> np.ndarray:
    """Face quality in [0, 1] from the pixel box and the frame (size share, edge margin, aspect)."""
    if len(boxes) == 0:
        return np.array([], np.float32)
    face_w = boxes[:, 2] - boxes[:, 0]
    face_h = boxes[:, 3] - boxes[:, 1]
    size_score = np.clip((face_w * face_h) / (height * width) * 10, 0, 1)
    margin = 0.02
    at_edge = (
        (boxes[:, 0] < width * margin)
        | (boxes[:, 2] > width * (1 - margin))
        | (boxes[:, 1] < height * margin)
        | (boxes[:, 3] > height * (1 - margin))
    )
    boundary = np.where(at_edge, 0.8, 1.0)
    aspect = np.minimum(face_w, face_h) / (np.maximum(face_w, face_h) + 1e-6)
    quality: np.ndarray = np.clip(size_score * boundary * aspect, 0, 1).astype(np.float32)
    return quality


def expression_spec() -> wire.ExpressionSpec:
    """The ``expressions`` branch of a library ingest: the face landmarker and the blendshape model on the faces the
    ``faces`` branch found, at the batch and the smallest face (``min_side_px``) of the wire's defaults (R5's smallest
    face; :class:`wire.ExpressionSpec`)."""
    return wire.ExpressionSpec(
        landmarker=FRAME_ENGINE_FACE_LANDMARKER, blendshapes=FRAME_ENGINE_FACE_BLENDSHAPES
    )


def _scores(column: np.ndarray, expressed: np.ndarray) -> list[float | None]:
    """One expression column: the score of each face the engine judged, ``None`` for the others (absent, never 0)."""
    return [
        float(v) if on and np.isfinite(v) else None for v, on in zip(column, expressed, strict=True)
    ]


def face_result(
    eng: Engine, *, embedded: bool, regions: int = 0, expressions: bool = False
) -> dict[str, Any]:
    """The faces as the old face client gave them: ``num_faces``, normalized ``face_boxes``,
    ``face_scores``, ``face_landmarks`` (flat 10), ``face_quality``, ``face_sharpness`` (the Laplacian
    variance of the face box, 0.0 under 2 pixels on a side), ``orig_shape`` (height, width)
    and, with ``embedded``, ``face_embeddings`` (ArcFace, 512, L2-normalized). ``face_regions`` names
    for each face the plan's region whose template face it is, -1 for a detected face: with
    ``regions`` boxes in the plan the engine's last ``regions`` rows are those template faces. With ``expressions``
    (the plan ran the ``expressions`` branch) each face also has ``face_eyes_closed`` and ``face_smile``, 0 to 1, or
    ``None`` when the engine did not judge it."""
    eng.require(
        'faces', *(('face_embed',) if embedded else ()), *(('expressions',) if expressions else ())
    )
    out = eng.outputs
    boxes = np.asarray(out[engine_out.FACE_BOXES], np.float32).reshape(-1, 4)
    landmarks = np.asarray(out[engine_out.FACE_LANDMARKS], np.float32).reshape(-1, 10)
    scores = np.asarray(out[engine_out.FACE_SCORES], np.float32).reshape(-1)
    region_of = np.full(len(boxes), -1, np.int64)
    if regions:
        region_of[len(boxes) - regions :] = np.arange(regions)
    keep = np.ones(len(boxes), np.bool_)
    vectors = np.empty((0, 512), np.float32)
    marks = np.empty((len(boxes), 2), np.float32)
    expressed = np.zeros(len(boxes), np.bool_)
    if expressions:
        marks = np.asarray(out[engine_out.FACE_EXPRESSIONS], np.float32).reshape(-1, 2)
        expressed = np.asarray(out[engine_out.FACE_EXPRESSED], np.bool_).reshape(-1)
        if len(marks) != len(boxes) or len(expressed) != len(boxes):
            raise UpstreamError('frame_engine', 'expressions_failed')
    if embedded:
        keep = np.asarray(out[engine_out.FACE_EMBEDDED], np.bool_).reshape(-1)
        vectors = unit_rows(
            np.asarray(out[engine_out.FACE_EMBEDDINGS], np.float32).reshape(-1, 512)
        )
    blur = np.asarray(out[engine_out.FACE_BLUR_SUMS], np.int64).reshape(-1, 3)
    boxes, landmarks, scores, blur = boxes[keep], landmarks[keep], scores[keep], blur[keep]
    region_of = region_of[keep]
    marks, expressed = marks[keep], expressed[keep]
    w, h = eng.width, eng.height
    # SCRFD regresses boxes that run past the frame; a stored box outside [0, 1] cannot be cut, so
    # it is clipped here like the object boxes (`inverse_letterbox_coords`) and a face with no
    # area left inside the frame is dropped with its row of every list.
    norm = np.clip(boxes / np.array([w, h, w, h], np.float32), 0.0, 1.0)
    inside = (norm[:, 2] > norm[:, 0]) & (norm[:, 3] > norm[:, 1])
    boxes, norm, landmarks = boxes[inside], norm[inside], landmarks[inside]
    scores, blur, region_of = scores[inside], blur[inside], region_of[inside]
    marks, expressed = marks[inside], expressed[inside]
    if embedded:
        vectors = vectors[inside]
    result: dict[str, Any] = {
        'status': 'success',
        'num_faces': len(boxes),
        'face_boxes': norm.tolist(),
        'face_scores': scores.tolist(),
        'face_landmarks': (landmarks / np.array([w, h] * 5, np.float32)).tolist(),
        'face_quality': _quality(boxes, h, w).tolist(),
        'face_sharpness': face_sharpness(blur, boxes, w, h),
        'orig_shape': (h, w),
        'face_regions': region_of.tolist(),
    }
    if embedded:
        result['face_embeddings'] = vectors.tolist()
    if expressions:
        columns = dict(zip(engine_out.FACE_EXPRESSION_COLUMNS, marks.T, strict=True))
        result['face_eyes_closed'] = _scores(columns['eyes_closed'], expressed)
        result['face_smile'] = _scores(columns['smile'], expressed)
    return result
