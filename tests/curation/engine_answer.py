"""What a frame engine answers for one photo: the ONE builder of a fake engine's answer.

The fake the ingest unit tests use builds its answers here (the in-process pool of
``tests/curation/engine_fakes.py``, fixed numbers); the live harness's engine is the native stub.
The answer's structure is here once: the branch states, the letterbox, one blur row per detection, only the rows the plan
embeds, only the outputs the plan asks for (:func:`~src.domain.frame_engine_wire.expected_outputs`).

It imports only numpy, the wire module and the API client's answer type, so the harness
container (the API image) runs it too.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import numpy as np

from src.clients.frame_engine import EngineAnswer
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire


#: The detector canvas the fixed numbers of the unit-test fake are written for.
DEFAULT_CANVAS = 320
#: One detection of the unit-test fake, in canvas pixels: ``x1, y1, x2, y2, score, class``.
DEFAULT_BOX = (16.0, 16.0, 192.0, 192.0, 0.9)
#: Blur sums ``[n, sum, squares]`` the fakes report: the frame's variance is 5.0, a box's 2.0.
FRAME_BLUR = (100, 0, 500)
BOX_BLUR = (10, 10, 30)
#: Exposure counts ``[pixels, dark, bright]``: the frame has none clipped, a box 3 dark and 1 bright of 10.
FRAME_EXPOSURE = (100, 0, 0)
BOX_EXPOSURE_COUNTS = (10, 3, 1)
#: One person of the pose branch: box (fractions of the photo), score, class id, two key points as ``x, y, v``.
DEFAULT_POSE = ((0.25, 0.25, 0.75, 0.75), 0.8, 0, (0.4, 0.4, 0.9, 0.6, 0.6, 0.8))
Pose = tuple[Sequence[float], float, int, Sequence[float]]
#: One rotated box of the obb branch: its four corners (``x, y``, fractions of the photo), its upright bounds, score
#: and class id.
DEFAULT_ROTATED = ((0.7, 0.6, 0.6, 0.3, 0.2, 0.4, 0.3, 0.7), (0.2, 0.3, 0.7, 0.7), 0.7, 0)
Rotated = tuple[Sequence[float], Sequence[float], float, int]


def _axis(dim: int, index: int, value: float) -> np.ndarray:
    out = np.zeros(dim, np.float32)
    out[index] = value
    return out


def letterbox_of(width: int, height: int, canvas: int) -> tuple[float, float, float]:
    """``(scale, pad_x, pad_y)`` of a ``width`` x ``height`` photo centred on a ``canvas`` square."""
    scale = min(canvas / width, canvas / height)
    return scale, (canvas - round(width * scale)) // 2, (canvas - round(height * scale)) // 2


def failed_answer(plan: wire.EnginePlan, status: str) -> EngineAnswer:
    """The answer for a photo the engine could not read: ``status`` is one of
    :data:`src.domain.decode_route.PREP_STATUSES`, no branch ran."""
    branches: dict[str, tuple[wire.BranchState, str]] = dict.fromkeys(
        plan.branches, ('error', wire.IMAGE_FAILED)
    )
    return EngineAnswer(status, wire.DECODED_NONE, branches, {})


def engine_answer(
    plan: wire.EnginePlan,
    width: int,
    height: int,
    *,
    route: str = 'gpu',
    failed_branch: str | None = None,
    canvas: int = DEFAULT_CANVAS,
    det_class: int = 1,
    embed_dim: int = 3,
    detections: np.ndarray | None = None,
    whole: np.ndarray | None = None,
    crop_vectors: np.ndarray | None = None,
    crop_jpegs: list[bytes] | None = None,
    jpeg: bytes = b'\xff\xd8crop',
    box_count: int | None = None,
    derived: wire.DerivedSpec | None = None,
    det_source: np.ndarray | None = None,
    detector_errors: list[dict[str, object]] | None = None,
    frame: int | None = 1,
    poses: Sequence[Pose] | None = None,
    classified: Sequence[tuple[int, float] | None] | None = None,
    rotated: Sequence[Rotated] | None = None,
) -> EngineAnswer:
    """The answer for a decoded ``width`` x ``height`` photo under ``plan``.

    ``detections`` (rows ``x1, y1, x2, y2, score, class`` in canvas pixels), ``whole`` (the frame
    vector), ``crop_vectors`` (one row per detection or box, before the plan picks rows) and
    ``crop_jpegs`` (one per detection or box) replace the fixed numbers. ``box_count`` is the
    number of stored boxes the caller sent: the plan has no ``detect`` then, so no detection
    tensor is answered, and the rows are the boxes'. With ``derived`` the engine has written the
    crops and thumbnails to the store: the answer holds their names, not their JPEGs.

    ``det_source`` (one detector index per detection row; zeros by default) says which of the plan's
    detectors gave each row; ``det_letterbox`` has one row per detector, each from the photo and that
    detector's own input size; ``detector_errors`` are the failed later detectors
    (``{"detector": 2, "error": "..."}``). ``frame`` is the orientation the pixels are in (lane N1);
    ``None`` answers none. ``poses`` are the people the ``pose`` branch answers (the fixed one when ``None``): their
    boxes follow the detections' in the crop rows, as the engine's crop list does. ``rotated`` are the rotated boxes
    of the ``obb`` branch (the fixed one when ``None``), whose upright bounds follow the people's. ``classified`` is the
    ``classify_crops`` branch's answer, one ``(class number, probability)`` per crop row, ``None`` for a box the engine
    did not send (every box is class 0 at 0.9 when ``None``)."""
    branches: dict[str, tuple[wire.BranchState, str]] = dict.fromkeys(plan.branches, ('ok', ''))
    if failed_branch is not None:
        branches[failed_branch] = ('error', wire.MODEL_ERROR)
    if detections is None:
        detections = np.array([[*DEFAULT_BOX, det_class]], np.float32)
    detections = np.asarray(detections, np.float32).reshape(-1, 6)
    # a plan with no detector (the pose model's crop list alone) has no detections to cut
    n_detected = (
        box_count if box_count is not None else detections.shape[0] if plan.runs('detect') else 0
    )
    people = list(poses if poses is not None else [DEFAULT_POSE]) if plan.runs('pose') else []
    turned = list(rotated if rotated is not None else [DEFAULT_ROTATED]) if plan.runs('obb') else []
    n = n_detected + len(people) + len(turned)
    classes = detections[:, 5].astype(np.int32) if box_count is None else None
    out: dict[str, np.ndarray | list[bytes]] = {
        engine_out.SIZE: np.array([width, height], np.int32),
        engine_out.LETTERBOX: np.array(letterbox_of(width, height, canvas), np.float64),
        engine_out.DET_SOURCE: np.zeros(detections.shape[0], np.int32)
        if det_source is None
        else np.asarray(det_source, np.int32),
        engine_out.DET_LETTERBOX: np.array(
            [
                letterbox_of(width, height, canvas),
                *(letterbox_of(width, height, e.input_size) for e in plan.more_detectors),
            ],
            np.float64,
        ),
        engine_out.DETECTOR_ERRORS: [json.dumps(detector_errors or []).encode()],
        engine_out.DET_BOXES: detections[:, :4],
        engine_out.DET_SCORES: detections[:, 4],
        engine_out.DET_CLASSES: detections[:, 5].astype(np.int32),
        engine_out.WHOLE_EMBEDDING: _axis(embed_dim, embed_dim - 1, 2.0)
        if whole is None
        else whole,
        engine_out.BLUR_SUMS: np.array([FRAME_BLUR, *([BOX_BLUR] * n)], np.int64),
        engine_out.BOX_EXPOSURE: np.array([FRAME_EXPOSURE, *([BOX_EXPOSURE_COUNTS] * n)], np.int64),
        engine_out.CROP_JPEGS: crop_jpegs if crop_jpegs is not None else [jpeg] * n,
        engine_out.POSE_BOXES: np.array([p[0] for p in people], np.float32).reshape(-1, 4),
        engine_out.POSE_KEYPOINTS: np.array([p[3] for p in people], np.float32).reshape(
            len(people), len(people[0][3]) if people else 0
        ),
        engine_out.POSE_SCORES: np.array([p[1] for p in people], np.float32),
        engine_out.POSE_CLASSES: np.array([p[2] for p in people], np.int32),
        engine_out.OBB_CORNERS: np.array([r[0] for r in turned], np.float32).reshape(-1, 8),
        engine_out.OBB_BOXES: np.array([r[1] for r in turned], np.float32).reshape(-1, 4),
        engine_out.OBB_SCORES: np.array([r[2] for r in turned], np.float32),
        engine_out.OBB_CLASSES: np.array([r[3] for r in turned], np.int32),
    }
    if plan.crop_classify is not None:
        answers = list(classified if classified is not None else [(0, 0.9)] * n)[:n]
        k = plan.crop_classify.top_k
        out[engine_out.CROP_CLASS_IDS] = np.array(
            [[a[0] if a else 0] * k for a in answers], np.int32
        ).reshape(len(answers), k)
        out[engine_out.CROP_CLASS_SCORES] = np.array(
            [[a[1] if a else 0.0] * k for a in answers], np.float32
        ).reshape(len(answers), k)
        out[engine_out.CROP_CLASSIFIED] = np.array([a is not None for a in answers], np.bool_)
    if derived is not None:
        out[engine_out.DERIVED_NAMES] = [
            *(f'{i:016x}_0.jpg'.encode() for i in range(n if derived.crops else 0)),
            *(f'{r}.jpg'.encode() for r in derived.renditions),
        ]
    if plan.runs('embed_crops'):
        # as the engine does: only the picked rows are embedded, their rows come first
        picked = np.ones(n, np.bool_)
        if classes is not None:
            limits = [plan.embed_classes, *(e.embed_classes for e in plan.more_detectors)]
            origin = out[engine_out.DET_SOURCE]
            for row in range(n_detected):
                limit = limits[int(origin[row])]
                if limit is not None:
                    picked[row] = int(classes[row]) in limit
        dim = len(out[engine_out.WHOLE_EMBEDDING])
        rows = (
            np.tile(_axis(dim, min(1, dim - 1), 3.0), (n, 1))
            if crop_vectors is None
            else np.asarray(crop_vectors, np.float32).reshape(n, dim)
        )
        out[engine_out.CROP_EMBEDDINGS] = rows[picked].astype(np.float32)
        out[engine_out.CROP_EMBEDDED] = picked
    if frame is not None:
        out[engine_out.FRAME] = np.array([frame], np.int32)
    wanted = {
        engine_out.SIZE,
        engine_out.FRAME,
        *wire.expected_outputs(plan, derived=derived is not None),
    }
    return EngineAnswer(
        wire.STATUS_OK, route, branches, {k: v for k, v in out.items() if k in wanted}
    )
