"""The pose answer of one engine call as items: one item per person the key-point model found.

The engine's branch ``pose`` answers the boxes, key points, scores and classes of the pose model of the plan
(:class:`~src.domain.frame_engine_wire.PoseSpec`), all normalized to the displayed photo. This module reads those
rows; :mod:`~src.services.curation.ingest_box_models` says what each item is. The key points are the flat
``x, y, visibility`` triples of the model's order, kept in ``extra_fields`` until the detection row writes them
(``detections.keypoints``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from src.config.settings import ServedModels
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.services.curation.ingest_box_models import BoxModelOrigin, box_model_item
from src.utils.class_names import resolve_class_name


if TYPE_CHECKING:
    from collections.abc import Mapping

    from src.services.curation.item_doc import DetectedItem


def pose_origin(spec: wire.PoseSpec) -> BoxModelOrigin:
    return BoxModelOrigin('pose', spec.model, spec.to_json())


def stage_off_origin() -> BoxModelOrigin:
    """The origin a photo stored while ``pose`` is off names in its ledger row: the configured model at the
    size the plan falls back to. The row says no pose model ran; the analyser only names what would have."""
    from src.services.engine_inference import DEFAULT_DETECTOR_SIZE, DETECTOR_FILL

    return pose_origin(wire.PoseSpec(ServedModels.POSE_MODEL, DEFAULT_DETECTOR_SIZE, DETECTOR_FILL))


@dataclass(frozen=True)
class PoseRow:
    """One person of the pose answer: the model's own class label, the box normalized to the displayed frame, the
    score and the flat ``x, y, visibility`` key points in the model's order."""

    label: str
    box: tuple[float, float, float, float]
    score: float
    keypoints: tuple[float, ...]


def pose_rows(outputs: Mapping[str, Any], spec: wire.PoseSpec) -> list[PoseRow]:
    """The rows of the pose answer, in the answer's order. The one reader of the answer: a photo's items
    (:func:`pose_items`) and the boxes of a video's still are made from it."""
    boxes = np.asarray(outputs[engine_out.POSE_BOXES], np.float64).reshape(-1, 4)
    scores = np.asarray(outputs[engine_out.POSE_SCORES]).reshape(-1)
    classes = np.asarray(outputs[engine_out.POSE_CLASSES]).reshape(-1)
    points = np.asarray(outputs[engine_out.POSE_KEYPOINTS], np.float32)
    # one flat row per person; numpy cannot infer the row length of no person (``reshape(0, -1)`` raises)
    points = points.reshape(len(boxes), points.size // len(boxes) if len(boxes) else 0)
    return [
        PoseRow(
            resolve_class_name(spec.model, int(class_id)),
            (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
            float(score),
            tuple(float(v) for v in flat),
        )
        for box, score, class_id, flat in zip(boxes, scores, classes, points, strict=True)
    ]


def pose_items(
    outputs: Mapping[str, Any], spec: wire.PoseSpec, width: int, height: int, *, det_source: int
) -> list[DetectedItem]:
    """One item per row of the pose answer, in the answer's order (the order of the crop rows after the
    detectors'). ``det_source`` is above the last detector's index."""
    return [
        box_model_item(
            spec.model, row.label, row.box, row.score, width, height,
            det_source=det_source, extra_fields={'keypoints': list(row.keypoints)},
        )
        for row in pose_rows(outputs, spec)
    ]  # fmt: skip


__all__ = [
    'PoseRow',
    'pose_items',
    'pose_origin',
    'pose_rows',
    'stage_off_origin',
]
