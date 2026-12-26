"""The pose answer of one engine call as items: one item per person the key-point model found.

The engine's branch ``pose`` answers the boxes, key points, scores and classes of the pose model of the plan
(:class:`~src.domain.frame_engine_wire.PoseSpec`), all normalized to the displayed photo. This module is the
pose side of :mod:`~src.services.curation.ingest_detector_items`: it turns those rows into
:class:`~src.services.curation.item_doc.DetectedItem` objects, which the ingest then treats as a detector's boxes.

* The box origin is the pose model, an analyser of the kind ``detector`` whose configuration is the plan's spec
  (:class:`PoseOrigin`). It is no entry of the project's ingest profile, so a re-detect never replaces a pose
  item. A pose box that pairs by overlap with an existing item joins it as one more detection (below); a pose box
  with no partner is an item of its own (its id holds the detector, ``detector_crop_id``).
* The class is the pose model's own label, by NAME (``person``): the item is an unlabeled proposal named like the
  label, which the ingest's class resolution by name turns into the registry class of that name, a machine label
  that is never validated. No class index is carried over.
* The key points are the flat ``x, y, visibility`` triples of the model's order, kept in ``extra_fields`` until the
  detection row writes them (``detections.keypoints``).
* A pose item gets its crop, its crop vector and its blur sums from the same decode: the engine's crop list is the
  detector's boxes followed by the pose boxes, and ``GpuDecodeFrame.det_of`` addresses the rows in that order.
* A person a human or an import already decided is never rewritten: a pose box is found by the record's matcher
  like any detection, so it joins the item that holds the claims as one more detection, and the item's class and
  box stay as the person left them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from src.config.settings import ServedModels
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.services.curation.item_doc import DetectedItem
from src.utils.class_names import normalize_class_name, resolve_class_name


if TYPE_CHECKING:
    from collections.abc import Mapping

#: The ledger kind of a photo's pose pass (``done``, or ``skipped`` for ``stage_off``).
LEDGER_KIND = 'pose'


@dataclass(frozen=True)
class PoseOrigin:
    """The pose model that found a photo's pose items: the box origin of those items. Its analyser is a row of kind
    ``detector`` named like the model, with the plan's spec as its configuration."""

    model: str
    params: Mapping[str, Any]

    @property
    def pair(self) -> tuple[str, str | None]:
        """The box-origin pair the items name (a pose model has no version label)."""
        return (self.model, None)


def pose_origin(spec: wire.PoseSpec) -> PoseOrigin:
    return PoseOrigin(spec.model, spec.to_json())


def stage_off_origin() -> PoseOrigin:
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
    detectors'). ``det_source`` is the item's index among the plan's detectors, after the last one."""
    return [
        DetectedItem(
            bbox_pixel=(
                row.box[0] * width,
                row.box[1] * height,
                row.box[2] * width,
                row.box[3] * height,
            ),
            score=row.score,
            class_source=f'{spec.model}_proposal',
            proposal_name=row.label,
            detector_class_name=normalize_class_name(row.label) or None,
            detector_confidence=row.score,
            class_detector=spec.model,
            box_detector=spec.model,
            det_source=det_source,
            extra_fields={'keypoints': list(row.keypoints)},
        )
        for row in pose_rows(outputs, spec)
    ]


__all__ = [
    'LEDGER_KIND',
    'PoseOrigin',
    'PoseRow',
    'pose_items',
    'pose_origin',
    'pose_rows',
    'stage_off_origin',
]
