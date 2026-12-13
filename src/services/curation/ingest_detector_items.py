"""The objects of every detector of one engine answer.

The engine answers the kept boxes of all of a plan's detectors in one list (the main detector's
first, then each later one's in plan order) and names the detector of each box (``det_source``) and
its letterbox (``det_letterbox``). Every detector keeps all of its own boxes: nothing is matched
between detectors, so two detectors that find the same car give two items.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np

from src.domain import frame_engine_outputs as engine_out
from src.services.curation.ingest_models import DetectorError


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.config import DetectionProfile
    from src.services.curation.ingest_detect import WholeImageDetector
    from src.services.curation.item_doc import DetectedItem


class DetectorSourceError(ValueError):
    """The engine named a detector the plan did not carry."""


def _letterbox_row(outputs: Mapping[str, Any], k: int) -> tuple[float, tuple[float, float]]:
    """``(scale, (pad_w, pad_h))`` of detector ``k``: ``letterbox`` for the main detector, its own
    row of ``det_letterbox`` for a later one."""
    row = (
        outputs[engine_out.LETTERBOX]
        if k == 0
        else np.asarray(outputs[engine_out.DET_LETTERBOX])[k]
    )
    scale, pad_w, pad_h = (float(v) for v in row)
    return scale, (pad_w, pad_h)


def items_for_detectors(
    outputs: Mapping[str, Any], detectors: Sequence[WholeImageDetector]
) -> list[DetectedItem]:
    """One item per box of the answer, in the answer's order, each decoded by the detector that
    gave it (its profile's classes, words and floor, its own letterbox) and carrying that
    detector's ``det_source``, ``box_detector`` and ``box_detector_version``.

    Raises:
        DetectorSourceError: a box names a detector index with no detector in ``detectors``.
    """
    boxes = np.asarray(outputs[engine_out.DET_BOXES]).reshape(-1, 4)
    scores = np.asarray(outputs[engine_out.DET_SCORES])
    classes = np.asarray(outputs[engine_out.DET_CLASSES])
    source = np.asarray(outputs[engine_out.DET_SOURCE]).reshape(-1)
    unknown = sorted({int(k) for k in source if not 0 <= int(k) < len(detectors)})
    if unknown:
        raise DetectorSourceError(
            f'the engine answered boxes of detector {unknown} but the plan has {len(detectors)}'
        )
    items: list[DetectedItem | None] = [None] * len(source)
    for k, detector in enumerate(detectors):
        rows = np.flatnonzero(source == k)
        if not len(rows):
            continue
        scale, pad = _letterbox_row(outputs, k)
        found = detector.decode_primary_row(boxes[rows], scores[rows], classes[rows], scale, pad)
        profile = detector.profile
        for row, item in zip(rows, found, strict=True):
            item.det_source = k
            item.box_detector, item.box_detector_version = detector_identity(profile)
            items[int(row)] = item
    return [item for item in items if item is not None]


def detector_identity(profile: DetectionProfile) -> tuple[str, str | None]:
    """The name and version of the detector a profile entry runs: its stored model, or the entry's
    name when the model is empty. The one spelling of a detector's identity (box origin, analyser
    row, the active profile's detector list)."""
    name = profile.detector_model if profile.detector_model else profile.name
    return name, profile.detector_version


def detector_errors(
    outputs: Mapping[str, Any], detectors: Sequence[WholeImageDetector]
) -> list[DetectorError]:
    """The later detectors the engine reports as failed, each with its plan index, its model and
    the engine's text; empty when none failed."""
    raw = np.asarray(outputs[engine_out.DETECTOR_ERRORS], dtype=object).reshape(-1)[0]
    failures = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
    errors = []
    for failure in failures:
        k = int(failure['detector'])
        profile = detectors[k].profile if 0 <= k < len(detectors) else None
        model = detector_identity(profile)[0] if profile is not None else str(k)
        errors.append(DetectorError(detector=k, model=model, error=str(failure['error'])))
    return errors


def decode_detector_answer(
    outputs: Mapping[str, Any], detectors: Sequence[WholeImageDetector]
) -> tuple[list[DetectedItem], list[DetectorError]]:
    """The items of the answer's boxes and the later detectors that failed: what every caller of
    a detect plan reads from the engine's outputs.

    Raises:
        DetectorSourceError: see :func:`items_for_detectors`.
    """
    return items_for_detectors(outputs, detectors), detector_errors(outputs, detectors)


__all__ = [
    'DetectorSourceError',
    'decode_detector_answer',
    'detector_errors',
    'detector_identity',
    'items_for_detectors',
]
