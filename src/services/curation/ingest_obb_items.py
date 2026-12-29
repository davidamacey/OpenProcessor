"""The rotated-box answer of one engine call as items: one item per box the ``obb`` model found.

The engine's branch ``obb`` answers, per box, its four corners, its upright bounds, its score and its class
(:class:`~src.domain.frame_engine_wire.ObbSpec`; :mod:`~src.domain.frame_engine_outputs` says the canonical form and
the corner order). The item's box is the upright bounds, so every reader of a box works unchanged, and the corners
are kept in ``extra_fields`` until the detection row writes them (``detections.obb``).
:mod:`~src.services.curation.ingest_box_models` says what each item is.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from src.config.settings import ServedModels
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.services.curation.ingest_box_models import BoxModelOrigin, box_model_item
from src.utils.class_names import resolve_class_name


if TYPE_CHECKING:
    from collections.abc import Mapping

    from src.services.curation.item_doc import DetectedItem


#: The input side of the shipped rotated-box model, for a ledger row that names a model no plan ran.
OBB_INPUT_SIZE = 1024


def obb_origin(spec: wire.ObbSpec) -> BoxModelOrigin:
    return BoxModelOrigin('obb', spec.model, spec.to_json())


def stage_off_origin() -> BoxModelOrigin:
    """The origin a photo stored while ``obb`` is off names in its ledger row: the configured model at its shipped
    input size. The row says no rotated-box model ran; the analyser only names what would have."""
    from src.services.engine_obb import obb_spec_of

    return obb_origin(obb_spec_of(ServedModels.OBB_MODEL, OBB_INPUT_SIZE))


def obb_items(
    outputs: Mapping[str, Any], spec: wire.ObbSpec, width: int, height: int, *, det_source: int
) -> list[DetectedItem]:
    """One item per row of the obb answer, in the answer's order (the order of its crop rows, after the detectors'
    and the pose model's). ``det_source`` is above the last detector's index.

    Raises:
        ValueError: the outputs do not have one row each per box.
    """
    corners = np.asarray(outputs[engine_out.OBB_CORNERS], np.float32).reshape(-1, 8)
    boxes = np.asarray(outputs[engine_out.OBB_BOXES], np.float64).reshape(-1, 4)
    scores = np.asarray(outputs[engine_out.OBB_SCORES]).reshape(-1)
    classes = np.asarray(outputs[engine_out.OBB_CLASSES]).reshape(-1)
    return [
        box_model_item(
            spec.model, resolve_class_name(spec.model, int(class_id)), [float(v) for v in box], float(score),
            width, height, det_source=det_source, extra_fields={'obb': [float(v) for v in outline]},
        )
        for outline, box, score, class_id in zip(corners, boxes, scores, classes, strict=True)
    ]  # fmt: skip


__all__ = ['obb_items', 'obb_origin', 'stage_off_origin']
