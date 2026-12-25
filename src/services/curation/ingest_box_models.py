"""The models of a branch of their own that find boxes of a photo (the key-point model of ``pose``, the rotated-box
model of ``obb``): which one found an item, and the item a row of its answer becomes.

The engine answers their rows normalized to the displayed photo. Each becomes a
:class:`~src.services.curation.item_doc.DetectedItem` the ingest then treats as a detector's box:

* The box origin is the model, an analyser of the kind ``detector`` whose configuration is the plan's spec
  (:class:`BoxModelOrigin`). It is no entry of the project's ingest profile, so a re-detect never replaces such an
  item. A box that pairs by overlap with an existing item joins it as one more detection; a box with no partner is
  an item of its own (its id holds the model, ``detector_crop_id``).
* The class is the model's own label, by NAME: the item is an unlabeled proposal named like the label, which the
  ingest's class resolution by name turns into the registry class of that name, a machine label that is never
  validated. No class index is carried over.
* Its crop, its crop vector and its blur sums come from the same decode: the engine's crop list is the detectors'
  boxes, then the pose model's, then the rotated boxes' upright bounds, and ``GpuDecodeFrame.det_of`` addresses the
  rows in that order.
* A person a human or an import already decided is never rewritten: a box is found by the record's matcher like any
  detection, so it joins the item that holds the claims as one more detection, and the item's class and box stay as
  the person left them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal, get_args

from src.services.curation.item_doc import DetectedItem
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


BoxModelStage = Literal['pose', 'obb']
#: In the order their boxes follow the detectors' in the engine's crop list.
BOX_MODEL_STAGES: Final[tuple[BoxModelStage, ...]] = get_args(BoxModelStage)


@dataclass(frozen=True)
class BoxModelOrigin:
    """The model that found some of a photo's items: the box origin of those items. ``stage`` is its branch and the
    kind of the photo's ledger row; its analyser is a row of kind ``detector`` named like the model, with the plan's
    spec as its configuration."""

    stage: BoxModelStage
    model: str
    params: Mapping[str, Any]

    @property
    def pair(self) -> tuple[str, str | None]:
        """The box-origin pair the items name (such a model has no version label)."""
        return (self.model, None)


def box_model_item(
    model: str,
    label: str,
    box: Sequence[float],
    score: float,
    width: int,
    height: int,
    *,
    det_source: int,
    extra_fields: dict[str, Any],
) -> DetectedItem:
    """The item of one row of ``model``'s answer: ``box`` is its upright box, normalized to the displayed photo of
    ``width`` x ``height``; ``det_source`` is above the last detector's index, so the id holds the model."""
    x1, y1, x2, y2 = box
    return DetectedItem(
        bbox_pixel=(x1 * width, y1 * height, x2 * width, y2 * height),
        score=score,
        class_source=f'{model}_proposal',
        proposal_name=label,
        detector_class_name=normalize_class_name(label) or None,
        detector_confidence=score,
        class_detector=model,
        box_detector=model,
        det_source=det_source,
        extra_fields=extra_fields,
    )


__all__ = ['BOX_MODEL_STAGES', 'BoxModelOrigin', 'BoxModelStage', 'box_model_item']
