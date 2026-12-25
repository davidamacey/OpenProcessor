"""The classify answer of one engine call: each box's class by the classifier's own name, and the opinion it
becomes on the record.

The engine's branch ``classify_crops`` answers, for every box of its crop list (the detectors' boxes, then the pose
model's, or the request's stored boxes), the best classes of the plan's classifier and whether the box was sent. A
classifier's answer is an OPINION about the class of a box (``class_opinions``, source ``classifier``), never a new
item and never a claim:

* its name becomes the object's class only when it is one of the project's classes (resolved by NAME through
  :func:`~src.services.curation.ingest_policy.registry_name_index`; the model's class numbers never leave the
  reader);
* otherwise, or under :data:`~src.domain.ingest_class_sources.CLASSIFIER_CONFIDENT_MIN` (outcome ``low_conf``),
  the row holds no class, only the classifier's own name (``raw_class``) and confidence, and the fold leaves the
  detector's class, or a person's, as it is;
* a person's claim outranks every opinion, so a decision is never overwritten.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from src.config.settings import ServedModels
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.ingest_class_sources import CLASSIFIER_CONFIDENT_MIN
from src.services.curation.item_doc import Classification
from src.services.engine_classify import CLASSIFY_INPUT_SIZE, classify_spec_of
from src.utils.class_names import get_class_names, normalize_class_name


if TYPE_CHECKING:
    from collections.abc import Mapping


#: The ledger kind of a photo's classify pass (``done``, ``pending``, or ``skipped`` for ``stage_off``).
LEDGER_KIND: Final = 'classifier'


@dataclass(frozen=True)
class ClassifyOrigin:
    """The classifier that answered a photo's boxes. Its analyser is a row of kind ``classifier`` named like the
    model, with the plan's spec as its configuration."""

    model: str
    params: Mapping[str, Any]


def classify_origin(spec: wire.CropClassifySpec) -> ClassifyOrigin:
    return ClassifyOrigin(spec.model, spec.to_json())


def stage_off_origin() -> ClassifyOrigin:
    """The origin a photo stored without a classify run names in its ledger row: the configured model at the
    size it ships with. The row says no classifier ran; the analyser only names what would have."""
    return classify_origin(classify_spec_of(ServedModels.CLASSIFY_MODEL, CLASSIFY_INPUT_SIZE))


def classifications(
    outputs: Mapping[str, Any], spec: wire.CropClassifySpec, boxes: int
) -> list[Classification | None]:
    """The best class of each of the ``boxes`` rows of the answer, ``None`` for a box the engine did not send.

    Raises:
        ValueError: the answer has another number of rows, or a class number the model's labels give no name
            (a number is never used as a name).
    """
    sent = np.asarray(outputs[engine_out.CROP_CLASSIFIED], np.bool_).reshape(-1)
    ids = np.asarray(outputs[engine_out.CROP_CLASS_IDS]).reshape(-1, spec.top_k)
    scores = np.asarray(outputs[engine_out.CROP_CLASS_SCORES]).reshape(-1, spec.top_k)
    if not sent.shape[0] == ids.shape[0] == scores.shape[0] == boxes:
        msg = f'the engine answered {sent.shape[0]} classifications for {boxes} boxes'
        raise ValueError(msg)
    names = get_class_names(spec.model)
    out: list[Classification | None] = []
    for row, was_sent in enumerate(sent):
        if not was_sent:
            out.append(None)
            continue
        class_id = int(ids[row, 0])
        name = names.get(class_id)
        if name is None:
            msg = f'the classifier {spec.model} has no name for class {class_id}'
            raise ValueError(msg)
        out.append(Classification(name, float(scores[row, 0])))
    return out


def classifier_opinion(
    found: Classification, analyser_id: int, names: Mapping[str, tuple[int, str]]
) -> dict[str, Any]:
    """The ``class_opinions`` row (without ``item_key``) of one box's answer. ``names`` is the project's
    ``{normalized name: (class_id, class_name)}``; a name outside it, or an unsure answer, leaves the row without a
    class."""
    confident = found.confidence >= CLASSIFIER_CONFIDENT_MIN
    known = names.get(normalize_class_name(found.name)) if confident else None
    return {
        'analyser_id': analyser_id,
        'source': 'classifier',
        'class_name': known[1] if known else None,
        'class_id_hint': known[0] if known else None,
        'outcome': 'model' if confident else 'low_conf',
        'confidence': found.confidence,
        'raw_class': found.name,
        'op_id': None,
    }


__all__ = [
    'LEDGER_KIND',
    'ClassifyOrigin',
    'classifications',
    'classifier_opinion',
    'classify_origin',
    'stage_off_origin',
]
