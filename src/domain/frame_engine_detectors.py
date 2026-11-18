"""The detector settings objects of the frame engine plan after the main detector: the later
detectors of ``more_detectors`` and the detector of the branch ``region``
(:mod:`src.domain.frame_engine_wire` parses them and checks the rules between them). Pure
dataclasses, standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


#: Detectors in one plan, the main one included (more is the fault ``too_many_detectors``).
MAX_DETECTORS = 8
#: How a detector's rows reach the boxes: ``fused`` rows are boxes ready to use, ``raw`` output
#: needs the engine's own suppression.
DETECTOR_OUTPUTS = ('fused', 'raw')


@dataclass(frozen=True)
class ExtraDetectorSpec:
    """A detector after the main one: its own letterbox, ``confidence_floor`` and ``output``
    (:data:`DETECTOR_OUTPUTS`). ``embed_classes`` are that detector's own class ids that get a crop
    vector; ``None`` means every box it keeps."""

    model: str
    input_size: int
    letterbox_fill: int
    confidence_floor: float
    output: str
    embed_classes: frozenset[int] | None = None

    def to_json(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            'model': self.model,
            'input_size': self.input_size,
            'letterbox_fill': self.letterbox_fill,
            'confidence_floor': self.confidence_floor,
            'output': self.output,
        }
        if self.embed_classes is not None:
            body['embed_classes'] = sorted(self.embed_classes)
        return body


@dataclass(frozen=True)
class RegionDetectorSpec:
    """The detector the branch ``region`` runs inside each of the request's ``boxes``."""

    model: str
    input_size: int
    letterbox_fill: int
    confidence_floor: float
    output: str

    def to_json(self) -> dict[str, Any]:
        return {
            'model': self.model,
            'input_size': self.input_size,
            'letterbox_fill': self.letterbox_fill,
            'confidence_floor': self.confidence_floor,
            'output': self.output,
        }
