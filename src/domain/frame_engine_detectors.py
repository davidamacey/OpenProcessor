"""The detector settings objects of the frame engine plan after the main detector: the later
detectors of ``more_detectors``, the detector of the branch ``region`` and the key-point model of
the branch ``pose`` (:mod:`src.domain.frame_engine_wire` parses them and checks the rules between
them). Pure dataclasses, standard library only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.domain.suppression import SuppressionSettings


#: Detectors in one plan, the main one included (more is the fault ``too_many_detectors``).
MAX_DETECTORS = 8


@dataclass(frozen=True)
class ExtraDetectorSpec:
    """A detector after the main one: its own letterbox. Its rows are boxes ready to use, as the main
    detector's. ``embed_classes`` are that detector's own class ids that get a crop vector; ``None``
    means every box it keeps."""

    model: str
    input_size: int
    letterbox_fill: int
    embed_classes: frozenset[int] | None = None
    suppression: SuppressionSettings = field(default_factory=SuppressionSettings)

    def to_json(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            'model': self.model,
            'input_size': self.input_size,
            'letterbox_fill': self.letterbox_fill,
        }
        if self.embed_classes is not None:
            body['embed_classes'] = sorted(self.embed_classes)
        if not self.suppression.is_empty:
            body['suppression'] = self.suppression.to_json()
        return body


@dataclass(frozen=True)
class RegionDetectorSpec:
    """The detector the branch ``region`` runs inside each of the request's ``boxes``."""

    model: str
    input_size: int
    letterbox_fill: int
    confidence_floor: float
    suppression: SuppressionSettings = field(default_factory=SuppressionSettings)

    def to_json(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            'model': self.model,
            'input_size': self.input_size,
            'letterbox_fill': self.letterbox_fill,
            'confidence_floor': self.confidence_floor,
        }
        if not self.suppression.is_empty:
            body['suppression'] = self.suppression.to_json()
        return body


@dataclass(frozen=True)
class PoseSpec:
    """The key-point model of the branch ``pose``: its own letterbox of the whole photo, rows of a
    box, a score, a class and the key points of that box."""

    model: str
    input_size: int
    letterbox_fill: int
    suppression: SuppressionSettings = field(default_factory=SuppressionSettings)

    def to_json(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            'model': self.model,
            'input_size': self.input_size,
            'letterbox_fill': self.letterbox_fill,
        }
        if not self.suppression.is_empty:
            body['suppression'] = self.suppression.to_json()
        return body
