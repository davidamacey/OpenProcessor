"""The region detector: the frame engine runs the profile's detector inside given boxes."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.suppression import SuppressionSettings
from src.services.curation.ingest_gpu_decode import EngineFailure, call_engine, engine_failure_kind
from src.services.curation.ingest_models import ERROR_KIND_ENGINE_UNAVAILABLE
from src.services.detection.cascade_detect.candidate import RegionCandidate
from src.services.models import suppression as model_suppression


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.config import DetectionProfile
    from src.domain.content_ref import PhotoFile

logger = logging.getLogger(__name__)

Box = tuple[float, float, float, float]
_WHOLE_FRAME: Box = (0.0, 0.0, 1.0, 1.0)


class RegionDetector:
    """Runs a YOLO-style sub-region model inside each object's box, in the frame engine.

    The engine decodes the stored photo once, cuts each given box, letterboxes it to the model's
    input and answers the regions found, normalized to that box (the engine branch ``region``,
    ``INTERFACE.md`` section 8). The model is served by the engine's own model server; this class
    only names it and reads the answer.
    """

    def __init__(
        self,
        profile: DetectionProfile,
        *,
        confidence_floor: float | None = None,
        model_name: str | None = None,
    ) -> None:
        """Initialize the detector.

        Args:
            profile: Model identity and input shape for this region type. Required -- the caller
                resolves the active profile (or its own) rather than getting a silent default.
            confidence_floor: Override the profile's confidence floor.
            model_name: Override the model name; tests sometimes point at a stubbed model.
        """
        self.profile = profile
        self.confidence_floor = (
            confidence_floor if confidence_floor is not None else profile.confidence_floor
        )
        self.model_name = model_name or profile.detector_model
        self._planned: wire.EnginePlan | None = None

    async def _plan(self) -> wire.EnginePlan:
        """The plan every call of this detector sends: its stored suppression settings are read once
        (one database read per detector, not one per photo); a caller that wants a change built a
        new detector, which every page of work does."""
        if self._planned is None:
            self._planned = await self._build_plan()
        return self._planned

    async def _build_plan(self) -> wire.EnginePlan:
        fills = set(self.profile.letterbox_fill)
        if len(fills) != 1:
            raise ValueError(
                f'region_letterbox_fill_not_one_grey: {self.profile.letterbox_fill} (the engine '
                f'fills the canvas with one value)'
            )
        settings = await model_suppression.for_plan([self.model_name], floor=self.confidence_floor)
        spec = wire.RegionDetectorSpec(
            model=self.model_name,
            input_size=self.profile.input_size,
            letterbox_fill=fills.pop(),
            confidence_floor=self.confidence_floor,
            suppression=settings.get(self.model_name, SuppressionSettings()),
        )
        return wire.EnginePlan(branches=('region',), region_detector=spec)

    async def detect_batch_multi(
        self, photo: bytes | PhotoFile, boxes: Sequence[Box]
    ) -> list[list[RegionCandidate]]:
        """Every region above the confidence floor inside each of ``boxes`` of ``photo``.

        One engine call. The answer is aligned 1:1 with ``boxes``; each entry holds the
        candidates in that box's normalized frame (``[]`` on a floor miss, an engine failure or
        with no detector model configured).
        """
        if not boxes:
            return []
        empty: list[list[RegionCandidate]] = [[] for _ in boxes]
        if not self.model_name:
            return empty
        from src.app.resources import get_frame_engine_pool

        rows = np.asarray(boxes, np.float64).reshape(-1, 4)
        answer = await call_engine(
            get_frame_engine_pool(), photo, await self._plan(), rows, caller='region_stage'
        )
        if isinstance(answer, EngineFailure):
            if engine_failure_kind(answer) == ERROR_KIND_ENGINE_UNAVAILABLE:
                # Not a fact about the photo: "found nothing" would be written as a verdict.
                from src.core.exceptions import (
                    EngineUnavailableError,  # src.core imports this package
                )

                raise EngineUnavailableError(answer.detail)
            logger.warning('region_infer_failed: %s', answer.detail)
            return empty
        return self._candidates(answer.outputs, len(boxes)) or empty

    async def detect_multi(self, jpeg: bytes) -> list[RegionCandidate]:
        """Every region inside one picture (its whole frame), for a test run on a given crop."""
        [found] = await self.detect_batch_multi(jpeg, [_WHOLE_FRAME])
        return found

    def _candidates(self, outputs: dict[str, object], n_boxes: int) -> list[list[RegionCandidate]]:
        counts = np.asarray(outputs[engine_out.REGION_COUNTS]).reshape(-1)
        found = np.asarray(outputs[engine_out.REGION_BOXES], np.float64).reshape(-1, 4)
        scores = np.asarray(outputs[engine_out.REGION_SCORES], np.float64).reshape(-1)
        if len(counts) != n_boxes or int(counts.sum()) != len(found) or len(scores) != len(found):
            logger.warning('region_infer_wrong_rows: boxes=%d counts=%s', n_boxes, counts.tolist())
            return []
        out: list[list[RegionCandidate]] = []
        row = 0
        for count in counts:
            out.append(
                [
                    RegionCandidate(
                        bbox_norm=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                        score=float(s),
                        source=self.model_name,
                        rectangularity=None,
                    )
                    for b, s in zip(
                        found[row : row + int(count)], scores[row : row + int(count)], strict=True
                    )
                ]
            )
            row += int(count)
        return out
