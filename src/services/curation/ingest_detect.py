"""A detector's rows as items for the curation ingest pipeline.

The frame engine runs every detector (:mod:`src.services.curation.ingest_gpu_decode`); this module
turns one detector's rows into :class:`~src.services.curation.item_doc.DetectedItem` lists. It is
driven by :class:`~src.config.DetectionProfile`: no model name, class taxonomy or input size is
hardcoded.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.ingest_profiles import model_class_name, proposer_label
from src.domain.image_geometry import undo_letterbox
from src.services.curation.detector_class_map import registry_class_for
from src.services.curation.ingest_policy import registry_name_index
from src.services.curation.item_doc import DetectedItem
from src.utils.class_names import normalize_class_name


if TYPE_CHECKING:
    import numpy as np

    from src.clients.curation_opensearch import ClassRegistryFile
    from src.config import DetectionProfile


RAW_OUTPUT = 'output0'


class WholeImageDetector:
    """One detector profile's decoding of the engine's rows into items."""

    def __init__(self, *, registry: ClassRegistryFile, profile: DetectionProfile) -> None:
        self.registry = registry
        self.profile = profile

    def decode_primary_row(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        classes: np.ndarray,
        scale: float,
        pad: tuple[float, float],
    ) -> list[DetectedItem]:
        """Decode one image's detections (``boxes`` in letterboxed network-input pixels, one
        row per real detection, as :class:`~src.clients.model_adapters.FusedDetAdapter`
        returns them) into items.

        A detection below ``profile.confidence_floor`` stays an unlabeled
        proposal: its class fields are left unset but the proposed name
        and raw score are kept for lineage. A non-empty
        ``profile.class_ids`` drops detections of any other class. With
        ``profile.assigns_class`` false every detection is an unlabeled
        ``{name}_proposal`` carrying the proposer's own label. With it true the registry class is
        the active one named like the model's output (never the output index); a model name
        with no such class stays an unlabeled ``{name}_low_conf`` proposal.
        """
        floor = self.profile.confidence_floor
        by_name = registry_name_index(self.registry) if self.profile.assigns_class else {}

        out: list[DetectedItem] = []
        for box, score, cls in zip(boxes, scores, classes, strict=True):
            full = undo_letterbox(
                (float(box[0]), float(box[1]), float(box[2]), float(box[3])), scale, pad
            )
            cls_id = int(cls)
            conf = float(score)
            if not self.profile.assigns_class:
                # Generic proposer: its class ids are not registry ids, so
                # never label from them -- keep its own label for lineage.
                out.append(
                    DetectedItem(
                        bbox_pixel=full,
                        score=conf,
                        class_source=f'{self.profile.name}_proposal',
                        proposal_name=(label := proposer_label(self.profile, cls_id)),
                        detector_class_name=normalize_class_name(label) or None,
                        detector_confidence=conf,
                        class_detector=self.profile.detector_model or self.profile.name,
                        class_detector_version=self.profile.detector_version,
                    )
                )
                continue
            model_name = model_class_name(self.profile, cls_id)
            found = registry_class_for(self.profile, cls_id, by_name)
            registry_id, class_name = found if found is not None else (None, None)
            confident = conf >= floor and found is not None
            out.append(
                DetectedItem(
                    bbox_pixel=full,
                    score=conf,
                    class_id=registry_id if confident else None,
                    class_name=class_name if confident else None,
                    class_source=(
                        f'{self.profile.name}_model'
                        if confident
                        else f'{self.profile.name}_low_conf'
                    ),
                    proposal_name=class_name or model_name,
                    detector_class_name=normalize_class_name(model_name or class_name or '')
                    or None,
                    detector_class_id=registry_id,
                    detector_confidence=conf,
                    class_detector=self.profile.detector_model or self.profile.name,
                    class_detector_version=self.profile.detector_version,
                )
            )
        return out


__all__ = ['WholeImageDetector']
