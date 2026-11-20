"""What a detected object is while ingest handles it: :class:`DetectedItem`, its object id and the
region status and placement fields it starts with. Ingest writes the record, not a search document."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.config.region_state import RegionStatus
from src.domain.detector_ids import detector_id
from src.services.curation.region_scope import in_parent_classes
from src.services.detection.geometry import crop_id
from src.services.detection.profile_registry import get_active_region_profile


if TYPE_CHECKING:
    from src.services.clustering.assign import Placement
    from src.services.curation.class_label import ItemLabel


# ``class_labeler`` recorded on every ingest-written class.
INGEST_CLASS_LABELER = 'ingest'


def region_seed_status(item: DetectedItem | None = None) -> RegionStatus | None:
    """Region status a newly created item starts in, or ``None``.

    The region-detection worker only selects items already carrying a
    pending status (``scripts/curation/worker/cascade.py``), so with a
    region profile active every new item in the profile's scope
    (``parent_classes``, see :mod:`src.services.curation.region_scope`) is
    seeded ``pending_detection`` — otherwise nothing ever reaches the
    cascade. With no profile (the neutral default) the worker idles and
    nothing is written. Without ``item`` the answer is whether the region
    stage is on at all.
    """
    profile = get_active_region_profile()
    if profile is None:
        return None
    if item is not None and not in_parent_classes(
        profile.parent_classes, class_name=item.class_name, proposal_name=item.proposal_name
    ):
        return None
    return RegionStatus.PENDING_DETECTION


@dataclass
class DetectedItem:
    """One detected object on a source image, in the ingest pipeline's
    internal representation — full-image pixel-space bbox plus whatever
    the detector cascade attached before doc-building.
    """

    bbox_pixel: tuple[float, float, float, float]
    score: float
    class_id: int | None = None
    class_name: str | None = None
    class_source: str = 'unlabeled_proposal'
    proposal_name: str | None = None
    # What the primary detector itself said, kept apart from ``class_*`` (which a
    # later classifier, VLM or human overwrites): the label in registry-name form,
    # its raw score, and the registry id only when that label is a registry class.
    detector_class_name: str | None = None
    detector_class_id: int | None = None
    detector_confidence: float | None = None
    # Which detector found the BOX (its profile model name and version label), main detector
    # included; ``class_detector`` says where the class came from and changes. A person's move
    # clears the pair; a drawn or imported item has none.
    box_detector: str | None = None
    box_detector_version: str | None = None
    # Index of the detector in the run's list (0 is the main one); picks the object id, never stored.
    det_source: int = 0
    pe_embedding: Any | None = None  # np.ndarray | None, kept loose to avoid a numpy import here
    # Why there is no ``pe_embedding``; ignored when the vector is present.
    embedding_state: str | None = None
    # Where the serving partition placed the item at ingest (4F ``assign.place_new``); None when
    # the project has no serving partition for the item target.
    placement: Placement | None = None
    # Model name + version of whichever detector last set this item's
    # class/proposal (primary, or a secondary that overrode it).
    class_detector: str | None = None
    class_detector_version: str | None = None
    # set for a labeled object from a dataset import (or, in
    # principle, any other first-write labeler); its class comes from the label, not from the
    # detector class fields above.
    label: ItemLabel | None = None
    # Provenance/split fields a labeler stamps on the new item (a dataset
    # import's ``import_ids``, ``dataset_split``, ...).
    extra_fields: dict[str, Any] = field(default_factory=dict)


def detector_crop_id(
    image_id: str, bbox_norm: list[float] | tuple[float, ...], item: DetectedItem
) -> str:
    """The object id of ``item``'s box: the plain id for the main detector's box, the id that also
    holds the detector for a later detector's (``det_source`` above 0).

    Raises:
        ValueError: a later detector's item that names no ``box_detector`` (two detectors' equal
            boxes would share one id).
    """
    if item.det_source <= 0:
        return crop_id(image_id, bbox_norm)
    if not item.box_detector:
        raise ValueError(f'the box of detector {item.det_source} has no box_detector')
    return crop_id(
        image_id, bbox_norm, detector=detector_id(item.box_detector, item.box_detector_version)
    )


def placement_fields(placed: Placement) -> dict[str, Any]:
    """The item fields that record where the serving partition placed it."""
    return {
        'cluster_partition_id': str(placed.partition_id),
        'cluster_uid': None if placed.cluster_uid is None else str(placed.cluster_uid),
        'cluster_state': placed.state,
        'cluster_score': placed.score,
        'cluster_margin': placed.margin,
        'cluster_assigned_by': placed.assigned_by,
    }


__all__ = [
    'INGEST_CLASS_LABELER',
    'DetectedItem',
    'detector_crop_id',
    'region_seed_status',
]
