"""OpenSearch document builders for the curation ingest service.

Split out of :mod:`src.services.curation.ingest` (which would otherwise
exceed the repo's 700-LOC ratchet) so the "how do we shape an ingest
result into an images/items document" logic has its own file, separate
from pipeline orchestration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.config.region_fields import get_region_fields
from src.config.region_state import RegionStatus
from src.domain.detector_ids import detector_id
from src.domain.embedding_state import EMBEDDED
from src.services.curation.region_scope import in_parent_classes
from src.services.detection.cascade_detect.sanity import class_provenance
from src.services.detection.geometry import crop_id
from src.services.detection.profile_registry import get_active_region_profile
from src.utils.vectors import float_list


if TYPE_CHECKING:
    from src.services.clustering.assign import Placement
    from src.services.curation.class_label import ItemLabel


# ``class_labeler`` recorded on every ingest-written items doc — the same
# id ``occ_upsert_bulk`` logs ingest writes under.
INGEST_CLASS_LABELER = 'ingest'

# Written by ingest from the detection itself and by no other writer, so the
# detector's answer stays comparable with whatever class later replaces it.
DETECTOR_FIELDS = (
    'detector_class_name',
    'detector_class_id',
    'detector_confidence',
    'box_detector',
    'box_detector_version',
)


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
    # principle, any other first-write labeler). When set,
    # build_item_doc() writes class_label_fields(label) instead of the
    # detector class fields above -- the single class-label writer
    # (src/services/curation/class_label.py) applies even to brand-new
    # items, not just updates to existing ones.
    label: ItemLabel | None = None
    # Provenance/split fields a labeler stamps on the new doc (a dataset
    # import's ``import_ids``, ``dataset_split``, ...). Written before
    # ``label``, so they can never override a class field.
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


def build_image_doc(
    *,
    image_id: str,
    image_path: str,
    source: str,
    width: int,
    height: int,
    imohash: str,
    now: str,
    vector_field: str,
    whole_frame_embedding: Any | None = None,
    source_identifier: str | None = None,
    ingest_run_id: str | None = None,
    decode_route: str | None = None,
) -> dict[str, Any]:
    """Build the single images-index document for one ingested photo.

    ``source_identifier`` is the client-supplied identifier for a
    byte-upload ingest (``POST /ingest/upload``) -- ``image_path`` there
    is now the server-persisted, servable path, so the client's own
    identifier (which need not exist on the server and previously WAS
    ``image_path``, before bytes were persisted) is kept in this
    separate field. ``None`` for a server-path ingest, where
    ``image_path`` already *is* the client-meaningful identifier.

    ``ingest_run_id`` is an optional client-supplied tag for one
    upload call, so ``GET /ingest/status?run_id=`` can scope counts to
    it.

    ``decode_route`` (:mod:`src.domain.decode_route`) is how the photo's pixels were decoded; this
    create is its only writer.
    """
    doc: dict[str, Any] = {
        'image_id': image_id,
        'image_path': image_path,
        'source': source,
        'width': width,
        'height': height,
        'imohash': imohash,
        'indexed_at': now,
        'original_resolution': f'{width}x{height}',
    }
    if whole_frame_embedding is not None:
        doc[vector_field] = float_list(whole_frame_embedding)
    if source_identifier is not None:
        doc['source_identifier'] = source_identifier
    if ingest_run_id is not None:
        doc['ingest_run_id'] = ingest_run_id
    if decode_route is not None:
        doc['decode_route'] = decode_route
    return doc


def build_item_doc(
    *,
    crop_id: str,
    image_id: str,
    image_path: str,
    source: str,
    request_id: str,
    bbox_norm: list[float],
    item: DetectedItem,
    now: str,
    crop_area_norm: float,
    crop_rank_in_image: int,
    vector_field: str,
    state_field: str,
    blur_full_var: float | None,
    blur_lap_var: float | None,
    blur_lap_ratio: float | None,
    region_status: RegionStatus | None = None,
) -> dict[str, Any]:
    """Build one items-index document for a single detected object.

    Field names match the mapping in ``src/clients/curation_opensearch/bodies_core.py``
    and the router queries in ``src/routers/curation/{crops,clusters,regions}.py``
    exactly — this is the first production writer of ``crop_area_norm``,
    ``crop_rank_in_image``, ``blur_lap_var``, ``blur_lap_ratio`` and
    the vector on the items index (``vector_field`` and ``state_field`` name where the item
    space of the bound project keeps them).

    When the item carries a ``class_detector``, the class-provenance
    fields (``class_detector``, ``class_detector_version``,
    ``class_labeler='ingest'``, ``class_labeled_at=now``) are stamped
    with the same shape every other class writer uses.

    ``region_status`` (see :func:`region_seed_status`) is written under
    ``RegionFields.status`` when given; the ingest upsert only applies it
    to an existing doc that has no status yet.
    """
    doc: dict[str, Any] = {
        'crop_id': crop_id,
        'image_id': image_id,
        'image_path': image_path,
        'source': source,
        'request_id': request_id,
        'bbox_norm': bbox_norm,
        'class_source': item.class_source,
        'confidence': float(item.score),
        'class_validated': False,
        'label_source': item.class_source,
        'test_holdout': False,
        'created_at': now,
        'updated_at': now,
        'crop_area_norm': round(crop_area_norm, 6),
        'crop_rank_in_image': crop_rank_in_image,
    }
    if blur_full_var is not None and blur_full_var > 0:
        doc['blur_full_var'] = blur_full_var
    if blur_lap_var is not None:
        doc['blur_lap_var'] = blur_lap_var
    if blur_lap_ratio is not None:
        doc['blur_lap_ratio'] = blur_lap_ratio
    if item.class_id is not None:
        doc['class_id'] = item.class_id
    if item.class_name:
        doc['class_name'] = item.class_name
    if item.proposal_name:
        # Diagnostic only — the primary detector's raw proposal name,
        # kept even when a secondary/ensemble detector or human relabel
        # later overrides class_id/class_name, so mismatches stay
        # auditable.
        doc['proposal_name'] = item.proposal_name
    for name in DETECTOR_FIELDS:
        if getattr(item, name) is not None:
            doc[name] = getattr(item, name)
    if item.placement is not None:
        doc.update(placement_fields(item.placement))
    if item.pe_embedding is not None:
        doc[vector_field] = float_list(item.pe_embedding)
        doc[state_field] = EMBEDDED
    elif item.embedding_state is not None:
        doc[state_field] = item.embedding_state
    if item.class_detector:
        doc.update(
            class_provenance(
                item.class_detector,
                item.class_detector_version or '1',
                labeler=INGEST_CLASS_LABELER,
                labeled_at=now,
            )
        )
    if region_status is not None:
        doc[get_region_fields().status] = region_status.value
    doc.update(item.extra_fields)
    if item.label is not None:
        from src.services.curation.class_label import class_label_fields

        doc.update(class_label_fields(item.label))
    return doc


__all__ = [
    'DETECTOR_FIELDS',
    'INGEST_CLASS_LABELER',
    'DetectedItem',
    'build_image_doc',
    'build_item_doc',
    'detector_crop_id',
    'region_seed_status',
]
