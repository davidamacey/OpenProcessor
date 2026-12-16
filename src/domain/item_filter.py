"""The item filter: the predicates a list, search, stats or selection route builds its query from.

A filter is a conjunction of predicates over stored items; a list inside one predicate is an OR.
The database layer (``src/db``) imports this module, so it holds no service import: the clause
builders that turn a filter into a query are in ``src/db/queries/item_filter/``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.domain.audit_math import AuditOutcome
from src.domain.embedding_state import EmbeddingState
from src.domain.exclude_reasons import ExcludeReason
from src.domain.geo_box import GeoBox, check_polygon
from src.domain.region_text import TextMatch
from src.domain.viz_box import VizBox, check_viz_box


__all__ = [
    'MAX_SELECTION_IDS',
    'QUERY_IDS_MAX',
    'FaceEyes',
    'ItemFilter',
    'Origin',
    'ReviewStatus',
    'manifest_form',
]

Origin = Literal['detector', 'sam3', 'human', 'import', 'drawn']
ReviewStatus = Literal['pending', 'validated', 'dismissed', 'excluded']
FaceEyes = Literal['open', 'closed']

# The most image or cluster ids one filter carries in a body; a query string stays at 200.
MAX_SELECTION_IDS = 5000
QUERY_IDS_MAX = 200


class ItemFilter(BaseModel):
    """Predicates over stored items. Every field unset = no constraint."""

    # ``region_text`` and ``item_text`` are text typed into a search: an error must not print them.
    model_config = ConfigDict(extra='forbid', hide_input_in_errors=True)

    class_names: list[str] = Field(default_factory=list)
    exclude_class_names: list[str] = Field(default_factory=list)
    conf_min: float | None = Field(default=None, ge=0.0, le=1.0)
    conf_max: float | None = Field(default=None, ge=0.0, le=1.0)
    # Box area as a fraction of its image.
    min_area: float | None = Field(default=None, ge=0.0, le=1.0)
    max_area: float | None = Field(default=None, ge=0.0, le=1.0)
    max_rank: int | None = Field(default=None, ge=1)
    origin: list[Origin] = Field(default_factory=list)
    embedding_state: list[EmbeddingState] = Field(default_factory=list)
    review_status: list[ReviewStatus] = Field(default_factory=list)
    # Ingest source tag (not the same thing as ``origin``).
    source: str | None = None
    class_id: int | None = None
    # The items' clusters in the served partition (UUIDs, OR); the facet chips of one cluster open it.
    cluster_uids: list[uuid.UUID] = Field(default_factory=list, max_length=MAX_SELECTION_IDS)
    import_id: str | None = None
    dataset_split: str | None = None
    label_source: str | None = None
    class_source: str | None = None
    label_validated: bool | None = None
    proposed_by_import: bool | None = None
    on_negative_frame: bool | None = None
    # True: only items one of whose detections carries key points (a person the pose model found, or an item of
    # another detector that a pose box joined); False: the others.
    has_pose: bool | None = None
    needs_new_class: bool | None = None
    review_dismissed: bool | None = None
    # Audited crops whose human verdict is one of these (the accuracy audit's report counts,
    # listed): a drawn crop a person labelled and whose label still stands.
    audit_outcome: list[AuditOutcome] = Field(default_factory=list)
    min_blur_ratio: float | None = Field(default=None, ge=0.0)
    # Box quality: keep out boxes whose absolute sharpness (Laplacian variance) is below ``min_box_sharpness``, or
    # whose larger dark or bright share is above ``max_box_exposure``. A box never measured is not hidden.
    min_box_sharpness: float | None = Field(default=None, ge=0.0)
    max_box_exposure: float | None = Field(default=None, ge=0.0, le=1.0)
    # Faces in a labeling project (stage ``face_traits``, plan 17 section 3.6): a face belongs to an item when its centre
    # lies inside the item's detection box on the same photo. ``closed`` keeps items with a judged face whose eyes are
    # closed, ``open`` every item without one; ``face_smiling`` is the same for a smile. ``min_face_sharpness`` keeps out
    # items with a face blurrier than it; a face never measured is not hidden. Nothing here reads a person or a vector.
    face_eyes: FaceEyes | None = None
    face_smiling: bool | None = None
    min_face_sharpness: float | None = Field(default=None, ge=0.0)
    classifier_conf_lt: float | None = Field(default=None, ge=0.0, le=1.0)
    item_text: str | None = Field(default=None, max_length=200)
    # Plate-text search on a box: the item has a box whose folded
    # text matches.
    region_text: str | None = Field(default=None, max_length=200)
    region_text_match: TextMatch = 'exact'
    # The detector's own class (``detector_class_name``, by NAME like ``class_names``).
    detector_class_names: list[str] = Field(default_factory=list)
    # The detector's confidence: ``detector_conf_min`` inclusive, ``detector_conf_max``
    # exclusive, so adjacent bands (the cluster facets' histogram bins) never overlap.
    detector_conf_min: float | None = Field(default=None, ge=0.0, le=1.0)
    detector_conf_max: float | None = Field(default=None, ge=0.0, le=1.0)
    # A review tab id (one of ``review_tabs.TABS``): only the items that
    # tab's queue matches, the same clauses ``GET /review/{tab}`` runs.
    review_tab: str | None = None
    # Provenance of an item a full-image SAM 3 pass wrote.
    open_vocab_set: str | None = None
    source_prompt: str | None = None
    # True: only items the region gate skipped (``region_gate_skip`` set; the
    # segmenter was never asked, so they are safe to re-run).
    region_gate_skipped: bool | None = None
    # Capture date range, inclusive days. Compared with the UTC capture time when the offset is
    # known and with the wall-clock time (as if UTC) when it is not.
    taken_from: dt.date | None = None
    taken_to: dt.date | None = None
    # Only items on these images (the map opens the list on the images of one cell).
    image_ids: list[str] = Field(default_factory=list, max_length=MAX_SELECTION_IDS)
    # Predicates about the item's image. Items carry no coordinate, so these are resolved to the
    # matching images first (``ImageJoin``) and snapped to the project's location policy.
    geo_bbox: GeoBox | None = None
    geo_polygon: list[tuple[float, float]] | None = None
    has_location: bool | None = None
    near_dup_group: uuid.UUID | None = None
    # A box drawn on the embedding scatter: the items whose cached projection point is inside it.
    viz_box: VizBox | None = None
    detectors: list[str] = Field(
        default_factory=list,
        max_length=QUERY_IDS_MAX,
        description=(
            'Items whose box came from one of these detectors (served ids, `name@version`, OR; '
            'every configuration of the name and version).'
        ),
    )
    in_training_set: bool | None = Field(
        default=None,
        description=(
            'true: the objects an export writes (validated, not excluded, not dismissed, box not '
            'from a detector switched off for training). false: objects with a class that are out '
            'by exclusion or by a switched-off detector; excluded ones list only with '
            '`include_excluded`. An object with no class is in neither list.'
        ),
    )
    excluded_reason: list[ExcludeReason] = Field(
        default_factory=list,
        description=(
            'Excluded objects whose exclusion reason is one of these (OR); lists only with '
            '`include_excluded`.'
        ),
    )

    @field_validator('viz_box')
    @classmethod
    def _viz_box_not_inverted(cls, box: VizBox | None) -> VizBox | None:
        return None if box is None else check_viz_box(box)

    @field_validator('geo_polygon')
    @classmethod
    def _polygon_ring(
        cls, vertices: list[tuple[float, float]] | None
    ) -> list[tuple[float, float]] | None:
        return None if vertices is None else check_polygon(vertices)

    def is_empty(self) -> bool:
        return self == type(self)()


TEXT_FIELDS: Final = ('region_text', 'region_text_match', 'item_text')
"""The fields of a filter that hold text typed into a search: a reading of plate text."""


def manifest_form(item_filter: ItemFilter | None) -> dict[str, Any] | None:
    """The filter as an export's ``manifest.json`` records it: every set field, except that the text
    fields give way to ``text_filter_used: true``. The manifest is copied into training sets and
    experiment artifacts, so it says that a text filter narrowed the export and never what it was."""
    if item_filter is None:
        return None
    recorded = item_filter.model_dump(exclude_defaults=True)
    dropped = [recorded.pop(field, None) for field in TEXT_FIELDS]
    return (
        {**recorded, 'text_filter_used': True} if any(v is not None for v in dropped) else recorded
    )
