"""Wire models for items: the shared item document and the browse page.

Documentation/OpenAPI models only — handlers return
``src.services.curation.wire.serialize_item`` output directly. Leaf module
(re-exported by ``_common``).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

# Runtime import: pydantic resolves the annotation from module globals.
from src.domain.embedding_state import EmbeddingState
from src.schemas.curation.views import HiddenCounts, SortOption
from src.services.curation.reprocess_models import ReprocessRequest


class ClusterRef(BaseModel):
    """The served cluster of an item (the active partition's assignment)."""

    uid: str | None = None
    partition_id: str
    score: float | None = None
    margin: float | None = None
    display_no: int | None = Field(
        default=None,
        description='The number the serving partition gave the cluster; null until a list route '
        'looks it up or when no serving partition numbers it.',
    )


class ItemTextLine(BaseModel):
    """One OCR text line on the item crop (``box_norm`` in the item-crop
    frame; ``rel_height`` = line height / crop height)."""

    text: str | None = None
    box_norm: list[float] | None = None
    confidence: float | None = None
    rel_height: float | None = None


class AssistAttributeWire(BaseModel):
    """One suggested attribute: a pack-declared ``key``, its normalized
    ``value`` and the VLM's confidence."""

    key: str
    value: str
    confidence: Literal['high', 'medium', 'low']


class AssistBoxWire(BaseModel):
    box_id: str
    attributes: list[AssistAttributeWire] = Field(default_factory=list)


class ItemAssistWire(BaseModel):
    """The VLM's suggestions for an item from the newest assist run that
    answered it. Suggestions only: they never change the item's class or boxes,
    and a locked item carries them too (``class_name`` is what the VLM said)."""

    run_id: str
    run_created_at: str
    vlm_endpoint: str | None = None
    vlm_model: str | None = None
    prompt_pack: str | None = None
    prompt_pack_revision: int | None = None
    class_name: str | None = None
    class_confidence: Literal['high', 'medium', 'low'] | None = None
    attributes: list[AssistAttributeWire] = Field(default_factory=list)
    boxes: list[AssistBoxWire] = Field(default_factory=list)


class ItemCapture(BaseModel):
    """When and with what the photo was taken; never a coordinate. A list row carries the two
    times only (the rest null); `GET /crops/{id}` carries all of it. `taken_local` is wall-clock
    time without a zone; `taken_utc` is set only when the offset is known."""

    taken_local: str | None = None
    taken_utc: str | None = None
    offset_minutes: int | None = None
    time_source: str | None = None
    offset_source: str | None = None
    time_precision: str | None = None
    camera_make: str | None = None
    camera_model: str | None = None
    lens_model: str | None = None
    focal_length_mm: float | None = None
    focal_length_35mm: float | None = None
    orientation: int | None = None
    has_location: bool | None = None
    exif_status: str | None = None


class ItemDoc(BaseModel):
    """The wire item every item-returning endpoint emits.

    Documentation/OpenAPI model only: handlers return
    ``src.services.curation.wire.serialize_item`` output directly (a test
    pins this model's fields to that serializer's keys), so a stored value
    of an unexpected type never 500s a browse page. Region attributes use
    the fixed ``region_<attr>`` wire names.
    """

    id: str
    crop_id: str
    image_id: str = ''
    bbox_norm: list[float] = Field(default_factory=list)
    class_id: int | None = None
    class_name: str | None = ''
    class_source: str | None = ''
    # The detector/classifier score, whatever wrote the label.
    confidence: float | None = None
    # Per item space (keyed by space key): 'embedded' = has a vector in it; the other values
    # say why not. A space with no entry: written before the field existed, or not built yet.
    embedding_states: dict[str, EmbeddingState] = Field(default_factory=dict)
    # Confidence of the writer that set the label: the VLM category mapped
    # through high 0.92 / medium 0.70 / low 0.40 ('vlm'), or the classifier
    # score ('model'); null for human / merge / import / proposal labels.
    class_confidence: float | None = None
    class_confidence_source: Literal['vlm', 'model'] | None = None
    # label_source is nullable: VLM writers set it to None when
    # overwriting a prior validation tag.
    label_source: str | None = ''
    # Derived: class_validated OR region_validated.
    label_validated: bool = False
    class_validated: bool = False
    # The stored class name means no class of the project now (none has it, or more than one
    # could be meant): the item has no class until a person chooses one.
    class_unresolved: bool = False
    class_detector: str | None = None
    class_detector_version: str | None = None
    class_labeled_at: str | None = None
    class_labeler: str | None = None
    vlm_confidence: str | None = None
    # Provenance of the VLM's most recent write: the prompt pack
    # (`name@revision`), the endpoint (`name@revision`, or `env@<sha12>`)
    # and the resolved model that answered.
    vlm_prompt_pack: str | None = None
    vlm_endpoint: str | None = None
    vlm_model: str | None = None
    # When a VLM was last asked for this item's class, and why that attempt
    # gave no class (no_answer / no_match / invalid_index / unparseable);
    # null reason = it answered. An empty answer leaves the class untouched.
    vlm_class_attempted_at: str | None = None
    vlm_class_empty_reason: str | None = None
    # The VLM's class answer verbatim (for vlm_unmatched: the label it
    # named that is not in the registry).
    vlm_raw_class: str | None = None
    # VLM class suggestion: the registry class the VLM chose while the
    # label is unvalidated (class_source vlm / vlm_reclassified), or, for
    # vlm_new_class_pending, the proposed new class name with a null id.
    vlm_proposed_class_id: int | None = None
    vlm_proposed_class_name: str | None = None
    # What a one-key confirm applies: the VLM suggestion, else the current
    # class (name falls back to the raw unmatched VLM answer).
    proposed_class_id: int | None = None
    proposed_class_name: str = ''
    # The one name to show for the item and where it came from (class, proposed class, the
    # detector's own label, or none).
    display_name: str = ''
    display_name_kind: Literal['class', 'proposed', 'detector', 'none'] = 'none'
    needs_new_class: bool = False
    needs_new_class_note: str | None = None
    cluster: ClusterRef | None = None
    class_excluded: bool = False
    excluded_reason: str | None = None
    excluded_at: str | None = None
    review_dismissed_at: str | None = None
    # Accuracy audit (#119): drawn into a sample (null = never drawn), the batch
    # and time, the machine label it carried when drawn (name and class_source),
    # and, once a human labeled it, the verdict and the human's class.
    audit_sample: bool | None = None
    audit_batch_id: str | None = None
    audit_sampled_at: str | None = None
    audit_label_name: str | None = None
    audit_label_source: str | None = None
    audit_outcome: Literal['agree', 'detector_wrong', 'vlm_wrong', 'both_wrong'] | None = None
    audit_human_name: str | None = None
    # Ingest source tag.
    source: str = ''
    test_holdout: bool = False
    crop_rank_in_image: int | None = None
    crop_area_norm: float | None = None
    blur_lap_ratio: float | None = None
    clarity_label: Literal['soft', 'clear', 'sharp'] | None = None
    # "Dark", "Bright" or "Well exposed": the box's dark and bright pixel shares, in words.
    exposure_label: str | None = None
    rank_label: str | None = None
    proposal_name: str | None = None
    # The detector's own answer (set at ingest, never overwritten by a relabel):
    # its label in registry-name form, its raw score, and its registry id when the
    # label is a registry class.
    detector_class_name: str | None = None
    detector_class_id: int | None = None
    detector_confidence: float | None = None
    # The classify stage's answer for the item, whether or not its name is a project class (it is the item's
    # class only when it is one, and no person or higher source says otherwise).
    classifier_class_name: str | None = None
    classifier_confidence: float | None = None
    # Full-image open-vocabulary pass provenance: the target prompt that found
    # the item, the prompt set and revision that ran it, and the outline
    # (normalized (x, y) points in the source frame; null in list responses,
    # present on GET /crops/{id} and the items of GET /images/{image_id}).
    source_prompt: str | None = None
    open_vocab_set: str | None = None
    open_vocab_revision: int | None = None
    mask_polygon: list[list[float]] | None = None
    # A pose item's key points as ``[x, y, visibility]`` triples in the pose model's order, normalized to the
    # photo (null in list responses; present on GET /crops/{id} and the items of GET /images/{image_id}).
    keypoints: list[list[float]] | None = None
    # A rotated box's four corners as ``[x, y]`` points normalized to the photo, not clamped (a corner of a box
    # at the edge lies outside 0 to 1); null in list responses, like ``keypoints``.
    obb_corners: list[list[float]] | None = None
    probe_pred_class: Any = None
    probe_pred_class_id: int | None = None
    probe_pred_entropy: float | None = None
    # D1: null = the probe has no opinion (not scored yet, or the item's
    # class is outside the probe's class set — see probe_in_scope). The UI
    # must not offer an "accept model's class" action when this is null.
    probe_disagreement: bool | None = None
    # True once the probe has scored this item AND its class is one the
    # probe was trained on (probe_disagreement is then a real bool); False
    # when scored but out of the probe's class set (probe_disagreement is
    # then null, not agreement); null before the probe has scored it.
    probe_in_scope: bool | None = None
    # Probe checkpoint version tag -- the closest thing to a "probe run
    # id" today (see src.services.curation.probe_predictions).
    probe_model_version: str | None = None
    # Backend's own accept/no-accept decision (D1 follow-up): null mirrors
    # probe_in_scope/probe_disagreement (not scored yet); true only when
    # in-scope + disagreeing + the probe is confident enough
    # (the project's probe confidence floor); false otherwise,
    # including disagreeing-but-unsure. Only true offers "accept model's
    # class"; disagreeing-but-not-actionable shows "model unsure: <class>"
    # with no accept action. See src.services.curation.wire.probe_actionable.
    probe_actionable: bool | None = None
    mistakenness_score: float | None = None
    mistakenness_method: str | None = None
    mistakenness_version: str | None = None
    mistakenness_scored_at: str | None = None
    uniqueness_score: float | None = None
    near_dup_group_id: Any = None
    near_dup_group_size: int | None = None
    near_dup_is_representative: bool | None = None
    updated_at: str = ''
    thumbnail_url: str = ''
    # The item's box with its surroundings (`GET /crops/{id}/preview`; the client adds `pad`).
    preview_url: str = ''
    # The box: how many times a person has edited it (0 = never), who set it, and whether an
    # editor may move it (not for a person's own box), with the text to show for that.
    geometry_revision: int = 0
    geometry_source: Literal['detector', 'human', 'import'] = 'detector'
    geometry_locked: bool = False
    lock_label: str | None = None
    region_status: str | None = None
    region_reason: str | None = None
    region_rejection_reason: str | None = None
    # Human validation only (a human confirmed / drew / rejected it).
    region_validated: bool | None = None
    # The worker's auto-confirm policy accepted the box: an accepted but
    # not human-reviewed region (it stays in the region review queue).
    region_auto_confirmed: bool | None = None
    region_verified: bool | None = None
    region_verified_at: str | None = None
    region_verifier: str | None = None
    region_verifier_version: str | None = None
    region_visible: bool | None = None
    region_detector_chain: list[str] | None = None
    region_detected_at: str | None = None
    # Config-store provenance: the activated region profile
    # name/revision that produced this item's region write. Null for an
    # item never touched by a config-store-hot-reloadable worker write.
    region_profile: str | None = None
    region_profile_revision: int | None = None
    region_class_id: int | None = None
    region_label_source: str | None = None
    region_pairing: Any = None
    region_skip_verify: bool | None = None
    # Set when the region gate skipped the segmenter for this item (the item
    # sits in ``no_region_box`` without having been looked at); re-run it with
    # the reprocess filter ``region_gate_skipped``.
    region_gate_skip: str | None = None
    # The per-item box list plus its item-level summary fields. A box's own
    # data (state, geometry in both frames, score, detector, text, cluster
    # placement, thumbnail_url) is an element; element keys are fixed
    # strings.
    region_boxes: list[dict[str, Any]] = Field(default_factory=list)
    region_count: int = 0
    region_rejected_count: int = 0
    region_max_score: float | None = None
    region_set_complete: bool | None = None
    region_revision: int = 0
    # The lock rule, server-computed: a human- or import-owned label/box/verdict.
    label_locked: bool = False
    # Dataset-import provenance and split.
    import_ids: list[str] = Field(default_factory=list)
    dataset_split: str | None = None
    imported_at: str | None = None
    proposed_by_import: str | None = None
    on_negative_frame: bool = False
    import_standalone_region: bool = False
    proposal_chain: list[str] = Field(default_factory=list)
    # Project-combine provenance: the source project / item / image / split a
    # copied item came from, and a label conflict left for a human.
    origin_project: str | None = None
    origin_item_id: str | None = None
    origin_image_id: str | None = None
    origin_split: str | None = None
    # Where in the origin video a copied still was taken (seconds); null for a photo's own copy.
    origin_t_s: float | None = None
    combine_conflict: bool = False
    combine_conflict_origins: list[str] = Field(default_factory=list)
    combine_merged_origins: list[str] = Field(default_factory=list)
    # Every OCR line read on the item crop ([] when none / not yet read).
    item_text_lines: list[ItemTextLine] = Field(default_factory=list)
    # The VLM's assist-run suggestions; null when no run answered this item.
    assist: ItemAssistWire | None = None
    # Capture time (list rows) and camera details (item detail); null when none was read.
    capture: ItemCapture | None = None


class CropLocate(BaseModel):
    """``GET /crops/locate``: where a crop sits in the list the same filters and sort would serve."""

    crop_id: str
    in_view: bool
    index: int | None = Field(description='0-based position in the list; null when not in it.')
    total: int = Field(description='Items in the list; at most 10,000 when `total_capped`.')
    total_capped: bool = Field(
        default=False, description='The list has more items than `total` says.'
    )
    total_unknown: bool = Field(
        default=False, description='The count did not finish in time; `total` means nothing.'
    )
    index_capped: bool = Field(
        default=False,
        description='`index` is a lower bound: more than 10,000 items come before this one.',
    )
    cursor_before: str | None = Field(
        description='Pass as `cursor` to `GET /crops` for the page that starts at this crop; '
        'null for the first row and when not in the list.'
    )
    cursor_after: str | None = Field(
        description='Pass as `cursor` for the page right after this crop; null when not in the list.'
    )
    reason: Literal['not_found', 'filtered_out'] | None = Field(
        description='Why it is not in the list; null when in_view.'
    )
    reason_message: str | None = Field(description='The served sentence for `reason`.')


class CropsPageResponse(BaseModel):
    total: int = Field(description='Items in the list; at most 10,000 when `total_capped`.')
    total_capped: bool = Field(
        default=False, description='The list has more items than `total` says.'
    )
    total_unknown: bool = Field(
        default=False, description='The count did not finish in time; `total` means nothing.'
    )
    next_cursor: str | None = Field(
        description='Pass as `cursor` for the next page; null on the last page, and for the computed '
        'orders `outliers` and `diverse`, which serve one bounded page.'
    )
    limit: int
    crops: list[ItemDoc]
    sort_applied: str = Field(
        description="The applied sort id, the computed `order` when one ranked the page, or 'ids' for an id lookup."
    )
    sort_options: list[SortOption] = Field(
        description='Every sort id `sort` takes, with its label.'
    )
    empty_reason: Literal['no_items', 'no_match'] | None = Field(
        description='Why a zero-result list is empty; null when it has items.'
    )
    empty_message: str | None = Field(description='The served sentence for `empty_reason`.')
    # Only set for a pool-scale overlay ordering (order='outliers' /
    # 'diverse') — the operator-facing "from N crops in scope" caption
    # needs to know it's looking at a ranked overlay rather than the
    # default newest-first sort. Absent (None) for every other ordering.
    method: str | None = None
    version: str | None = None
    n_pool: int | None = None
    # Of n_pool, the items an ordering could not rank because they have no
    # vector (never embedded, or embedding failed); null for unordered pages.
    n_unembedded: int | None = None
    # With n_unembedded > 0: the embed request to POST to /reprocess (dry run first)
    # for the items the ordering could not rank; reads never embed. Null otherwise.
    suggested_reprocess: ReprocessRequest | None = None
    hidden: HiddenCounts | None = Field(
        default=None, description='What this page hides; null for an id lookup.'
    )


__all__ = [
    'AssistAttributeWire',
    'AssistBoxWire',
    'CropLocate',
    'CropsPageResponse',
    'ItemAssistWire',
    'ItemDoc',
    'ItemTextLine',
]
