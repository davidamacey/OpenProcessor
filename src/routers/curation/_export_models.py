"""Request models for the YOLO and single-class exports."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# Runtime import: pydantic resolves the Literal annotation from module globals.
from src.domain.item_filter import ItemFilter
from src.schemas.curation.exports import ExportName


class ExportYoloRequest(BaseModel):
    # G-16: this endpoint used to silently ignore unknown keys (e.g. a
    # 'classes' field a caller expected to narrow the export, which
    # actually lives on ExportSingleClassRequest / train include_classes).
    # 422 on typos/misplaced fields instead of quietly exporting everything.
    model_config = ConfigDict(extra='forbid')

    # The folder the export is written to; null names it by the UTC timestamp.
    export_name: ExportName | None = None
    # Narrow the exported items with the shared item filter (class names,
    # confidence band, box size, origin, ...); recorded in manifest.json.
    item_filter: ItemFilter | None = None
    # Free-form version tag (e.g. 'v7.0a'). Recorded in manifest.json only.
    version_tag: str = ''
    # RNG seed for the stratified split. Recording it in the manifest is what
    # makes an export re-derivable.
    seed: int = 42
    # Cap on exported source images (a class-balanced sample; every object
    # on a kept image stays). None = full export.
    max_images: int | None = None
    # Keep one image per near-duplicate group of the project's current run
    # (a burst collapses to one image); 409 when the project has no run yet.
    collapse_near_duplicates: bool = False
    # False (default): an image that also holds unreviewed objects (or
    # objects on a class the export leaves out) is exported with its
    # validated objects labeled; the manifest counts the rest, and training
    # preflight warns, because a detector learns unlabeled objects as
    # background. True: leave such images out.
    require_fully_labeled_images: bool = False
    # 'keep_imported' (default) keeps the split a dataset import filed each
    # frame under; 'recompute' ignores it and splits by the exporter's rule.
    split_mode: Literal['keep_imported', 'recompute'] = 'keep_imported'
    # Write an imported reviewed-negative frame as an empty label file when
    # its negative_for covers every class this export has objects for.
    include_negative_frames: bool = True
    # Served detector ids (`name@version`) whose objects this export leaves out, instead of the
    # project's saved training-set choice. null = use the saved choice; [] = every detector in.
    # 422 when an id is not a detector of the project. Recorded in manifest.json.
    excluded_detectors: list[str] | None = None


class ExportSingleClassRequest(BaseModel):
    """Body for the narrowed single-class / class-subset dataset export.

    Positives come from either the items' own class-labeled boxes
    (``box_source='item'``) or their region-of-interest sub-annotation
    (``box_source='region'``). All ``detected`` positives and all human
    ``false_positive`` hard negatives are kept in full; ``empty_bg_ratio``
    adds a small sample of genuinely empty frames as a fraction of
    positives so the detector still sees some no-target images.
    """

    model_config = ConfigDict(extra='forbid')

    export_name: ExportName | None = None
    version_tag: str = ''
    # Registry class ids forming this export's vocabulary, IN ORDER — the
    # dense label id written into the .txt files is the index into this
    # list. Required for box_source='item'; an optional parent-class
    # filter for box_source='region' (empty = every item's region).
    class_ids: list[int] = Field(default_factory=list)
    # 'item' = each item's own bbox_norm; 'region' = its region-of-interest.
    box_source: Literal['item', 'region'] = 'item'
    # data.yaml class name for the single region class in region mode.
    region_class_name: str = 'region'
    # Directory name under the export root; also the manifest's default
    # dataset identity. Keeps this export's artifacts and its own
    # `current` symlink separate from the multi-class export root.
    profile_name: ExportName = 'single_class'
    # RNG seed for the cap sample + the split. Recorded in the manifest,
    # which is what makes an export re-derivable.
    seed: int = 42
    skip_test_split: bool = False
    # Fraction of positives to add as target-free frames (0.1 == 1 per 10).
    empty_bg_ratio: float = 0.1
    # Sample at most this many positive frames; None == all.
    max_positive_images: int | None = None
    # Keep one frame per near-duplicate group of the project's current run
    # (a burst collapses to one frame); 409 when the project has no run yet.
    collapse_near_duplicates: bool = False
    # 'whole_frame' (full source frame) or 'item_crop' (parent item crop
    # with the region re-projected) — for whole-image vs crop training
    # A/B. 'item_crop' requires box_source='region'.
    image_mode: Literal['whole_frame', 'item_crop'] = 'whole_frame'
    # Longest output side in px: 640 for rapid iteration, 1280 for the full run.
    img_max_side: int = 1280
    # False writes labels + artifacts only (fast dry run, no pixel copy).
    copy_images: bool = True
    # 'keep_imported' (default) keeps the split a dataset import filed each
    # frame under; 'recompute' ignores it and splits by the exporter's rule.
    split_mode: Literal['keep_imported', 'recompute'] = 'keep_imported'
    # As on ExportYoloRequest: replaces the saved training-set choice for this export (region
    # exports follow it too).
    excluded_detectors: list[str] | None = None
    # Write plate_text.jsonl next to the labels: one line per exported region box with its class
    # name and its reading (text, tier, reader, agreement). Off by default; with it off no reading
    # is in any exported file. Needs box_source='region' (422) and a project whose mode of text on
    # objects is not off (400 `plate_text_off`). manifest.json records that it was used.
    include_plate_text: bool = False


class SingleClassSplitCounts(BaseModel):
    train: int
    val: int
    test: int


class ExportSingleClassResponse(BaseModel):
    """``POST /export/single_class``: the finished export's integrity envelope."""

    status: Literal['success']
    profile_name: str
    export_name: str
    version_tag: str
    dataset_sha: str
    frozen_test_sha: str
    split_counts: SingleClassSplitCounts
    image_count: int
    class_count: int
    positive_images: int
    background_images: int
    positives_zero_warning: bool = Field(
        description='True when the dataset has no positives and cannot train a detector.'
    )
    images_not_copied: int = Field(
        description='Images left out because their picture could not be found or copied (0 when '
        'all are there). An export that left any out is not made the current one.'
    )
    warning: str | None = Field(
        description='The served words of what was left out and what to do; null otherwise.'
    )
    started_at: str | None
    finished_at: str | None


class ExportSingleClassStatus(BaseModel):
    """``GET /export/single_class/status``.

    ``idle`` carries only ``status``, ``last_run`` and ``profile_name``; ``unknown`` adds
    ``export_name``; ``success`` adds the manifest fields (``null`` when the manifest lacks
    one). Served with ``response_model_exclude_unset`` so a branch never gains keys.
    """

    status: Literal['idle', 'unknown', 'success']
    last_run: str | None = None
    profile_name: str
    export_name: str | None = None
    dataset_kind: str | None = None
    dataset_sha: str | None = None
    frozen_test_sha: str | None = None
    class_count: int | None = None
    class_names: list[str] | None = None
    image_count: int | None = None
    positive_images: int | None = None
    background_images: int | None = None
    false_positive_background_images: int | None = None
    positives_zero_warning: bool | None = None
    split_counts: dict[str, Any] | None = None
