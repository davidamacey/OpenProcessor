"""Profiles, results and artifact names shared by the dataset exporters.

:class:`~src.services.curation.export.GenericYoloExportService` (the
multi-class exporter) and
:class:`~src.services.curation.export_single_class.SingleClassExportService`
(the class-subset exporter) write the same artifact set next to a dataset,
so the filenames and the per-split counter live here once. Each exporter's
own knobs (``ExportProfile`` / ``SingleClassExportProfile``) and result
envelope sit beside them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal


if TYPE_CHECKING:
    from src.services.curation.export_split import SplitMode


BoxSource = Literal['item', 'region']

# Artifacts written next to every dataset. `GET /curation/export/registry/{artifact}`
# serves ARTIFACT_FILENAMES read-only: a fixed, whitelisted set, never
# derived from user input.
MANIFEST_FILENAME = 'manifest.json'
DATA_YAML_FILENAME = 'data.yaml'
CLASS_REGISTRY_FILENAME = 'class_registry.json'
LABEL_STATS_FILENAME = 'label_stats.json'
STRATUM_MAP_FILENAME = 'stratum_map.json'
# Written only when the export is asked for the readings of its boxes (``include_plate_text``);
# not an ``ARTIFACT_FILENAMES`` entry, so no route serves it.
PLATE_TEXT_FILENAME = 'plate_text.jsonl'

ARTIFACT_FILENAMES: dict[str, str] = {
    'manifest': MANIFEST_FILENAME,
    'data_yaml': DATA_YAML_FILENAME,
    'class_registry': CLASS_REGISTRY_FILENAME,
    'label_stats': LABEL_STATS_FILENAME,
}

REGISTRY_ARTIFACT_CONTENT_TYPES: dict[str, str] = {
    'class_registry.json': 'application/json',
    'data.yaml': 'application/x-yaml',
    'manifest.json': 'application/json',
    'label_stats.json': 'application/json',
}


@dataclass(frozen=True)
class ExportProfile:
    """Deployment-tunable export knobs."""

    name: str = 'default'
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    # test_ratio is whatever remains: 1 - train_ratio - val_ratio.


@dataclass(frozen=True)
class BoxReading:
    """What an export written with ``include_plate_text`` says of one exported box: the box's
    own id and its stored reading (the reading's fields are ``None`` for a box that has none)."""

    box_id: str
    text: str | None = None
    tier: str | None = None
    reader: str | None = None
    agreement: str | None = None


@dataclass
class SplitCounts:
    train: int = 0
    val: int = 0
    test: int = 0

    def to_dict(self) -> dict[str, int]:
        return {'train': self.train, 'val': self.val, 'test': self.test}


@dataclass(frozen=True)
class ExportPreview:
    """What an export with the same options would write, counted without writing anything.
    ``warning`` is the served reason to think twice (nothing, or mostly nothing, would be
    exported), null otherwise."""

    image_count: int
    object_count: int
    images_dropped_not_fully_labeled: int
    images_with_unlabeled_items: int
    unlabeled_items_on_exported_images: int
    warning: str | None


@dataclass
class ExportResult:
    """What one export wrote. ``split_counts`` / ``image_count`` count
    images; ``split_object_counts`` / ``object_count`` count label lines."""

    export_dir: str
    version_tag: str
    dataset_sha: str
    split_counts: SplitCounts
    image_count: int
    class_count: int
    classes_with_objects: int
    started_at: str
    finished_at: str
    object_count: int = 0
    split_object_counts: SplitCounts = field(default_factory=SplitCounts)
    unlabeled_items_on_exported_images: int = 0
    images_with_unlabeled_items: int = 0
    images_dropped_not_fully_labeled: int = 0
    skipped_items: dict[str, int] = field(default_factory=dict)
    images_not_copied: int = 0

    @property
    def export_name(self) -> str:
        return Path(self.export_dir).name


@dataclass(frozen=True)
class SingleClassExportProfile:
    """Deployment-supplied configuration for one narrowed export.

    This is the whole reason the exporter is generic: a deployment names
    its own target classes, its own region vocabulary and its own output
    location here, instead of the exporter hardcoding any of them.
    """

    # Directory name under the export root, and the default dataset
    # identity recorded in the manifest. Keeps a narrowed export's
    # artifacts (and its own `current` symlink) out of the multi-class
    # export root, so the two can never clobber each other.
    name: str = 'single_class'

    # Ordered registry class ids forming this export's vocabulary. One id
    # is the single-class case; several is a class-subset export. The
    # dense label id written into the .txt files is the INDEX INTO THIS
    # TUPLE, so the ordering here is the dataset's class order and is
    # frozen into class_registry.json's export_id_map.
    #
    # Required for box_source='item'. For box_source='region' it is
    # instead an optional filter on which parent items' regions are
    # collected (empty = every item's region).
    class_ids: tuple[int, ...] = ()

    # Where each label box comes from: the item's own `bbox_norm`, or the
    # item's region-of-interest sub-annotation (its region box).
    box_source: BoxSource = 'item'

    # Class name for the region vocabulary in region mode, where the
    # single exported class is the region itself rather than a registry
    # entry. Purely a label in data.yaml.
    region_class_name: str = 'region'

    train_ratio: float = 0.8
    val_ratio: float = 0.1
    # test_ratio is whatever remains: 1 - train_ratio - val_ratio.

    current_link_name: str = 'current'

    # Recorded in the manifest so a consumer can tell a narrowed export
    # from a full multi-class one without inspecting data.yaml. Read by
    # `src/services/training/preflight_checks.py`'s single-class preflight branch.
    dataset_kind: str = 'single_class'

    # 'keep_imported' honours the split a dataset import filed each frame
    # under (``dataset_split``); 'recompute' ignores it.
    split_mode: SplitMode = 'keep_imported'

    # Served ids of the detectors switched off for this export, replacing the project's saved
    # training-set choice; ``None`` uses the saved choice. The choice applies to region exports too.
    excluded_detectors: tuple[str, ...] | None = None


@dataclass
class SingleClassExportResult:
    export_dir: str
    version_tag: str
    dataset_sha: str
    frozen_test_sha: str
    split_counts: SplitCounts
    image_count: int
    class_count: int
    positive_images: int
    background_images: int
    started_at: str
    finished_at: str
    images_not_copied: int = 0

    @property
    def export_name(self) -> str:
        return Path(self.export_dir).name
