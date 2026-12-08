"""Dataset-import issue vocabulary: a stable, served catalog of
codes, so ``GET /datasets/formats`` never needs a hardcoded copy on the
client.

Every code a reader (``yolo.py``, ``coco.py``, ``op_export.py``), the
mapping (``mapping.py``) or the job emits is here, plus the
DatasetIssue/DatasetIssueSample shapes ``scan.py`` and the routes build
responses from. Adding a code is additive; renaming one is breaking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


Severity = Literal['error', 'warning', 'info']


@dataclass(frozen=True)
class IssueSpec:
    severity: Severity
    blocking: bool
    bypassable: bool
    label: str


# Served by GET /datasets/formats so the GUI hardcodes none of it.
ISSUE_CATALOG: dict[str, IssueSpec] = {
    'dataset_path_not_allowed': IssueSpec('error', True, False, 'Dataset path is not allowed'),
    'format_undetected': IssueSpec('error', True, False, 'Could not detect a dataset format'),
    'dataset_too_large': IssueSpec('error', True, False, 'Dataset exceeds the preview file limit'),
    'dataset_file_too_large': IssueSpec(
        'error', True, False, 'A label, annotation or manifest file is over the size cap'
    ),
    'data_yaml_invalid': IssueSpec('error', True, False, 'data.yaml is invalid'),
    'data_yaml_names_missing': IssueSpec('error', True, False, 'data.yaml has no class names'),
    'data_yaml_names_sparse': IssueSpec(
        'info', False, False, 'data.yaml class names have a gap in the index range'
    ),
    'split_dir_missing': IssueSpec('warning', False, False, 'A declared split resolves to nothing'),
    'no_train_split': IssueSpec(
        'info', False, False, 'The dataset declares splits but has no train split'
    ),
    'coco_json_invalid': IssueSpec('error', True, False, 'COCO annotation file is invalid'),
    'coco_category_duplicate_name': IssueSpec(
        'error', True, False, 'Two COCO categories share one name'
    ),
    'label_file_missing': IssueSpec('warning', False, False, 'Image has no label file'),
    'label_file_orphan': IssueSpec('info', False, False, 'Label file has no matching image'),
    'label_row_malformed': IssueSpec('warning', False, False, 'Label row is malformed'),
    'label_class_out_of_range': IssueSpec(
        'warning', False, False, 'Label row class id out of range'
    ),
    'label_coords_out_of_range': IssueSpec(
        'warning', False, False, 'Label row coordinates out of range'
    ),
    'label_coords_clamped': IssueSpec(
        'info', False, False, 'Label row coordinates clamped to [0,1]'
    ),
    'label_box_degenerate': IssueSpec('warning', False, False, 'Label row box has zero area'),
    'yolo_polygon_to_box': IssueSpec('info', False, False, 'Polygon/OBB row imported as its box'),
    'coco_crowd_skipped': IssueSpec('info', False, False, 'COCO crowd annotation skipped'),
    'coco_bbox_out_of_image': IssueSpec('warning', False, False, 'COCO bbox outside the image'),
    'image_size_mismatch': IssueSpec(
        'warning', False, False, 'Declared image size does not match the decoded image'
    ),
    'image_path_not_servable': IssueSpec('warning', False, False, 'Image path is not servable'),
    'image_duplicate_in_dataset': IssueSpec(
        'info', False, False, 'Two dataset files share the same image bytes'
    ),
    'images_already_indexed': IssueSpec(
        'info', False, False, 'Image already indexed in this project'
    ),
    'already_imported': IssueSpec('info', False, False, 'This import key was already completed'),
    'class_unmapped': IssueSpec('error', True, False, 'A dataset class with boxes has no mapping'),
    'class_mapping_conflict': IssueSpec(
        'error', True, False, 'Two "create" actions normalize to one name'
    ),
    'class_name_exists': IssueSpec('error', True, False, 'A "create" name already exists'),
    'class_mapped_to_deprecated': IssueSpec('error', True, False, 'Mapped to a deprecated class'),
    'class_index_name_mismatch': IssueSpec(
        'info', False, False, 'The old index-based mapping would have mislabeled this class'
    ),
    'region_profile_required': IssueSpec(
        'error', True, False, 'A region mapping needs an active region profile'
    ),
    'region_class_name_differs': IssueSpec(
        'warning', False, False, "Region class name differs from the profile's region class name"
    ),
    'region_box_no_parent': IssueSpec(
        'info', False, False, 'Boxes with no qualifying parent become standalone items'
    ),
    'label_conflicts_locked': IssueSpec(
        'warning', False, False, 'Label conflicted with a locked (human/import) item'
    ),
    'manifest_unreadable': IssueSpec(
        'error', True, False, 'manifest.json or class_registry.json is unreadable'
    ),
    'names_mismatch': IssueSpec(
        'error', True, False, 'data.yaml class names differ from class_registry.json'
    ),
    'test_split_changed': IssueSpec(
        'error', True, True, 'The frozen test split no longer matches TEST_FROZEN.json'
    ),
    'op_export_detected': IssueSpec('info', False, False, 'An OpenProcessor export'),
    'dataset_sha_mismatch': IssueSpec(
        'warning', False, False, 'The labels differ from the export manifest checksum'
    ),
    'test_frozen_from_manifest': IssueSpec(
        'info', False, False, 'Test split frozen: the export came from a frozen holdout'
    ),
    'test_frozen_missing': IssueSpec('info', False, False, 'No frozen test split on record'),
    'stratum_map_partial': IssueSpec(
        'warning', False, False, 'stratum_map.json names stems with no image'
    ),
    'item_crop_export_imported_as_frames': IssueSpec(
        'warning', False, False, 'Item-crop export imported as crop-sized frames'
    ),
    'images_reused_by_stem': IssueSpec(
        'info', False, False, 'Export stems resolved to images already in this project'
    ),
    'image_unreadable': IssueSpec('warning', False, False, 'Image could not be decoded'),
    'voc_xml_invalid': IssueSpec('warning', False, False, 'Pascal VOC annotation file is invalid'),
    'voc_size_missing': IssueSpec(
        'info', False, False, 'VOC file has no usable image size; read from the image'
    ),
    'voc_difficult_skipped': IssueSpec('info', False, False, 'VOC object marked difficult skipped'),
    'openimages_csv_invalid': IssueSpec('error', True, False, 'Open Images CSV is invalid'),
    'openimages_class_unknown': IssueSpec(
        'warning', False, False, 'Open Images row names a MID with no class description'
    ),
    'openimages_class_duplicate_name': IssueSpec(
        'error', True, False, 'Two Open Images MIDs share one display name'
    ),
    'openimages_group_skipped': IssueSpec('info', False, False, 'Open Images group box skipped'),
    'openimages_image_split_conflict': IssueSpec(
        'warning', False, False, 'Open Images image listed in two splits'
    ),
    'openimages_image_unreferenced': IssueSpec(
        'info', False, False, 'Image file has no Open Images box row (not imported)'
    ),
    'labelstudio_json_invalid': IssueSpec('error', True, False, 'Label Studio export is invalid'),
    'labelstudio_task_skipped': IssueSpec(
        'warning', False, False, 'Label Studio task skipped (no image, or several annotations)'
    ),
    'createml_json_invalid': IssueSpec('error', True, False, 'CreateML annotation file is invalid'),
    'labelme_json_invalid': IssueSpec(
        'warning', False, False, 'LabelMe annotation file is invalid'
    ),
    'yolo_names_file_invalid': IssueSpec(
        'error', True, False, 'YOLO class names file is empty, unreadable or has a bad name'
    ),
    'cvat_xml_invalid': IssueSpec('error', True, False, 'CVAT annotations.xml is invalid'),
    'shape_not_box_skipped': IssueSpec(
        'info', False, False, 'A shape that is not an axis-aligned box was skipped'
    ),
    'image_file_missing': IssueSpec('warning', False, False, 'Referenced image file not found'),
}


@dataclass
class DatasetIssueSample:
    file: str
    line: int | None = None
    detail: dict[str, object] = field(default_factory=dict)


@dataclass
class DatasetIssue:
    code: str
    severity: Severity
    blocking: bool
    bypassable: bool
    message: str
    count: int = 0
    samples: list[DatasetIssueSample] = field(default_factory=list)


_MAX_SAMPLES = 20


class IssueCollector:
    """Aggregates issues by code with exact counts and up to
    :data:`_MAX_SAMPLES` samples, in first-seen (scan) order."""

    def __init__(self) -> None:
        self._order: list[str] = []
        self._counts: dict[str, int] = {}
        self._samples: dict[str, list[DatasetIssueSample]] = {}

    def add(
        self,
        code: str,
        *,
        file: str,
        line: int | None = None,
        detail: dict[str, object] | None = None,
    ) -> None:
        if code not in self._counts:
            self._order.append(code)
            self._counts[code] = 0
            self._samples[code] = []
        self._counts[code] += 1
        if len(self._samples[code]) < _MAX_SAMPLES:
            self._samples[code].append(
                DatasetIssueSample(file=file, line=line, detail=detail or {})
            )

    def issues(self) -> list[DatasetIssue]:
        out: list[DatasetIssue] = []
        for code in self._order:
            spec = ISSUE_CATALOG.get(code, IssueSpec('info', False, False, code))
            out.append(
                DatasetIssue(
                    code=code,
                    severity=spec.severity,
                    blocking=spec.blocking,
                    bypassable=spec.bypassable,
                    message=spec.label,
                    count=self._counts[code],
                    samples=list(self._samples[code]),
                )
            )
        return out


__all__ = [
    'ISSUE_CATALOG',
    'DatasetIssue',
    'DatasetIssueSample',
    'IssueCollector',
    'IssueSpec',
    'Severity',
]
