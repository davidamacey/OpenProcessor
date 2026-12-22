"""COCO dataset scanning."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING

import pytest

from src.services.curation.dataset_import.coco import CocoAnnotationFile, scan_coco
from src.services.curation.dataset_import.options import DatasetSource
from src.services.curation.dataset_import.scan import DatasetScan, scan_dataset


if TYPE_CHECKING:
    from pathlib import Path


def _write(tmp_path: Path, name: str, data: dict) -> Path:
    """The annotation file, and beside it every image it names."""
    for image in data['images']:
        (tmp_path / image['file_name']).write_bytes(b'x')
    p = tmp_path / name
    p.write_text(json.dumps(data))
    return p


def _base_data(**overrides) -> dict:
    data = {
        'images': [{'id': 1, 'file_name': 'a.jpg', 'width': 100, 'height': 100}],
        'annotations': [
            {'id': 1, 'image_id': 1, 'category_id': 10, 'bbox': [10, 10, 20, 20], 'iscrowd': 0}
        ],
        'categories': [{'id': 10, 'name': 'car'}],
    }
    data.update(overrides)
    return data


def test_pixel_to_normalized(tmp_path: Path) -> None:
    ann_path = _write(tmp_path, 'instances_train.json', _base_data())
    scan = scan_coco([CocoAnnotationFile(path=ann_path, images_dir=tmp_path)])
    assert len(scan.entries) == 1
    entry = scan.entries[0]
    assert entry.label_state == 'labeled'
    box = entry.boxes[0]
    assert box.dataset_class == 'car'
    assert box.bbox_norm == (0.1, 0.1, 0.3, 0.3)


def test_crowd_skipped(tmp_path: Path) -> None:
    data = _base_data(
        annotations=[
            {'id': 1, 'image_id': 1, 'category_id': 10, 'bbox': [1, 1, 2, 2], 'iscrowd': 1}
        ]
    )
    ann_path = _write(tmp_path, 'instances_train.json', data)
    scan = scan_coco([CocoAnnotationFile(path=ann_path, images_dir=tmp_path)])
    codes = {i.code for i in scan.issues.issues()}
    assert 'coco_crowd_skipped' in codes
    # The image contains objects (only crowd regions), so it is not a verified empty image.
    assert scan.entries[0].label_state == 'unlabeled'
    assert scan.entries[0].boxes == []


def test_duplicate_category_names_blocking(tmp_path: Path) -> None:
    data = _base_data(categories=[{'id': 10, 'name': 'car'}, {'id': 11, 'name': 'car'}])
    ann_path = _write(tmp_path, 'instances_train.json', data)
    scan = scan_coco([CocoAnnotationFile(path=ann_path, images_dir=tmp_path)])
    codes = [i.code for i in scan.issues.issues()]
    assert 'coco_category_duplicate_name' in codes
    from src.services.curation.dataset_import.issues import ISSUE_CATALOG

    assert ISSUE_CATALOG['coco_category_duplicate_name'].blocking


def test_no_annotations_is_negative(tmp_path: Path) -> None:
    data = _base_data(annotations=[])
    ann_path = _write(tmp_path, 'instances_val.json', data)
    scan = scan_coco([CocoAnnotationFile(path=ann_path, images_dir=tmp_path)])
    assert scan.entries[0].label_state == 'negative'


def test_split_from_file_name(tmp_path: Path) -> None:
    ann_path = _write(tmp_path, 'instances_val.json', _base_data())
    scan = scan_coco([CocoAnnotationFile(path=ann_path, images_dir=tmp_path)])
    assert scan.entries[0].split == 'val'


def test_never_by_index_category_id_ignored(tmp_path: Path) -> None:
    """category_id 10 maps to class name 'car' regardless of its numeric
    value — never compared with a registry id."""
    data = _base_data(
        categories=[{'id': 999, 'name': 'car'}],
        annotations=[
            {'id': 1, 'image_id': 1, 'category_id': 999, 'bbox': [10, 10, 20, 20], 'iscrowd': 0}
        ],
    )
    ann_path = _write(tmp_path, 'instances_train.json', data)
    scan = scan_coco([CocoAnnotationFile(path=ann_path, images_dir=tmp_path)])
    assert scan.entries[0].boxes[0].dataset_class == 'car'


def test_images_beside_annotations_is_detected_as_coco(tmp_path: Path) -> None:
    from src.services.curation.dataset_import.scan import detect_format

    (tmp_path / 'images').mkdir()
    (tmp_path / 'annotations').mkdir()
    _write(tmp_path / 'annotations', 'instances_val.json', _base_data())
    assert detect_format(tmp_path) == 'coco'


def test_a_labels_directory_keeps_images_beside_annotations_yolo(tmp_path: Path) -> None:
    from src.services.curation.dataset_import.scan import detect_format

    for name in ('images', 'labels', 'annotations'):
        (tmp_path / name).mkdir()
    _write(tmp_path / 'annotations', 'instances_val.json', _base_data())
    assert detect_format(tmp_path) == 'yolo'


def test_polygon_only_annotation_becomes_its_tight_box(tmp_path: Path) -> None:
    """A segmentation-only annotation (no ``bbox``) is imported as the box that holds its polygon,
    the box pycocotools derives from the mask (https://cocodataset.org/#format-data)."""
    data = _base_data(
        annotations=[
            {
                'id': 1,
                'image_id': 1,
                'category_id': 10,
                'segmentation': [[10, 20, 30, 20, 30, 60, 10, 60], [50, 50, 70, 50, 60, 80]],
                'iscrowd': 0,
            }
        ]
    )
    ann_path = _write(tmp_path, 'instances_train.json', data)
    scan = scan_coco([CocoAnnotationFile(path=ann_path, images_dir=tmp_path)])
    entry = scan.entries[0]
    assert entry.label_state == 'labeled'
    assert [b.bbox_norm for b in entry.boxes] == [(0.1, 0.2, 0.7, 0.8)]
    assert not scan.issues.issues()


def test_bbox_wins_over_the_polygon(tmp_path: Path) -> None:
    data = _base_data(
        annotations=[
            {
                'id': 1,
                'image_id': 1,
                'category_id': 10,
                'bbox': [10, 10, 20, 20],
                'segmentation': [[0, 0, 90, 0, 90, 90]],
                'iscrowd': 0,
            }
        ]
    )
    ann_path = _write(tmp_path, 'instances_train.json', data)
    scan = scan_coco([CocoAnnotationFile(path=ann_path, images_dir=tmp_path)])
    assert [b.bbox_norm for b in scan.entries[0].boxes] == [(0.1, 0.1, 0.3, 0.3)]


def _coco_folder(root: Path, name: str) -> Path:
    (root / 'annotations').mkdir()
    (root / 'annotations' / f'instances_{name}.json').write_text(json.dumps(_base_data()))
    return root


def _scan(root: Path) -> DatasetScan:
    source = DatasetSource(path=str(root), format='coco')
    return asyncio.run(scan_dataset(source, path_guard=lambda _p: True))


@pytest.mark.parametrize('folder', ['train2017', 'images/train2017', 'images'])
def test_the_image_folder_named_after_the_annotation_file_is_read(
    tmp_path: Path, folder: str
) -> None:
    """The official download has ``train2017/`` beside ``annotations/instances_train2017.json``."""
    root = _coco_folder(tmp_path, 'train2017')
    (root / folder).mkdir(parents=True)
    (root / folder / 'a.jpg').write_bytes(b'x')
    (entry,) = _scan(root).entries
    assert entry.abs_image_path == (root / folder / 'a.jpg').resolve()
    assert entry.split == 'train'


def test_an_image_the_folder_does_not_hold_is_an_issue_of_the_preview(tmp_path: Path) -> None:
    """It was an entry "to ingest", and the import then failed on every image."""
    scan = _scan(_coco_folder(tmp_path, 'train2017'))
    assert scan.entries == []
    assert [i.code for i in scan.issues.issues()] == ['image_file_missing']


def test_two_splits_with_one_file_name_stay_two_images(tmp_path: Path) -> None:
    _coco_folder(tmp_path, 'train2017')
    (tmp_path / 'annotations' / 'instances_val2017.json').write_text(json.dumps(_base_data()))
    for folder in ('train2017', 'val2017'):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / 'a.jpg').write_bytes(b'x')
    found = [(e.rel_path, e.split) for e in _scan(tmp_path).entries]
    assert found == [('train2017/a.jpg', 'train'), ('val2017/a.jpg', 'val')]
