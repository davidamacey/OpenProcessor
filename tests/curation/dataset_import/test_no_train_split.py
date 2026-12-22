"""The preview says so when a dataset declares splits but none is ``train``.

An export keeps an imported split, so a val-only dataset exports train 0 and the
training preflight later refuses it; the preview is where a person can still know.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from src.services.curation.dataset_import.coco import CocoAnnotationFile, scan_coco
from src.services.curation.dataset_import.issues import ISSUE_CATALOG
from src.services.curation.dataset_import.prepare import split_issues


if TYPE_CHECKING:
    from pathlib import Path

    from src.services.curation.dataset_import.scan import DatasetScan


def _scan(tmp_path: Path, *files: str) -> DatasetScan:
    sources = []
    (tmp_path / 'a.jpg').write_bytes(b'x')
    for name in files:
        path = tmp_path / name
        path.write_text(
            json.dumps(
                {
                    'images': [{'id': 1, 'file_name': 'a.jpg', 'width': 100, 'height': 100}],
                    'annotations': [
                        {'id': 1, 'image_id': 1, 'category_id': 10, 'bbox': [1, 1, 5, 5]}
                    ],
                    'categories': [{'id': 10, 'name': 'car'}],
                }
            )
        )
        sources.append(CocoAnnotationFile(path=path, images_dir=tmp_path))
    return scan_coco(sources)


def test_the_catalog_lists_it_as_a_non_blocking_info() -> None:
    spec = ISSUE_CATALOG['no_train_split']
    assert (spec.severity, spec.blocking, spec.bypassable) == ('info', False, False)


def test_a_val_only_dataset_gets_the_info_issue(tmp_path: Path) -> None:
    (issue,) = split_issues(_scan(tmp_path, 'instances_val.json'))
    assert (issue.code, issue.severity, issue.blocking) == ('no_train_split', 'info', False)


def test_val_and_test_without_train_gets_it_too(tmp_path: Path) -> None:
    codes = [i.code for i in split_issues(_scan(tmp_path, 'val.json', 'test.json'))]
    assert codes == ['no_train_split']


@pytest.mark.parametrize('files', [('instances_train.json',), ('train.json', 'val.json')])
def test_a_dataset_with_a_train_split_gets_none(tmp_path: Path, files: tuple[str, ...]) -> None:
    assert split_issues(_scan(tmp_path, *files)) == []


def test_a_dataset_that_declares_no_splits_gets_none(tmp_path: Path) -> None:
    assert split_issues(_scan(tmp_path, 'annotations.json')) == []
