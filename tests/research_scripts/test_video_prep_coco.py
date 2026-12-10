"""COCO through the video prep path (scripts/research/video/video_prep_coco.py) on hand-made annotations and rows."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from scripts.research.video import video_prep_coco as vpc


if TYPE_CHECKING:
    from pathlib import Path


def _annotations() -> dict[str, Any]:
    boxes = [(1, 1, [10, 10, 40, 30]), (1, 3, [60, 20, 20, 50]), (2, 1, [5, 5, 50, 50])]
    return {
        'images': [
            {'id': 1, 'file_name': 'a.jpg', 'width': 100, 'height': 100},
            {'id': 2, 'file_name': 'b.jpg', 'width': 100, 'height': 100},
        ],
        'categories': [{'id': 1, 'name': 'person'}, {'id': 3, 'name': 'car'}],
        'annotations': [
            {'id': n, 'image_id': i, 'category_id': c, 'bbox': b, 'area': b[2] * b[3], 'iscrowd': 0}
            for n, (i, c, b) in enumerate(boxes, start=1)
        ],
    }


def _row(image: str, boxes: list[list[float]], labels: list[str]) -> dict[str, Any]:
    return {'image': image, 'boxes': boxes, 'scores': [0.9] * len(boxes), 'labels': labels}


def test_the_detectors_boxes_become_coco_entries_by_category_name() -> None:
    rows = [_row('a.jpg', [[10, 10, 50, 40], [1, 1, 2, 2]], ['person', 'face'])]
    dets, covered, dropped = vpc.coco_detections(rows, _annotations())
    assert dets == [{'image_id': 1, 'category_id': 1, 'bbox': [10, 10, 40, 30], 'score': 0.9}]
    assert covered == {1}
    assert dropped == 1, 'the face class is not a COCO category'


def test_boxes_equal_to_the_truth_score_one_on_the_images_the_rows_cover() -> None:
    rows = [
        _row('a.jpg', [[10, 10, 50, 40], [60, 20, 80, 70]], ['person', 'car']),
        _row('b.jpg', [[5, 5, 55, 55]], ['person']),
    ]
    got = vpc.score(rows, _annotations())
    assert got.ap == pytest.approx(1.0)
    assert got.ap50 == pytest.approx(1.0)
    assert (got.images, got.detections, got.dropped) == (2, 3, 0)


def test_a_missed_box_lowers_the_score() -> None:
    rows = [
        _row('a.jpg', [[10, 10, 50, 40]], ['person']),
        _row('b.jpg', [[5, 5, 55, 55]], ['person']),
    ]
    assert vpc.score(rows, _annotations()).ap < 1.0


def test_a_malformed_row_or_an_unknown_image_is_named() -> None:
    with pytest.raises(ValueError, match='line 2'):
        vpc.read_rows(
            '{"image": "a.jpg", "boxes": [], "scores": [], "labels": []}\n{"image": "a.jpg", "boxes": [[1, 2, 3, 4]]}\n'
        )
    with pytest.raises(ValueError, match='not in the annotations'):
        vpc.coco_detections([_row('z.jpg', [], [])], _annotations())


def test_the_list_takes_the_first_jpegs_by_name(tmp_path: Path) -> None:
    for name in ('c.jpg', 'a.jpg', 'b.png', 'b.JPEG'):
        (tmp_path / name).write_bytes(b'')
    assert [p.name for p in vpc.image_list(tmp_path, 2)] == ['a.jpg', 'b.JPEG']
    out = tmp_path / 'list.txt'
    assert vpc.main(['list', '--images', str(tmp_path), '--count', '5', '--out', str(out)]) == 0
    assert len(out.read_text().splitlines()) == 3


def test_the_score_step_writes_its_figures(tmp_path: Path) -> None:
    rows = tmp_path / 'rows.jsonl'
    rows.write_text(json.dumps(_row('b.jpg', [[5, 5, 55, 55]], ['person'])) + '\n')
    ann = tmp_path / 'ann.json'
    ann.write_text(json.dumps(_annotations()))
    out = tmp_path / 'ap.json'
    assert (
        vpc.main(['score', '--rows', str(rows), '--annotations', str(ann), '--out', str(out)]) == 0
    )
    assert json.loads(out.read_text())['images'] == 1
    assert (
        vpc.main(
            [
                'score',
                '--rows',
                str(tmp_path / 'none'),
                '--annotations',
                str(ann),
                '--out',
                str(out),
            ]
        )
        == 2
    )
