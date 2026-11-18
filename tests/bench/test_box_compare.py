"""``box_compare.py``: dump rows from canned answers and the per-detector compare."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import httpx

from scripts.bench import box_compare as bc


if TYPE_CHECKING:
    from pathlib import Path


def _row(
    image: str, bbox: list[float], detector: str | None, kind: str = 'item', cls: str = 'car'
) -> dict[str, Any]:
    return {
        'image_id': image,
        'kind': kind,
        'crop_id': f'{image}-c',
        'box_id': None,
        'parent': None,
        'bbox_norm': bbox,
        'detector': detector,
        'detector_version': '1' if detector else None,
        'class_name': cls,
        'class_source': 'model',
        'class_detector': detector,
        'score': 0.9,
    }


def _base() -> list[dict[str, Any]]:
    return [
        _row('i1', [0.1, 0.1, 0.5, 0.5], 'A'),
        _row('i1', [0.2, 0.2, 0.6, 0.6], 'B'),
        _row('i2', [0.1, 0.1, 0.3, 0.3], 'A'),
        _row('i2', [0.4, 0.4, 0.5, 0.5], None),
        _row('i1', [0.0, 0.0, 0.2, 0.2], 'R', kind='region'),
    ]


def _moved(rows: list[dict[str, Any]], index: int) -> list[dict[str, Any]]:
    out = [dict(r) for r in rows]
    out[index]['bbox_norm'] = [v + 0.1 for v in out[index]['bbox_norm']]
    return out


def test_identical_dumps_have_no_difference() -> None:
    assert bc.differing_images(_base(), _base(), tolerance=0.001) == []


def test_other_detectors_move_is_not_reported_and_own_move_is() -> None:
    assert bc.differing_images(_base(), _moved(_base(), 1), detector='A', tolerance=0.01) == []
    assert bc.differing_images(_base(), _moved(_base(), 0), detector='A', tolerance=0.01) == ['i1']


def test_detector_id_with_version_selects_that_version_only() -> None:
    changed = _base()
    changed[0]['detector_version'] = '2'
    changed[0]['bbox_norm'] = [0.9, 0.9, 1.0, 1.0]
    assert bc.differing_images(_base(), changed, detector='A@2', tolerance=0.01) == ['i1']
    assert bc.differing_images(_base(), changed, detector='A@1', tolerance=0.01) == ['i1']
    assert bc.differing_images(_base(), changed, detector='B@1', tolerance=0.01) == []


def test_box_with_no_detector_is_in_no_detectors_set() -> None:
    assert bc.differing_images(_base(), _moved(_base(), 3), detector='A', tolerance=0.01) == []
    assert bc.differing_images(_base(), _moved(_base(), 3), tolerance=0.01) == ['i2']


def test_region_kind_ignores_object_boxes() -> None:
    assert bc.differing_images(_base(), _moved(_base(), 4), kind='region', tolerance=0.01) == ['i1']
    assert bc.differing_images(_base(), _moved(_base(), 0), kind='region', tolerance=0.01) == []


def test_class_change_and_count_change_are_differences() -> None:
    other = _base()
    other[2]['class_name'] = 'truck'
    assert bc.differing_images(_base(), other, detector='A') == ['i2']
    assert bc.differing_images(_base(), _base()[:2] + _base()[3:], detector='A') == ['i2']


def test_cli_exit_codes_and_named_image(tmp_path: Path, capsys: Any) -> None:
    a, b = tmp_path / 'a.json', tmp_path / 'b.json'
    a.write_text(json.dumps({'boxes': _base()}))
    b.write_text(json.dumps({'boxes': _moved(_base(), 0)}))
    assert bc.main(['compare', str(a), str(a), '--detector', 'A']) == 0
    assert bc.main(['compare', str(a), str(b), '--detector', 'B']) == 0
    assert bc.main(['compare', str(a), str(b), '--detector', 'A', '--tolerance', '0.01']) == 1
    assert 'i1' in capsys.readouterr().out


def test_dump_reads_pages_and_details() -> None:
    detail = {
        'items': [
            {'crop_id': 'c1', 'confidence': 0.8, 'class_source': 'model', 'class_detector': 'A'},
            {'crop_id': 'c2', 'region_boxes': [{'box_id': 'r1', 'score': 0.5}]},
        ],
        'boxes': [
            {
                'crop_id': 'c1',
                'box_id': None,
                'kind': 'item',
                'bbox_norm': [0, 0, 1, 1],
                'class_name': 'car',
                'detector': 'A',
                'detector_version': '1',
            },
            {
                'crop_id': 'c2',
                'box_id': 'r1',
                'kind': 'region',
                'bbox_norm': [0, 0, 1, 1],
                'class_name': None,
                'detector': 'R',
                'detector_version': '1',
            },
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith('/images'):
            if request.url.params.get('cursor') == 'p2':
                return httpx.Response(200, json={'items': [{'image_id': 'z'}], 'next_cursor': None})
            return httpx.Response(200, json={'items': [{'image_id': 'y'}], 'next_cursor': 'p2'})
        return httpx.Response(200, json=detail)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    rows = bc.dump(client, 'http://x', 'proj')
    assert [r['image_id'] for r in rows] == ['y', 'y', 'z', 'z']
    first = rows[0]
    assert (first['detector'], first['class_source'], first['class_detector'], first['score']) == (
        'A',
        'model',
        'A',
        0.8,
    )
    region = rows[1]
    assert (region['kind'], region['parent'], region['score']) == ('region', 'c2', 0.5)
