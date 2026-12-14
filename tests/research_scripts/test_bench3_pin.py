"""The val-only 2,000-photo pin the bench accuracy step scores: tracked, deterministic, and accepted by gt.restrict."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.datasets import coco_val_pin
from scripts.research.bench3 import gt


ROOT = Path(__file__).resolve().parents[2]
PIN = ROOT / 'scripts/datasets/manifests/coco_val2017_2000.json'
BENCH = ROOT / 'scripts/datasets/manifests/coco_bench_2000.json'


def _doc(ids: list[int]) -> dict:
    return {
        'images': [{'id': i, 'width': 1, 'height': 1} for i in ids],
        'categories': [{'id': 1, 'name': 'person'}],
        'annotations': [],
    }


def test_tracked_pin_is_val_only_and_restrict_accepts_it() -> None:
    pin = json.loads(PIN.read_text())
    rows = pin['images']
    assert pin['count'] == len(rows) == 2000
    assert {r['split'] for r in rows} == {'val2017'}
    ids = {r['image_id'] for r in rows}
    assert len(ids) == 2000
    assert len(gt.restrict(_doc(sorted(ids)), ids)['images']) == 2000


def test_restrict_refuses_a_train2017_id() -> None:
    pin = json.loads(PIN.read_text())
    ids = {r['image_id'] for r in pin['images']}
    train = next(
        r['image_id'] for r in json.loads(BENCH.read_text())['images'] if r['split'] == 'train2017'
    )
    assert train not in ids
    with pytest.raises(ValueError, match='not in the ground truth'):
        gt.restrict(_doc(sorted(ids)), ids | {train})


def test_pin_manifest_row_is_the_hash_of_its_rows() -> None:
    pin = json.loads(PIN.read_text())
    assert pin['manifest_sha256'] == coco_val_pin.rows_hash(pin['images'])
    assert (
        pin['manifest_sha256']
        == hashlib.sha256(
            json.dumps(pin['images'], sort_keys=True, separators=(',', ':')).encode()
        ).hexdigest()
    )


def test_the_pin_keeps_every_val_photo_of_the_base_selection() -> None:
    pin = {r['image_id'] for r in json.loads(PIN.read_text())['images']}
    base = {
        r['image_id'] for r in json.loads(BENCH.read_text())['images'] if r['split'] == 'val2017'
    }
    assert base <= pin


def test_build_is_deterministic_and_val_only() -> None:
    val = [(f'val2017/{i:012d}.jpg', 10 + i, f'{i:064x}') for i in range(1, 41)]
    base = {
        'images': [
            {'image_id': 1, 'file_name': f'{1:012d}.jpg', 'split': 'val2017'},
            {'image_id': 99, 'file_name': f'{99:012d}.jpg', 'split': 'train2017'},
        ]
    }
    a = coco_val_pin.build(base, val, size=10, seed=7)
    assert a == coco_val_pin.build(base, val, size=10, seed=7)
    assert a != coco_val_pin.build(base, val, size=10, seed=8)
    assert {r['split'] for r in a['images']} == {'val2017'}
    assert 99 not in {r['image_id'] for r in a['images']}
    assert 1 in {r['image_id'] for r in a['images']}
    assert a['count'] == 10
    with pytest.raises(ValueError, match='val2017 holds only'):
        coco_val_pin.build(base, val, size=41, seed=7)
