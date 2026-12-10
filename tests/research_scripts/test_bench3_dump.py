"""dump.py and gt.py: the files accuracy_equal reads, from a stack's API response (MockTransport, no stack)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.research.bench3 import dump, gt, paths


if TYPE_CHECKING:
    from pathlib import Path


INSTANCES = {
    'images': [
        {'id': 1, 'width': 100, 'height': 50},
        {'id': 2, 'width': 100, 'height': 50},
        {'id': 3, 'width': 10, 'height': 10},
    ],
    'categories': [
        {'id': 1, 'name': 'person'},
        {'id': 3, 'name': 'car'},
        {'id': 90, 'name': 'toothbrush'},
    ],
    'annotations': [
        {'id': 1, 'image_id': 1, 'category_id': 3, 'bbox': [1, 1, 5, 5], 'area': 25, 'iscrowd': 0},
        {'id': 2, 'image_id': 3, 'category_id': 90, 'bbox': [1, 1, 5, 5], 'area': 25, 'iscrowd': 0},
    ],
}


def test_names_follow_the_coco_category_id_order() -> None:
    assert gt.names_from_instances(INSTANCES) == ['person', 'car', 'toothbrush']


def test_ground_truth_is_renumbered_by_name_and_restricted_to_the_evaluated_photos() -> None:
    doc = gt.restrict(INSTANCES, {1, 2})
    assert [i['id'] for i in doc['images']] == [1, 2]
    assert [(c['id'], c['name']) for c in doc['categories']] == [
        (1, 'person'),
        (2, 'car'),
        (3, 'toothbrush'),
    ]
    assert [(a['image_id'], a['category_id']) for a in doc['annotations']] == [(1, 2)]


def test_a_photo_the_ground_truth_lacks_is_refused() -> None:
    with pytest.raises(ValueError, match='not in the ground truth'):
        gt.restrict(INSTANCES, {1, 99})


ROWS: list[dict[str, Any]] = [
    {'image_id': 1, 'file_name': 'a.jpg'},
    {'image_id': 2, 'file_name': 'b.jpg'},
]


def _client(handler: Any) -> httpx.Client:
    return httpx.Client(base_url='http://stack', transport=httpx.MockTransport(handler))


def _images(tmp_path: Path) -> Path:
    for r in ROWS:
        (tmp_path / r['file_name']).write_bytes(b'jpeg')
    return tmp_path


def test_detections_are_scaled_to_pixels_and_named_by_class(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = {
            'status': 'success',
            'image': {'width': 100, 'height': 50},
            'detections': [
                {'x1': 0.1, 'y1': 0.2, 'x2': 0.5, 'y2': 0.6, 'confidence': 0.7, 'class': 1}
            ],
        }
        return httpx.Response(200, json=body)

    with _client(handler) as client:
        out = dump.detections(client, ROWS, _images(tmp_path), ['person', 'car'])
    assert out['1'] == [{'class': 'car', 'box': [10.0, 10.0, 50.0, 30.0], 'score': 0.7}]
    assert list(out) == ['1', '2']
    assert seen[0].url.params['confidence'] == '0.0'
    assert seen[0].url.path == '/detect'


def test_a_class_id_outside_the_names_is_refused(tmp_path: Path) -> None:
    body = {
        'status': 'success',
        'image': {'width': 1, 'height': 1},
        'detections': [{'x1': 0, 'y1': 0, 'x2': 1, 'y2': 1, 'confidence': 1, 'class': 5}],
    }
    with (
        _client(lambda r: httpx.Response(200, json=body)) as client,
        pytest.raises(dump.DumpError, match='outside'),
    ):
        dump.detections(client, ROWS[:1], _images(tmp_path), ['person'])


def test_an_error_response_is_refused_not_skipped(tmp_path: Path) -> None:
    with (
        _client(lambda r: httpx.Response(503)) as client,
        pytest.raises(dump.DumpError, match='503'),
    ):
        dump.detections(client, ROWS[:1], _images(tmp_path), ['person'])


def test_faces_pair_each_box_with_its_embedding(tmp_path: Path) -> None:
    body = {
        'status': 'success',
        'faces': [{'box': [0.1, 0.1, 0.2, 0.2], 'score': 0.9}],
        'embeddings': [[1.0, 0.0]],
    }
    with _client(lambda r: httpx.Response(200, json=body)) as client:
        out = dump.faces(client, ROWS[:1], _images(tmp_path))
    assert out['1'] == [{'box': [0.1, 0.1, 0.2, 0.2], 'score': 0.9, 'embedding': [1.0, 0.0]}]


def test_faces_and_embeddings_that_do_not_pair_are_refused(tmp_path: Path) -> None:
    body = {'status': 'success', 'faces': [{'box': [0, 0, 1, 1], 'score': 0.9}], 'embeddings': []}
    with (
        _client(lambda r: httpx.Response(200, json=body)) as client,
        pytest.raises(dump.DumpError, match='embeddings'),
    ):
        dump.faces(client, ROWS[:1], _images(tmp_path))


def test_main_writes_the_file_with_the_stack_and_the_set_name(tmp_path: Path) -> None:
    pin = tmp_path / 'pin.json'
    pin.write_text(json.dumps({'images': ROWS}))
    inst = tmp_path / 'inst.json'
    inst.write_text(json.dumps(INSTANCES))
    body = {'status': 'success', 'image': {'width': 100, 'height': 50}, 'detections': []}
    out = tmp_path / 'artifacts_local' / 'dets_C.json'
    out.parent.mkdir()
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get('authorization'))
        return httpx.Response(200, json=body)

    code = dump.main(
        ['detections', '--api-url', 'http://127.0.0.1:1', '--api-key', 'sekret', '--stack', 'C', '--pin', str(pin), '--images-dir', str(_images(tmp_path)),
         '--instances', str(inst), '--set-name', 'coco_val2017_2000', '--out', str(out)],
        transport=httpx.MockTransport(handler),
    )  # fmt: skip
    assert code == 0
    assert seen
    assert set(seen) == {'Bearer sekret'}
    doc = json.loads(out.read_text())
    assert (doc['stack'], doc['set_name']) == ('C', 'coco_val2017_2000')
    assert set(doc['detections']) == {'1', '2'}


def test_main_refuses_an_output_outside_artifacts_local(tmp_path: Path) -> None:
    pin = tmp_path / 'pin.json'
    pin.write_text(json.dumps({'images': ROWS}))
    with pytest.raises(paths.NotPrivatePathError):
        dump.main(
            ['faces', '--pin', str(pin), '--set-name', 's', '--out', str(tmp_path / 'x.json')]
        )


def test_ground_truth_command_writes_the_gt_and_the_names(tmp_path: Path) -> None:
    pin = tmp_path / 'pin.json'
    pin.write_text(json.dumps({'images': ROWS}))
    inst = tmp_path / 'inst.json'
    inst.write_text(json.dumps(INSTANCES))
    out = tmp_path / 'artifacts_local' / 'gt.json'
    out.parent.mkdir()
    assert (
        dump.main(
            [
                'ground-truth',
                '--pin',
                str(pin),
                '--instances',
                str(inst),
                '--set-name',
                's',
                '--out',
                str(out),
            ]
        )
        == 0
    )
    assert json.loads(out.with_name('gt.names.json').read_text()) == ['person', 'car', 'toothbrush']
    assert len(json.loads(out.read_text())['images']) == 2
