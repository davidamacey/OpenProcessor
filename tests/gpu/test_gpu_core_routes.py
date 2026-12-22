"""GPU tier: the core inference routes of a running stack answer with real models.

The routes that no offline or live test reaches with real weights (``tests/live`` runs against the
engine's stub pipeline): ``/faces/detect``, ``/faces/recognize``, ``/embed/image``, ``/embed/text``,
``/analyze`` and ``/query/stats``. Each answer is held to the invariant that ties its fields together,
not to the presence of a key.

Run (a stack with the models loaded; ``OP_API_KEY`` is a key of a signed-in account):

    OP_API=http://127.0.0.1:4603 OP_API_KEY=<key> OP_TEST_FACE_IMAGES=<dir of public JPEGs with faces> \\
        .venv/bin/python -m pytest tests/gpu/test_gpu_core_routes.py -q --no-cov -m gpu

A missing setting or an unreachable stack FAILS these tests; they are never skipped.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import httpx
import pytest


pytestmark = pytest.mark.gpu

REQUIRED_INPUTS = ('OP_API', 'OP_API_KEY', 'OP_TEST_FACE_IMAGES')


def _env(name: str) -> str:
    value = os.environ.get(name, '')
    if not value:
        pytest.fail(f'{name} is not set (docstring)')
    return value


@pytest.fixture(scope='module')
def api() -> Any:
    headers = {'Authorization': f'Bearer {_env("OP_API_KEY")}'}
    with httpx.Client(
        base_url=_env('OP_API').rstrip('/'), timeout=120.0, headers=headers
    ) as client:
        yield client


@pytest.fixture(scope='module')
def photo() -> bytes:
    images = sorted(Path(_env('OP_TEST_FACE_IMAGES')).glob('*.jpg'))
    assert images, 'OP_TEST_FACE_IMAGES holds no .jpg'
    return images[0].read_bytes()


def _post_image(api: Any, route: str, photo: bytes) -> dict[str, Any]:
    resp = api.post(route, files={'image': ('photo.jpg', photo, 'image/jpeg')})
    assert resp.status_code == 200, resp.text
    body: dict[str, Any] = resp.json()
    return body


def test_face_detect_counts_the_faces_it_lists(api: Any, photo: bytes) -> None:
    body = _post_image(api, '/faces/detect', photo)
    assert body['num_faces'] == len(body['faces'])
    for face in body['faces']:
        x1, y1, x2, y2 = face['box']
        assert 0.0 <= x1 < x2 <= 1.0
        assert 0.0 <= y1 < y2 <= 1.0


def test_face_recognize_gives_one_embedding_per_face(api: Any, photo: bytes) -> None:
    body = _post_image(api, '/faces/recognize', photo)
    assert body['num_faces'] == len(body['faces']) == len(body['embeddings'])
    assert body['num_faces'] > 0, 'the photo set holds faces'
    dims = {len(e) for e in body['embeddings']}
    assert dims == {512}


def test_image_and_text_embeddings_share_one_space(api: Any, photo: bytes) -> None:
    image = _post_image(api, '/embed/image', photo)
    text = api.post('/embed/text', json={'text': 'a person'})
    assert text.status_code == 200, text.text
    text_body = text.json()
    assert len(image['embedding']) == len(text_body['embedding']) > 0
    assert text_body['text'] == 'a person'
    for body in (image, text_body):
        norm = math.sqrt(sum(v * v for v in body['embedding']))
        assert norm == pytest.approx(body['embedding_norm'], rel=1e-3)
        assert norm > 0.0


def test_analyze_agrees_with_its_own_parts(api: Any, photo: bytes) -> None:
    plan = {'branches': ['detect', 'embed_frame', 'faces', 'ocr']}
    resp = api.post(
        '/analyze',
        files={'image': ('photo.jpg', photo, 'image/jpeg')},
        data={'plan': json.dumps(plan)},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body['num_detections'] == len(body['detections'])
    assert body['num_faces'] == len(body['faces'])
    assert body['global_embedding'], 'the whole-photo embedding is present'
    assert set(body['branches']) == set(plan['branches'])
    assert {b['status'] for b in body['branches'].values()} == {'ok'}


def test_query_stats_totals_are_the_sum_of_the_indexes(api: Any) -> None:
    resp = api.get('/query/stats')
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body['status'] == 'success'
    assert body['total_documents'] == sum(i.get('doc_count', 0) for i in body['indexes'])
