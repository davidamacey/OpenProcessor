"""acceptance_run.sh ``models_work`` against the fake HTTP server: every catalog model that is on and built is
loaded and called through the route that serves it, and a model that does not answer is named."""

from __future__ import annotations

from typing import Any

import pytest

from tests.release.test_acceptance_run import _happy_routes, by_name, run


DETECTOR = 'yolo26_small_trt'
OCR_DETECTOR = 'paddleocr_det'
ON_AND_BUILT = [
    (DETECTOR, 'detect', ['detect']),
    ('scrfd_10g_bnkps', 'detect_faces', ['faces']),
    ('arcface_w600k_r50', 'embed', ['faces']),
    ('mobileclip2_s2_image_encoder', 'embed', ['embed_frame']),
    (OCR_DETECTOR, 'ocr', ['ocr']),
    ('paddleocr_rec', 'ocr', ['ocr']),
]


@pytest.fixture
def images(tmp_path):
    d = tmp_path / 'images'
    d.mkdir()
    (d / 'a.jpg').write_bytes(b'x')
    (d / 'b.jpg').write_bytes(b'y')
    return d


def _catalog() -> dict[str, Any]:
    rows = [
        {'name': name, 'task': task, 'stages': stages, 'on': True, 'built': True}
        for name, task, stages in ON_AND_BUILT
    ]
    rows.append(
        {
            'name': 'plate_detector',
            'task': 'detect',
            'stages': ['plates'],
            'on': False,
            'built': True,
        }
    )
    rows.append(
        {'name': 'not_built', 'task': 'detect', 'stages': ['detect'], 'on': True, 'built': False}
    )
    return {'models': rows}


def _routes() -> dict[tuple[str, str], tuple[int, object]]:
    routes = _happy_routes()
    routes[('GET', '/models/catalog')] = (200, _catalog())
    for name, _task, _stages in ON_AND_BUILT:
        routes[('POST', f'/models/{name}/load')] = (200, {'success': True})
        routes[('GET', f'/models/{name}/status')] = (200, {'triton_status': 'READY'})

    def detect(_payload: str, query: dict):
        model = query.get('model_name', [DETECTOR])[0]
        return 200, {'detections': [{'class_name': 'person'}], 'model': {'name': model}}

    routes[('POST', '/detect')] = (200, detect)
    routes[('POST', '/faces/detect')] = (200, {'num_faces': 1})
    routes[('POST', '/embed/image')] = (200, {'embedding': [0.5]})
    routes[('POST', '/search/text')] = (200, {'results': []})
    routes[('POST', '/ocr/predict')] = (200, {'num_texts': 2})
    routes[('POST', '/analyze')] = (200, {'branches': {'detect': {'status': 'ok'}}})
    routes[('GET', '/api-metrics')] = (
        200,
        'op_model_evictions_total{model="a"} 2\nop_model_evictions_total{model="b"} 1\n',
    )
    return routes


def _walk(f, tmp_path, images, *args: str):
    return run(f, tmp_path, '--only', 'models_work', '--images-dir', str(images), *args)


def test_every_model_that_is_on_and_built_is_loaded_and_called(fake, tmp_path, images) -> None:
    f = fake(_routes())
    proc, data = _walk(f, tmp_path, images, '--api-metrics-url', f'{f.url}/api-metrics')

    assert by_name(data)['models_work']['status'] == 'pass', proc.stdout + proc.stderr
    for name, _task, _stages in ON_AND_BUILT:
        assert f.count('POST', f'/models/{name}/load') == 1, name
    assert f.count('POST', '/models/plate_detector/load') == 0
    assert f.count('POST', '/models/not_built/load') == 0
    for path in (
        '/detect',
        '/faces/detect',
        '/embed/image',
        '/search/text',
        '/ocr/predict',
        '/analyze',
    ):
        assert f.count('POST', path) >= 1, path
    assert ('GET', '/ready') in f.requests
    evidence = '\n'.join(by_name(data)['models_work']['evidence'])
    assert 'evictions counted by the server: 3' in evidence


def test_an_ocr_route_that_answers_503_fails_the_phase_naming_the_ocr_detector(
    fake, tmp_path, images
) -> None:
    routes = _routes()
    routes[('POST', '/ocr/predict')] = (503, {'detail': {'error': 'model_memory_full'}})
    f = fake(routes)
    proc, data = _walk(f, tmp_path, images)

    phase = by_name(data)['models_work']
    assert phase['status'] == 'fail', proc.stdout
    assert f'models_work: {OCR_DETECTOR}: HTTP 503' in '\n'.join(phase['evidence'])


def test_a_model_that_does_not_load_fails_the_phase_naming_it(fake, tmp_path, images) -> None:
    routes = _routes()
    routes[('POST', '/models/arcface_w600k_r50/load')] = (500, {'detail': 'no engine'})
    f = fake(routes)
    _proc, data = _walk(f, tmp_path, images)

    phase = by_name(data)['models_work']
    assert phase['status'] == 'fail'
    assert 'models_work: arcface_w600k_r50: load answered HTTP 500' in '\n'.join(phase['evidence'])


def test_an_answer_that_holds_nothing_on_any_photo_fails_the_phase(fake, tmp_path, images) -> None:
    routes = _routes()
    routes[('POST', '/faces/detect')] = (200, {'num_faces': 0})
    f = fake(routes)
    _proc, data = _walk(f, tmp_path, images)

    phase = by_name(data)['models_work']
    assert phase['status'] == 'fail'
    assert 'models_work: scrfd_10g_bnkps: /faces/detect answered none of 2 photos' in '\n'.join(
        phase['evidence']
    )
    assert f.count('POST', '/faces/detect') == 2
