"""acceptance_run.sh ``models_work`` against the fake HTTP server: every catalog model that is on and built is
loaded and called through the route that serves it, and a model that does not answer is named."""

from __future__ import annotations

import json
from typing import Any, cast

import pytest

from tests.release.test_acceptance_run import SLUG, _happy_routes, by_name, run


DETECTOR = 'yolo26_small_trt'
OCR_DETECTOR = 'paddleocr_det'
POSE = 'yolo26_small_pose'
OTHER = 'mobileclip2_s2_image_encoder'
ON_AND_BUILT = [
    (DETECTOR, 'detect', ['detect'], 'library_ingest'),
    ('scrfd_10g_bnkps', 'detect_faces', ['faces'], 'library_ingest'),
    ('arcface_w600k_r50', 'embed', ['faces'], 'library_ingest'),
    ('pe_image_encoder', 'embed', ['embed_frame'], 'library_ingest'),
    (OCR_DETECTOR, 'ocr', ['ocr'], 'library_ingest'),
    ('paddleocr_rec', 'ocr', ['ocr'], 'library_ingest'),
    (POSE, 'pose', ['pose'], 'poses'),
    (OTHER, 'embed', ['embed_frame', 'embed_crops'], 'other_family'),
]
LIB = f'{SLUG}-walk'
L = f'/curation/projects/{LIB}'
POSE_PROJECT = f'{SLUG}-pose'
P = f'/curation/projects/{POSE_PROJECT}'
STAGES_OFF_POSE = {'detect': True, 'pose': False, 'embed_frame': True}


@pytest.fixture
def images(tmp_path):
    d = tmp_path / 'images'
    d.mkdir()
    (d / 'a.jpg').write_bytes(b'x')
    (d / 'b.jpg').write_bytes(b'y')
    return d


def _catalog() -> dict[str, Any]:
    rows = [
        {
            'name': name,
            'task': task,
            'stages': stages,
            'model_set': model_set,
            'on': True,
            'built': True,
        }
        for name, task, stages, model_set in ON_AND_BUILT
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


class Library:
    """The library the walk creates, with what the phase changed on it."""

    def __init__(self, *, pose_boxes: bool = True) -> None:
        self.state = 'absent'
        self.pose_state = 'absent'
        self.encoder = 'pe'
        self.pose = False
        self.ingested = 0
        self.pose_boxes = pose_boxes
        self.order: list[str] = []  # what was asked, in the order the server saw it

    def routes(self) -> dict[tuple[str, str], tuple[int, object]]:
        base = _happy_routes()
        base_create = cast('Any', base[('POST', '/curation/projects')][1])

        def create(payload: str):
            if json.loads(payload)['slug'] == POSE_PROJECT:
                # the pose boxes are read back on the image routes, which a library does not serve
                assert json.loads(payload)['kind'] == 'workspace', payload
                self.pose_state = 'active'
                return 202, {'project': {'slug': POSE_PROJECT, 'status': 'building'}}
            if json.loads(payload)['slug'] != LIB:
                return base_create(payload)
            assert json.loads(payload)['kind'] == 'library', payload
            self.state = 'active'
            return 202, {'project': {'slug': LIB, 'status': 'building'}}

        def get_library(_payload: str):
            if self.state != 'active':
                return 404, {'detail': 'nf'}
            return 200, {'slug': LIB, 'status': 'active'}

        def get_pose_project(_payload: str):
            if self.pose_state != 'active':
                return 404, {'detail': 'nf'}
            return 200, {'slug': POSE_PROJECT, 'status': 'active'}

        def delete_pose_project(_payload: str):
            self.pose_state = 'deleted'
            return 200, {'deleted': True}

        def delete_library(_payload: str):
            self.state = 'deleted'
            return 200, {'deleted': True}

        def get_encoder(_payload: str):
            return 200, {
                'encoder': self.encoder,
                'install_encoder': 'pe',
                'state': 'ready',
                'revision': 1,
            }

        def put_encoder(payload: str):
            body = json.loads(payload)
            assert body['expected_revision'] == 1, body
            self.encoder = body['encoder']
            self.order.append('encoder')
            return 200, {}

        def get_processing(_payload: str):
            return 200, {'revision': 2, 'stages': {**STAGES_OFF_POSE, 'pose': self.pose}}

        def put_processing(payload: str):
            body = json.loads(payload)
            assert body['expected_revision'] == 2, body
            assert body['stages'] == {**STAGES_OFF_POSE, 'pose': True}, body
            self.pose = True
            self.order.append('pose')
            return 200, {}

        def upload(_payload: str):
            self.ingested += 1
            self.order.append('ingest')
            return 200, {'accepted': 1}

        def image(_payload: str):
            detectors = [DETECTOR] + ([POSE] if self.pose and self.pose_boxes else [])
            return 200, {'boxes': [{'kind': 'item', 'detector': d} for d in detectors]}

        return {
            ('POST', '/curation/projects'): (200, create),
            ('GET', L): (200, get_library),
            ('DELETE', L): (200, delete_library),
            ('GET', f'{L}/library/encoder'): (200, get_encoder),
            ('PUT', f'{L}/library/encoder'): (200, put_encoder),
            ('GET', f'{L}/ingest/status'): (200, lambda _p: (200, {'total': self.ingested})),
            ('POST', f'{L}/ingest/upload'): (200, upload),
            ('GET', P): (200, get_pose_project),
            ('DELETE', P): (200, delete_pose_project),
            ('GET', f'{P}/processing'): (200, get_processing),
            ('PUT', f'{P}/processing'): (200, put_processing),
            ('GET', f'{P}/ingest/status'): (200, lambda _p: (200, {'total': self.ingested})),
            ('POST', f'{P}/ingest/upload'): (200, upload),
            ('GET', f'{P}/images'): (200, {'items': [{'image_id': 'i1'}]}),
            ('GET', f'{P}/images/i1'): (200, image),
        }


def _routes(library: Library | None = None) -> dict[tuple[str, str], tuple[int, object]]:
    routes = _happy_routes()
    routes.update((library or Library()).routes())
    routes[('GET', '/models/catalog')] = (200, _catalog())
    for name, _task, _stages, _set in ON_AND_BUILT:
        routes[('POST', f'/models/{name}/load')] = (200, {'success': True})
        routes[('GET', f'/models/{name}/status')] = (200, {'frame_engine_status': 'READY'})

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
    library = Library()
    f = fake(_routes(library))
    proc, data = _walk(f, tmp_path, images, '--api-metrics-url', f'{f.url}/api-metrics')

    assert by_name(data)['models_work']['status'] == 'pass', proc.stdout + proc.stderr
    for name, _task, _stages, _set in ON_AND_BUILT:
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
    # the two models no core route reaches run in one ingest each, chosen before the photo goes in
    assert library.order == ['pose', 'ingest', 'encoder', 'ingest']
    assert (library.encoder, library.state, library.pose_state) == (
        'mobileclip',
        'deleted',
        'deleted',
    )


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


def _catalog_of(*, drop: tuple[str, ...] = (), off: tuple[str, ...] = ()) -> dict[str, Any]:
    rows = [r for r in _catalog()['models'] if r['name'] not in drop]
    for row in rows:
        if row['name'] in off:
            row['on'] = False
    return {'models': rows}


def _phase_with(fake, tmp_path, images, catalog, library: Library | None = None):
    routes = _routes(library)
    routes[('GET', '/models/catalog')] = (200, catalog)
    f = fake(routes)
    proc, data = _walk(f, tmp_path, images)
    return f, proc, by_name(data)['models_work']


def test_a_catalog_with_no_detector_fails_the_phase(fake, tmp_path, images) -> None:
    catalog = _catalog()
    for row in catalog['models']:
        if row['task'] == 'detect':
            row['task'] = 'detection'
    _f, _proc, phase = _phase_with(fake, tmp_path, images, catalog)

    assert phase['status'] == 'fail'
    assert 'no model that is on and built has the task detect' in '\n'.join(phase['evidence'])


@pytest.mark.parametrize(
    ('stage', 'models'),
    [('ocr', (OCR_DETECTOR, 'paddleocr_rec')), ('pose', (POSE,))],
)
def test_a_stage_with_no_model_fails_the_phase_unless_it_is_declared_off(
    fake, tmp_path, images, stage: str, models: tuple[str, ...]
) -> None:
    _f, _proc, phase = _phase_with(fake, tmp_path, images, _catalog_of(drop=models))

    assert phase['status'] == 'fail'
    assert f'serves the stage {stage}, and none is declared off' in '\n'.join(phase['evidence'])


def test_a_stage_that_is_turned_off_is_named_and_left_out(fake, tmp_path, images) -> None:
    library = Library()
    catalog = _catalog_of(off=(OCR_DETECTOR, 'paddleocr_rec', POSE))
    f, proc, phase = _phase_with(fake, tmp_path, images, catalog, library)

    assert phase['status'] == 'pass', proc.stdout + proc.stderr
    evidence = '\n'.join(phase['evidence'])
    assert 'SKIP-PART: the stage ocr is off' in evidence
    assert 'SKIP-PART: the stage pose is off' in evidence
    assert f.count('POST', '/ocr/predict') == 0
    assert library.order == ['encoder', 'ingest']


def test_a_pose_model_that_finds_no_pose_fails_the_phase_naming_it(fake, tmp_path, images) -> None:
    _f, _proc, phase = _phase_with(fake, tmp_path, images, _catalog(), Library(pose_boxes=False))

    assert phase['status'] == 'fail'
    assert f'models_work: {POSE}: no box' in '\n'.join(phase['evidence'])


def test_an_install_with_one_embedding_family_walks_without_a_second(
    fake, tmp_path, images
) -> None:
    library = Library()
    f, proc, phase = _phase_with(fake, tmp_path, images, _catalog_of(drop=(OTHER,)), library)

    assert phase['status'] == 'pass', proc.stdout + proc.stderr
    assert f.count('PUT', f'{L}/library/encoder') == 0
    assert library.order == ['pose', 'ingest']
