"""The inference routes answer from the frame engine (fake engine, no picture library, no Triton).

Each route sends the client's bytes to the engine once and maps the recorded tensors to today's
response; the plan names the deployment's core encoder (``OP_CORE_ENCODER``).
"""

from __future__ import annotations

import io
import json
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.clients import engine_control, frame_engine
from src.config.settings import TritonModelConfig
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.content_ref import ContentRef, PhotoFile
from src.domain.suppression import SuppressionSettings
from src.routers.core_binding import bind_core
from src.services import engine_inference
from tests._engine_fake import (
    HEIGHT,
    WIDTH,
    FakeEngine,
    detect_outputs,
    face_outputs,
    install,
    ocr_outputs,
    unit,
)
from tests._suppression_fake import NMS, TOPK, install_store, no_session


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> FakeEngine:
    return install(monkeypatch)


@pytest.fixture
def jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new('RGB', (WIDTH, HEIGHT), 'white').save(buf, format='JPEG')
    return buf.getvalue()


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, SuppressionSettings]:
    """The detectors the routes name and the stored suppression settings, in place of the table."""
    served = {TritonModelConfig.YOLO_MODEL: NMS, 'one_to_one': TOPK}
    return install_store(monkeypatch, tmp_path / 'models', served)


@pytest.fixture
def client(store: dict[str, SuppressionSettings]) -> Iterator[TestClient]:
    from src.main import app

    with no_session():
        yield TestClient(app, raise_server_exceptions=False)


def _image(jpeg: bytes) -> dict[str, Any]:
    return {'image': ('a.jpg', jpeg, 'image/jpeg')}


def _family(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', key)


# --- /detect and the model test route ------------------------------------------------------------


def test_detect_maps_the_engine_rows_to_normalized_boxes(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    engine.outputs = detect_outputs(
        [[0.1, 0.2, 0.5, 0.8], [0.0, 0.0, 0.1, 0.1]], [0.9, 0.1], [0, 1]
    )
    body = client.post('/detect', files=_image(jpeg)).json()
    assert body['image'] == {'height': HEIGHT, 'width': WIDTH}
    # the engine applies the floor, so the rows it answers are the answer
    assert body['num_detections'] == 2
    det = body['detections'][0]
    assert [round(det[k], 3) for k in ('x1', 'y1', 'x2', 'y2')] == [0.1, 0.2, 0.5, 0.8]
    assert (det['class'], det['class_name'], round(det['confidence'], 2)) == (0, 'cat', 0.9)
    photo, plan, _ = engine.calls[0]
    assert photo == jpeg
    assert plan.branches == ('detect',)
    assert plan.detector is not None
    assert plan.detector.model == TritonModelConfig.YOLO_MODEL
    assert plan.detector.suppression == SuppressionSettings(0.25, 0.7, True, 300)


@pytest.fixture
def one_cat(engine: FakeEngine) -> FakeEngine:
    engine.outputs = detect_outputs([[0.1, 0.2, 0.5, 0.8]], [0.9], [0])
    return engine


def _asked(engine: FakeEngine) -> SuppressionSettings:
    detector = engine.calls[-1][1].detector
    assert detector is not None
    return detector.suppression


@pytest.mark.usefixtures('one_cat')
def test_a_request_value_wins_over_the_stored_one_over_the_models_own(
    client: TestClient,
    engine: FakeEngine,
    jpeg: bytes,
    store: dict[str, SuppressionSettings],
) -> None:
    store[TritonModelConfig.YOLO_MODEL] = SuppressionSettings(conf=0.4, iou=0.5)
    assert client.post('/detect', files=_image(jpeg)).status_code == 200
    assert _asked(engine) == SuppressionSettings(0.4, 0.5, True, 300)
    url = '/detect?confidence=0.6&agnostic=false&max_det=10'
    assert client.post(url, files=_image(jpeg)).status_code == 200
    assert _asked(engine) == SuppressionSettings(0.6, 0.5, False, 10)
    assert client.post('/detect?iou=0.2', files=_image(jpeg)).status_code == 200
    assert _asked(engine) == SuppressionSettings(0.4, 0.2, True, 300)


@pytest.mark.usefixtures('one_cat')
def test_the_batch_route_asks_the_engine_the_same_for_every_image(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    files = [('images', ('a.jpg', jpeg, 'image/jpeg')), ('images', ('b.jpg', jpeg, 'image/jpeg'))]
    resp = client.post('/detect/batch?iou=0.3&confidence=0.5', files=files)
    assert resp.status_code == 200, resp.text
    detectors = [c[1].detector for c in engine.calls]
    assert all(d is not None for d in detectors)
    assert [d.suppression for d in detectors if d is not None] == [
        SuppressionSettings(0.5, 0.3, True, 300)
    ] * 2


@pytest.mark.parametrize(
    'query',
    ['confidence=1.5', 'confidence=-0.1', 'iou=1.01', 'iou=-1', 'max_det=0', 'max_det=301'],
)
def test_a_request_value_out_of_bounds_answers_422_and_runs_nothing(
    client: TestClient, engine: FakeEngine, jpeg: bytes, query: str
) -> None:
    assert client.post(f'/detect?{query}', files=_image(jpeg)).status_code == 422
    assert (
        client.post(f'/detect/batch?{query}', files=[('images', ('a.jpg', jpeg))]).status_code
        == 422
    )
    assert engine.calls == []


@pytest.mark.usefixtures('one_cat')
def test_a_head_with_no_suppression_takes_a_floor_and_refuses_iou_and_agnostic_by_name(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    ok = client.post('/detect?model_name=one_to_one&max_det=20', files=_image(jpeg))
    assert ok.status_code == 200, ok.text
    assert _asked(engine) == SuppressionSettings(conf=0.25, max_det=20)
    engine.calls.clear()
    for query, field in (('iou=0.5', 'iou'), ('agnostic=true', 'agnostic')):
        resp = client.post(f'/detect?model_name=one_to_one&{query}', files=_image(jpeg))
        assert resp.status_code == 422, query
        detail = resp.json()['detail']
        assert (detail['error'], detail['model'], detail['field']) == (
            'suppression_not_supported',
            'one_to_one',
            field,
        )
    assert engine.calls == [], 'a refused request reaches no engine'


def test_a_model_the_repository_does_not_hold_is_a_404_not_a_guess(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    resp = client.post('/detect?model_name=absent', files=_image(jpeg))
    assert resp.status_code == 404
    assert engine.calls == []


def test_a_busy_engine_is_a_503_with_retry_after(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    engine.error = frame_engine.EngineCallError('busy', overloaded=True)
    for path in ('/detect', '/faces/detect', '/embed/image', '/ocr/predict', '/analyze'):
        resp = client.post(path, files=_image(jpeg))
        assert resp.status_code == 503, path
        assert resp.headers['Retry-After'] == '5', path


#: A load the governor refuses (``gpu_runtime::VramError::DeviceFull``), as the engine words it.
_REFUSAL = (
    'workspace: 1513349200 bytes requested but the device reports 2345074688 free, of which 0 are '
    'leased to allocations still being made and 1073741824 must stay free'
)


def _card_full(name: str) -> engine_control.EngineControlError:
    status = 'StatusCode.RESOURCE_EXHAUSTED'
    return engine_control.EngineControlError(
        f'engine load {name}: {status}: {name} {_REFUSAL}', status=status
    )


class _FullCard:
    """The engine's repository calls on a card that holds no further model."""

    def __init__(self, *_a: object, **_k: object) -> None:
        pass

    async def is_ready(self, name: str) -> bool:
        return False

    async def index(self) -> list[dict[str, str]]:
        return [
            {'name': 'scrfd_10g_bnkps', 'version': '1', 'state': 'READY', 'reason': ''},
            {
                'name': 'pe_text_encoder',
                'version': '1',
                'state': 'UNAVAILABLE',
                'reason': 'unloaded',
            },
            {'name': 'arcface_w600k_r50', 'version': '1', 'state': 'READY', 'reason': ''},
        ]

    async def statistics(self, name: str) -> dict[str, object]:
        """Every model was used just now, so none is taken off the card to make room."""
        return {'model_stats': [{'last_inference': int(time.time() * 1000)}]}

    async def load(self, name: str) -> None:
        raise _card_full(name)


class _FullCardNoIndex(_FullCard):
    """A call refused by a full card, on an engine that then does not answer the index read."""

    async def is_ready(self, name: str) -> bool:
        return True

    async def index(self) -> list[dict[str, str]]:
        raise engine_control.EngineControlError(
            'engine index: StatusCode.UNAVAILABLE', status='StatusCode.UNAVAILABLE'
        )


def test_analyze_on_a_full_card_is_a_typed_503(
    client: TestClient, engine: FakeEngine, jpeg: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(engine_control, 'EngineControl', _FullCard)

    resp = client.post('/analyze', files=_image(jpeg))

    assert resp.status_code == 503, resp.text
    assert resp.headers['Retry-After'] == '30'
    detail = resp.json()['detail']
    assert detail['error'] == 'model_memory_full'
    assert (detail['needed_mib'], detail['free_mib']) == (1444, 1212)
    assert [(m['name'], m['evictable'], m['held_by']) for m in detail['resident']] == [
        ('arcface_w600k_r50', False, 'in_use'),
        ('scrfd_10g_bnkps', False, 'in_use'),
    ]


def test_a_full_card_whose_models_cannot_be_read_names_none(
    client: TestClient, engine: FakeEngine, jpeg: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(engine_control, 'EngineControl', _FullCardNoIndex)
    engine.error = _card_full('a_model')

    resp = client.post('/analyze', files=_image(jpeg))

    assert resp.status_code == 503, resp.text
    detail = resp.json()['detail']
    assert detail['error'] == 'model_memory_full'
    assert 'resident' not in detail  # never an empty list for "unknown"


@pytest.mark.parametrize(
    ('path', 'parts', 'data'),
    [
        ('/detect', ('image',), None),
        ('/faces/detect', ('image',), None),
        ('/faces/recognize', ('image',), None),
        ('/faces/verify', ('image1', 'image2'), None),
        ('/faces/search', ('image',), None),
        ('/faces/identify', ('image',), None),
        ('/embed/image?use_cache=false', ('image',), None),
        ('/embed/boxes', ('image',), {'boxes': '[[0.1,0.1,0.5,0.5]]'}),
        ('/ocr/predict', ('image',), None),
        ('/ocr/batch', ('images',), None),
    ],
)
def test_every_photo_route_answers_a_full_card_with_the_typed_503(
    client: TestClient,
    engine: FakeEngine,
    jpeg: bytes,
    path: str,
    parts: tuple[str, ...],
    data: dict[str, str] | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.main import app

    # /faces/search and /faces/identify bind the core library, which only a started server has created
    monkeypatch.setitem(app.dependency_overrides, bind_core, lambda: None)
    engine.error = _card_full('a_model')

    files = [(part, ('a.jpg', jpeg, 'image/jpeg')) for part in parts]
    resp = client.post(path, files=files, data=data)

    assert resp.status_code == 503, resp.text
    assert resp.headers['Retry-After'] == '30'
    assert resp.json()['detail']['error'] == 'model_memory_full'


def test_an_inline_engine_call_gets_the_request_budget_and_a_spent_one_names_the_stage(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    engine.error = frame_engine.EngineCallError(
        'busy', overloaded=True, attempts=7, budget_spent=True, cause='slab', waited_s=30.1
    )
    resp = client.post('/detect', files=_image(jpeg))
    assert resp.status_code == 503
    assert resp.headers['Retry-After'] == '5'
    assert 'stage=engine cause=slab attempts=7 waited_s=30.1' in resp.json()['detail']
    assert engine.deadlines == [frame_engine.SYNC_DEADLINE_SECONDS]


def test_the_model_test_route_answers_a_good_photo_and_refuses_an_unreadable_one(
    client: TestClient,
    engine: FakeEngine,
    jpeg: bytes,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # `mine` names no folder of its own: the route tests the shipped `mine_trt_end2end` one.
    (tmp_path / 'mine_trt_end2end').mkdir()
    monkeypatch.setenv('OP_MODEL_REPO', str(tmp_path))

    async def index(_self: Any) -> list[dict[str, str]]:
        return [{'name': 'mine_trt_end2end', 'state': 'READY'}]

    monkeypatch.setattr(
        'src.services.models.model_control.ModelControlService.get_repository_index', index
    )
    engine.outputs = detect_outputs([[0.1, 0.2, 0.5, 0.8]], [0.9], [0])
    ok = client.post('/models/mine/test', files={'file': ('a.jpg', jpeg, 'image/jpeg')})
    assert ok.status_code == 200
    assert ok.json()['num_detections'] == 1
    detector = engine.calls[0][1].detector
    assert detector is not None
    assert detector.model == 'mine_trt_end2end'
    engine.status = 'corrupt'
    bad = client.post('/models/mine/test', files={'file': ('a.jpg', jpeg, 'image/jpeg')})
    assert (bad.status_code, bad.json()['detail']) == (400, 'Invalid image file')


# --- faces ---------------------------------------------------------------------------------------


def test_faces_recognize_normalizes_boxes_landmarks_and_keeps_the_vectors(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    engine.outputs = face_outputs(2)
    body = client.post('/faces/recognize', files=_image(jpeg)).json()
    assert body['num_faces'] == 2
    assert len(body['embeddings']) == 2
    face = body['faces'][0]
    assert face['box'] == pytest.approx([0.1, 0.1, 0.3, 0.5])
    assert face['landmarks'][:2] == pytest.approx([10 / WIDTH, 11 / HEIGHT])
    assert 0 < face['quality'] <= 1
    assert np.linalg.norm(body['embeddings'][0]) == pytest.approx(1.0, abs=1e-5)
    assert engine.calls[0][1].branches == ('faces', 'face_embed')


def test_faces_detect_runs_no_recogniser(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    engine.outputs = face_outputs(1)
    assert client.post('/faces/detect', files=_image(jpeg)).json()['num_faces'] == 1
    assert engine.calls[0][1].branches == ('faces',)


def test_an_undecodable_photo_is_the_400_of_the_face_routes(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    engine.status = 'corrupt'
    resp = client.post('/faces/detect', files=_image(jpeg))
    assert (resp.status_code, resp.json()['detail']) == (400, 'Failed to decode image')


# --- embed: the core encoder ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ('key', 'model', 'size', 'recipe', 'width'),
    [
        ('pe', 'pe_image_encoder', 336, 'whole_frame', 1024),
        ('mobileclip', 'mobileclip2_s2_image_encoder', 256, 'whole_frame_bilinear', 512),
    ],
)
def test_embed_image_plan_and_answer_follow_the_core_encoder(
    client: TestClient,
    engine: FakeEngine,
    jpeg: bytes,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    model: str,
    size: int,
    recipe: str,
    width: int,
) -> None:
    _family(monkeypatch, key)
    engine.outputs = {engine_out.WHOLE_EMBEDDING: unit(width)}
    body = client.post('/embed/image', files=_image(jpeg), params={'use_cache': False}).json()
    assert len(body['embedding']) == width
    assert body['encoder'] == engine_inference.encoder_space('frame')
    assert body['embedding_norm'] == pytest.approx(1.0, abs=1e-5)
    embed = engine.calls[0][1].embed
    assert embed is not None
    assert (embed.model, embed.size, embed.frame_recipe) == (model, size, recipe)


def test_embed_boxes_use_the_crop_encoder_and_name_its_space(
    client: TestClient, engine: FakeEngine, jpeg: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    _family(monkeypatch, 'mobileclip')
    engine.outputs = {
        engine_out.CROP_EMBEDDINGS: unit(512, 2),
        engine_out.CROP_EMBEDDED: np.ones(2, np.bool_),
    }
    resp = client.post(
        '/embed/boxes', files=_image(jpeg), data={'boxes': '[[0.1,0.1,0.5,0.5],[0.2,0.2,0.9,0.9]]'}
    )
    body = resp.json()
    assert body['num_boxes'] == 2
    assert body['encoder'] == engine_inference.encoder_space('crop')
    _, plan, boxes = engine.calls[0]
    assert plan.crop_embed is not None
    assert plan.crop_embed.crop_recipe == 'center_crop_bilinear'
    assert boxes is not None
    assert boxes.shape == (2, 4)


def test_vectors_of_another_width_are_the_502_and_nothing_is_returned(
    client: TestClient, engine: FakeEngine, jpeg: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    _family(monkeypatch, 'mobileclip')
    engine.outputs = {engine_out.WHOLE_EMBEDDING: unit(1024)}
    resp = client.post('/embed/image', files=_image(jpeg), params={'use_cache': False})
    assert resp.status_code == 502
    assert resp.json()['detail']['code'] == 'encoder_width_mismatch'


@pytest.mark.parametrize('key', ['pe', 'mobileclip'])
def test_text_uses_the_text_path_of_the_family(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    _family(monkeypatch, key)
    width = 1024 if key == 'pe' else 512
    seen: list[str] = []

    class PE:
        def encode_text(self, queries: list[str]) -> np.ndarray:
            seen.append('pe')
            return unit(1024, len(queries))

    class Clip:
        def encode_text(self, queries: list[str]) -> np.ndarray:
            seen.append('mobileclip')
            return unit(512, len(queries))

    monkeypatch.setattr('src.services.inference._pe_text_encoder', lambda: PE())
    monkeypatch.setattr('src.services.inference.clip_text_encoder', lambda: Clip())
    body = client.post(
        '/embed/text', json={'text': f'a cat {key}'}, params={'use_cache': False}
    ).json()
    assert seen == [key]
    assert len(body['embedding']) == width
    assert body['encoder'] == engine_inference.encoder_space('frame')


# --- ocr -----------------------------------------------------------------------------------------


def test_ocr_predict_filters_lines_and_keeps_the_response_shape(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    engine.outputs = ocr_outputs(['HELLO', 'WORLD'])
    body = client.post('/ocr/predict', files=_image(jpeg)).json()
    assert body['full_text'] == 'HELLO WORLD'
    assert body['num_texts'] == 2
    region = body['regions'][0]
    assert region['box'][:2] == [10.0, 10.0]
    assert region['box_normalized'] == pytest.approx(
        [10 / WIDTH, 10 / HEIGHT, 50 / WIDTH, 20 / HEIGHT]
    )
    assert region['rec_error'] is None
    engine.outputs = ocr_outputs(['LOW'], rec=0.5)
    assert client.post('/ocr/predict', files=_image(jpeg)).json()['num_texts'] == 0


def test_ocr_of_an_undecodable_photo_is_the_422(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    engine.status = 'corrupt'
    assert client.post('/ocr/predict', files=_image(jpeg)).status_code == 422


def test_a_failed_text_branch_is_the_502_not_no_text(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    engine.branch_states = {'ocr': ('error', 'model_error')}
    assert client.post('/ocr/predict', files=_image(jpeg)).status_code == 502


# --- analyze -------------------------------------------------------------------------------------


def _analyze_outputs(width: int) -> dict[str, Any]:
    out = detect_outputs([[0.1, 0.2, 0.5, 0.8], [0.6, 0.1, 0.9, 0.4]], [0.9, 0.8], [0, 1])
    out |= face_outputs(1) | ocr_outputs(['HI'])
    out[engine_out.WHOLE_EMBEDDING] = unit(width)
    out[engine_out.CROP_EMBEDDINGS] = unit(width, 2, seed=5)
    out[engine_out.CROP_EMBEDDED] = np.ones(2, np.bool_)
    return out


def _plan(*branches: str, **if_detected: list[str]) -> dict[str, str]:
    """The ``plan`` form field of a request."""
    body: dict[str, Any] = {'branches': list(branches)}
    if if_detected:
        body['if_detected'] = if_detected
    return {'plan': json.dumps(body)}


ALL_BRANCHES = ('detect', 'embed_frame', 'embed_crops', 'faces', 'face_embed', 'ocr')


@pytest.mark.parametrize(('key', 'width'), [('pe', 1024), ('mobileclip', 512)])
def test_analyze_is_one_engine_call_with_the_encoder_named(
    client: TestClient,
    engine: FakeEngine,
    jpeg: bytes,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    width: int,
) -> None:
    _family(monkeypatch, key)
    engine.outputs = _analyze_outputs(width)
    body = client.post('/analyze', files=_image(jpeg), data=_plan(*ALL_BRANCHES)).json()
    assert len(engine.calls) == 1
    assert engine.calls[0][1].branches == ALL_BRANCHES
    assert body['num_detections'] == 2
    assert body['num_faces'] == 1
    assert len(body['global_embedding']) == width
    assert [len(d['embedding']) for d in body['detections']] == [width, width]
    assert body['encoder'] == engine_inference.encoder_space('frame')
    assert body['crop_encoder'] == engine_inference.encoder_space('crop')
    assert body['ocr']['full_text'] == 'HI'
    assert body['timing']['engine_ms'] >= 0
    assert len(body['faces'][0]['embedding']) == 512
    assert body['branches'] == {b: {'status': 'ok', 'error': None} for b in ALL_BRANCHES}


def test_analyze_default_runs_no_encoder_and_names_none(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    engine.outputs = _analyze_outputs(1024)
    body = client.post('/analyze', files=_image(jpeg)).json()
    assert engine.calls[0][1].branches == ('detect', 'faces', 'ocr')
    assert body['global_embedding'] is None
    assert body['encoder'] is None
    assert list(body['branches']) == ['detect', 'faces', 'ocr']


def test_a_branch_that_is_not_in_the_plan_is_not_asked_of_the_engine_and_has_no_output(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    engine.outputs = _analyze_outputs(1024)
    body = client.post('/analyze', files=_image(jpeg), data=_plan('detect', 'ocr')).json()
    plan = engine.calls[0][1]
    assert plan.branches == ('detect', 'ocr')
    assert (plan.faces, plan.embed, plan.crop_embed) == (None, None, None)
    assert (body['faces'], body['num_faces']) == (None, None)
    assert body['ocr']['full_text'] == 'HI'
    assert list(body['branches']) == ['detect', 'ocr']


def test_a_condition_names_the_detector_classes_it_waits_for_by_name(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    engine.outputs = _analyze_outputs(1024)
    plan = _plan('detect', 'faces', faces=['Dog'])
    assert client.post('/analyze', files=_image(jpeg), data=plan).status_code == 200
    assert dict(engine.calls[0][1].if_detected) == {'faces': (1,)}


@pytest.mark.parametrize(
    ('data', 'reason', 'subject'),
    [
        (_plan('detect', 'face_embed'), 'missing_dependency', 'faces'),
        (_plan('detect', 'expressions'), 'branch_not_supported', 'expressions'),
        (_plan('detect', 'telepathy'), 'unknown_branch', 'telepathy'),
        (_plan('detect', 'detect'), 'duplicate_branch', 'detect'),
        (_plan(), 'empty_plan', None),
        (_plan('detect', 'faces', ocr=['cat']), 'condition_on_unconditional', 'ocr'),
        (_plan('faces', faces=['cat']), 'missing_dependency', 'detect'),
        (_plan('detect', 'faces', faces=['unicorn']), 'unknown_class', 'unicorn'),
        ({'plan': '["detect"]'}, 'malformed', None),
        ({'plan': '{"branches": ["detect"], "extra": 1}'}, 'malformed', None),
        ({'plan': 'detect,faces'}, 'malformed', None),
    ],
)
def test_a_plan_the_route_cannot_run_as_written_is_422_and_runs_nothing(
    client: TestClient,
    engine: FakeEngine,
    jpeg: bytes,
    data: dict[str, str],
    reason: str,
    subject: str | None,
) -> None:
    for path, files in (
        ('/analyze', _image(jpeg)),
        ('/analyze/batch', [('images', ('a.jpg', jpeg, 'image/jpeg'))]),
    ):
        resp = client.post(path, files=files, data=data)
        assert resp.status_code == 422, (path, resp.text)
        detail = resp.json()['detail']
        assert (detail['error'], detail['reason']) == ('plan_invalid', reason), path
        assert subject is None or subject in {detail.get('branch'), detail.get('class')}, path
    assert engine.calls == []


def test_faces_in_the_plan_while_the_server_has_them_off_is_refused_and_the_default_drops_them(
    client: TestClient, engine: FakeEngine, jpeg: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_FACES_ENABLED', 'false')
    engine.outputs = _analyze_outputs(1024)
    resp = client.post('/analyze', files=_image(jpeg), data=_plan('detect', 'faces'))
    assert resp.status_code == 422
    assert resp.json()['detail']['reason'] == 'faces_disabled'
    assert engine.calls == []
    body = client.post('/analyze', files=_image(jpeg)).json()
    assert engine.calls[0][1].branches == ('detect', 'ocr')
    assert body['faces_enabled'] is False


@pytest.mark.parametrize(
    ('flag', 'replacement'),
    [
        ('include_embedding', 'embed_frame'),
        ('include_face_embeddings', 'face_embed'),
        ('enable_ocr', 'ocr'),
    ],
)
@pytest.mark.parametrize('where', ['query', 'form'])
def test_a_removed_flag_is_422_naming_the_flag_and_its_replacement(
    client: TestClient, engine: FakeEngine, jpeg: bytes, flag: str, replacement: str, where: str
) -> None:
    query = {flag: 'true'} if where == 'query' else None
    form = {flag: 'true'} if where == 'form' else None
    for path, files in (
        ('/analyze', _image(jpeg)),
        ('/analyze/batch', [('images', ('a.jpg', jpeg, 'image/jpeg'))]),
    ):
        resp = client.post(path, files=files, params=query, data=form)
        assert resp.status_code == 422, (path, resp.text)
        detail = resp.json()['detail']
        assert detail['error'] == 'parameter_removed'
        assert detail['field'] == flag
        assert replacement in detail['replacement']
    assert engine.calls == []


def test_a_failed_branch_is_reported_with_a_null_output_and_keeps_the_other_branches(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    engine.outputs = _analyze_outputs(1024)
    engine.branch_states = {'ocr': ('error', 'model_error')}
    body = client.post('/analyze', files=_image(jpeg)).json()
    assert body['branches']['ocr'] == {'status': 'error', 'error': 'ocr_failed'}
    assert body['branches']['detect'] == {'status': 'ok', 'error': None}
    assert body['ocr'] is None
    assert body['ocr_error'] == 'ocr_failed'
    assert body['num_detections'] == 2


def test_a_branch_whose_condition_did_not_hold_is_skipped_not_failed(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    engine.outputs = _analyze_outputs(1024)
    engine.branch_states = dict.fromkeys(('faces', 'face_embed'), ('not_run', ''))
    plan = _plan('detect', 'faces', 'face_embed', 'ocr', faces=['dog'])
    resp = client.post('/analyze', files=_image(jpeg), data=plan)
    assert resp.status_code == 200
    body = resp.json()
    assert body['branches']['faces'] == {'status': 'skipped', 'error': None}
    assert body['branches']['face_embed'] == {'status': 'skipped', 'error': None}
    assert body['branches']['detect']['status'] == 'ok'
    assert (body['faces'], body['num_faces'], body['faces_error']) == (None, None, None)
    assert body['ocr']['full_text'] == 'HI'
    batch = client.post(
        '/analyze/batch',
        files=[('images', ('a.jpg', jpeg, 'image/jpeg'))],
        data=_plan('detect', 'faces', faces=['dog']),
        params={'include_full_results': True},
    ).json()['results'][0]
    assert batch['branches']['faces']['status'] == 'skipped'
    assert (batch['num_faces'], batch['faces']) == (None, None)


def test_a_skipped_branch_does_not_count_toward_all_branches_failed(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    engine.outputs = _analyze_outputs(1024)
    engine.branch_states = {'detect': ('error', 'model_error'), 'faces': ('not_run', '')}
    resp = client.post('/analyze', files=_image(jpeg), data=_plan('detect', 'faces', faces=['dog']))
    assert resp.status_code == 502
    detail = resp.json()['detail']
    assert detail['error'] == 'all_branches_failed'
    assert detail['branches'] == {'detect': 'detect_failed'}


def test_a_plan_in_the_query_string_is_422_not_ignored(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    for path, files in (
        ('/analyze', _image(jpeg)),
        ('/analyze/batch', [('images', ('a.jpg', jpeg, 'image/jpeg'))]),
    ):
        resp = client.post(path, files=files, params={'plan': ['detect', 'faces']})
        assert resp.status_code == 422, path
        detail = resp.json()['detail']
        assert (detail['error'], detail['reason'], detail['field']) == (
            'plan_invalid',
            'plan_in_query',
            'plan',
        )
    assert engine.calls == []


def test_the_plan_field_carries_the_plan_schema_in_the_contract() -> None:
    from src.main import app

    spec = app.openapi()
    for path in ('/analyze', '/analyze/batch'):
        body = spec['paths'][path]['post']['requestBody']['content']['multipart/form-data']
        schema = spec['components']['schemas'][body['schema']['$ref'].rsplit('/', 1)[1]]
        plan = schema['properties']['plan']
        assert plan['contentMediaType'] == 'application/json', path
        assert set(plan['contentSchema']['properties']) == {'branches', 'if_detected'}, path


def test_a_failed_face_branch_is_reported_and_keeps_the_other_stages(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    engine.outputs = _analyze_outputs(1024)
    engine.branch_states = {'faces': ('error', 'model_error')}
    body = client.post('/analyze', files=_image(jpeg)).json()
    assert body['faces_error'] == 'faces_failed'
    assert body['faces'] is None
    assert body['num_detections'] == 2


def test_failed_face_vectors_keep_the_faces(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    engine.outputs = _analyze_outputs(1024)
    engine.branch_states = {'face_embed': ('error', 'model_error')}
    body = client.post(
        '/analyze', files=_image(jpeg), data=_plan('detect', 'faces', 'face_embed')
    ).json()
    assert body['branches']['face_embed'] == {'status': 'error', 'error': 'face_embed_failed'}
    assert body['branches']['faces']['status'] == 'ok'
    assert body['num_faces'] == 1
    assert body['faces'][0]['embedding'] is None


def test_a_crop_vector_branch_cannot_succeed_when_detection_failed(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    engine.outputs = _analyze_outputs(1024)
    engine.branch_states = {'detect': ('error', 'model_error')}
    body = client.post(
        '/analyze', files=_image(jpeg), data=_plan('detect', 'embed_crops', 'ocr')
    ).json()
    assert body['branches']['detect']['status'] == 'error'
    assert body['branches']['embed_crops'] == {'status': 'error', 'error': 'detect_failed'}
    assert (body['detections'], body['num_detections']) == (None, None)
    assert body['ocr']['full_text'] == 'HI'


def test_every_branch_failed_is_a_502_naming_each_reason(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    engine.outputs = _analyze_outputs(1024)
    engine.branch_states = dict.fromkeys(('detect', 'faces', 'ocr'), ('error', 'model_error'))
    resp = client.post('/analyze', files=_image(jpeg))
    assert resp.status_code == 502
    detail = resp.json()['detail']
    assert detail['error'] == 'all_branches_failed'
    assert detail['branches'] == {
        'detect': 'detect_failed', 'faces': 'faces_failed', 'ocr': 'ocr_failed',
    }  # fmt: skip


def test_analyze_batch_counts_and_full_results(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    engine.outputs = _analyze_outputs(1024)
    files = [('images', (f'i{i}.jpg', jpeg, 'image/jpeg')) for i in range(2)]
    body = client.post(
        '/analyze/batch',
        files=files,
        data=_plan('detect', 'faces', 'ocr'),
        params={'include_full_results': True},
    ).json()
    assert (body['processed_images'], body['total_detections'], body['total_faces']) == (2, 4, 2)
    assert body['images_with_text'] == 2
    assert len(engine.calls) == 2
    assert body['results'][0]['encoder'] is None  # no embeddings were asked for
    assert list(body['results'][0]['branches']) == ['detect', 'faces', 'ocr']


def test_analyze_batch_default_plan_reads_no_text(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    engine.outputs = _analyze_outputs(1024)
    files = [('images', ('a.jpg', jpeg, 'image/jpeg'))]
    body = client.post('/analyze/batch', files=files).json()
    assert engine.calls[0][1].branches == ('detect', 'faces')
    assert body['results'][0]['has_text'] is None
    assert body['images_with_text'] == 0


def test_analyze_batch_vectors_need_full_results_and_come_back_with_them(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    engine.outputs = _analyze_outputs(1024)
    files = [('images', ('a.jpg', jpeg, 'image/jpeg'))]
    plan = _plan('detect', 'embed_frame', 'embed_crops')
    refused = client.post('/analyze/batch', files=files, data=plan)
    assert refused.status_code == 422
    assert refused.json()['detail']['reason'] == 'full_results_required'
    assert engine.calls == []
    ok = client.post('/analyze/batch', files=files, data=plan, params={'include_full_results': 1})
    row = ok.json()['results'][0]
    assert len(row['global_embedding']) == 1024
    assert row['encoder'] == engine_inference.encoder_space('frame')
    assert [len(d['embedding']) for d in row['detections']] == [1024, 1024]


def test_a_batch_image_whose_every_branch_failed_is_a_failure_entry_not_a_502(
    client: TestClient, engine: FakeEngine, jpeg: bytes
) -> None:
    engine.outputs = _analyze_outputs(1024)
    engine.branch_states = dict.fromkeys(('detect', 'faces'), ('error', 'model_error'))
    files = [('images', ('a.jpg', jpeg, 'image/jpeg'))]
    resp = client.post('/analyze/batch', files=files)
    assert resp.status_code == 200
    body = resp.json()
    assert (body['status'], body['failed_images']) == ('all_failed', 1)


# --- the file input ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_photo_file_goes_to_the_engine_as_a_file_not_bytes(engine: FakeEngine) -> None:
    engine.outputs = {engine_out.WHOLE_EMBEDDING: unit(1024)}
    photo = PhotoFile('source/a.jpg', ContentRef(10, 'a' * 32, 'b' * 64))
    await engine_inference.encode_image(photo, use_cache=False)
    assert engine.calls[0][0] is photo  # frame_engine.process builds the `source` input from it


def test_the_source_input_of_a_photo_file_is_not_the_image_input() -> None:
    photo = PhotoFile('source/a.jpg', ContentRef(10, 'a' * 32, 'b' * 64))
    assert frame_engine._photo_input(photo).name() == wire.SOURCE
    assert frame_engine._photo_input(b'x').name() == wire.IMAGE
