"""One photo through the shared service (``op.vision``), through the tensor route (``ModelInfer``) and
through the product's own routes, on a real engine; the same pixels give the same answer. Also what
only a card shows: the order of crop vectors with a class filter and pose rows, a cancelled photo's
memory, and the first call of a model that is not loaded.

Needs the real-engine stack (``docker/test/compose.real-engine.yml``, tier ``py-gpu``), its model
repository as ``OP_TEST_MODELS`` and public photos: ``OP_TEST_PHOTO_DIR`` (common objects and people,
two object classes and a person on one of them), ``OP_TEST_FACE_IMAGES`` (faces) and
``OP_PLATE_TEST_PHOTOS`` (readable number plates; the repository then holds ``plate_detector`` and
``plate_reader``, whose weights are not published). A missing input fails. The bars are those of plan 38, section E3 (``_vision_compare.py``).
"""

from __future__ import annotations

import asyncio
import dataclasses
import io
import json
import logging
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from openprocessor_vision import pb

from src.app.resources import job_frame_engine_pool
from src.clients.frame_engine import open_pool
from src.config.engine_client import engine_headers
from src.config.library_plates import LIBRARY_PLATE_PROFILE, PLATE_READ_MIN_PX
from src.db.vector_names import checked_table
from src.domain.frame_engine_outputs import CROP_JPEGS, SIZE
from src.domain.frame_engine_wire import parse_plan
from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer
from src.services.detection.region_text import DominantTextConfig, read_dominant_text
from src.services.detection.region_text_read import resolve_text_fields
from src.services.detection.region_text_rules import RegionTextRules
from src.utils.affine import inverse_letterbox_coords

from ._compose import psql
from ._ingest_support import ingest_project
from ._vision_compare import QUALITY_WITHIN, assert_near, assert_same_vector, cosine, order_errors
from ._vision_engine import CALL_S, Engine, capability, open_engine, photos
from .conftest import REPO_ROOT, all_crops, wait_until


if TYPE_CHECKING:
    from collections.abc import Iterator


pytestmark = pytest.mark.live

logger = logging.getLogger(__name__)

SPECS = json.loads((REPO_ROOT / 'contracts/json/vision_spaces.json').read_text())['defaults']
TEXT_CARD = REPO_ROOT / 'tests/fixtures/vision/text_card.png'
PHOTOS = 8
#: A plate is small in most photos, so more of them are read.
PLATE_PHOTOS = 32
#: The text branch's line limit in the product's plan, so that both sides cut at the same row.
MAX_LINES = SPECS['text']['max_lines']
TEXTS = (
    'a dog running on a beach',
    'a red bus in a city street',
    'two people at a table',
    'a page of printed text',
    'the café on the corner',
)
#: The engine's memory in use by the work in hand; all of it goes back when the work ends.
IN_USE = (
    'op_frame_engine_slab_in_use_bytes',
    'op_frame_engine_budget_in_use_bytes',
    'op_frame_engine_host_decode_bytes_in_use',
    'op_frame_engine_nvjpeg_in_use_bytes',
    'op_frame_engine_in_flight',
)
#: Three health ticks (2 s by default): the gauges then show the card at rest.
SETTLE_S = 6.0


@pytest.fixture(scope='module')
def engine(api: Any) -> Iterator[Engine]:
    yield from open_engine()


def _image(photo: bytes) -> pb.ImageSource:
    return pb.ImageSource(content=photo)


def _file(name: str, photo: bytes) -> dict[str, tuple[str, bytes, str]]:
    return {'image': (name, photo, 'image/png' if name.endswith('.png') else 'image/jpeg')}


def _post(api: Any, path: str, **kwargs: Any) -> dict[str, Any]:
    response = api.post(path, **kwargs)
    assert response.status_code == 200, f'{path}: {response.text}'
    body: dict[str, Any] = response.json()
    return body


def _corners(box: pb.Box) -> list[float]:
    return [box.x1, box.y1, box.x2, box.y2]


def _labels(model: str) -> list[str]:
    """``labels.txt`` of the model in the repository the engine serves: what the product names classes by."""
    repository = os.environ.get('OP_TEST_MODELS')
    if not repository:
        pytest.fail('OP_TEST_MODELS is not set: the model repository the stack serves')
    return (Path(repository) / model / 'labels.txt').read_text(encoding='utf-8').splitlines()


def _detect(engine: Engine, photo: bytes) -> pb.DetectResult:
    request = pb.DetectRequest(image=_image(photo), spec=pb.DetectSpec())
    return engine.client.stub.Detect(request, timeout=CALL_S).result


def _embed_boxes(engine: Engine, photo: bytes, boxes: list[pb.Box], space: str = '') -> list[Any]:
    request = pb.EmbedBoxesRequest(
        image=_image(photo), spec=pb.EmbedBoxesSpec(space=space, boxes=boxes)
    )
    vectors = list(engine.client.stub.EmbedBoxes(request, timeout=CALL_S).result.vectors)
    assert len(vectors) == len(boxes)
    assert all(v.embedded for v in vectors), 'a box with no vector'
    return vectors


def tensor_detect_plan() -> Any:
    """The product's detector at the specs the shared service runs it at."""
    plan = {'version': 1, 'branches': ['detect'], 'detector': SPECS['detector']}
    return parse_plan(json.dumps(plan), has_boxes=False)


def test_detect_is_the_tensor_route_and_the_product_route(api: Any, engine: Engine) -> None:
    compared = 0
    for name, photo in photos('OP_TEST_PHOTO_DIR', PHOTOS):
        result = _detect(engine, photo)
        model = result.model.name
        labels = _labels(model)
        shared = [(d.class_name, _corners(d.box), d.score) for d in result.detections]

        out = engine.tensor_route(photo, tensor_detect_plan()).outputs
        width, height = (int(v) for v in out['size'])
        scale, pad_w, pad_h = (float(v) for v in out['letterbox'])
        boxes = inverse_letterbox_coords(
            np.asarray(out['det_boxes'], np.float64).reshape(-1, 4),
            (height, width),
            scale,
            (pad_w, pad_h),
            'pixels',
        )
        rows = zip(
            np.asarray(out['det_classes']).reshape(-1),
            boxes.tolist(),
            np.asarray(out['det_scores']).reshape(-1).tolist(),
            strict=True,
        )
        tensor = sorted(((labels[int(c)], b, s) for c, b, s in rows), key=lambda row: -row[2])

        body = _post(api, '/detect', params={'model_name': model}, files=_file(name, photo))
        route = sorted(
            (
                (labels[d['class']], [d['x1'], d['y1'], d['x2'], d['y2']], d['confidence'])
                for d in body['detections']
            ),
            key=lambda row: -row[2],
        )

        for other, rows_of in (('ModelInfer', tensor), ('/detect', route)):
            assert [r[0] for r in shared] == [r[0] for r in rows_of], f'{name}: {other}'
            for at, (mine, theirs) in enumerate(zip(shared, rows_of, strict=True)):
                assert_near(f'{name}: box {at} against {other}', mine[1], theirs[1])
                assert_near(f'{name}: score {at} against {other}', [mine[2]], [theirs[2]])
        compared += len(shared)
    assert compared > 0, 'no object on any photo'


def test_faces_are_the_route_s_faces(api: Any, engine: Engine) -> None:
    compared = 0
    for name, photo in photos('OP_TEST_FACE_IMAGES', PHOTOS):
        request = pb.FacesRequest(image=_image(photo), spec=pb.FacesSpec(identity_vectors=True))
        answered = engine.client.stub.Faces(request, timeout=CALL_S).result.faces
        # the route leaves out a face the recogniser did not embed
        shared = sorted((f for f in answered if f.identity.values), key=lambda f: -f.score)
        body = _post(api, '/faces/recognize', params={'confidence': 0.5}, files=_file(name, photo))
        route = sorted(
            zip(body['faces'], body['embeddings'], strict=True), key=lambda row: -row[0]['score']
        )
        assert len(shared) == len(route), f'{name}: faces'
        for at, (face, (other, vector)) in enumerate(zip(shared, route, strict=True)):
            label = f'{name}: face {at}'
            assert_near(label, _corners(face.box), other['box'])
            points = [v for p in face.five_points for v in (p.x, p.y)]
            assert_near(label, points, other['landmarks'])
            assert_near(label, [face.score], [other['score']])
            assert_near(label, [face.quality], [other['quality']], QUALITY_WITHIN)
            assert_same_vector(label, face.identity.values, vector)
        compared += len(shared)
    assert compared > 0, 'no face on any photo'


def test_text_is_the_route_s_text(api: Any, engine: Engine) -> None:
    lines_on_the_card = 0
    pictures = [*photos('OP_TEST_PHOTO_DIR', PHOTOS), (TEXT_CARD.name, TEXT_CARD.read_bytes())]
    for name, photo in pictures:
        request = pb.TextRequest(images=[_image(photo)], spec=pb.TextSpec(max_lines=MAX_LINES))
        (page,) = engine.client.stub.Text(request, timeout=CALL_S).pages
        assert page.status.state == pb.ITEM_STATE_OK, f'{name}: {page.status.reason}'
        shared = page.result.lines
        regions = _post(api, '/ocr/predict', files=_file(name, photo))['regions']
        assert [line.text for line in shared] == [r['text'] for r in regions], name
        for line, region in zip(shared, regions, strict=True):
            label = f'{name}: {line.text!r}'
            q = line.quad
            corners = (q.top_left, q.top_right, q.bottom_right, q.bottom_left)
            xs, ys = [c.x for c in corners], [c.y for c in corners]
            # the route gives the upright rectangle around the quad, the service the quad
            around = [min(max(v, 0.0), 1.0) for v in region['box_normalized']]
            assert_near(label, [min(xs), min(ys), max(xs), max(ys)], around)
            assert_near(label, [line.detector_score], [region['det_score']])
            assert_near(label, [line.score], [region['rec_score']])
        if name == TEXT_CARD.name:
            lines_on_the_card = len(shared)
    assert lines_on_the_card > 0, 'the card of printed lines was not read'


#: The product's plate profile set to the line reader alone, which is what ``Plates`` reads with; its default,
#: ``pair``, asks the page reader too and keeps what both agree on.
LINE_READER_ALONE = dataclasses.replace(LIBRARY_PLATE_PROFILE, text_recognizer='line_reader')


def _product_plate_texts(cuts: list[bytes]) -> list[str]:
    """The text the product's region reader gives each cut under ``LINE_READER_ALONE``, empty for none."""
    profile = LINE_READER_ALONE
    rules = RegionTextRules.from_profile(profile)
    config = DominantTextConfig.from_profile(profile)

    async def read() -> list[str]:
        pool = await open_pool(pool_size=1, max_concurrent=1)
        try:
            with job_frame_engine_pool(pool):
                reader = PaddleOcrTextRecognizer(profile)
                texts = []
                for cut in cuts:
                    lines = await reader.read_region_lines(
                        cut, min_height=profile.text_crop_min_height
                    )
                    reading = read_dominant_text(lines, config)
                    fields = resolve_text_fields(profile, reading, rules=rules)
                    texts.append(fields.get('text') or '')
                return texts
        finally:
            await pool.close()

    return asyncio.run(read())


def test_a_plate_s_text_is_the_product_line_reader_s(engine: Engine) -> None:
    """The product reads a stored JPEG cut of the plate, so the cuts are the engine's own JPEG crops."""
    plan = parse_plan(
        json.dumps(
            {
                'version': 1,
                'branches': ['region'],
                'region_detector': SPECS['plates']['detector'],
                'crops': 'inline',
            }
        ),
        has_boxes=True,
    )
    read = 0
    for name, photo in photos('OP_PLATE_TEST_PHOTOS', PLATE_PHOTOS):
        request = pb.PlatesRequest(image=_image(photo), spec=pb.PlatesSpec())
        plates = engine.client.stub.Plates(request, timeout=CALL_S).result.plates
        if not plates:
            continue
        boxes = np.asarray([_corners(plate.box) for plate in plates], np.float64)
        out = engine.tensor_route(photo, plan, boxes).outputs
        height = int(out[SIZE][1])
        cuts = [bytes(cut) for cut in np.asarray(out[CROP_JPEGS]).reshape(-1)]
        assert len(cuts) == len(plates), f'{name}: cuts'
        # neither side reads a plate lower than the floor
        rows = [
            (plate, cut)
            for plate, cut in zip(plates, cuts, strict=True)
            if (plate.box.y2 - plate.box.y1) * height >= PLATE_READ_MIN_PX
        ]
        product = _product_plate_texts([cut for _, cut in rows])
        assert [plate.text for plate, _ in rows] == product, name
        read += sum(bool(text) for text in product)
    assert read > 0, 'no plate of any photo was read'


def test_the_vectors_are_the_embed_routes_vectors(api: Any, engine: Engine) -> None:
    uncached = {'use_cache': False}
    boxes_compared = 0
    space = crop_space = ''
    for name, photo in photos('OP_TEST_PHOTO_DIR', PHOTOS):
        body = _post(api, '/embed/image', params=uncached, files=_file(name, photo))
        space = body['encoder']
        request = pb.EmbedImageRequest(image=_image(photo), spec=pb.EmbedImageSpec(space=space))
        vector = engine.client.stub.EmbedImage(request, timeout=CALL_S).result.vector.values
        assert_same_vector(f'{name}: /embed/image', vector, body['embedding'])

        boxes = [d.box for d in _detect(engine, photo).detections][:8]
        if not boxes:
            continue
        sent = {'boxes': json.dumps([_corners(b) for b in boxes])}
        body = _post(api, '/embed/boxes', data=sent, files=_file(name, photo))
        crop_space = body['encoder']
        shared = _embed_boxes(engine, photo, boxes, crop_space)
        for at, (mine, theirs) in enumerate(zip(shared, body['boxes'], strict=True)):
            label = f'{name}: /embed/boxes {at}'
            assert_same_vector(label, mine.vector.values, theirs['embedding'])
        boxes_compared += len(shared)
    assert boxes_compared > 0, 'no box on any photo'

    asked = pb.EmbedTextRequest(texts=list(TEXTS), space=space)
    shared_texts = engine.client.stub.EmbedText(asked, timeout=CALL_S).vectors
    words = []
    for text, mine in zip(TEXTS, shared_texts, strict=True):
        body = _post(api, '/embed/text', params=uncached, json={'text': text})
        assert_same_vector(f'/embed/text {text!r}', mine.vector.values, body['embedding'])
        words.append(body['embedding'])

    # Score has no route: it is held against the two vectors the routes give
    name, photo = photos('OP_TEST_PHOTO_DIR', 1)[0]
    picture = _post(api, '/embed/image', params=uncached, files=_file(name, photo))['embedding']
    scored = engine.client.stub.Score(
        pb.ScoreRequest(images=[_image(photo)], texts=list(TEXTS), space=space), timeout=CALL_S
    )
    assert_near('Score', scored.similarities, [cosine(picture, word) for word in words])


def _stored_vectors(slug: str) -> dict[str, list[float]]:
    """``crop_id`` to the vector in the project's primary item space, read from the database."""
    project = f"(SELECT id FROM projects WHERE slug = '{slug}')"  # nosec B608 - the test's own slug
    table = checked_table(
        psql(
            f'SELECT vector_table FROM embedding_spaces WHERE project_id = {project} '  # nosec B608
            "AND target = 'item' AND role = 'primary'"
        )
    )
    rows = json.loads(
        psql(
            "SELECT coalesce(json_object_agg(i.crop_id, v.embedding::text), '{}') "  # nosec B608
            f'FROM {table} v JOIN items i ON i.item_key = v.subject_key WHERE i.project_id = {project}'
        )
    )
    return {crop_id: json.loads(vector) for crop_id, vector in rows.items()}


def test_embed_boxes_is_the_vector_the_project_stored(api: Any, engine: Engine) -> None:
    compared = 0
    with ingest_project(api, 'vision') as project:
        seen: set[str] = set()
        for name, photo in photos('OP_TEST_PHOTO_DIR', 4):
            _post(
                api,
                f'{project.prefix}/ingest/upload',
                files=[('images', (name, photo, 'image/jpeg'))],
            )
            crops = [c for c in all_crops(api, project.prefix) if c['crop_id'] not in seen]
            seen.update(c['crop_id'] for c in crops)
            if not crops:
                continue
            keys = ('x1', 'y1', 'x2', 'y2')
            boxes = [pb.Box(**dict(zip(keys, c['bbox_norm'], strict=True))) for c in crops]
            shared = [v.vector.values for v in _embed_boxes(engine, photo, boxes)]
            stored = _stored_vectors(project.slug)
            assert order_errors(shared, [stored[c['crop_id']] for c in crops]) == [], name
            compared += len(crops)
    assert compared > 0, 'no object of any photo was stored'


def test_each_crop_vector_is_its_own_box_s_with_a_class_filter_and_pose_rows(
    engine: Engine,
) -> None:
    for candidate, photo in photos('OP_TEST_PHOTO_DIR', 40):
        request = pb.AnalyzeRequest(image=_image(photo), detect=pb.DetectSpec(), pose=pb.PoseSpec())
        whole = engine.client.stub.Analyze(request, timeout=CALL_S)
        classes = sorted({d.class_name for d in whole.detect.detections})
        if len(classes) >= 2 and whole.pose.people:
            name = candidate
            break
    else:
        pytest.fail(
            'OP_TEST_PHOTO_DIR: no photo of the first 40 has two object classes and a person'
        )
    wanted = classes[-1]
    request.detect.filter.class_names.append(wanted)
    request.embed_boxes.SetInParent()
    answer = engine.client.stub.Analyze(request, timeout=CALL_S)

    detections, people = answer.detect.detections, answer.pose.people
    assert {d.class_name for d in detections} == {wanted}, name
    assert len(detections) < len(whole.detect.detections), f'{name}: the filter left nothing out'
    assert people, name
    keys = [(pb.TASK_DETECT, i) for i in range(len(detections))]
    keys += [(pb.TASK_POSE, i) for i in range(len(people))]
    vectors = {(v.origin.task, v.origin.index): v for v in answer.embed_boxes.vectors}
    assert len(answer.embed_boxes.vectors) == len(keys), f'{name}: vectors'
    assert sorted(vectors) == sorted(keys), f'{name}: origins'
    boxes = [d.box for d in detections] + [p.box for p in people]
    for key, box in zip(keys, boxes, strict=True):
        assert_near(f'{name}: the box of vector {key}', _corners(vectors[key].box), _corners(box))
    alone = _embed_boxes(engine, photo, boxes)
    errors = order_errors(
        [vectors[key].vector.values for key in keys], [v.vector.values for v in alone]
    )
    assert errors == [], name


def test_a_photo_cancelled_half_way_gives_its_memory_back(engine: Engine) -> None:
    from ._vision_page import sheet

    buffer = io.BytesIO()
    sheet()[0].save(buffer, 'JPEG', quality=95)
    request = pb.AnalyzeRequest(
        image=_image(buffer.getvalue()),
        detect=pb.DetectSpec(),
        pose=pb.PoseSpec(),
        faces=pb.FacesSpec(identity_vectors=True),
        text=pb.TextSpec(),
        embed_image=pb.EmbedImageSpec(),
        embed_boxes=pb.EmbedBoxesSpec(),
    )
    engine.client.stub.Analyze(request, timeout=CALL_S)  # loads what it needs
    started = time.monotonic()
    engine.client.stub.Analyze(request, timeout=CALL_S)
    took = time.monotonic() - started
    time.sleep(SETTLE_S)
    before = {name: engine.gauges(name) for name in IN_USE}

    cancelled = 0
    for share in (0.1, 0.25, 0.4, 0.55, 0.7) * 3:
        call = engine.client.stub.Analyze.future(request, timeout=CALL_S)
        time.sleep(took * share)
        cancelled += bool(call.cancel())
    assert cancelled >= 8, f'only {cancelled} calls were still running when they were cancelled'

    def given_back() -> bool:
        return all(engine.gauges(name) <= before[name] for name in IN_USE)

    assert wait_until(given_back, timeout=60.0, interval=2.0), {
        name: (before[name], engine.gauges(name)) for name in IN_USE
    }
    engine.client.stub.Analyze(request, timeout=CALL_S)


def test_the_first_call_of_a_model_that_is_not_loaded_loads_it(
    engine: Engine, record_property: Any
) -> None:
    """The engine loads it and waits up to 10 s, so an answer means the load fitted; the times and the
    memory go into the report."""
    from tritonclient.grpc import InferenceServerClient

    model = capability(engine, pb.TASK_POSE).model.name
    loaded_before = capability(engine, pb.TASK_POSE).state == pb.MODEL_STATE_LOADED
    repository = InferenceServerClient(url=engine.address)
    if loaded_before:
        repository.unload_model(model, headers=engine_headers())
    photo = photos('OP_TEST_PHOTO_DIR', 1)[0][1]

    def device_bytes() -> float:
        return engine.gauges('op_frame_engine_model_device_bytes', model=model)

    try:
        assert capability(engine, pb.TASK_POSE).state == pb.MODEL_STATE_ON_DEMAND
        took = []
        for _ in range(2):
            started = time.monotonic()
            engine.client.stub.Pose(pb.PoseRequest(image=_image(photo)), timeout=CALL_S)
            took.append(time.monotonic() - started)
        assert capability(engine, pb.TASK_POSE).state == pb.MODEL_STATE_LOADED
        assert wait_until(lambda: device_bytes() > 0, timeout=30.0, interval=2.0), model
        figures = {'first_call_s': took[0], 'next_call_s': took[1], 'device_bytes': device_bytes()}
        for key, value in figures.items():
            record_property(key, round(value, 3))
        logger.info('first call of %s: %s', model, figures)
    finally:
        if not loaded_before:
            repository.unload_model(model, headers=engine_headers())
