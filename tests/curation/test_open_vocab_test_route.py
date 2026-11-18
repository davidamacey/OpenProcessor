"""``POST /open_vocab/test`` -- shows what a pass would keep, writes nothing."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from _curation_app import mount_curation_routers
from _engine_fake import HEIGHT, WIDTH, FakeEngine, install as install_fake_engine
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation.open_vocab_fixtures import BOX, FakeSegmenter, cand, install_cutting_engine
from curation.query_fakes import QueryFakeOpenSearch
from curation.reprocess_fixtures import images_index, items_index, jpeg_bytes, servable_root
from src.domain import frame_engine_wire as wire


URL = '/curation/projects/default/open_vocab/test'
IMAGE_ID = 'ab' * 16


def _seg() -> FakeSegmenter:
    seg = FakeSegmenter()
    seg.default = [
        cand(BOX, 0.9),
        cand((0.5, 0.5, 0.6, 0.6), 0.2),
    ]
    return seg


@pytest.fixture
def env(tmp_path: Any, monkeypatch: pytest.MonkeyPatch, photo_front: Any) -> dict[str, Any]:
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    servable_root(photo_front.root, monkeypatch)
    path = Path(photo_front.put('a.jpg', jpeg_bytes()))
    cutting = install_cutting_engine(tmp_path, monkeypatch)
    fake = QueryFakeOpenSearch(
        {
            items_index(): {
                'locked-1': {
                    'crop_id': 'locked-1',
                    'image_id': IMAGE_ID,
                    'bbox_norm': list(BOX),
                    'class_source': 'human',
                    'class_validated': True,
                }
            },
            images_index(): {IMAGE_ID: {'image_id': IMAGE_ID, 'image_path': str(path)}},
        }
    )
    seg = _seg()
    monkeypatch.setattr('src.routers.curation.open_vocab_test.segment_image_http', seg)
    monkeypatch.setattr(
        'src.services.curation.index_bootstrap.ensure_indexes', AsyncMock(return_value=None)
    )
    monkeypatch.delenv('OP_INGEST_PRIMARY_DETECTOR_MODEL', raising=False)
    monkeypatch.delenv('OP_SEGMENTER_URL', raising=False)
    app = FastAPI()
    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake
    return {
        'client': TestClient(app),
        'fake': fake,
        'seg': seg,
        'path': path,
        'engine': cutting,
    }


def _body(**kw: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        'image_id': IMAGE_ID,
        'target': {'prompt': 'traffic cone', 'class_name': 'cone'},
    }
    body.update(kw)
    return body


def test_it_shows_every_candidate_and_why_it_was_dropped_and_writes_nothing(
    env: dict[str, Any],
) -> None:
    fake = env['fake']
    before = {
        i: {k: dict(v) for k, v in fake.docs(i).items()} for i in (items_index(), images_index())
    }

    r = env['client'].post(URL, json=_body())

    assert r.status_code == 200, r.text
    out = r.json()
    assert out['image'] == {'width': 400, 'height': 300}
    by_score = {h['score']: h for h in out['hits']}
    # The strong hit sits on a locked item: shown, with the reason.
    assert by_score[0.9]['selected'] is False
    assert by_score[0.9]['drop_reason'] == 'skipped_locked'
    assert by_score[0.9]['mask_polygon'] == [[0.1, 0.2], [0.3, 0.2], [0.3, 0.5]]
    assert by_score[0.2]['drop_reason'] == 'below_min_score'
    assert out['prompt'] == 'traffic cone'
    assert env['seg'].calls[0]['return_masks'] is True
    after = {
        i: {k: dict(v) for k, v in fake.docs(i).items()} for i in (items_index(), images_index())
    }
    assert after == before


def test_a_stored_image_is_the_engines_whole_frame_cut_at_the_requested_size(
    env: dict[str, Any],
) -> None:
    r = env['client'].post(URL, json=_body(image_max_side=256))

    assert r.status_code == 200, r.text
    assert r.json()['image'] == {'width': 400, 'height': 300}
    [call] = env['engine'].calls
    [cut] = call['derived'].cuts
    assert (cut.box, cut.max_side) == ((0.0, 0.0, 1.0, 1.0), 256)
    assert env['seg'].calls[0]['size'] == (256, 192)


def test_a_busy_engine_is_a_503_with_retry_after_and_no_segmenter_call(
    env: dict[str, Any],
) -> None:
    from src.services.curation.ingest_gpu_decode import CALL_FAILED, EngineFailure

    env['engine'].failure = EngineFailure(CALL_FAILED, 'busy')

    r = env['client'].post(URL, json=_body())

    assert r.status_code == 503
    assert r.headers['Retry-After'].isdigit()
    assert env['seg'].calls == []


def test_a_stored_image_whose_file_is_gone_is_refused_422(env: dict[str, Any]) -> None:
    env['path'].unlink()

    r = env['client'].post(URL, json=_body())

    assert r.status_code == 422
    assert env['seg'].calls == []


@pytest.fixture
def upload_engine(monkeypatch: pytest.MonkeyPatch) -> FakeEngine:
    engine = install_fake_engine(monkeypatch)
    engine.outputs = {wire.DERIVATIVE_JPEGS: [jpeg_bytes((512, 384))]}
    return engine


def test_an_uploaded_image_is_one_engine_call_that_decodes_and_scales_it(
    env: dict[str, Any], upload_engine: FakeEngine
) -> None:
    payload = base64.b64encode(env['path'].read_bytes()).decode()
    r = env['client'].post(
        URL, json={'image_base64': payload, 'image_max_side': 512, 'target': {'prompt': 'cup'}}
    )
    assert r.status_code == 200, r.text
    assert all(h['selected'] for h in r.json()['hits'] if h['score'] == 0.9)
    assert r.json()['image'] == {'width': WIDTH, 'height': HEIGHT}
    [(photo, plan, boxes)] = upload_engine.calls
    assert (photo, boxes, plan.branches) == (env['path'].read_bytes(), None, ())
    assert [(d.side, d.format) for d in plan.derivatives] == [(512, 'jpeg')]
    assert env['seg'].calls[0]['size'] == (512, 384)


def test_exactly_one_image_source_is_required(env: dict[str, Any]) -> None:
    c = env['client']
    assert c.post(URL, json={'target': {'prompt': 'cup'}}).status_code == 422
    assert c.post(URL, json=_body(image_base64='AAAA')).status_code == 422


def test_garbage_upload_and_unknown_image_are_refused(
    env: dict[str, Any], upload_engine: FakeEngine
) -> None:
    c = env['client']
    upload_engine.status = 'corrupt'  # the engine, not Python, says the bytes are no image
    assert c.post(URL, json={'image_base64': '!!!', 'target': {'prompt': 'cup'}}).status_code == 422
    bad = base64.b64encode(b'not an image').decode()
    assert c.post(URL, json={'image_base64': bad, 'target': {'prompt': 'cup'}}).status_code == 422
    r = c.post(URL, json=_body(image_id='nope'))
    assert (r.status_code, r.json()['detail']['error']) == (404, 'image_not_found')
    assert env['seg'].calls == []


def test_an_invalid_target_is_refused_before_any_call(env: dict[str, Any]) -> None:
    r = env['client'].post(URL, json=_body(target={'prompt': '', 'class_name': 'cone'}))
    assert r.status_code == 422
    assert r.json()['detail']['report']['errors'][0]['code'] == 'segmenter_prompt_empty'
    assert env['seg'].calls == []


def test_a_segmenter_outage_is_a_502_not_no_hits(env: dict[str, Any]) -> None:
    env['seg'].down = True
    r = env['client'].post(URL, json=_body())
    assert (r.status_code, r.json()['detail']['error']) == (502, 'segmenter_error')


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('status', 'message'),
    [('huge', 'too large'), ('over_budget', 'too large'), ('corrupt', 'not a readable image')],
)
async def test_decode_upload_turns_an_engine_refusal_into_the_callers_error(
    upload_engine: FakeEngine, status: str, message: str
) -> None:
    """The size limit is the engine's: it refuses a picture whose header declares too many pixels
    before it decodes them, so a small file with a huge canvas costs no memory here."""
    from src.services.curation.open_vocab_test_run import TrialImageError, decode_upload

    upload_engine.status = status
    with pytest.raises(TrialImageError, match=message):
        await decode_upload(base64.b64encode(b'x').decode(), 1024)
