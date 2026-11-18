"""POST /curation/projects/{project}/search/image: query by a picture (#402)."""

from __future__ import annotations

import io
from unittest.mock import AsyncMock

import numpy as np
import pytest
from _msearch_fake import install_msearch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from src.clients.photo_path import PhotoPathError
from src.core.exceptions import EngineUnavailableError
from src.domain import frame_engine_wire as wire
from src.domain.content_ref import ContentRef, PhotoFile
from src.services.curation.ingest_gpu_decode import crop_embed_spec
from tests._engine_fake import install


URL = '/curation/projects/default/search/image'
PE_DIM = 1024
QUERY_VECTOR = [1.0] + [0.0] * (PE_DIM - 1)

_HIT = {
    '_id': 'crop_1',
    '_score': 0.9,
    '_source': {
        'crop_id': 'crop_1',
        'image_path': '/data/foo.jpg',
        'region_boxes': [{'box_id': 'b1', 'bbox_norm': [0.1, 0.1, 0.5, 0.5], 'state': 'accepted'}],
        'region_box_embeddings': [{'box_id': 'b1', 'bbox_norm': [0.1, 0.1, 0.5, 0.5]}],
    },
    'inner_hits': {'matched_box': {'hits': {'hits': [{'_nested': {'offset': 0}}]}}},
}


def _image(size=(40, 20), mode='RGB') -> bytes:
    img = Image.new(mode, size, (200, 30, 30, 255)[: len(mode)] if mode != 'L' else 128)
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    import src.config.curation_accessors as accessors
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    monkeypatch.setattr(
        'src.services.curation.index_bootstrap.ensure_indexes', AsyncMock(return_value=None)
    )
    monkeypatch.setenv('OP_SEMANTIC_SEARCH_ENABLED', 'true')
    monkeypatch.setattr(accessors, '_default_curation_config', None)

    fake_os = install_msearch(AsyncMock())
    fake_os.search = AsyncMock(return_value={'hits': {'hits': [_HIT], 'total': {'value': 1}}})
    fake_os.count = AsyncMock(return_value={'count': 4})
    fake_os.get = AsyncMock(return_value={'found': False})

    engine = install(monkeypatch)
    engine.outputs = {wire.CROP_EMBEDDINGS: np.asarray([QUERY_VECTOR], np.float32)}

    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake_os
    c = TestClient(app)
    c.fake_os = fake_os  # type: ignore[attr-defined]
    c.engine = engine  # type: ignore[attr-defined]
    yield c
    monkeypatch.setattr(accessors, '_default_curation_config', None)


def _post(client, data: bytes | None = None, *, form=None, params=None):
    files = {'image': ('q.png', data, 'image/png')} if data is not None else None
    return client.post(URL, files=files, data=form or {}, params=params or {})


def _knn_body(client) -> dict:
    return client.fake_os.search.call_args_list[0].kwargs['body']


def test_disabled_flag_is_400(client, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv('OP_SEMANTIC_SEARCH_ENABLED', 'false')
    resp = _post(client, _image())
    assert resp.status_code == 400
    assert 'OP_SEMANTIC_SEARCH_ENABLED' in resp.json()['detail']
    assert not client.engine.calls


def test_happy_path_sends_the_engine_one_call_with_the_pe_crop_plan(client):
    data = _image()
    resp = _post(client, data)
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {
        'items',
        'total',
        'page',
        'page_size',
        'unembedded_in_scope',
        'space',
        'fuse',
    }
    assert body['items'][0]['semantic_score'] == 0.9
    assert body['unembedded_in_scope'] == 4
    ((photo, plan, boxes),) = client.engine.calls
    assert photo == data
    assert plan.branches == ('embed_crops',)
    assert plan.crop_embed == crop_embed_spec()
    assert boxes.tolist() == [[0.0, 0.0, 1.0, 1.0]]
    assert _knn_body(client)['query']['knn']['pe_embedding']['vector'][0] == 1.0


@pytest.mark.parametrize('encoder', ['pe', 'mobileclip'])
def test_no_core_encoder_setting_changes_the_plan(
    client, monkeypatch: pytest.MonkeyPatch, encoder: str
):
    from src.config.settings import TritonModelConfig

    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', encoder)
    assert _post(client, _image()).status_code == 200
    ((_, plan, _),) = client.engine.calls
    assert plan.crop_embed == crop_embed_spec()


def test_item_target_does_not_report_a_matched_box(client):
    item = _post(client, _image()).json()['items'][0]
    assert 'matched_box_id' not in item


def test_box_target_reports_the_matched_box(client):
    resp = _post(client, _image(), params={'target': 'box'})
    assert resp.status_code == 200
    assert resp.json()['items'][0]['matched_box_id'] == 'b1'
    assert 'nested' in _knn_body(client)['query']['bool']['must'][0]


def test_a_project_built_at_the_other_crop_size_is_refused_before_encoding(
    client, monkeypatch: pytest.MonkeyPatch
):
    """A picture encoded at 336 cannot be ranked against vectors made at 224 (and the reverse)."""
    from src.clients import pe_encoder

    monkeypatch.setattr(pe_encoder, 'PE_CROP_SIZE', 336)  # the default project's spaces are 224
    resp = _post(client, _image())
    assert resp.status_code == 422
    message = resp.json()['detail']['message']
    assert '224x224' in message
    assert '336x336' in message
    assert not client.engine.calls


def test_unknown_target_is_422(client):
    assert _post(client, _image(), params={'target': 'frame'}).status_code == 422


def test_a_box_goes_to_the_engine_as_the_boxes_input(client):
    resp = _post(client, _image(size=(100, 50)), form={'box': '0.5,0,1,0.5'})
    assert resp.status_code == 200
    ((_, _, boxes),) = client.engine.calls
    assert boxes.tolist() == [[0.5, 0.0, 1.0, 0.5]]


@pytest.mark.parametrize(
    'box',
    [
        '0.5,0.5,0.4,0.9',
        '0,0,1.5,1',
        '-0.1,0,1,1',
        'a,b,c,d',
        '0.1,0.1,0.5',
        'nan,0,1,1',
    ],
)
def test_bad_box_is_400(client, box: str):
    resp = _post(client, _image(size=(100, 50)), form={'box': box})
    assert resp.status_code == 400
    assert resp.json()['detail']['error'] == 'bad_box'
    assert not client.engine.calls


def test_a_box_under_one_pixel_is_400(client):
    client.engine.outputs = {wire.CROP_EMBEDDINGS: np.empty((0, PE_DIM), np.float32)}
    resp = _post(client, _image(size=(100, 50)), form={'box': '0,0,0.001,1'})
    assert resp.status_code == 400
    assert resp.json()['detail']['error'] == 'bad_box'


def test_undecodable_bytes_are_400(client):
    client.engine.status = 'corrupt'
    resp = _post(client, b'this is not a picture')
    assert resp.status_code == 400
    assert resp.json()['detail']['error'] == 'image_unreadable'


def test_oversize_bytes_are_413_before_the_engine_is_asked(client, monkeypatch: pytest.MonkeyPatch):
    import src.config.curation_accessors as accessors

    monkeypatch.setenv('OP_SEARCH_IMAGE_MAX_BYTES', '100')
    monkeypatch.setattr(accessors, '_default_curation_config', None)
    resp = _post(client, _image(size=(200, 200)))
    assert resp.status_code == 413
    assert resp.json()['detail']['error'] == 'upload_too_large'
    assert not client.engine.calls


@pytest.mark.parametrize('status', ['huge', 'over_budget'])
def test_a_picture_the_engine_calls_too_large_is_413(client, status: str):
    client.engine.status = status
    resp = _post(client, _image())
    assert resp.status_code == 413
    assert resp.json()['detail']['error'] == 'upload_too_large'


def test_a_busy_engine_is_503_never_an_empty_200(client):
    client.engine.error = EngineUnavailableError('the image engine did not answer (busy)')
    resp = _post(client, _image())
    assert resp.status_code == 503
    assert resp.json()['detail']['error'] == 'image_encoder_unavailable'
    client.fake_os.search.assert_not_called()


def test_a_failed_crop_branch_is_503(client):
    client.engine.branch_states = {'embed_crops': ('failed', 'oom')}
    resp = _post(client, _image())
    assert resp.status_code == 503
    assert resp.json()['detail']['error'] == 'image_encoder_unavailable'
    client.fake_os.search.assert_not_called()


def test_filters_reach_the_knn_filter(client):
    resp = _post(
        client,
        _image(),
        params={'cluster_uid': '6f1c1d3e-0a7e-4c55-9d5e-2f0f8f2a9b11', 'min_score': 0.3},
    )
    assert resp.status_code == 200
    body = _knn_body(client)
    assert {'term': {'cluster_uid': '6f1c1d3e-0a7e-4c55-9d5e-2f0f8f2a9b11'}} in body['query'][
        'knn'
    ]['pe_embedding']['filter']['bool']['filter']
    assert body['min_score'] == 0.3


def test_malformed_item_filter_band_is_400(client):
    resp = _post(client, _image(), params={'conf_min': 0.9, 'conf_max': 0.1})
    assert resp.status_code == 400


def test_only_the_bound_projects_indexes_are_read(client):
    _post(client, _image())
    seen = {c.kwargs['index'] for c in client.fake_os.search.call_args_list}
    seen |= {c.kwargs['index'] for c in client.fake_os.count.call_args_list}
    assert seen
    assert all(i.endswith('__items') for i in seen)
    resp = client.post(
        '/curation/projects/nope/search/image', files={'image': ('q.png', _image(), 'image/png')}
    )
    assert resp.status_code == 404
    assert resp.json()['detail']['error'] == 'project_not_found'


def test_nothing_sent_is_400(client):
    resp = _post(client)
    assert resp.status_code == 400
    assert resp.json()['detail']['error'] == 'invalid_request'


def test_both_image_and_image_id_is_400(client):
    resp = _post(client, _image(), form={'image_id': 'img1'})
    assert resp.status_code == 400
    assert resp.json()['detail']['error'] == 'invalid_request'


# --- referenced image (image_id) ------------------------------------------------------------


def test_unknown_image_id_is_404(client):
    resp = _post(client, form={'image_id': 'nope'})
    assert resp.status_code == 404
    assert resp.json()['detail']['error'] == 'image_not_found'


def _stored(client, monkeypatch: pytest.MonkeyPatch, tmp_path, outcome=None) -> None:
    import src.config.curation_accessors as accessors

    (tmp_path / 'a.png').write_bytes(_image(size=(100, 50)))
    monkeypatch.setenv('OP_SOURCE_ROOT', str(tmp_path))
    monkeypatch.setattr(accessors, '_default_curation_config', None)
    client.fake_os.get = AsyncMock(
        return_value={'found': True, '_source': {'image_path': str(tmp_path / 'a.png')}}
    )
    asked: list[list[str]] = []

    class _Front:
        async def fingerprint(self, keys):
            asked.append(list(keys))
            return [outcome or ContentRef(size=123, imohash='a' * 32, sha256='b' * 64)]

    monkeypatch.setattr(
        'src.services.curation.semantic_search_image.get_photo_path_client', lambda: _Front()
    )
    client.asked_keys = asked


def test_referenced_image_goes_to_the_engine_as_a_file_and_boxed(
    client, tmp_path, monkeypatch: pytest.MonkeyPatch
):
    _stored(client, monkeypatch, tmp_path)
    resp = _post(client, form={'image_id': 'img1', 'box': '0,0,0.5,1'})
    assert resp.status_code == 200
    ((photo, plan, boxes),) = client.engine.calls
    assert photo == PhotoFile(
        'source/source_root/a.png', ContentRef(size=123, imohash='a' * 32, sha256='b' * 64)
    )
    assert client.asked_keys == [['source/source_root/a.png']]
    assert plan.branches == ('embed_crops',)
    assert boxes.tolist() == [[0.0, 0.0, 0.5, 1.0]]
    assert client.fake_os.get.call_args.kwargs['id'] == 'img1'


def test_referenced_image_the_front_cannot_find_is_404(
    client, tmp_path, monkeypatch: pytest.MonkeyPatch
):
    _stored(client, monkeypatch, tmp_path, PhotoPathError('k', 'not_found', 'gone'))
    resp = _post(client, form={'image_id': 'img1'})
    assert resp.status_code == 404
    assert resp.json()['detail']['error'] == 'image_not_found'
    assert not client.engine.calls


def test_referenced_image_the_engine_cannot_decode_is_404_not_400(
    client, tmp_path, monkeypatch: pytest.MonkeyPatch
):
    """The client's request is valid; the stored file is what is broken."""
    _stored(client, monkeypatch, tmp_path)
    client.engine.status = 'corrupt'
    resp = _post(client, form={'image_id': 'img1'})
    assert resp.status_code == 404
    assert resp.json()['detail']['error'] == 'image_not_found'


@pytest.mark.parametrize('status', ['huge', 'over_budget'])
def test_referenced_image_the_engine_calls_too_large_is_still_413(
    client, tmp_path, monkeypatch: pytest.MonkeyPatch, status: str
):
    _stored(client, monkeypatch, tmp_path)
    client.engine.status = status
    resp = _post(client, form={'image_id': 'img1'})
    assert resp.status_code == 413


def test_referenced_image_over_the_byte_cap_is_413(
    client, tmp_path, monkeypatch: pytest.MonkeyPatch
):
    import src.config.curation_accessors as accessors

    _stored(client, monkeypatch, tmp_path)
    monkeypatch.setenv('OP_SEARCH_IMAGE_MAX_BYTES', '100')
    monkeypatch.setattr(accessors, '_default_curation_config', None)
    resp = _post(client, form={'image_id': 'img1'})
    assert resp.status_code == 413
    assert not client.engine.calls


def test_referenced_image_outside_the_source_roots_is_refused(
    client, tmp_path, monkeypatch: pytest.MonkeyPatch
):
    import src.config.curation_accessors as accessors

    root = tmp_path / 'root'
    root.mkdir()
    (tmp_path / 'secret.png').write_bytes(_image())
    monkeypatch.setenv('OP_SOURCE_ROOT', str(root))
    monkeypatch.setattr(accessors, '_default_curation_config', None)
    client.fake_os.get = AsyncMock(
        return_value={'found': True, '_source': {'image_path': str(tmp_path / 'secret.png')}}
    )
    resp = _post(client, form={'image_id': 'img1'})
    assert resp.status_code == 400
    assert not client.engine.calls
