"""POST /curation/projects/{project}/search/image: query by a picture (#402)."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import numpy as np
import pytest
from fastapi.testclient import TestClient
from fixtures.project_features import serve_features
from PIL import Image

from src.clients.photo_path_errors import PhotoPathError
from src.core.error_handlers import frame_engine_unavailable_response
from src.core.exceptions import EngineUnavailableError, RequestRejectedError
from src.db.repos.photo_reads import PhotoSource
from src.db.repos.vector_search import Hit
from src.domain import frame_engine_outputs as engine_out
from src.domain.content_ref import ContentRef, PhotoFile
from src.services.curation.ingest_gpu_decode import crop_embed_spec
from src.utils.retry import RetryExhaustedError
from tests._engine_fake import HoldsEveryModel, install
from tests._fake_args import stub_attr
from tests.curation import search_fakes


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


URL = '/curation/projects/default/search/image'
PE_DIM = 1024
QUERY_VECTOR = [1.0] + [0.0] * (PE_DIM - 1)


def _image(size=(40, 20), mode='RGB') -> bytes:
    img = Image.new(mode, size, (200, 30, 30, 255)[: len(mode)] if mode != 'L' else 128)
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    from _curation_app import shared_curation_app

    import src.config.curation_accessors as accessors
    from src.core.db_session import get_db
    from src.routers.curation import router as curation_router
    from src.services.curation import semantic_search_image

    accessors.base_curation_config.cache_clear()

    calls = search_fakes.install(monkeypatch)
    calls.answer('pe_core_l14_336_v1', Hit(1, 0.1, 'b1', False))
    calls.unembedded = 4
    photos: dict[str, PhotoSource] = {}

    async def find_photo(_session: object, _project: object, image_id: str) -> PhotoSource:
        if image_id not in photos:
            raise RequestRejectedError(status_code=404, detail=f'image not found: {image_id}')
        return photos[image_id]

    monkeypatch.setattr(semantic_search_image, 'find_photo', find_photo)

    engine = install(monkeypatch)
    engine.outputs = {engine_out.CROP_EMBEDDINGS: np.asarray([QUERY_VECTOR], np.float32)}

    async def no_database() -> AsyncIterator[None]:
        yield None

    app = shared_curation_app(curation_router)
    app.dependency_overrides[get_db] = no_database
    c = TestClient(app)
    stub_attr(c, 'calls', calls)
    stub_attr(c, 'photos', photos)
    stub_attr(c, 'engine', engine)
    yield c
    accessors.base_curation_config.cache_clear()


def _post(client, data: bytes | None = None, *, form=None, params=None):
    files = {'image': ('q.png', data, 'image/png')} if data is not None else None
    return client.post(URL, files=files, data=form or {}, params=params or {})


def test_disabled_flag_is_400(client, monkeypatch: pytest.MonkeyPatch):
    serve_features(monkeypatch, semantic_search=False)
    resp = _post(client, _image())
    assert resp.status_code == 400
    assert 'off for this project' in resp.json()['detail']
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
    assert body['items'][0]['semantic_score'] == pytest.approx(0.9)
    assert body['unembedded_in_scope'] == 4
    ((photo, plan, boxes),) = client.engine.calls
    assert photo == data
    assert plan.branches == ('embed_crops',)
    assert plan.crop_embed == crop_embed_spec(None)
    assert boxes.tolist() == [[0.0, 0.0, 1.0, 1.0]]
    assert client.calls.vectors[0].startswith('[1.0,0.0,0.0')
    assert client.calls.transactions == 1


@pytest.mark.parametrize('encoder', ['pe', 'mobileclip'])
def test_no_core_encoder_setting_changes_the_plan(
    client, monkeypatch: pytest.MonkeyPatch, encoder: str
):
    from src.clients import engine_control
    from src.config.settings import ServedModels

    asked: list[str] = []

    class _ReadyEngine:
        """An engine with every model loaded; records which models the call made sure of."""

        async def is_ready(self, name: str) -> bool:
            asked.append(name)
            return True

    monkeypatch.setattr(engine_control, 'EngineControl', _ReadyEngine)
    monkeypatch.setattr(ServedModels, 'CORE_ENCODER', encoder)
    assert _post(client, _image()).status_code == 200
    ((_, plan, _),) = client.engine.calls
    assert plan.crop_embed == crop_embed_spec(None)
    # The call makes sure of its model on every install: the engine may have unloaded it, or never
    # have loaded it (it is in no start list on a small card).
    assert asked == [plan.crop_embed.model]


def test_item_target_does_not_report_a_matched_box(client):
    item = _post(client, _image()).json()['items'][0]
    assert 'matched_box_id' not in item


def test_box_target_reports_the_matched_box(client):
    resp = _post(client, _image(), params={'target': 'box'})
    assert resp.status_code == 200
    assert resp.json()['items'][0]['matched_box_id'] == 'b1'
    assert resp.json()['items'][0]['matched_box_stale'] is False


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
    client.engine.outputs = {engine_out.CROP_EMBEDDINGS: np.empty((0, PE_DIM), np.float32)}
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
    accessors.base_curation_config.cache_clear()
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
    assert resp.headers['Retry-After'] == '5'
    assert client.calls.spaces_searched == []


@pytest.mark.parametrize(
    ('status', 'error'),
    [
        ('StatusCode.UNAVAILABLE', 'image_encoder_unavailable'),
        ('StatusCode.RESOURCE_EXHAUSTED', 'model_memory_full'),
    ],
)
def test_a_model_that_cannot_be_made_ready_is_a_typed_503(
    client, monkeypatch: pytest.MonkeyPatch, status: str, error: str
):
    from src.clients import engine_control

    class _NoModel(HoldsEveryModel):
        async def is_ready(self, name: str) -> bool:
            raise engine_control.EngineControlError(f'engine ready {name}', status=status)

    monkeypatch.setattr(engine_control, 'EngineControl', _NoModel)
    client.app.add_exception_handler(
        RetryExhaustedError, frame_engine_unavailable_response
    )  # the factory's
    resp = _post(client, _image())
    assert resp.status_code == 503
    assert resp.json()['detail']['error'] == error
    assert not client.engine.calls


def test_a_failed_crop_branch_is_503(client):
    client.engine.branch_states = {'embed_crops': ('failed', 'oom')}
    resp = _post(client, _image())
    assert resp.status_code == 503
    assert resp.json()['detail']['error'] == 'image_encoder_unavailable'
    assert client.calls.spaces_searched == []


def test_filters_reach_the_search(client):
    resp = _post(
        client,
        _image(),
        params={'date_from': '2024-01-01', 'min_score': 0.95, 'include_test': 'true'},
    )
    assert resp.status_code == 200
    (where,) = client.calls.wheres
    assert where.params['search_from'] == '2024-01-01'
    assert 'NOT s.holdout' not in where.where
    assert resp.json()['items'] == []  # the hit scores 0.9, below min_score


def test_a_filter_that_has_not_moved_is_400(client, monkeypatch):
    from src.db.queries.item_filter.registry import PENDING

    monkeypatch.setitem(PENDING, 'projections', ('viz_box',))  # a family held back by its lane
    resp = _post(client, _image(), params={'viz_box': '0,0,1,1'})
    assert resp.status_code == 400
    assert 'viz_box' in resp.text
    assert not client.engine.calls


def test_a_project_that_does_not_exist_is_404(client):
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


def _stored(
    client, monkeypatch: pytest.MonkeyPatch, *, sha: str | None = None, outcome=None
) -> None:
    client.photos['img1'] = PhotoSource(
        photo_key=5,
        image_id='img1',
        storage_key='source/source_root/a.png',
        size_bytes=123,
        imohash='a' * 32,
        content_sha256=sha,
        width=100,
        height=50,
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
    client, monkeypatch: pytest.MonkeyPatch
):
    _stored(client, monkeypatch, sha='b' * 64)
    resp = _post(client, form={'image_id': 'img1', 'box': '0,0,0.5,1'})
    assert resp.status_code == 200
    ((photo, plan, boxes),) = client.engine.calls
    assert photo == PhotoFile(
        'source/source_root/a.png', ContentRef(size=123, imohash='a' * 32, sha256='b' * 64)
    )
    assert client.asked_keys == []  # the row already holds the content hash
    assert plan.branches == ('embed_crops',)
    assert boxes.tolist() == [[0.0, 0.0, 0.5, 1.0]]


def test_referenced_image_the_front_cannot_find_is_404(client, monkeypatch: pytest.MonkeyPatch):
    _stored(client, monkeypatch, outcome=PhotoPathError('k', 'not_found', 'gone'))
    resp = _post(client, form={'image_id': 'img1'})
    assert resp.status_code == 404
    assert resp.json()['detail']['error'] == 'image_not_found'
    assert not client.engine.calls


def test_referenced_image_the_engine_cannot_decode_is_404_not_400(
    client, monkeypatch: pytest.MonkeyPatch
):
    """The client's request is valid; the stored file is what is broken."""
    _stored(client, monkeypatch, sha='b' * 64)
    client.engine.status = 'corrupt'
    resp = _post(client, form={'image_id': 'img1'})
    assert resp.status_code == 404
    assert resp.json()['detail']['error'] == 'image_not_found'


@pytest.mark.parametrize('status', ['huge', 'over_budget'])
def test_referenced_image_the_engine_calls_too_large_is_still_413(
    client, monkeypatch: pytest.MonkeyPatch, status: str
):
    _stored(client, monkeypatch, sha='b' * 64)
    client.engine.status = status
    resp = _post(client, form={'image_id': 'img1'})
    assert resp.status_code == 413


def test_referenced_image_over_the_byte_cap_is_413(client, monkeypatch: pytest.MonkeyPatch):
    import src.config.curation_accessors as accessors

    _stored(client, monkeypatch, sha='b' * 64)
    monkeypatch.setenv('OP_SEARCH_IMAGE_MAX_BYTES', '100')
    accessors.base_curation_config.cache_clear()
    resp = _post(client, form={'image_id': 'img1'})
    assert resp.status_code == 413
    assert not client.engine.calls


def test_referenced_image_not_hashed_yet_is_fingerprinted_by_the_front(
    client, monkeypatch: pytest.MonkeyPatch
):
    _stored(client, monkeypatch, sha=None)
    assert _post(client, form={'image_id': 'img1'}).status_code == 200
    ((photo, _, _),) = client.engine.calls
    assert photo == PhotoFile(
        'source/source_root/a.png', ContentRef(size=123, imohash='a' * 32, sha256='b' * 64)
    )
    assert client.asked_keys == [['source/source_root/a.png']]
