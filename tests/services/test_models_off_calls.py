"""A call a person makes is refused when a model it needs is turned off, before anything is loaded."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pytest
from _full_app import full_app
from curation.ingest_fakes import _jpeg_bytes
from fastapi.testclient import TestClient

from src.config.settings import TritonModelConfig
from src.core.exceptions import RequestRejectedError
from src.services import core_search, engine_inference
from src.services.curation import reprocess_analysis, semantic_search
from src.services.curation.autolabel.embed_stage import run_embed_missing_stage
from src.services.curation.reprocess_images import process_images
from tests._engine_fake import FakeEngine, install
from tests._server_settings_fake import serve_models_off


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

FACE = 'scrfd_10g_bnkps_uint8'
CALLS: list[tuple[str, str, Callable[[bytes], Awaitable[Any]]]] = [
    ('detect_faces', FACE, lambda b: engine_inference.detect_faces(b)),
    ('extract_text', TritonModelConfig.OCR_DET_MODEL, lambda b: engine_inference.extract_text(b)),
    (
        'encode_image',
        TritonModelConfig.PE_IMAGE_MODEL,
        lambda b: engine_inference.encode_image(b, use_cache=False),
    ),
    (
        'embed_boxes',
        'pe_crop_encoder',
        lambda b: engine_inference.embed_boxes(b, [(0.0, 0.0, 1.0, 1.0)]),
    ),
]


def _refused(refused: pytest.ExceptionInfo[RequestRejectedError], model: str) -> None:
    detail = cast('dict[str, Any]', refused.value.detail)
    assert (refused.value.status_code, detail['error'], detail['model']) == (
        409,
        'model_disabled',
        model,
    )


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> FakeEngine:
    return install(monkeypatch)


@pytest.mark.asyncio
@pytest.mark.parametrize(('name', 'model', 'call'), CALLS, ids=[c[0] for c in CALLS])
async def test_a_call_whose_model_is_off_is_refused_before_the_engine(
    name: str,
    model: str,
    call: Callable[[bytes], Awaitable[Any]],
    engine: FakeEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_models_off(monkeypatch, model)

    with pytest.raises(RequestRejectedError) as refused:
        await call(_jpeg_bytes())

    _refused(refused, model)
    assert engine.calls == []


def test_the_text_route_answers_409_when_a_text_model_is_off(
    engine: FakeEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve_models_off(monkeypatch, TritonModelConfig.OCR_REC_MODEL)

    response = TestClient(full_app()).post(
        '/ocr/predict', files={'image': ('a.jpg', _jpeg_bytes(), 'image/jpeg')}
    )

    assert response.status_code == 409, response.text
    assert response.json()['detail']['error'] == 'model_disabled'
    assert engine.calls == []


def test_a_text_embedding_is_refused_when_the_text_tower_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_models_off(monkeypatch, TritonModelConfig.PE_TEXT_MODEL)

    response = TestClient(full_app()).post('/embed/text', json={'text': 'a red car'})

    assert response.status_code == 409, response.text
    assert response.json()['detail']['model'] == TritonModelConfig.PE_TEXT_MODEL


@pytest.mark.asyncio
async def test_a_text_search_is_refused_when_the_text_tower_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_models_off(monkeypatch, TritonModelConfig.PE_TEXT_MODEL)

    with pytest.raises(RequestRejectedError) as refused:
        await core_search.search_by_text(cast('Any', None), 'a red car', 5, 0.0, use_cache=False)

    _refused(refused, TritonModelConfig.PE_TEXT_MODEL)


@pytest.mark.asyncio
async def test_a_search_by_words_in_a_space_is_refused_when_its_tower_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Tower:
        text_model = TritonModelConfig.PE_TEXT_MODEL

        def encode_text(self, _queries: list[str]) -> Any:
            raise AssertionError('the tower is off and was asked')

    monkeypatch.setattr(semantic_search, 'text_tower_for', lambda *_a: _Tower())
    serve_models_off(monkeypatch, TritonModelConfig.PE_TEXT_MODEL)

    with pytest.raises(RequestRejectedError) as refused:
        await semantic_search.text_vectors(None, None, 'a red car', [cast('Any', object())])

    _refused(refused, TritonModelConfig.PE_TEXT_MODEL)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('scope', 'model'),
    [
        ('ocr', TritonModelConfig.OCR_DET_MODEL),
        ('faces', FACE),
        ('expressions', 'facemesh_v2'),
        ('embed', TritonModelConfig.PE_IMAGE_MODEL),
    ],
)
async def test_a_reprocess_scope_whose_stage_is_off_is_refused(
    scope: str, model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def own_encoder() -> None:
        return None

    monkeypatch.setattr('src.services.curation.stage_switches.project_encoder', own_encoder)
    serve_models_off(monkeypatch, model)

    with pytest.raises(RequestRejectedError) as refused:
        await reprocess_analysis.refuse_off_scopes([scope])
    _refused(refused, model)

    # the same check is made when a job starts on the images, before any of them is read
    with pytest.raises(RequestRejectedError):
        await process_images(cast('Any', None), scopes=[cast('Any', scope)], image_ids=['a'])


@pytest.mark.asyncio
async def test_a_scope_that_needs_no_model_that_is_off_is_not_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def own_encoder() -> None:
        return None

    monkeypatch.setattr('src.services.curation.stage_switches.project_encoder', own_encoder)
    serve_models_off(monkeypatch, FACE)

    async def refused(scopes: list[str]) -> bool:
        try:
            await reprocess_analysis.refuse_off_scopes(scopes)
        except RequestRejectedError:
            return True
        return False

    assert not await refused(['ocr', 'signals', 'embed', 'detect'])
    assert await refused(['ocr', 'faces'])


@pytest.mark.asyncio
async def test_the_auto_label_embed_stage_asks_no_engine_when_its_encoder_is_off(
    engine: FakeEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def own_encoder() -> None:
        return None

    monkeypatch.setattr('src.services.curation.stage_switches.project_encoder', own_encoder)
    serve_models_off(monkeypatch, TritonModelConfig.PE_IMAGE_MODEL)

    summary = await run_embed_missing_stage(
        class_id=1, cluster_uid=None, item_filter=None, route=cast('Any', object())
    )

    assert summary['status'] == 'error'
    assert 'turned off' in summary['error']
    assert engine.calls == []
