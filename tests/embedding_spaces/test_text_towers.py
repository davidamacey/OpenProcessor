"""The text tower follows the space: a MobileCLIP space is searched with the MobileCLIP tower.

Library search, the meanings build and a memory from words encode the query with the tower of the
space's own text model, so a library of MobileCLIP vectors needs no PE text model.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from _embedding_registry_fake import new_space
from fastapi import HTTPException

from src.config.settings import TritonModelConfig
from src.domain.embedding_spaces import EmbeddingSpaceError, ResolvedSpace, Target
from src.routers.curation._search_params import ready_text_tower
from src.services import clip_text_encoder as clip_module
from src.services.curation.semantic_search import text_vectors
from src.services.embedding_spaces import text_towers
from src.services.library import search
from src.services.library.meanings import phrases
from src.services.library.memories import from_prompt
from tests._server_settings_fake import serve_models_off


CLIP_MODEL = TritonModelConfig.CLIP_TEXT_MODEL
PE_MODEL = TritonModelConfig.PE_TEXT_MODEL


class _Tower:
    """A text tower: ``width`` wide rows, deliberately not unit length."""

    def __init__(self, model: str, width: int, *, ready: bool = True) -> None:
        self.text_model = model
        self.width = width
        self.ready = ready
        self.asked: list[list[str]] = []

    def ensure_text_ready(self) -> bool:
        return self.ready

    def encode_text(self, queries: list[str]) -> np.ndarray:
        self.asked.append(list(queries))
        return np.full((len(queries), self.width), 3.0, dtype=np.float32)


def _space(model: str, width: int, key: str) -> ResolvedSpace:
    return new_space(Target.FRAME, key, text_model=model, dim=width)


@pytest.fixture
def clip(monkeypatch: pytest.MonkeyPatch) -> _Tower:
    tower = _Tower(CLIP_MODEL, 512)
    monkeypatch.setattr(text_towers, 'clip_text_encoder', lambda: tower)
    return tower


def _width_of(literal: str) -> int:
    return len(json.loads(literal))


@pytest.mark.asyncio
async def test_a_mobileclip_space_is_searched_with_a_512_wide_unit_clip_vector(
    clip: _Tower,
) -> None:
    pe = _Tower(PE_MODEL, 1024)
    space = _space(CLIP_MODEL, 512, 'mobileclip2_s2')
    found = await text_vectors(pe, None, 'a beach', [space])
    literal = found[space.space_key].literal
    vector = np.asarray(json.loads(literal), np.float32)
    assert vector.shape == (512,)
    assert float(np.linalg.norm(vector)) == pytest.approx(1.0, abs=1e-5)
    assert clip.asked == [['a beach']]
    assert pe.asked == []


@pytest.mark.asyncio
async def test_a_pe_space_is_still_searched_with_the_pe_tower(clip: _Tower) -> None:
    pe = _Tower(PE_MODEL, 1024)
    space = _space(PE_MODEL, 1024, 'pe_core_l14_336')
    found = await text_vectors(pe, None, 'a beach', [space])
    assert _width_of(found[space.space_key].literal) == 1024
    assert pe.asked == [['a beach']]
    assert clip.asked == []


@pytest.mark.asyncio
async def test_fused_spaces_of_two_models_each_get_their_own_tower(clip: _Tower) -> None:
    pe = _Tower(PE_MODEL, 1024)
    spaces = [_space(PE_MODEL, 1024, 'pe_core_l14_336'), _space(CLIP_MODEL, 512, 'mobileclip2_s2')]
    found = await text_vectors(pe, None, 'a beach', spaces)
    assert {k: _width_of(v.literal) for k, v in found.items()} == {
        spaces[0].space_key: 1024,
        spaces[1].space_key: 512,
    }


@pytest.mark.asyncio
async def test_a_space_of_another_text_model_is_refused_422(clip: _Tower) -> None:
    with pytest.raises(EmbeddingSpaceError) as err:
        await text_vectors(_Tower(PE_MODEL, 4), None, 'x', [_space('other_text', 4, 'other')])
    assert err.value.status == 422
    assert "'other_text'" in err.value.detail


def test_the_clip_tower_normalises_rows_and_reports_readiness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Client:
        def encode_text(self, _tokens: Any) -> np.ndarray:
            return np.full(512, 2.0, dtype=np.float32)

    monkeypatch.setattr(clip_module, 'engine_client', lambda: Client())
    monkeypatch.setattr(clip_module, 'clip_text_tokens', lambda _t: None)
    rows = clip_module.ClipTextEncoder().encode_text(['a', 'b'])
    assert rows.shape == (2, 512)
    assert np.linalg.norm(rows, axis=1) == pytest.approx([1.0, 1.0], abs=1e-5)


def test_the_clip_tower_is_not_ready_when_the_engine_cannot_be_reached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.utils.retry import RetryExhaustedError

    def unreachable(_url: str) -> str:
        raise RetryExhaustedError('engine down')

    monkeypatch.setattr(clip_module.ModelClientManager, 'get_sync_client', unreachable)
    assert clip_module.ClipTextEncoder().ensure_text_ready() is False


def _request(pe: Any) -> Any:
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(pe_encoder=pe)))


def test_a_cold_clip_tower_is_503_naming_its_model(monkeypatch: pytest.MonkeyPatch) -> None:
    cold = _Tower(CLIP_MODEL, 512, ready=False)
    monkeypatch.setattr(text_towers, 'clip_text_encoder', lambda: cold)
    space = _space(CLIP_MODEL, 512, 'mobileclip2_s2')
    with pytest.raises(HTTPException) as caught:
        ready_text_tower(_request(None), 'the library search', space)
    assert caught.value.status_code == 503
    assert f"'{CLIP_MODEL}'" in caught.value.detail
    assert 'pe_text' not in caught.value.detail


@pytest.mark.parametrize(('kind', 'named'), [('library', True), ('workspace', False)])
def test_a_library_whose_model_is_down_is_given_the_encoder_choice_route(
    monkeypatch: pytest.MonkeyPatch, kind: str, named: bool
) -> None:
    """The install serves PE (the default); this library's space is MobileCLIP, whose tower is down:
    the 503 names the model and, for a library, the route that moves it to a built encoder."""
    import dataclasses

    from src.config.curation_accessors import base_curation_config
    from src.config.project_context import bind_project
    from src.config.projects import ProjectKind, new_project_record

    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'pe')
    monkeypatch.setattr(
        text_towers, 'clip_text_encoder', lambda: _Tower(CLIP_MODEL, 512, ready=False)
    )
    record = dataclasses.replace(
        new_project_record('shots', base_curation_config()), kind=cast('ProjectKind', kind)
    )
    with bind_project(record), pytest.raises(HTTPException) as caught:
        ready_text_tower(
            _request(None), 'the library search', _space(CLIP_MODEL, 512, 'mobileclip2_s2')
        )
    assert CLIP_MODEL in caught.value.detail
    assert ('PUT /curation/projects/shots/library/encoder' in caught.value.detail) is named


def test_an_absent_pe_tower_is_503_for_a_pe_space_and_a_ready_tower_is_returned(
    clip: _Tower,
) -> None:
    with pytest.raises(HTTPException) as caught:
        ready_text_tower(_request(None), 'x', _space(PE_MODEL, 1024, 'pe_core_l14_336'))
    assert caught.value.status_code == 503
    assert ready_text_tower(_request(None), 'x', _space(CLIP_MODEL, 512, 'mobileclip2_s2')) is clip


def test_the_library_search_takes_the_tower_of_the_space(clip: _Tower) -> None:
    got: list[ResolvedSpace] = []

    def get(space: ResolvedSpace) -> _Tower:
        got.append(space)
        return clip

    encoder = search.TextEncoder(get, None)
    space = _space(CLIP_MODEL, 512, 'mobileclip2_s2')
    assert encoder.get(space) is clip
    assert got == [space]


class _Pool:
    async def close(self) -> None:
        return None


def test_the_meanings_build_encodes_phrases_with_the_clip_tower(
    clip: _Tower, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def open_pool(**_k: Any) -> _Pool:
        return _Pool()

    monkeypatch.setattr(phrases, 'open_routed_pool', open_pool)
    space = _space(CLIP_MODEL, 512, 'mobileclip2_s2')

    async def run() -> dict[str, np.ndarray]:
        async with phrases.text_encoder(space) as encoder:
            return await phrases.encode(encoder, ['a beach', 'a dog'], space)

    vectors = asyncio.run(run())
    assert {t: v.shape for t, v in vectors.items()} == {'a beach': (512,), 'a dog': (512,)}
    assert clip.asked == [['a beach'], ['a dog']]


def test_the_meanings_build_waits_when_the_clip_tower_is_cold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def open_pool(**_k: Any) -> _Pool:
        return _Pool()

    monkeypatch.setattr(phrases, 'open_routed_pool', open_pool)
    monkeypatch.setattr(
        text_towers, 'clip_text_encoder', lambda: _Tower(CLIP_MODEL, 512, ready=False)
    )

    async def run() -> None:
        async with phrases.text_encoder(_space(CLIP_MODEL, 512, 'mobileclip2_s2')):
            pass

    with pytest.raises(phrases.TextModelNotReadyError, match=CLIP_MODEL):
        asyncio.run(run())


@pytest.mark.parametrize(
    ('space_model', 'pe_ready', 'clip_ready', 'opens', 'names'),
    [
        (CLIP_MODEL, False, True, True, ''),
        (CLIP_MODEL, True, False, False, CLIP_MODEL),
        # a PE library on a MobileCLIP install (it needs the switch): its own PE tower is checked
        (PE_MODEL, True, False, True, ''),
        (PE_MODEL, False, True, False, PE_MODEL),
    ],
)
def test_a_memory_from_words_checks_the_tower_of_the_librarys_own_frame_space(
    monkeypatch: pytest.MonkeyPatch,
    space_model: str,
    pe_ready: bool,
    clip_ready: bool,
    opens: bool,
    names: str,
) -> None:
    from src.clients import pe_encoder as pe_module
    from src.services import serving_router

    async def open_pool(**_k: Any) -> Any:
        return SimpleNamespace(close=_Pool().close)

    async def frame_space() -> Any:
        return _space(space_model, 512, 'mobileclip2_s2')

    pe_tower = _Tower(PE_MODEL, 1024, ready=pe_ready)
    monkeypatch.setattr(TritonModelConfig, 'CORE_ENCODER', 'mobileclip')
    monkeypatch.setattr(serving_router, 'open_routed_pool', open_pool)
    monkeypatch.setattr(from_prompt.search, 'frame_space', frame_space)
    monkeypatch.setattr(pe_module, 'PEEncoder', lambda triton_pool, **_kwargs: pe_tower)
    monkeypatch.setattr(
        text_towers, 'clip_text_encoder', lambda: _Tower(CLIP_MODEL, 512, ready=clip_ready)
    )

    async def run() -> Any:
        tower = await from_prompt.open_text_tower()
        tower.executor.shutdown(wait=False)
        return tower

    if opens:
        assert asyncio.run(run()) is not None
    else:
        with pytest.raises(from_prompt.TextTowerError, match=names):
            asyncio.run(run())


def test_a_job_that_reads_words_does_not_run_a_tower_that_is_turned_off(
    clip: _Tower, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services import serving_router

    async def open_pool(**_k: Any) -> _Pool:
        return _Pool()

    space = _space(CLIP_MODEL, 512, 'mobileclip2_s2')

    async def frame_space() -> ResolvedSpace:
        return space

    monkeypatch.setattr(phrases, 'open_routed_pool', open_pool)
    monkeypatch.setattr(serving_router, 'open_routed_pool', open_pool)
    monkeypatch.setattr(from_prompt.search, 'frame_space', frame_space)
    serve_models_off(monkeypatch, CLIP_MODEL)

    async def meanings() -> None:
        async with phrases.text_encoder(space):
            pass

    with pytest.raises(phrases.TextModelNotReadyError, match='turned off'):
        asyncio.run(meanings())
    with pytest.raises(from_prompt.TextTowerError, match='turned off'):
        asyncio.run(from_prompt.open_text_tower())
    assert clip.asked == []
