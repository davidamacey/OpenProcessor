"""A video's stills reach the photo engine through the pool the job opened, not through the app's.

The analysis worker has no app lifespan, so ``AppResources.frame_engine_pool`` is unset there; a still that
asked for it raised ``RuntimeError`` and failed the whole job (live, 2026-12-04: eight jobs at once, every
engine call cancelled)."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any, cast

import pytest
from _switch_sets import faces_switch

from src.app.resources import AppResources
from src.clients import frame_engine
from src.domain.video_choice import stored_video_choice
from src.services import engine_inference
from src.services.core_encoder import install_encoder
from src.services.curation.raw_preview import DecodeInput
from src.services.library.settings import LibraryValues
from src.services.library.video import analyse_run, analyse_stills
from src.services.library.video.analyse_stills import StillAnalyser, StillFailure
from src.services.models.job_pool import TRITON_CLIENT
from src.tasks import library_video_analyse
from tests._engine_fake import HoldsEveryModel


if TYPE_CHECKING:
    from src.clients.model_pool import AsyncModelPool


class _Pool:
    """Stands for the job's own photo-engine pool."""


@pytest.fixture(autouse=True)
def _no_app_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(AppResources, 'frame_engine_pool', None)


def _analyser(pool: _Pool) -> StillAnalyser:
    return StillAnalyser(
        LibraryValues(),
        stored_video_choice(None, allowed=faces_switch(True), on=faces_switch(True)),
        pool=cast('AsyncModelPool', pool),
        video_image_id=uuid.UUID(int=1),
        photo_key=7,
        face_analyser=1,
        text_analyser=2,
    )


@pytest.mark.asyncio
async def test_a_still_is_sent_through_the_pool_the_analyser_was_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[object] = []

    async def ensure_loaded(pool: object, _model: str) -> None:
        seen.append(pool)

    async def fit_batches(plan: Any) -> Any:
        return plan

    async def decode_input(photo: Any, _derived: Any = None) -> DecodeInput:
        return DecodeInput(photo)

    async def process(pool: object, *_args: Any, **_kw: Any) -> Any:
        seen.append(pool)
        raise frame_engine.EngineCallError('down', overloaded=False)

    monkeypatch.setattr(engine_inference, 'ensure_loaded', ensure_loaded)
    monkeypatch.setattr('src.clients.engine_control.EngineControl', HoldsEveryModel)
    monkeypatch.setattr(engine_inference, 'fit_batches', fit_batches)
    monkeypatch.setattr(engine_inference, 'decode_input', decode_input)
    monkeypatch.setattr(engine_inference.frame_engine, 'process', process)
    pool = _Pool()

    result = await _analyser(pool).analyse(b'jpeg', 1.0)

    assert isinstance(result, StillFailure)
    assert result.reason.startswith('engine_unavailable')
    assert seen
    assert all(p is pool for p in seen)


@pytest.mark.asyncio
async def test_the_poster_is_sent_through_the_pool_it_was_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[object] = []

    async def call_engine(pool: object, *_args: Any, **_kw: Any) -> Any:
        seen.append(pool)
        return analyse_stills.EngineFailure('call_failed', 'down')

    class _Front:
        async def forget_derived(self, *_args: Any, **_kw: Any) -> int:
            return 0

    monkeypatch.setattr(analyse_stills, 'call_engine', call_engine)
    monkeypatch.setattr(analyse_stills, 'get_photo_path_client', _Front)
    pool = _Pool()

    answer = await analyse_stills.poster(
        b'jpeg',
        pool=cast('AsyncModelPool', pool),
        project_key=1,
        image_id=uuid.UUID(int=1),
        encoder=install_encoder(),
        embed=True,
    )

    assert answer is None
    assert seen == [pool]


def test_the_worker_registers_a_photo_engine_client_beside_the_video_engine() -> None:
    names = set(library_video_analyse.CLIENT_FACTORIES)
    assert names == {analyse_run.ENGINE_CLIENT, analyse_run.PHOTO_ENGINE_CLIENT, TRITON_CLIENT}
