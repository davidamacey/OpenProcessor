"""A photo's faces go to the recogniser, and its boxes to the crop encoder, in calls no larger than
the loaded model's own ``max_batch_size``, so every face and box of a photo gets its vector whatever
the count.

The plan asks for ``FACE_BATCH`` faces and ``CROP_BATCH`` crops per call; the frame engine refuses a call above
the loaded model's ``max_batch_size`` (a deployment's GPU profile sets it for ArcFace and the
MobileCLIP image encoder: 16 on the small and minimal profiles), and the engine then fails
``face_embed`` or ``embed_crops`` for the whole photo. Both callers of the engine
(``engine_inference.run`` and ``ingest_gpu_decode.call_engine``) take the limit from the model's
config through the one function ``engine_inference.model_max_batch``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from src.clients import frame_engine
from src.clients.model_pool import AsyncModelPool
from src.config.faces import FRAME_ENGINE_FACE_RECOGNISER
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.services import engine_faces, engine_inference
from src.services.curation import ingest_gpu_decode
from src.services.curation.raw_preview import DecodeInput
from src.services.models import model_control
from src.utils.upstream_errors import UpstreamError
from tests._fake_args import fake_as


if TYPE_CHECKING:
    from collections.abc import Iterator


class _Answer:
    status = wire.STATUS_OK
    branches: dict[str, Any] = {}
    outputs = {engine_out.SIZE: [4, 3]}
    decode_route = 'cpu'


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    """The frame engine answers ``served['config']`` for any model; the memo starts and ends empty."""
    state: dict[str, Any] = {'config': {'max_batch_size': 16}, 'asked': []}

    async def config(_self: object, name: str) -> dict[str, Any] | None:
        state['asked'].append(name)
        answer: dict[str, Any] | None = state['config']
        return answer

    monkeypatch.setattr(model_control.ModelControlService, 'get_model_config', config)
    engine_inference._served.clear()
    yield state
    engine_inference._served.clear()


def _sent_plans(monkeypatch: pytest.MonkeyPatch) -> list[wire.EnginePlan]:
    sent: list[wire.EnginePlan] = []

    async def process(_pool: Any, _photo: Any, plan: wire.EnginePlan, *_a: Any, **_k: Any) -> Any:
        sent.append(plan)
        return _Answer()

    async def decode_input(photo: Any, _derived: Any = None) -> DecodeInput:
        return DecodeInput(photo)

    monkeypatch.setattr(frame_engine, 'process', process)
    monkeypatch.setattr(ingest_gpu_decode, 'decode_input', decode_input)
    monkeypatch.setattr(engine_inference, 'decode_input', decode_input)
    monkeypatch.setattr(engine_inference, 'plan_models', lambda _plan: ())
    return sent


def _faces_plan() -> wire.EnginePlan:
    plan = engine_inference.engine_plan(['faces'])
    assert plan.faces is not None
    return plan


def _batch(plan: wire.EnginePlan) -> int:
    assert plan.faces is not None
    return plan.faces.batch


@pytest.mark.parametrize(
    ('config', 'expected'),
    [
        ({'max_batch_size': 16}, 16),
        ({'max_batch_size': 8}, 8),
        ({'max_batch_size': 32}, 32),
        ({'max_batch_size': 128}, engine_faces.FACE_BATCH),
        ({}, 1),
    ],
)
@pytest.mark.asyncio
async def test_the_plans_face_batch_never_exceeds_the_loaded_models_max_batch_size(
    served: dict[str, Any], config: dict[str, Any], expected: int
) -> None:
    served['config'] = config

    fitted = await engine_inference.fit_batches(_faces_plan())

    assert _batch(fitted) == expected
    assert served['asked'] == [FRAME_ENGINE_FACE_RECOGNISER]


@pytest.mark.asyncio
async def test_a_plan_without_faces_asks_frame_engine_nothing(served: dict[str, Any]) -> None:
    plan = engine_inference.engine_plan(['embed_frame'])

    assert await engine_inference.fit_batches(plan) is plan
    assert served['asked'] == []


@pytest.mark.asyncio
async def test_the_limit_is_kept_until_the_model_is_swapped(served: dict[str, Any]) -> None:
    assert await engine_inference.model_max_batch('arc') == 16
    served['config'] = {'max_batch_size': 64}
    assert await engine_inference.model_max_batch('arc') == 16

    engine_inference.forget_detector_size('arc')

    assert await engine_inference.model_max_batch('arc') == 64


@pytest.mark.asyncio
async def test_a_model_whose_config_cannot_be_read_refuses_the_plan(
    served: dict[str, Any],
) -> None:
    served['config'] = None

    with pytest.raises(UpstreamError):
        await engine_inference.fit_batches(_faces_plan())


@pytest.mark.asyncio
async def test_the_inference_call_sends_the_engine_the_fitted_batch(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = _sent_plans(monkeypatch)

    await engine_inference.run(b'photo', _faces_plan(), pool=fake_as(AsyncModelPool, object()))

    assert [_batch(p) for p in sent] == [16]


@pytest.mark.asyncio
async def test_the_ingest_call_sends_the_engine_the_fitted_batch(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = _sent_plans(monkeypatch)

    answer = await ingest_gpu_decode.call_engine(object(), b'photo', _faces_plan(), caller='ingest')

    assert not isinstance(answer, ingest_gpu_decode.EngineFailure)
    assert [_batch(p) for p in sent] == [16]


@pytest.mark.asyncio
async def test_the_ingest_call_reports_a_model_it_cannot_size_instead_of_sending_a_batch_frame_engine_may_refuse(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = _sent_plans(monkeypatch)
    served['config'] = None

    answer = await ingest_gpu_decode.call_engine(object(), b'photo', _faces_plan(), caller='ingest')

    assert isinstance(answer, ingest_gpu_decode.EngineFailure)
    assert answer.reason == ingest_gpu_decode.CALL_FAILED
    assert sent == []


CROP_MODEL = 'crop_encoder'


def _crops_plan(batch: int = engine_inference.CROP_BATCH) -> wire.EnginePlan:
    return wire.EnginePlan(
        branches=('detect', 'embed_crops'),
        detector=wire.DetectorSpec('det', 640, 114),
        crop_embed=wire.CropEmbedSpec(model=CROP_MODEL, size=224, batch=batch),
    )


def _crop_batch(plan: wire.EnginePlan) -> int:
    assert plan.crop_embed is not None
    return plan.crop_embed.batch


@pytest.mark.parametrize(
    ('config', 'expected'),
    [
        ({'max_batch_size': 16}, 16),
        ({'max_batch_size': 64}, engine_inference.CROP_BATCH),
        ({}, 1),
    ],
)
@pytest.mark.asyncio
async def test_the_plans_crop_batch_never_exceeds_the_crop_encoders_max_batch_size(
    served: dict[str, Any], config: dict[str, Any], expected: int
) -> None:
    served['config'] = config

    fitted = await engine_inference.fit_batches(_crops_plan())

    assert _crop_batch(fitted) == expected
    assert served['asked'] == [CROP_MODEL]


@pytest.mark.asyncio
async def test_a_plan_with_faces_and_crops_fits_both_from_their_own_models(
    served: dict[str, Any],
) -> None:
    plan = engine_inference.engine_plan(['faces'])
    both = wire.EnginePlan(
        branches=('detect', 'embed_crops', 'faces', 'face_embed'),
        detector=wire.DetectorSpec('det', 640, 114),
        crop_embed=wire.CropEmbedSpec(model=CROP_MODEL, size=224, batch=32),
        faces=plan.faces,
    )

    fitted = await engine_inference.fit_batches(both)

    assert (_batch(fitted), _crop_batch(fitted)) == (16, 16)
    assert sorted(served['asked']) == sorted([CROP_MODEL, FRAME_ENGINE_FACE_RECOGNISER])


@pytest.mark.asyncio
async def test_forty_boxes_on_a_profile_max_of_16_go_out_in_calls_of_at_most_16(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = _sent_plans(monkeypatch)

    await engine_inference.run(b'photo', _crops_plan(), pool=fake_as(AsyncModelPool, object()))

    batch = _crop_batch(sent[0])
    calls = [min(batch, 40 - done) for done in range(0, 40, batch)]
    assert calls == [16, 16, 8]
