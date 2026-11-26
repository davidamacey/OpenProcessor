"""A photo's faces go to the recogniser in calls no larger than the loaded model's own
``max_batch_size``, so every face of a photo gets its vector whatever the count.

The plan asks for ``FACE_BATCH`` faces per call; Triton refuses a call above the loaded model's
``max_batch_size`` (a deployment's GPU profile sets it: 16 on the small and minimal profiles, 128 in
the committed config), and the engine then fails ``face_embed`` for the whole photo. Both callers of
the engine (``engine_inference.run`` and ``ingest_gpu_decode.call_engine``) take the limit from the
model's config through the one function ``engine_inference.model_max_batch``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from src.clients import frame_engine
from src.domain import frame_engine_wire as wire
from src.services import engine_inference
from src.services.curation import ingest_gpu_decode
from src.services.models import triton_control
from src.utils.upstream_errors import UpstreamError


if TYPE_CHECKING:
    from collections.abc import Iterator


class _Answer:
    status = wire.STATUS_OK
    branches: dict[str, Any] = {}
    outputs = {wire.SIZE: [4, 3]}
    decode_route = 'cpu'


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    """Triton answers ``served['config']`` for any model; the memo starts and ends empty."""
    state: dict[str, Any] = {'config': {'max_batch_size': 16}, 'asked': []}

    async def config(_self: object, name: str) -> dict[str, Any] | None:
        state['asked'].append(name)
        answer: dict[str, Any] | None = state['config']
        return answer

    monkeypatch.setattr(triton_control.TritonControlService, 'get_model_config', config)
    engine_inference._served.clear()
    yield state
    engine_inference._served.clear()


def _sent_plans(monkeypatch: pytest.MonkeyPatch) -> list[wire.EnginePlan]:
    sent: list[wire.EnginePlan] = []

    async def process(_pool: Any, _photo: Any, plan: wire.EnginePlan, *_a: Any, **_k: Any) -> Any:
        sent.append(plan)
        return _Answer()

    async def decode_input(photo: Any) -> Any:
        return photo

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
        ({'max_batch_size': 128}, engine_inference.FACE_BATCH),
        ({}, 1),
    ],
)
@pytest.mark.asyncio
async def test_the_plans_face_batch_never_exceeds_the_loaded_models_max_batch_size(
    served: dict[str, Any], config: dict[str, Any], expected: int
) -> None:
    served['config'] = config

    fitted = await engine_inference.fit_face_batch(_faces_plan())

    assert _batch(fitted) == expected
    assert served['asked'] == [engine_inference.FRAME_ENGINE_FACE_RECOGNISER]


@pytest.mark.asyncio
async def test_a_plan_without_faces_asks_triton_nothing(served: dict[str, Any]) -> None:
    plan = engine_inference.engine_plan(['embed_frame'])

    assert await engine_inference.fit_face_batch(plan) is plan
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
        await engine_inference.fit_face_batch(_faces_plan())


@pytest.mark.asyncio
async def test_the_inference_call_sends_the_engine_the_fitted_batch(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = _sent_plans(monkeypatch)

    await engine_inference.run(b'photo', _faces_plan(), pool=object())  # type: ignore[arg-type]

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
async def test_the_ingest_call_reports_a_model_it_cannot_size_instead_of_sending_a_batch_triton_may_refuse(
    served: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = _sent_plans(monkeypatch)
    served['config'] = None

    answer = await ingest_gpu_decode.call_engine(object(), b'photo', _faces_plan(), caller='ingest')

    assert isinstance(answer, ingest_gpu_decode.EngineFailure)
    assert answer.reason == ingest_gpu_decode.CALL_FAILED
    assert sent == []
