"""The two callers of the frame engine hand it the picture inside a camera RAW, not the RAW.

``decode_input`` (``src/services/curation/raw_preview.py``) decides; these tests hold both callers
(``ingest_gpu_decode.call_engine``, ``engine_inference.run``) to it, and a RAW that gave no picture to
the error kind the caller's own failures already use, with the file named.
"""

from __future__ import annotations

from typing import Any

import pytest

from src.clients import frame_engine
from src.clients.model_pool import AsyncModelPool
from src.core.exceptions import EngineUnavailableError
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.content_ref import ContentRef, PhotoFile
from src.services import engine_inference
from src.services.curation import ingest_gpu_decode, raw_preview
from src.services.curation.ingest_models import (
    ERROR_KIND_DECODE_FAILED,
    ERROR_KIND_ENGINE_UNAVAILABLE,
    ERROR_KIND_NO_EMBEDDED_JPEG,
    ERROR_KIND_NOT_A_RAW,
    ERROR_KIND_TOO_LARGE,
    ERROR_KIND_UNDECODABLE_PICTURE,
)
from tests._fake_args import fake_as


PLAN = wire.EnginePlan(branches=(), crops='none')
RAW = PhotoFile('source/source_root/IMG_1.CR2', ContentRef(20, '1' * 32, 'ab' * 32))
PICTURE = b'\xff\xd8\xff\xe0 the picture inside the RAW'


class _Answer:
    status = wire.STATUS_OK
    branches: dict[str, Any] = {}
    outputs = {engine_out.SIZE: [4, 3]}
    decode_route = 'cpu'


def _engine_sees(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    seen: list[Any] = []

    async def process(_pool: Any, photo: Any, *_a: Any, **_k: Any) -> Any:
        seen.append(photo)
        return _Answer()

    monkeypatch.setattr(frame_engine, 'process', process)
    return seen


def _decode_gives(monkeypatch: pytest.MonkeyPatch, result: bytes | Exception) -> None:
    async def decode_input(photo: Any) -> Any:
        if isinstance(result, Exception):
            raise result
        return result if photo is RAW else photo

    monkeypatch.setattr(ingest_gpu_decode, 'decode_input', decode_input)
    monkeypatch.setattr(engine_inference, 'decode_input', decode_input)


@pytest.mark.asyncio
async def test_ingest_hands_the_engine_the_picture_of_a_raw_and_other_photos_as_they_are(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _engine_sees(monkeypatch)
    _decode_gives(monkeypatch, PICTURE)
    jpeg = PhotoFile('source/source_root/IMG_2.jpg', ContentRef(20, '2' * 32, 'cd' * 32))

    await ingest_gpu_decode.call_engine(object(), RAW, PLAN, caller='ingest')
    await ingest_gpu_decode.call_engine(object(), jpeg, PLAN, caller='ingest')

    assert seen == [PICTURE, jpeg]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('kind', 'expected'),
    [
        (raw_preview.NOT_A_RAW, ERROR_KIND_NOT_A_RAW),
        (raw_preview.NO_EMBEDDED_JPEG, ERROR_KIND_NO_EMBEDDED_JPEG),
        (raw_preview.UNREADABLE, ERROR_KIND_DECODE_FAILED),
        (raw_preview.UNAVAILABLE, ERROR_KIND_ENGINE_UNAVAILABLE),
    ],
)
async def test_a_raw_that_gave_no_picture_fails_the_photo_with_its_kind_and_its_name(
    monkeypatch: pytest.MonkeyPatch, kind: str, expected: str
) -> None:
    seen = _engine_sees(monkeypatch)
    detail = f'{RAW.key}: this IIQ file carries no embedded JPEG'
    _decode_gives(monkeypatch, raw_preview.RawPreviewError(kind, detail))

    failure = await ingest_gpu_decode.call_engine(object(), RAW, PLAN, caller='ingest')

    assert isinstance(failure, ingest_gpu_decode.EngineFailure)
    assert ingest_gpu_decode.engine_failure_kind(failure) == expected
    assert failure.detail == detail
    assert seen == [], 'the engine is never asked for a photo with no picture'


class _Refused:
    branches: dict[str, Any] = {}
    outputs: dict[str, Any] = {}
    decode_route = 'none'

    def __init__(self, status: str) -> None:
        self.status = status


def _engine_refuses(monkeypatch: pytest.MonkeyPatch, status: str) -> None:
    async def process(_pool: Any, _photo: Any, *_a: Any, **_k: Any) -> Any:
        return _Refused(status)

    monkeypatch.setattr(frame_engine, 'process', process)


@pytest.mark.asyncio
@pytest.mark.parametrize('status', ['decoder', 'corrupt'])
async def test_a_raw_whose_picture_the_engine_cannot_read_is_refused_with_its_own_kind_naming_the_file(
    monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    _engine_refuses(monkeypatch, status)
    _decode_gives(monkeypatch, PICTURE)

    failure = await ingest_gpu_decode.call_engine(object(), RAW, PLAN, caller='ingest')

    assert isinstance(failure, ingest_gpu_decode.EngineFailure)
    assert ingest_gpu_decode.engine_failure_kind(failure) == ERROR_KIND_UNDECODABLE_PICTURE
    assert RAW.key in failure.detail
    assert 'inside' in failure.detail, 'it says the picture is the one inside the RAW'


@pytest.mark.asyncio
async def test_a_tiff_candidate_the_engine_cannot_read_is_refused_with_the_same_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scan = PhotoFile('source/source_root/scan.tif', ContentRef(20, '3' * 32, 'ef' * 32))
    _engine_refuses(monkeypatch, 'decoder')
    _decode_gives(monkeypatch, PICTURE)  # decode_input hands a TIFF candidate back as it is

    failure = await ingest_gpu_decode.call_engine(object(), scan, PLAN, caller='ingest')

    assert isinstance(failure, ingest_gpu_decode.EngineFailure)
    assert ingest_gpu_decode.engine_failure_kind(failure) == ERROR_KIND_UNDECODABLE_PICTURE
    assert scan.key in failure.detail
    assert 'inside' not in failure.detail


@pytest.mark.asyncio
async def test_an_ordinary_photo_the_engine_cannot_read_stays_a_decode_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jpeg = PhotoFile('source/source_root/IMG_2.jpg', ContentRef(20, '2' * 32, 'cd' * 32))
    _engine_refuses(monkeypatch, 'decoder')
    _decode_gives(monkeypatch, PICTURE)

    failure = await ingest_gpu_decode.call_engine(object(), jpeg, PLAN, caller='ingest')

    assert isinstance(failure, ingest_gpu_decode.EngineFailure)
    assert ingest_gpu_decode.engine_failure_kind(failure) == ERROR_KIND_DECODE_FAILED


@pytest.mark.asyncio
async def test_a_raw_the_engine_refuses_for_its_size_or_memory_keeps_the_engines_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _engine_refuses(monkeypatch, 'huge')
    _decode_gives(monkeypatch, PICTURE)

    failure = await ingest_gpu_decode.call_engine(object(), RAW, PLAN, caller='ingest')

    assert isinstance(failure, ingest_gpu_decode.EngineFailure)
    assert failure.reason == 'huge'
    assert ingest_gpu_decode.engine_failure_kind(failure) == ERROR_KIND_TOO_LARGE


@pytest.mark.asyncio
async def test_the_inference_call_hands_the_engine_the_picture_of_a_raw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _engine_sees(monkeypatch)
    _decode_gives(monkeypatch, PICTURE)
    monkeypatch.setattr(engine_inference, 'plan_models', lambda _plan: ())

    engine = await engine_inference.run(RAW, PLAN, pool=fake_as(AsyncModelPool, object()))

    assert seen == [PICTURE]
    assert (engine.width, engine.height) == (4, 3)


@pytest.mark.asyncio
async def test_the_inference_call_turns_a_refused_raw_into_a_rejected_picture_naming_the_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _engine_sees(monkeypatch)
    monkeypatch.setattr(engine_inference, 'plan_models', lambda _plan: ())
    detail = f'{RAW.key}: ExifTool reads this file as TIFF, not as a camera RAW'
    _decode_gives(monkeypatch, raw_preview.RawPreviewError(raw_preview.NOT_A_RAW, detail))

    with pytest.raises(engine_inference.ImageRejectedError) as caught:
        await engine_inference.run(RAW, PLAN, pool=fake_as(AsyncModelPool, object()))

    assert detail in str(caught.value)


@pytest.mark.asyncio
async def test_the_inference_call_reports_a_front_that_cannot_answer_as_an_outage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _engine_sees(monkeypatch)
    monkeypatch.setattr(engine_inference, 'plan_models', lambda _plan: ())
    _decode_gives(monkeypatch, raw_preview.RawPreviewError(raw_preview.UNAVAILABLE, 'busy'))

    with pytest.raises(EngineUnavailableError, match='busy'):
        await engine_inference.run(RAW, PLAN, pool=fake_as(AsyncModelPool, object()))
