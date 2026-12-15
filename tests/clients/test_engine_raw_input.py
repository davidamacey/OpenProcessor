"""The two callers of the frame engine hand it what ``decode_input`` decides: the picture inside a camera RAW
when it serves, else the RAW.

``decode_input`` (``src/services/curation/raw_preview.py``) decides; these tests hold both callers
(``ingest_gpu_decode.call_engine``, ``engine_inference.run``) to it, a RAW that gave no picture to the error
kind the caller's own failures already use, with the file named, and a preview the engine cannot read to one
retry with the RAW.
"""

from __future__ import annotations

from typing import Any

import pytest

from src.clients import frame_engine
from src.clients.model_pool import AsyncModelPool
from src.core.exceptions import EngineUnavailableError
from src.core.metrics import OP_RAW_DECODE_SOURCE_TOTAL
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.content_ref import ContentRef, PhotoFile
from src.services import engine_inference
from src.services.curation import ingest_gpu_decode, raw_preview
from src.services.curation.ingest_models import (
    ERROR_KIND_DECODE_FAILED,
    ERROR_KIND_ENGINE_UNAVAILABLE,
    ERROR_KIND_NOT_A_RAW,
    ERROR_KIND_TOO_LARGE,
    ERROR_KIND_UNDECODABLE_PICTURE,
)
from src.services.curation.raw_preview import DecodeInput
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


def _decode_gives(
    monkeypatch: pytest.MonkeyPatch, result: bytes | Exception, asked: list[Any] | None = None
) -> None:
    """``decode_input`` answers the picture ``result`` for the RAW (and the file itself for any other photo), or
    raises it; ``asked`` collects the ``derived`` each call passed."""

    async def decode_input(photo: Any, derived: Any = None) -> DecodeInput:
        if asked is not None:
            asked.append(derived)
        if isinstance(result, Exception):
            raise result
        if photo is RAW:
            return DecodeInput(result, 'served', (4416, 2944), (7752, 5178))
        return DecodeInput(photo)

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
async def test_a_raw_whose_picture_and_whose_sensor_data_the_engine_cannot_read_is_refused_naming_the_file(
    monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    _engine_refuses(monkeypatch, status)
    _decode_gives(monkeypatch, PICTURE)

    failure = await ingest_gpu_decode.call_engine(object(), RAW, PLAN, caller='ingest')

    assert isinstance(failure, ingest_gpu_decode.EngineFailure)
    assert ingest_gpu_decode.engine_failure_kind(failure) == ERROR_KIND_UNDECODABLE_PICTURE
    assert RAW.key in failure.detail
    assert 'inside' in failure.detail, 'it says the picture is the one inside the RAW'
    assert 'RAW itself' in failure.detail, 'and that the RAW itself was tried too'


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


def _count(source: str, reason: str) -> float:
    return OP_RAW_DECODE_SOURCE_TOTAL.labels(source=source, reason=reason)._value.get()


@pytest.mark.asyncio
async def test_ingest_gives_decode_input_the_derived_files_it_asks_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _engine_sees(monkeypatch)
    asked: list[Any] = []
    _decode_gives(monkeypatch, PICTURE, asked)
    derived = wire.DerivedSpec(
        project_key=12,
        image_id='a' * 32,
        cuts=(wire.CutSpec((0.0, 0.0, 1.0, 1.0), max_side=8192),),
    )

    await ingest_gpu_decode.call_engine(object(), RAW, PLAN, caller='derived', derived=derived)

    assert asked == [derived], (
        'the rule sees the cuts, so a cut the preview cannot fill sends the RAW'
    )


@pytest.mark.asyncio
async def test_a_raw_the_rule_sends_in_full_reaches_the_engine_as_the_file_not_as_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _engine_sees(monkeypatch)

    async def decode_input(photo: Any, _derived: Any = None) -> DecodeInput:
        return DecodeInput(photo, 'no_embedded_jpeg')

    monkeypatch.setattr(ingest_gpu_decode, 'decode_input', decode_input)

    answer = await ingest_gpu_decode.call_engine(object(), RAW, PLAN, caller='ingest')

    assert not isinstance(answer, ingest_gpu_decode.EngineFailure)
    assert seen == [RAW]


@pytest.mark.asyncio
@pytest.mark.parametrize('status', ['decoder', 'corrupt'])
async def test_a_preview_the_engine_cannot_read_is_retried_once_with_the_raw(
    monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    seen: list[Any] = []

    async def process(_pool: Any, photo: Any, *_a: Any, **_k: Any) -> Any:
        seen.append(photo)
        return _Refused(status) if photo == PICTURE else _Answer()

    monkeypatch.setattr(frame_engine, 'process', process)
    _decode_gives(monkeypatch, PICTURE)
    before = _count('full', 'preview_unreadable')

    answer = await ingest_gpu_decode.call_engine(object(), RAW, PLAN, caller='ingest')

    assert not isinstance(answer, ingest_gpu_decode.EngineFailure)
    assert seen == [PICTURE, RAW], 'the same call, once more, with the RAW itself'
    assert _count('full', 'preview_unreadable') == before + 1


@pytest.mark.asyncio
async def test_the_retry_is_the_only_one_and_only_a_preview_gets_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[Any] = []

    async def process(_pool: Any, photo: Any, *_a: Any, **_k: Any) -> Any:
        seen.append(photo)
        return _Refused('decoder')

    monkeypatch.setattr(frame_engine, 'process', process)
    _decode_gives(monkeypatch, PICTURE)

    failure = await ingest_gpu_decode.call_engine(object(), RAW, PLAN, caller='ingest')

    assert seen == [PICTURE, RAW]
    assert isinstance(failure, ingest_gpu_decode.EngineFailure)
    assert ingest_gpu_decode.engine_failure_kind(failure) == ERROR_KIND_UNDECODABLE_PICTURE

    seen.clear()

    async def full_input(photo: Any, _derived: Any = None) -> DecodeInput:
        return DecodeInput(photo, 'preview_small')

    monkeypatch.setattr(ingest_gpu_decode, 'decode_input', full_input)
    failure = await ingest_gpu_decode.call_engine(object(), RAW, PLAN, caller='ingest')

    assert seen == [RAW], 'a RAW decoded in full is not asked twice'
    assert isinstance(failure, ingest_gpu_decode.EngineFailure)
    assert 'inside' not in failure.detail
    assert RAW.key in failure.detail


@pytest.mark.asyncio
async def test_ingest_learns_the_full_size_of_a_raw_the_preview_served(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _engine_sees(monkeypatch)
    _decode_gives(monkeypatch, PICTURE)

    called = await ingest_gpu_decode.call_engine_decoded(object(), RAW, PLAN, caller='ingest')

    assert called.decoded is not None
    assert called.decoded.full_size == (7752, 5178)
    assert not isinstance(called.outcome, ingest_gpu_decode.EngineFailure)
