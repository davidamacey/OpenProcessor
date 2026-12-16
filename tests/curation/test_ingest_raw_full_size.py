"""A camera RAW whose embedded JPEG served as its picture is stored at the RAW's full size, with the boxes still
the engine's: the row feeds zoom, print and export, which must ask the RAW for full-resolution pixels."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.clients.frame_engine import EngineAnswer
from src.domain import frame_engine_outputs as engine_out
from src.domain.content_ref import ContentRef, PhotoFile
from src.services.curation import ingest_gpu_decode
from src.services.curation.ingest import CurationIngestService
from src.services.curation.ingest_gpu_decode import EngineCall, EngineStaged, GpuDecodeFrame
from src.services.curation.ingest_index import ImageContext, PreparedImage, _new_photo
from src.services.curation.raw_preview import DecodeInput
from tests._fake_args import fake_as


RAW = PhotoFile('source/source_root/IMG_1.RAF', ContentRef(20, '1' * 32, 'ab' * 32))
FULL = (7752, 5178)
PREVIEW = (4416, 2944)


def _frame(full_size: tuple[int, int] | None) -> GpuDecodeFrame:
    return GpuDecodeFrame(
        width=PREVIEW[0],
        height=PREVIEW[1],
        whole_embedding=None,
        crop_embeddings=None,
        blur_sums=np.zeros((1, 3), np.int64),
        exposure_sums=np.zeros((1, 3), np.int64),
        frame=1,
        storage_key=RAW.key,
        full_size=full_size,
    )


def test_the_photo_size_of_a_preview_is_the_raws_full_size_and_of_anything_else_its_own() -> None:
    assert _frame(FULL).photo_size == FULL
    assert _frame(None).photo_size == PREVIEW


def _prepared(frame: GpuDecodeFrame) -> PreparedImage:
    ctx = ImageContext(
        image_id='a' * 32,
        image_path=RAW.key,
        created=True,
        width=frame.width,
        height=frame.height,
        imohash='1' * 32,
        content=RAW.content,
        source='folder',
        gpu_frame=frame,
        decode_route='cpu_jpeg',
    )
    return fake_as(PreparedImage, SimpleNamespace(ctx=ctx))


def test_the_new_photo_row_takes_the_full_size_while_the_engines_frame_keeps_its_own() -> None:
    row = _new_photo(_prepared(_frame(FULL)))

    assert row is not None
    assert (row.width, row.height) == FULL


def test_the_new_photo_row_of_any_other_photo_takes_the_size_the_engine_answered() -> None:
    row = _new_photo(_prepared(_frame(None)))

    assert row is not None
    assert (row.width, row.height) == PREVIEW


def _answer() -> EngineAnswer:
    outputs = {engine_out.SIZE: np.array(PREVIEW), engine_out.FRAME: np.array([1])}
    return EngineAnswer(status='ok', decode_route='cpu_jpeg', branches={}, outputs=outputs)


async def _stage(monkeypatch: pytest.MonkeyPatch, decoded: DecodeInput) -> EngineStaged:
    async def call(*_a: Any, **_k: Any) -> EngineCall:
        return EngineCall(_answer(), decoded)

    monkeypatch.setattr(ingest_gpu_decode, 'call_engine_decoded', call)
    monkeypatch.setattr(ingest_gpu_decode, 'ingest_engine_plan', lambda *_a, **_k: None)
    monkeypatch.setattr(ingest_gpu_decode, 'is_library', lambda: False)
    service = SimpleNamespace(
        recipe=SimpleNamespace(
            runs=lambda _name: False, stage=lambda _name: False, runs_face_traits=lambda: False
        ),
        frame_engine=object(),
        detector=None,
        later_detectors=(),
    )
    staged = await ingest_gpu_decode.run_engine_stage(
        fake_as(CurationIngestService, service), RAW, 'a' * 32
    )
    assert isinstance(staged, EngineStaged)
    return staged


@pytest.mark.asyncio
async def test_the_stage_carries_the_full_size_of_a_raw_the_preview_served(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    staged = await _stage(monkeypatch, DecodeInput(b'jpeg', 'served', PREVIEW, FULL))

    assert (staged.frame.width, staged.frame.height) == PREVIEW
    assert staged.frame.full_size == FULL


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'decoded',
    [
        DecodeInput(RAW, 'preview_small', (1920, 1440), FULL),
        DecodeInput(RAW, 'no_embedded_jpeg'),
        DecodeInput(RAW),
        DecodeInput(b'jpeg', 'served', PREVIEW, None),
    ],
    ids=['full_decode', 'no_preview', 'not_a_raw', 'libraw_cannot_read'],
)
async def test_the_stage_of_any_other_decode_keeps_the_size_the_engine_answered(
    monkeypatch: pytest.MonkeyPatch, decoded: DecodeInput
) -> None:
    staged = await _stage(monkeypatch, decoded)

    assert staged.frame.full_size is None
    assert staged.frame.photo_size == PREVIEW
