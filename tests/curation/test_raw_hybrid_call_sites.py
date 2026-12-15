"""The call sites that ask for a bigger picture than a camera RAW's embedded JPEG holds send the RAW (plan 08
section 4.7): editor zoom and the share's full picture (``whole_frame_store_key``), print cuts and export cuts
(``crop_store_keys``). Each reaches the engine through ``derived_files._render``, which hands its cuts to
``call_engine``; a recording engine and a front with an X-H2 sized preview (4,416 px of 7,752) show what it got."""

from __future__ import annotations

import struct
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest

from src.clients import frame_engine, photo_path
from src.clients.photo_path_answers import RawPreview
from src.domain import frame_engine_outputs as engine_out
from src.domain.content_ref import ContentRef, PhotoFile
from src.domain.derived_keys import MAX_CUT_MAX_SIDE
from src.services import engine_inference
from src.services.curation import derived_files, ingest_gpu_decode, raw_preview
from src.services.curation.derived_files import CropCut, DerivedPhoto


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

RAW = PhotoFile('source/source_root/shots/DSCF0001.RAF', ContentRef(20, '1' * 32, 'ab' * 32))
PHOTO = DerivedPhoto('a' * 32, '/data/source/shots/DSCF0001.RAF', RAW.key, RAW.content)
SOF = b'\xff\xc0' + struct.pack('>HBHHB', 11, 8, 2944, 4416, 1) + b'\x01\x11\x00'
PREVIEW = b'\xff\xd8' + SOF + b'\xff\xd9'
WHOLE = (0.0, 0.0, 1.0, 1.0)
THE_PREVIEW_KEY = 'store/projects/12/derived/raw_previews/ab/x.jpg'


class _Front:
    async def raw_preview(self, _project: int, _keys: list[str]) -> list[RawPreview]:
        return [RawPreview(THE_PREVIEW_KEY, len(PREVIEW), created=False, full_size=(7752, 5178))]


class _Answer:
    status = 'ok'
    branches: dict[str, Any] = {}
    decode_route = 'cpu_raw'

    def __init__(self, names: list[bytes]) -> None:
        self.outputs = {engine_out.DERIVED_NAMES: names}


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The photos the engine was handed, in order (the preview's bytes, or the RAW file)."""
    seen: list[Any] = []

    async def process(
        _pool: Any, photo: Any, _plan: Any, _boxes: Any, derived: Any = None, **_k: Any
    ) -> Any:
        seen.append(photo)
        return _Answer(
            [c.name.encode() for c in derived.cuts]
            + [
                derived_files.derived_keys.rendition_file_name(r).encode()
                for r in derived.renditions
            ]
        )

    @asynccontextmanager
    async def pool() -> AsyncIterator[object]:
        yield object()

    async def source(_photo: DerivedPhoto) -> PhotoFile:
        return RAW

    async def nothing_is_stored(keys: Any) -> list[int]:
        return list(range(len(keys)))

    monkeypatch.setattr(frame_engine, 'process', process)
    monkeypatch.setattr(derived_files, '_engine_pool', pool)
    monkeypatch.setattr(derived_files, '_source_file', source)
    monkeypatch.setattr(derived_files, '_missing', nothing_is_stored)
    monkeypatch.setattr(raw_preview, 'current_project_key', lambda: 12)
    monkeypatch.setattr(derived_files, 'current_project_key', lambda: 12)
    monkeypatch.setattr(raw_preview, '_read', lambda _key: PREVIEW)
    monkeypatch.setattr(photo_path, 'get_photo_path_client', lambda: _Front())

    async def fit(plan: Any) -> Any:
        return plan

    monkeypatch.setattr(ingest_gpu_decode, 'fit_batches', fit)
    monkeypatch.setattr(engine_inference, 'plan_models', lambda _plan: ())
    return seen


@pytest.mark.asyncio
async def test_editor_zoom_and_the_share_full_picture_at_8192_pixels_send_the_raw(
    engine: list[Any],
) -> None:
    await derived_files.whole_frame_store_key(PHOTO, MAX_CUT_MAX_SIDE)

    assert engine == [RAW]


@pytest.mark.asyncio
async def test_editor_zoom_levels_the_preview_holds_are_served_from_the_preview(
    engine: list[Any],
) -> None:
    await derived_files.whole_frame_store_key(PHOTO, 2048)
    await derived_files.whole_frame_store_key(PHOTO, 4096)

    assert engine == [PREVIEW, PREVIEW]


@pytest.mark.asyncio
async def test_a_thumbnail_rendition_is_served_from_the_preview(engine: list[Any]) -> None:
    await derived_files.rendition_store_key(PHOTO, 720)

    assert engine == [PREVIEW]


@pytest.mark.asyncio
async def test_a_print_or_export_cut_wider_than_the_preview_sends_the_raw(
    engine: list[Any],
) -> None:
    await derived_files.crop_store_keys(PHOTO, [CropCut((0.0, 0.0, 0.9, 0.9), max_side=5000)])
    await derived_files.crop_store_keys(PHOTO, [CropCut(WHOLE)])  # source size

    assert engine == [RAW, RAW]


@pytest.mark.asyncio
async def test_a_cut_the_preview_holds_is_served_from_the_preview(engine: list[Any]) -> None:
    await derived_files.crop_store_keys(PHOTO, [CropCut((0.0, 0.0, 0.5, 0.5), max_side=1000)])

    assert engine == [PREVIEW]
