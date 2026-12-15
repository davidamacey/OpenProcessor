"""The region stage's pictures are derived files of the stored photo (lane D4a)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from curation.derived_fakes import IMAGE_ID, JPEG, FakeDerivedEngine
from scripts.curation.worker import state as worker_state
from scripts.curation.worker.region_cuts import cuts_of
from src.clients.photo_path_keys import file_key
from src.config import DetectionProfile
from src.domain import derived_keys
from src.services.curation.derived_files import DerivedBusyError
from src.services.curation.ingest_gpu_decode import CALL_FAILED, EngineFailure
from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer
from src.services.detection.region_text_read import read_region_text
from tests._fake_args import fake_as


if TYPE_CHECKING:
    from pathlib import Path

ITEM = (0.2, 0.2, 0.6, 0.8)


def _task(photo_front: Any) -> worker_state._ItemTask:
    return worker_state._ItemTask(
        crop_id='crop-1',
        image_id=IMAGE_ID,
        storage_key=file_key(photo_front.put('a.jpg', b'photo bytes')),
        item_bbox_norm=ITEM,
        region_status='pending',
        class_name='audi',
    )


class _Ocr:
    """A text reader that keeps the bytes it is given."""

    def __init__(self) -> None:
        self.seen: list[bytes] = []

    async def read_region_lines(self, region_jpeg: bytes, *, min_height: int) -> list[Any]:
        self.seen.append(region_jpeg)
        return []


def _profile() -> Any:
    return DetectionProfile(name='test', text_crop_margin=0.0)


@pytest.mark.asyncio
async def test_the_item_crop_is_the_bytes_of_one_derived_file(
    derived_engine: FakeDerivedEngine, photo_front: Any
) -> None:
    task = _task(photo_front)
    assert await worker_state._crop_jpeg_for_task(task) == JPEG
    [call] = derived_engine.calls
    [cut] = call['derived'].cuts
    assert cut.box == ITEM
    assert call['derived'].image_id == IMAGE_ID


@pytest.mark.asyncio
async def test_an_item_without_the_photos_wire_id_is_unreadable(
    derived_engine: FakeDerivedEngine, photo_front: Any
) -> None:
    task = _task(photo_front)
    task.image_id = ''
    assert await worker_state._crop_jpeg_for_task(task) is None
    assert derived_engine.calls == []


@pytest.mark.asyncio
async def test_a_busy_engine_is_not_an_unreadable_crop(
    derived_engine: FakeDerivedEngine, photo_front: Any
) -> None:
    derived_engine.failure = EngineFailure(CALL_FAILED, 'down')
    with pytest.raises(DerivedBusyError):
        await worker_state._crop_jpeg_for_task(_task(photo_front))


@pytest.mark.asyncio
async def test_a_box_inside_an_object_is_one_cut_of_the_photo_in_the_photos_frame(
    derived_engine: FakeDerivedEngine, derived_store: Path, photo_front: Any
) -> None:
    task = _task(photo_front)
    ocr = _Ocr()
    await read_region_text(
        fake_as(PaddleOcrTextRecognizer, ocr), cuts_of(task), (0.25, 0.5, 0.75, 1.0), _profile()
    )
    [call] = derived_engine.calls
    [cut] = call['derived'].cuts
    assert cut.box == pytest.approx((0.3, 0.5, 0.5, 0.8))
    assert (cut.pad, cut.min_side, cut.max_side) == (0.0, 0, 0)
    assert ocr.seen == [JPEG]
    name = derived_keys.crop_name(cut.box)
    assert (derived_store / 'projects/12/derived/crops' / IMAGE_ID / name).read_bytes() == JPEG


@pytest.mark.asyncio
async def test_the_regions_of_one_object_are_one_engine_call(
    derived_engine: FakeDerivedEngine, photo_front: Any
) -> None:
    task = _task(photo_front)
    regions = [(0.0, 0.0, 0.5, 0.5), (0.5, 0.5, 1.0, 1.0), (0.0, 0.0, 0.5, 0.5)]
    cuts = cuts_of(task)
    await cuts.load(regions)
    await cuts.load(regions)
    assert len(derived_engine.calls) == 1
    assert len(derived_engine.calls[0]['derived'].cuts) == 2
    assert all(cuts.jpeg(r) == JPEG for r in regions)


@pytest.mark.asyncio
async def test_a_region_with_no_area_is_not_cut(
    derived_engine: FakeDerivedEngine, photo_front: Any
) -> None:
    cuts = cuts_of(_task(photo_front))
    await cuts.load([(0.4, 0.4, 0.4, 0.6)])
    assert derived_engine.calls == []
    assert cuts.jpeg((0.4, 0.4, 0.4, 0.6)) is None
