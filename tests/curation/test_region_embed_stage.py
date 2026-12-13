"""The region-embedding stage: the frame engine embeds each accepted box of a photo (lane D4a)."""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pytest
from _image_helpers import make_jpeg as _make_jpeg

import scripts.curation.worker.region_embed_stage as stage
from scripts.curation.worker.state import _ItemTask
from src.domain import frame_engine_outputs as engine_out
from src.domain.region_boxes import RegionBox


def _box(box_id: str, state: str = 'accepted', x: float = 0.1) -> RegionBox:
    return RegionBox(box_id=box_id, bbox_norm=(x, 0.1, x + 0.2, 0.4), state=state)


def _make_task(
    *,
    crop_id: str = 'crop-1',
    boxes: list[RegionBox] | None = None,
    crop_jpeg: bytes | None = None,
    storage_key: str = 'source/photos/a.jpg',
) -> _ItemTask:
    t = _ItemTask(
        crop_id=crop_id,
        storage_key=storage_key,
        item_bbox_norm=(0.0, 0.0, 1.0, 1.0),
        region_status='pending',
        class_name='',
        crop_jpeg=crop_jpeg if crop_jpeg is not None else _make_jpeg(),
    )
    t.pending_boxes = boxes
    return t


class _FakeEngine:
    """``call_frame_engine`` replaced: one row per box, its first value the box's left edge."""

    def __init__(self, *, fail_paths: tuple[str, ...] = (), answer: str | None = None) -> None:
        self.calls: list[tuple[Any, Any, np.ndarray]] = []
        self.fail_paths = fail_paths
        self.answer = answer

    async def __call__(
        self, pool: Any, photo: Any, plan: Any, boxes: np.ndarray, *, caller: str
    ) -> Any:
        self.calls.append((photo, plan, boxes))
        if photo in self.fail_paths:
            msg = 'the engine blew up'
            raise RuntimeError(msg)
        if self.answer is not None:
            return self.answer
        vectors = np.zeros((len(boxes), 4), np.float32)
        vectors[:, 0] = boxes[:, 0] + 1.0
        n = len(boxes)
        outputs = {
            engine_out.CROP_EMBEDDINGS: vectors,
            # the frame's row first, then one per box: 10 pixels, Laplacian sums giving variance 2.0
            engine_out.BLUR_SUMS: np.array([[100, 0, 500], *([[10, 10, 30]] * n)], np.int64),
            engine_out.BOX_EXPOSURE: np.array([[100, 0, 0], *([[10, 3, 1]] * n)], np.int64),
        }
        return type('Answer', (), {'outputs': outputs})()


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> _FakeEngine:
    fake = _FakeEngine()

    async def photo_file(path: str) -> str | None:
        return None if path.endswith('gone.jpg') else path

    monkeypatch.setattr(stage, 'call_frame_engine', fake)
    monkeypatch.setattr(stage, 'photo_file_for_key', photo_file)
    return fake


@pytest.mark.asyncio
async def test_every_accepted_box_gets_its_own_unit_norm_vector(engine: _FakeEngine) -> None:
    t = _make_task(boxes=[_box('b1', x=0.1), _box('b2', x=0.5)])
    await stage.embed_written_regions([t], object())
    assert set(t.box_vectors) == {'b1', 'b2'}
    assert all(np.isclose(np.linalg.norm(v), 1.0) for v in t.box_vectors.values())


@pytest.mark.asyncio
async def test_a_photo_is_one_engine_call_for_all_its_boxes_with_the_stored_rectangles(
    engine: _FakeEngine,
) -> None:
    first = _make_task(crop_id='c1', boxes=[_box('b1', x=0.1)])
    second = _make_task(crop_id='c2', boxes=[_box('b2', x=0.5)])
    other = _make_task(crop_id='c3', boxes=[_box('b3')], storage_key='source/photos/b.jpg')
    await stage.embed_written_regions([first, second, other], object())
    by_photo = {photo: rows for photo, _plan, rows in engine.calls}
    assert len(engine.calls) == 2
    assert by_photo['source/photos/a.jpg'].tolist() == [
        [0.1, 0.1, 0.30000000000000004, 0.4],
        [0.5, 0.1, 0.7, 0.4],
    ]
    assert engine.calls[0][1].branches == ('embed_crops',)


@pytest.mark.asyncio
async def test_only_accepted_boxes_are_embedded(engine: _FakeEngine) -> None:
    t = _make_task(
        boxes=[_box('ok'), _box('no', state='rejected'), _box('maybe', state='proposed')]
    )
    await stage.embed_written_regions([t], object())
    assert set(t.box_vectors) == {'ok'}
    assert engine.calls[0][2].shape == (1, 4)


@pytest.mark.asyncio
async def test_a_task_with_no_boxes_or_no_loaded_crop_makes_no_call(engine: _FakeEngine) -> None:
    await stage.embed_written_regions(
        [_make_task(boxes=None), _make_task(boxes=[_box('b')], crop_jpeg=b'')], object()
    )
    unloaded = _make_task(boxes=[_box('b')])
    unloaded.crop_jpeg = None
    await stage.embed_written_regions([unloaded], object())
    assert unloaded.box_vectors == {}
    assert len(engine.calls) == 1


@pytest.mark.asyncio
async def test_a_photo_the_front_cannot_read_leaves_its_boxes_without_a_vector(
    engine: _FakeEngine,
) -> None:
    t = _make_task(boxes=[_box('b1')], storage_key='source/photos/gone.jpg')
    await stage.embed_written_regions([t], object())
    assert t.box_vectors == {}
    assert engine.calls == []


@pytest.mark.asyncio
async def test_one_failing_photo_leaves_only_its_own_boxes_without_a_vector(
    engine: _FakeEngine,
) -> None:
    engine.fail_paths = ('source/photos/bad.jpg',)
    bad = _make_task(crop_id='c1', boxes=[_box('b1')], storage_key='source/photos/bad.jpg')
    good = _make_task(crop_id='c2', boxes=[_box('b2')], storage_key='source/photos/good.jpg')
    await stage.embed_written_regions([bad, good], object())
    assert bad.box_vectors == {}
    assert set(good.box_vectors) == {'b2'}


@pytest.mark.asyncio
async def test_an_engine_that_cannot_answer_leaves_the_boxes_without_a_vector(
    engine: _FakeEngine,
) -> None:
    engine.answer = 'corrupt'
    t = _make_task(boxes=[_box('b1')])
    await stage.embed_written_regions([t], object())
    assert t.box_vectors == {}


@pytest.mark.asyncio
async def test_an_answer_with_the_wrong_row_count_leaves_the_boxes_without_a_vector(
    engine: _FakeEngine,
) -> None:
    engine.answer = type(
        'A', (), {'outputs': {engine_out.CROP_EMBEDDINGS: np.ones((1, 4), np.float32)}}
    )()
    t = _make_task(boxes=[_box('b1'), _box('b2', x=0.5)])
    await stage.embed_written_regions([t], object())
    assert t.box_vectors == {}


@pytest.mark.asyncio
async def test_cancellation_is_not_swallowed(
    engine: _FakeEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def cancelled(*_a: Any, **_k: Any) -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr(stage, 'call_frame_engine', cancelled)
    with pytest.raises(asyncio.CancelledError):
        await stage.embed_written_regions([_make_task(boxes=[_box('b1')])], object())


@pytest.mark.asyncio
async def test_each_accepted_box_carries_its_sharpness_and_dark_and_bright_shares(
    engine: _FakeEngine,
) -> None:
    t = _make_task(boxes=[_box('b1', x=0.1), _box('b2', x=0.5)])
    await stage.embed_written_regions([t], object())
    assert set(t.box_quality) == {'b1', 'b2'}
    assert tuple(t.box_quality['b1']) == (2.0, 0.3, 0.1)


@pytest.mark.asyncio
async def test_a_box_the_engine_counted_no_pixel_in_has_no_measure(
    engine: _FakeEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def zero_row(pool: Any, photo: Any, plan: Any, boxes: np.ndarray, *, caller: str) -> Any:
        answer = await engine(pool, photo, plan, boxes, caller=caller)
        answer.outputs[engine_out.BOX_EXPOSURE][1] = [0, 0, 0]
        return answer

    monkeypatch.setattr(stage, 'call_frame_engine', zero_row)
    t = _make_task(boxes=[_box('b1', x=0.1), _box('b2', x=0.5)])
    await stage.embed_written_regions([t], object())
    assert set(t.box_quality) == {'b2'}
    assert set(t.box_vectors) == {'b1', 'b2'}


@pytest.mark.asyncio
async def test_an_answer_with_the_wrong_number_of_sums_rows_gives_no_vector_and_no_measure(
    engine: _FakeEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def short(pool: Any, photo: Any, plan: Any, boxes: np.ndarray, *, caller: str) -> Any:
        answer = await engine(pool, photo, plan, boxes, caller=caller)
        answer.outputs[engine_out.BOX_EXPOSURE] = answer.outputs[engine_out.BOX_EXPOSURE][:1]
        return answer

    monkeypatch.setattr(stage, 'call_frame_engine', short)
    t = _make_task(boxes=[_box('b1')])
    await stage.embed_written_regions([t], object())
    assert not t.box_quality
    assert not t.box_vectors
