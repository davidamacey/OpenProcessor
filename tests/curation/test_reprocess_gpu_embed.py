"""The embed pass on the GPU decode (#259): every photo is sent to the frame engine with its
stored boxes (protocol version 1, the ``boxes`` input), whatever its size, and never decoded in
the API; every photo the engine declines takes the CPU path as before. No GPU here: a fake pool on the engine's address answers through the real client."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any

import grpc
import numpy as np
import pytest
from prometheus_client import REGISTRY
from tritonclient.utils import InferenceServerException

from curation.reprocess_fixtures import (
    F,
    FakePE,
    FakeTriton,
    box,
    docs,
    images_index,
    item,
    jpeg_bytes,
    make_fake,
    make_service,
    servable_root,
)
from src.clients import frame_engine
from src.config.curation import CurationConfig
from src.domain import frame_engine_wire as wire
from src.domain.content_ref import ContentRef
from src.services.curation import ingest_gpu_decode, reprocess_embed
from src.services.curation.reprocess_embed import EmbedTarget, reembed_items
from src.services.curation.reprocess_embed_spec import EmbedSpec
from src.services.curation.reprocess_gpu_embed import gpu_embed_route
from src.services.curation.reprocess_images import process_images


if TYPE_CHECKING:
    from _content_fake import PhotoFront

CROP_BOX = (0.1, 0.1, 0.6, 0.6)
REGION_BOX = (0.2, 0.2, 0.4, 0.3)


class _Result:
    def __init__(self, outputs: dict[str, np.ndarray]) -> None:
        self.outputs = outputs

    def as_numpy(self, name: str) -> np.ndarray | None:
        return self.outputs.get(name)


def _text(value: str) -> np.ndarray:
    return np.array([value.encode()], dtype=np.object_)


class GpuTriton(FakeTriton):
    """Triton with the PE encoder and the detector loaded (the models the engine calls)."""

    def __init__(self) -> None:
        super().__init__([])

    async def is_model_ready(self, _model: str) -> bool:
        return True


class Engine:
    """The frame engine in stored-box mode: one row per box sent, row ``k`` is ``[1, k, 0]``."""

    def __init__(self, *, status: str = 'ok') -> None:
        self.status = status
        self.streams: list[dict[str, Any]] = []
        self.fail: Exception | None = None
        self.rows_short = False
        self.ready = True

    async def probe_model_ready(self, model: str, **_k: Any) -> bool:
        return model == wire.MODEL_NAME and self.ready

    async def infer(self, model: str, inputs: list, outputs: list, **_k: Any) -> _Result:
        assert model == wire.MODEL_NAME
        by_name = {i.name(): i for i in inputs}
        raw = by_name['source']._raw_content
        (n_bytes,) = struct.unpack_from('<I', raw)
        plan_raw = by_name['plan']._raw_content
        (n_plan,) = struct.unpack_from('<I', plan_raw)
        boxes = np.frombuffer(by_name['boxes']._raw_content, np.float64).reshape(-1, 4)
        plan = wire.parse_plan(plan_raw[4 : 4 + n_plan], has_boxes=True)
        self.streams.append(
            {
                'source': json.loads(bytes(raw[4 : 4 + n_bytes])),
                'boxes': boxes,
                'dtype': by_name['boxes'].datatype(),
                'names': sorted(by_name),
                'plan': plan,
            }
        )
        if self.fail is not None:
            raise self.fail
        if self.status != 'ok':
            failed = {b: {'status': 'error', 'reason': 'image_failed'} for b in plan.branches}
            return _Result(
                {
                    'status': _text(self.status),
                    'decode_route': _text('none'),
                    'branch_status': _text(json.dumps(failed)),
                }
            )
        n = boxes.shape[0] - (1 if self.rows_short else 0)
        rows = np.array([[1.0, float(k), 0.0] for k in range(n)], np.float32).reshape(-1, 3)
        return _Result(
            {
                'status': _text('ok'),
                'decode_route': _text('gpu'),
                'branch_status': _text(json.dumps({b: {'status': 'ok'} for b in plan.branches})),
                'size': np.array([400, 300], np.int32),
                'whole_embedding': np.array([0.0, 0.0, 2.0], np.float32),
                'crop_embeddings': rows,
                'crop_embedded': np.ones(n, np.bool_),
            }
        )


def _unit(v: list[float]) -> list[float]:
    a = np.asarray(v, np.float64)
    return list(a / np.linalg.norm(a))


@pytest.fixture(autouse=True)
def _fresh_ready_cache() -> Any:
    ingest_gpu_decode._READY.clear()
    yield
    ingest_gpu_decode._READY.clear()


def _sample(route: str) -> float:
    return (
        REGISTRY.get_sample_value('op_decode_route_total', {'route': route, 'path': 'reprocess'})
        or 0.0
    )


def _world(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    engine: Engine,
    front: PhotoFront,
    *,
    gpu_decode: bool = True,
) -> tuple[Any, FakePE, Any, bytes, EmbedTarget]:
    servable_root(tmp_path, monkeypatch)
    data = jpeg_bytes((400, 300), seed=11)  # 0.12 MP: no size gate sends it to the CPU
    path = Path(front.put('a.jpg', data))
    doc = item(
        'c0',
        image_path=str(path),
        bbox_norm=CROP_BOX,
        boxes=(
            box('b1', state='accepted', bbox=REGION_BOX, reason=None),
            box('b2', state='accepted', bbox=CROP_BOX, reason=None),  # same box as the crop
            box('b3', state='rejected', bbox=(0.5, 0.5, 0.7, 0.7)),  # never embedded
        ),
    )
    fake = make_fake([doc], [{'image_id': 'img-1', 'image_path': str(path)}])
    pe = FakePE()
    service = make_service(fake, GpuTriton(), pe)
    service.frame_engine = engine
    service.config = dataclasses.replace(CurationConfig(), ingest_gpu_decode=gpu_decode)
    target = EmbedTarget(image_id='img-1', image_path=str(path), items=[('c0', doc)])
    return fake, pe, service, data, target


@pytest.mark.asyncio
async def test_a_small_photo_is_embedded_from_the_gpu_decode_with_its_stored_boxes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: PhotoFront
) -> None:
    triton = Engine()
    fake, pe, service, data, target = _world(tmp_path, monkeypatch, triton, photo_front)

    def no_cpu_decode(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError('the photo was decoded in the API')

    monkeypatch.setattr(reprocess_embed, '_decode_image', no_cpu_decode)
    before = _sample('gpu')
    route = await gpu_embed_route(service)
    assert route is not None
    counts = await reembed_items(fake, pe, [target], gpu=route)

    [call] = triton.streams
    # the engine is given the file's key, size and imohash, never the bytes
    assert call['source'] == {
        'imohash': ContentRef.of_bytes(data).imohash,
        'key': 'source/source_root/a.jpg',
        'size': len(data),
    }
    assert photo_front.calls == [('fingerprint', ['source/source_root/a.jpg'])]
    assert call['dtype'] == 'FP64'  # the stored floats exactly, so the rectangle is the CPU's
    assert call['names'] == ['boxes', 'plan', 'source']
    assert call['plan'].branches == ('embed_frame', 'embed_crops')
    assert call['plan'].crops == 'none'
    assert call['plan'].embed == wire.EmbedSpec('pe_image_encoder', 336)
    assert call['plan'].crop_embed == wire.CropEmbedSpec('pe_crop_encoder', 224, 32)
    # The crop box, then the embeddable region boxes; a region box equal to the crop box is
    # sent once and the rejected box not at all.
    np.testing.assert_array_equal(call['boxes'], np.array([CROP_BOX, REGION_BOX], np.float64))
    assert (pe.crop_calls, pe.frame_calls) == (0, 0)

    stored = docs(fake)['c0']
    assert stored['pe_embedding'] == pytest.approx(_unit([1.0, 0.0, 0.0]))
    assert stored['embedding_state'] == 'embedded'
    vectors = {e['box_id']: e['embedding'] for e in stored[F.box_embeddings]}
    assert vectors['b1'] == pytest.approx(_unit([1.0, 1.0, 0.0]))
    assert vectors['b2'] == pytest.approx(_unit([1.0, 0.0, 0.0]))
    assert set(vectors) == {'b1', 'b2'}
    assert fake.docs(images_index())['img-1']['pe_embedding'] == pytest.approx([0.0, 0.0, 1.0])
    assert counts['crop_written'] == 1
    assert counts['frame_written'] == 1
    assert counts['region_written'] == 2
    assert _sample('gpu') == before + 1


@pytest.mark.parametrize(
    ('status', 'fail', 'short', 'route'),
    [
        ('progressive', None, False, 'cpu_progressive'),
        ('gpu_memory', None, False, 'cpu_gpu_memory'),
        ('over_budget', None, False, 'cpu_over_budget'),
        ('ok', RuntimeError('stream closed'), False, 'cpu_call_failed'),
        (
            'ok',
            InferenceServerException(
                msg='overload', status=str(grpc.StatusCode.RESOURCE_EXHAUSTED)
            ),
            False,
            'cpu_gpu_memory',
        ),
        ('ok', None, True, 'cpu_box_count'),
    ],
)
@pytest.mark.asyncio
async def test_a_photo_the_gpu_decode_declines_falls_back_to_the_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    photo_front: PhotoFront,
    status: str,
    fail: Exception | None,
    short: bool,
    route: str,
) -> None:
    async def tick(_s: float) -> None:
        await asyncio.sleep(0.01)

    # an overload is retried until the photo's deadline (a few tries here), then the CPU path
    monkeypatch.setattr(frame_engine, 'DEADLINE_SECONDS', 0.05)
    monkeypatch.setattr(frame_engine, 'RETRY_SLEEP', tick)
    triton = Engine(status=status)
    triton.fail = fail
    triton.rows_short = short
    fake, pe, service, _data, target = _world(tmp_path, monkeypatch, triton, photo_front)
    before = _sample(route)
    counts = await reembed_items(fake, pe, [target], gpu=await gpu_embed_route(service))
    overloaded = fail is not None and route == 'cpu_gpu_memory'
    assert len(triton.streams) >= 1 if overloaded else len(triton.streams) == 1
    assert (pe.crop_calls, pe.frame_calls) == (3, 1)
    assert docs(fake)['c0']['pe_embedding'] == pytest.approx([0.0, 0.0, 1.0])
    assert counts['crop_written'] == 1
    assert counts['region_written'] == 2
    assert _sample(route) == before + 1


@pytest.mark.asyncio
async def test_an_engine_that_is_not_ready_gives_no_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: PhotoFront
) -> None:
    triton = Engine()
    _fake, _pe, service, _data, _target = _world(tmp_path, monkeypatch, triton, photo_front)
    triton.ready = False
    assert await gpu_embed_route(service) is None


@pytest.mark.asyncio
async def test_gpu_decode_off_gives_no_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: PhotoFront
) -> None:
    triton = Engine()
    _fake, _pe, service, _data, _target = _world(
        tmp_path, monkeypatch, triton, photo_front, gpu_decode=False
    )
    assert await gpu_embed_route(service) is None


@pytest.mark.asyncio
async def test_the_reprocess_embed_scope_takes_the_gpu_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: PhotoFront
) -> None:
    triton = Engine()
    fake, pe, service, _data, _target = _world(tmp_path, monkeypatch, triton, photo_front)
    [res], cancelled = await process_images(
        fake,
        service,
        scopes=['embed'],
        image_ids=['img-1'],
        embed=EmbedSpec(parts=['crop', 'frame', 'region']),
    )
    assert not cancelled
    assert (res.queued, res.failed) == (1, 0)
    assert len(triton.streams) == 1
    assert (pe.crop_calls, pe.frame_calls) == (0, 0)
    assert docs(fake)['c0']['pe_embedding'] == pytest.approx(_unit([1.0, 0.0, 0.0]))


@pytest.mark.asyncio
async def test_only_the_parts_asked_for_are_sent_and_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: PhotoFront
) -> None:
    triton = Engine()
    fake, pe, service, _data, target = _world(tmp_path, monkeypatch, triton, photo_front)
    counts = await reembed_items(
        fake, pe, [target], parts=frozenset({'region'}), gpu=await gpu_embed_route(service)
    )
    [call] = triton.streams
    np.testing.assert_array_equal(call['boxes'], np.array([REGION_BOX, CROP_BOX], np.float64))
    assert (counts['crop_written'], counts['frame_written'], counts['region_written']) == (0, 0, 2)
    assert 'pe_embedding' not in fake.docs(images_index())['img-1']


@pytest.mark.asyncio
async def test_a_photo_whose_file_is_gone_is_one_missing_photo_and_no_engine_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: PhotoFront
) -> None:
    triton = Engine()
    fake, pe, service, _data, target = _world(tmp_path, monkeypatch, triton, photo_front)
    Path(target.image_path).unlink()
    counts = await reembed_items(fake, pe, [target], gpu=await gpu_embed_route(service))
    assert counts['missing_image'] == 1
    assert (counts['crop_written'], counts['frame_written'], counts['region_written']) == (0, 0, 0)
    assert triton.streams == []
    assert (pe.crop_calls, pe.frame_calls) == (0, 0)
