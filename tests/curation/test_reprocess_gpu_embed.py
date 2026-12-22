"""The embed pass on the engine (#259): every photo is sent to the frame engine with its stored
boxes (protocol version 1, the ``boxes`` input), whatever its size, and never decoded in the API.
A photo the engine cannot read is one missing photo; an engine that cannot take the call refuses
(``engine_unavailable``). No GPU here: a fake pool on the engine's address answers through the
real client."""

from __future__ import annotations

import asyncio
import json
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import grpc
import numpy as np
import pytest
from prometheus_client import REGISTRY
from tritonclient.utils import InferenceServerException

from curation.reprocess_fixtures import (
    FakeModelServer,
    box,
    item,
    jpeg_bytes,
    make_service,
    servable_root,
)
from src.clients import frame_engine
from src.clients.photo_path_keys import file_key, key_path
from src.core.exceptions import EngineUnavailableError
from src.domain import frame_engine_wire as wire
from src.domain.content_ref import ContentRef
from src.services.curation import ingest_gpu_decode, reprocess_images
from src.services.curation.reprocess_embed import EmbedTarget, reembed_items
from src.services.curation.reprocess_embed_spec import EmbedSpec
from src.services.curation.reprocess_gpu_embed import gpu_embed_route
from src.services.curation.reprocess_images import process_images
from tests._engine_fake import HoldsEveryModel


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


class GpuModelServer(FakeModelServer):
    """The frame engine with the PE encoder and the detector loaded (the models the engine calls)."""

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
def _fake_embed_engine() -> None:
    """These tests send the real engine call to a fake server: the shared fake route is off."""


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
) -> tuple[Any, bytes, EmbedTarget]:
    servable_root(front.root, monkeypatch)
    data = jpeg_bytes((400, 300), seed=11)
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
    service = make_service(GpuModelServer())
    service.frame_engine = engine
    target = EmbedTarget(image_id='img-1', storage_key=file_key(str(path)), items=[('c0', doc)])
    return service, data, target


@pytest.mark.asyncio
async def test_a_small_photo_is_embedded_from_the_gpu_decode_with_its_stored_boxes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: PhotoFront, written_vectors: Any
) -> None:
    model_server = Engine()
    service, data, target = _world(tmp_path, monkeypatch, model_server, photo_front)
    before = _sample('gpu')
    counts = await reembed_items(await gpu_embed_route(service), [target])

    [call] = model_server.streams
    # the engine is given the file's key, size and imohash, never the bytes
    assert call['source'] == {
        'imohash': ContentRef.of_bytes(data).imohash,
        'key': 'source/source_root/a.jpg',
        'size': len(data),
    }
    assert photo_front.calls == [('fingerprint', ['source/source_root/a.jpg'])]
    assert call['dtype'] == 'FP64'  # the stored floats exactly, so the rectangle is the stored one
    assert call['names'] == ['boxes', 'plan', 'source']
    assert call['plan'].branches == ('embed_frame', 'embed_crops')
    assert call['plan'].crops == 'none'
    assert call['plan'].embed == wire.EmbedSpec('pe_image_encoder', 336)
    assert call['plan'].crop_embed == wire.CropEmbedSpec('pe_crop_encoder', 224, 32)
    # The crop box, then the embeddable region boxes; a region box equal to the crop box is
    # sent once and the rejected box not at all.
    np.testing.assert_array_equal(call['boxes'], np.array([CROP_BOX, REGION_BOX], np.float64))

    assert written_vectors.crops['c0'] == pytest.approx(_unit([1.0, 0.0, 0.0]))
    vectors = written_vectors.boxes['c0']
    assert vectors['b1'] == pytest.approx(_unit([1.0, 1.0, 0.0]))
    assert vectors['b2'] == pytest.approx(_unit([1.0, 0.0, 0.0]))
    assert set(vectors) == {'b1', 'b2'}
    assert written_vectors.frames['img-1'] == pytest.approx([0.0, 0.0, 1.0])
    assert counts['crop_written'] == 1
    assert counts['frame_written'] == 1
    assert counts['region_written'] == 2
    assert _sample('gpu') == before + 1


@pytest.mark.parametrize('status', ['progressive', 'over_budget', 'corrupt'])
@pytest.mark.asyncio
async def test_a_photo_the_engine_cannot_read_is_one_missing_photo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    photo_front: PhotoFront,
    status: str,
    written_vectors: Any,
) -> None:
    model_server = Engine(status=status)
    service, _data, target = _world(tmp_path, monkeypatch, model_server, photo_front)
    counts = await reembed_items(await gpu_embed_route(service), [target])
    assert len(model_server.streams) == 1
    assert counts['missing_image'] == 1
    assert (counts['crop_written'], counts['frame_written'], counts['region_written']) == (0, 0, 0)
    assert written_vectors.crops == {}


@pytest.mark.asyncio
async def test_an_engine_out_of_gpu_memory_refuses_the_pass_it_is_not_a_missing_photo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: PhotoFront
) -> None:
    service, _data, target = _world(tmp_path, monkeypatch, Engine(status='gpu_memory'), photo_front)
    with pytest.raises(EngineUnavailableError, match='gpu_memory'):
        await reembed_items(await gpu_embed_route(service), [target])


@pytest.mark.parametrize(
    'fail',
    [
        RuntimeError('stream closed'),
        InferenceServerException(msg='overload', status=str(grpc.StatusCode.RESOURCE_EXHAUSTED)),
    ],
)
@pytest.mark.asyncio
async def test_an_engine_that_cannot_take_the_call_refuses_the_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    photo_front: PhotoFront,
    fail: Exception,
    written_vectors: Any,
) -> None:
    async def tick(_s: float) -> None:
        await asyncio.sleep(0.01)

    # an overload is retried until the photo's deadline (a few tries here), then refused
    monkeypatch.setattr(frame_engine, 'DEADLINE_SECONDS', 0.05)
    monkeypatch.setattr(frame_engine, 'RETRY_SLEEP', tick)
    monkeypatch.setattr('src.clients.engine_control.EngineControl', HoldsEveryModel)
    model_server = Engine()
    model_server.fail = fail
    service, _data, target = _world(tmp_path, monkeypatch, model_server, photo_front)
    with pytest.raises(EngineUnavailableError):
        await reembed_items(await gpu_embed_route(service), [target])
    assert written_vectors.crops == {}


@pytest.mark.asyncio
async def test_an_answer_with_the_wrong_row_count_is_refused_not_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: PhotoFront, written_vectors: Any
) -> None:
    model_server = Engine()
    model_server.rows_short = True
    service, _data, target = _world(tmp_path, monkeypatch, model_server, photo_front)
    with pytest.raises(ValueError, match='embeddings for 2 boxes'):
        await reembed_items(await gpu_embed_route(service), [target])
    assert written_vectors.crops == {}


@pytest.mark.asyncio
async def test_an_engine_that_is_not_ready_gives_no_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: PhotoFront
) -> None:
    model_server = Engine()
    service, _data, _target = _world(tmp_path, monkeypatch, model_server, photo_front)
    model_server.ready = False
    with pytest.raises(EngineUnavailableError, match='not ready'):
        await gpu_embed_route(service)


@pytest.mark.asyncio
async def test_a_service_without_an_engine_client_gives_no_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: PhotoFront
) -> None:
    service, _data, _target = _world(tmp_path, monkeypatch, Engine(), photo_front)
    service.frame_engine = None
    with pytest.raises(EngineUnavailableError, match='not configured'):
        await gpu_embed_route(service)


@pytest.mark.asyncio
async def test_the_reprocess_embed_scope_takes_the_gpu_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: PhotoFront, written_vectors: Any
) -> None:
    model_server = Engine()
    service, _data, target = _world(tmp_path, monkeypatch, model_server, photo_front)

    async def photos(ids: list[str]) -> list[Any]:
        return [SimpleNamespace(image_id=i, photo_key=1) for i in ids]

    async def targets(_photos: Any, _spec: Any) -> list[Any]:
        return [target]

    monkeypatch.setattr(reprocess_images, 'photos_for_image_ids', photos)
    monkeypatch.setattr(reprocess_images, 'embed_targets', targets)
    [res], cancelled = await process_images(
        service,
        scopes=['embed'],
        image_ids=['img-1'],
        embed=EmbedSpec(parts=['crop', 'frame', 'region']),
    )
    assert not cancelled
    assert (res.queued, res.failed) == (1, 0)
    assert len(model_server.streams) == 1
    assert written_vectors.crops['c0'] == pytest.approx(_unit([1.0, 0.0, 0.0]))


@pytest.mark.asyncio
async def test_only_the_parts_asked_for_are_sent_and_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: PhotoFront, written_vectors: Any
) -> None:
    model_server = Engine()
    service, _data, target = _world(tmp_path, monkeypatch, model_server, photo_front)
    counts = await reembed_items(
        await gpu_embed_route(service), [target], parts=frozenset({'region'})
    )
    [call] = model_server.streams
    np.testing.assert_array_equal(call['boxes'], np.array([REGION_BOX, CROP_BOX], np.float64))
    assert (counts['crop_written'], counts['frame_written'], counts['region_written']) == (0, 0, 2)
    assert (written_vectors.crops, written_vectors.frames) == ({}, {})


@pytest.mark.asyncio
async def test_a_photo_whose_file_is_gone_is_one_missing_photo_and_no_engine_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, photo_front: PhotoFront
) -> None:
    model_server = Engine()
    service, _data, target = _world(tmp_path, monkeypatch, model_server, photo_front)
    key_path(target.storage_key).unlink()
    counts = await reembed_items(await gpu_embed_route(service), [target])
    assert counts['missing_image'] == 1
    assert (counts['crop_written'], counts['frame_written'], counts['region_written']) == (0, 0, 0)
    assert model_server.streams == []
