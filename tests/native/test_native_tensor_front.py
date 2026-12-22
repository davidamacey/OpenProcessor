"""The tensor ``ModelInfer`` of the engine's front (every model of the native families), on the wire.

The release binary runs ``--pipeline stub`` (no GPU, no model server), and ``tritonclient`` drives
it the way the API's text callers and the detector and face callers do (``src/clients/pe_text_backends.py``, ``src/clients/
model_client.py``): int64 token ids in the raw binary layout, float32 embeddings back. The stub
answers each row with ``(sum of the row's bytes + column) % 97 / 97``, so a changed or reordered
byte shows in the answer. The table, the messages and the order of the checks are
``tensor_models``, ``tensor_request_rules`` and ``tensor_check_order`` of
``contracts/json/frame_engine_v1.json``.

Run with ``pytest -m native tests/native``.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import pytest_asyncio
from tritonclient.grpc import InferenceServerClient, InferInput, InferRequestedOutput, aio
from tritonclient.utils import InferenceServerException

from src.clients.pe_text_backends import FrameEngineTextBackend, trim_text_tokens


if TYPE_CHECKING:
    from .conftest import StartEngine
    from .engines import RustEngine

pytestmark = [pytest.mark.native, pytest.mark.asyncio(loop_scope='function')]

CONTRACTS = Path(__file__).resolve().parents[2] / 'contracts' / 'json'
PROTOCOL = json.loads((CONTRACTS / 'frame_engine_v1.json').read_text(encoding='utf-8'))
MODELS = {m['name']: m for m in PROTOCOL['tensor_models']}
RULES = {r['id']: r['message'] for r in PROTOCOL['tensor_request_rules']}
PE = 'pe_text_encoder'
CLIP = 'mobileclip2_s2_text_encoder'
DETECTOR = 'yolov11_small_trt_end2end'
FACES = 'scrfd_10g_bnkps_uint8'
ARCFACE = 'arcface_w600k_r50_uint8'


def stub_embeddings(tokens: np.ndarray, width: int) -> np.ndarray:
    """What the stub answers for ``tokens``: row ``r``, column ``c`` is ``(sum + c) % 97 / 97``."""
    rows = []
    for row in tokens:
        seed = sum(row.astype('<i8').tobytes())
        rows.append([((seed + c) % 97) / 97 for c in range(width)])
    return np.asarray(rows, dtype=np.float32)


def ids(rows: int, width: int) -> np.ndarray:
    return (np.arange(rows * width, dtype=np.int64) * 7919 % 49407).reshape(rows, width)


def tokens_input(array: np.ndarray, datatype: str = 'INT64') -> InferInput:
    inp = InferInput('text_tokens', list(array.shape), datatype)
    inp.set_data_from_numpy(array)
    return inp


@pytest_asyncio.fixture
async def client(start: StartEngine) -> Any:
    engine = await start()
    opened = aio.InferenceServerClient(engine.target)
    opened.engine = engine
    yield opened
    await opened.close()


async def test_pe_tokens_round_trip_in_the_binary_layout(client: Any) -> None:
    tokens = ids(3, 9)
    result = await client.infer(PE, [tokens_input(tokens)])
    got = result.as_numpy('text_embeddings')
    assert got.dtype == np.float32
    assert got.shape == (3, 1024)
    np.testing.assert_array_equal(got, stub_embeddings(tokens, 1024))
    response = result.get_response()
    assert (response.model_name, response.model_version) == (PE, '1')


async def test_the_clip_tower_takes_77_tokens_and_the_outputs_filter_applies(client: Any) -> None:
    tokens = ids(2, 77)
    wanted = [InferRequestedOutput('text_embeddings')]
    result = await client.infer(CLIP, [tokens_input(tokens)], outputs=wanted, request_id='q-9')
    np.testing.assert_array_equal(result.as_numpy('text_embeddings'), stub_embeddings(tokens, 512))
    assert result.get_response().id == 'q-9'


async def test_the_api_text_backend_gets_its_embeddings_through_the_engine(client: Any) -> None:
    """``FrameEngineTextBackend.encode`` is the caller: it trims the padding, sends int64 ``[B, T]``."""
    padded = np.zeros((2, 32), dtype=np.int64)
    padded[0, :4] = [49406, 320, 1125, 49407]
    padded[1, :3] = [49406, 2368, 49407]
    sync = InferenceServerClient(client.engine.target)
    try:
        backend = FrameEngineTextBackend(lambda: sync)
        got = await asyncio.to_thread(backend.encode, trim_text_tokens(padded))
    finally:
        sync.close()
    assert got.shape == (2, 1024)
    np.testing.assert_array_equal(got, stub_embeddings(trim_text_tokens(padded), 1024))


@pytest.mark.parametrize(
    ('model', 'array', 'datatype', 'rule', 'fields'),
    [
        (CLIP, ids(1, 76), 'INT64', 'tensor_shape',
         {'name': 'text_tokens', 'model': CLIP, 'want': '[-1, 77]', 'got': '[1, 76]'}),
        (PE, ids(1, 5)[0], 'INT64', 'tensor_shape',
         {'name': 'text_tokens', 'model': PE, 'want': '[-1, -1]', 'got': '[5]'}),
        (PE, ids(1, 5).astype(np.int32), 'INT32', 'tensor_datatype',
         {'name': 'text_tokens', 'want': 'INT64', 'got': 'INT32'}),
        (PE, ids(MODELS[PE]['max_batch_size'] + 1, 2), 'INT64', 'tensor_batch_size',
         {'model': PE, 'max': str(MODELS[PE]['max_batch_size'])}),
    ],
)  # fmt: skip
async def test_a_wrong_tensor_is_invalid_argument_with_the_contracts_text(
    client: Any, model: str, array: np.ndarray, datatype: str, rule: str, fields: dict[str, str]
) -> None:
    with pytest.raises(InferenceServerException) as err:
        await client.infer(model, [tokens_input(array, datatype)])
    assert str(err.value.status()) == 'StatusCode.INVALID_ARGUMENT'
    assert err.value.message() == RULES[rule].format(**fields)


async def test_an_unknown_model_is_not_found_and_an_unknown_input_is_not_a_tower_input(
    client: Any,
) -> None:
    with pytest.raises(InferenceServerException) as err:
        await client.infer('no_such_tower', [tokens_input(ids(1, 5))])
    assert str(err.value.status()) == 'StatusCode.NOT_FOUND'
    stray = InferInput('ids', [1, 5], 'INT64')
    stray.set_data_from_numpy(ids(1, 5))
    with pytest.raises(InferenceServerException) as err:
        await client.infer(PE, [stray])
    assert err.value.message() == RULES['tensor_unknown_input'].format(name='ids', model=PE)


async def test_metadata_and_readiness_are_the_tables_with_the_batch_dimension_first(
    client: Any,
) -> None:
    for name, model in MODELS.items():
        meta = await client.get_model_metadata(name, as_json=True)
        assert meta['name'] == name
        assert meta['platform'] == PROTOCOL['model']['platform']
        for side, key in (('inputs', 'inputs'), ('outputs', 'outputs')):
            assert [
                (t['name'], t['datatype'], [int(d) for d in t['shape']]) for t in meta[side]
            ] == [(t['name'], t['datatype'], [-1, *t['shape']]) for t in model[key]]
        assert await client.is_model_ready(name)
        assert await client.is_model_ready(name, '1')
        assert not await client.is_model_ready(name, '2')


async def test_a_wrong_request_is_refused_before_readiness_and_a_ready_one_waits_for_it(
    client: Any,
) -> None:
    engine: RustEngine = client.engine
    await engine.set_ready(False)
    assert not await client.is_model_ready(PE)
    with pytest.raises(InferenceServerException) as err:
        await client.infer(PE, [tokens_input(ids(1, 5).astype(np.int32), 'INT32')])
    assert str(err.value.status()) == 'StatusCode.INVALID_ARGUMENT'
    with pytest.raises(InferenceServerException) as err:
        await client.infer(PE, [tokens_input(ids(1, 5))])
    assert str(err.value.status()) == 'StatusCode.UNAVAILABLE'
    assert err.value.message() == f"model '{PE}' is not ready"
    await engine.set_ready(True)
    assert await client.is_model_ready(PE)


def planes(rows: int, height: int, width: int) -> np.ndarray:
    """Planar uint8 images ``[rows, 3, height, width]`` that differ from row to row."""
    flat = (np.arange(rows * 3 * height * width, dtype=np.int64) * 31 + 7) % 251
    return flat.astype(np.uint8).reshape(rows, 3, height, width)


def stub_rows(batch: np.ndarray, width: int) -> np.ndarray:
    """What the stub answers for uint8 rows: the byte sum of each row seeds the same series."""
    seeds = batch.reshape(len(batch), -1).sum(axis=1, dtype=np.int64)
    return np.asarray(
        [[((int(seed) + c) % 97) / 97 for c in range(width)] for seed in seeds], dtype=np.float32
    )


async def test_a_detector_takes_uint8_planes_and_answers_its_300_padded_rows(client: Any) -> None:
    """What ``frame_engine_trt`` and the incumbent comparison send: ``images`` UINT8, ``output0`` back."""
    images = planes(2, 640, 640)
    inp = InferInput('images', list(images.shape), 'UINT8')
    inp.set_data_from_numpy(images)
    result = await client.infer(DETECTOR, [inp])
    got = result.as_numpy('output0')
    assert (got.dtype, got.shape) == (np.float32, (2, 300, 6))
    expected = stub_rows(images, 300 * 6).reshape(2, 300, 6)
    np.testing.assert_array_equal(got, expected)
    assert await client.is_model_ready(DETECTOR)


async def test_a_face_call_gets_the_scrfd_heads_and_the_arcface_embeddings(client: Any) -> None:
    images = planes(1, 640, 640)
    inp = InferInput('images', list(images.shape), 'UINT8')
    inp.set_data_from_numpy(images)
    wanted = [InferRequestedOutput('kps_8'), InferRequestedOutput('score_32')]
    heads = await client.infer(FACES, [inp], outputs=wanted)
    assert heads.as_numpy('kps_8').shape == (1, 12800, 10)
    assert heads.as_numpy('score_32').shape == (1, 800, 1)
    assert [o.name for o in heads.get_response().outputs] == ['kps_8', 'score_32']
    full = await client.infer(FACES, [inp])
    assert [o.name for o in full.get_response().outputs] == [
        f'{kind}_{stride}' for kind in ('score', 'bbox', 'kps') for stride in (8, 16, 32)
    ]

    crops = planes(3, 112, 112)
    aligned = InferInput('images', list(crops.shape), 'UINT8')
    aligned.set_data_from_numpy(crops)
    embeddings = await client.infer(ARCFACE, [aligned])
    np.testing.assert_array_equal(embeddings.as_numpy('output'), stub_rows(crops, 512))


async def test_a_tensor_of_the_wrong_kind_for_a_family_model_is_refused_with_the_contracts_text(
    client: Any,
) -> None:
    floats = np.zeros((1, 3, 640, 640), dtype=np.float32)
    inp = InferInput('images', list(floats.shape), 'FP32')
    inp.set_data_from_numpy(floats)
    with pytest.raises(InferenceServerException) as err:
        await client.infer(DETECTOR, [inp])
    assert str(err.value.status()) == 'StatusCode.INVALID_ARGUMENT'
    assert err.value.message() == RULES['tensor_datatype'].format(
        name='images', got='FP32', want='UINT8'
    )
