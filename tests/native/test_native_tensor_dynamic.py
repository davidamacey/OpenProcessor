"""A model the contract does not pin, added to the repository while the engine runs, on the wire.

A promote (``src/services/training/triton_promote.py``) writes ``<name>/config.pbtxt`` beside
``<name>/<version>/model.json`` and ``model.safetensors``; a bake-off candidate is placed the same way.
The tensor front tables such a model from its own ``config.pbtxt`` (the file the contract's table of
the shipped models is generated from), so ``tritonclient`` can load it, ask for its metadata and infer
on it exactly as on a shipped model. The stub answers each row with ``(sum of the row's bytes +
column) % 97 / 97``.

Run with ``pytest -m native tests/native``.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import pytest_asyncio
from tritonclient.grpc import InferInput, aio
from tritonclient.utils import InferenceServerException

from src.domain.fused_detector_config import render_fused_config


if TYPE_CHECKING:
    from .conftest import StartEngine

pytestmark = [pytest.mark.native, pytest.mark.asyncio(loop_scope='function')]

TRACKED = Path(__file__).resolve().parents[2] / 'models'
PE = 'pe_text_encoder'
PROMOTED = 'promoted_detector'
SIDE = 32


def place(root: Path, name: str, config: str) -> None:
    """The folder a promote leaves: the config, and a version holding the manifest and weights."""
    version = root / name / '1'
    version.mkdir(parents=True)
    (version / 'model.json').write_text('{"architecture": "yolo26"}', encoding='utf-8')
    (version / 'model.safetensors').write_bytes(b'')
    (root / name / 'config.pbtxt').write_text(config, encoding='utf-8')


def promoted_config(name: str) -> str:
    return render_fused_config(name, 8, input_size=SIDE)


def pixels(rows: int) -> InferInput:
    data = (np.arange(rows * 3 * SIDE * SIDE) % 251).astype(np.uint8).reshape(rows, 3, SIDE, SIDE)
    inp = InferInput('images', list(data.shape), 'UINT8')
    inp.set_data_from_numpy(data)
    return inp


def stub_rows(array: np.ndarray, width: int) -> np.ndarray:
    return np.asarray(
        [
            [((sum(row.tobytes())) + c) % 97 / 97 for c in range(width)]
            for row in array.reshape(array.shape[0], -1)
        ],
        dtype=np.float32,
    )


@pytest_asyncio.fixture
async def folder(tmp_path: Path) -> Path:
    root = tmp_path / 'models'
    root.mkdir()
    (root / PE / '1').mkdir(parents=True)
    shutil.copy(TRACKED / PE / 'config.pbtxt', root / PE / 'config.pbtxt')
    return root


@pytest_asyncio.fixture
async def client(start: StartEngine, folder: Path) -> Any:
    engine = await start({'OP_FRAME_ENGINE_MODEL_DIR': str(folder)})
    opened = aio.InferenceServerClient(engine.target)
    yield opened
    await opened.close()


async def test_a_promoted_model_is_not_found_then_loads_and_answers_its_config(
    client: Any, folder: Path
) -> None:
    with pytest.raises(InferenceServerException) as err:
        await client.infer(PROMOTED, [pixels(1)])
    assert str(err.value.status()) == 'StatusCode.NOT_FOUND'

    place(folder, PROMOTED, promoted_config(PROMOTED))
    with pytest.raises(InferenceServerException) as err:
        await client.infer(PROMOTED, [pixels(1)])
    assert str(err.value.status()) == 'StatusCode.UNAVAILABLE'
    assert err.value.message() == f"model '{PROMOTED}' is not ready"

    await client.load_model(PROMOTED)
    assert await client.is_model_ready(PROMOTED)
    meta = await client.get_model_metadata(PROMOTED, as_json=True)
    assert meta['inputs'][0]['shape'] == ['-1', '3', str(SIDE), str(SIDE)]
    assert meta['outputs'][0]['shape'] == ['-1', '300', '6']

    result = await client.infer(PROMOTED, [pixels(2)])
    got = result.as_numpy('output0')
    assert got.dtype == np.float32
    assert got.shape == (2, 300, 6)
    sent = (np.arange(2 * 3 * SIDE * SIDE) % 251).astype(np.uint8).reshape(2, -1)
    np.testing.assert_array_equal(got.reshape(2, -1), stub_rows(sent, 300 * 6))

    await client.unload_model(PROMOTED)
    with pytest.raises(InferenceServerException) as err:
        await client.infer(PROMOTED, [pixels(1)])
    assert str(err.value.status()) == 'StatusCode.UNAVAILABLE'


async def test_a_config_the_front_cannot_table_is_refused(client: Any, folder: Path) -> None:
    no_output = (
        'name: "no_output"\nmax_batch_size: 4\n'
        'input [ { name: "images" data_type: TYPE_UINT8 dims: [ 3, 32, 32 ] } ]\n'
    )
    place(folder, 'no_output', no_output)
    with pytest.raises(InferenceServerException) as err:
        await client.infer('no_output', [pixels(1)])
    assert str(err.value.status()) == 'StatusCode.INVALID_ARGUMENT'


async def test_a_shipped_model_keeps_its_answer_beside_a_promoted_one(
    client: Any, folder: Path
) -> None:
    place(folder, PROMOTED, promoted_config(PROMOTED))
    await client.load_model(PROMOTED)
    await client.load_model(PE)
    tokens = (np.arange(3 * 9, dtype=np.int64) * 7919 % 49407).reshape(3, 9)
    inp = InferInput('text_tokens', list(tokens.shape), 'INT64')
    inp.set_data_from_numpy(tokens)
    result = await client.infer(PE, [inp])
    got = result.as_numpy('text_embeddings')
    assert got.shape == (3, 1024)
    np.testing.assert_array_equal(got, stub_rows(tokens, 1024))
