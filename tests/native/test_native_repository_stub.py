"""The model repository calls of the engine's stub pipeline, on the wire.

The stub serves ``OP_FRAME_ENGINE_MODEL_DIR`` through the same ``NativeRepository`` as the real
engine, with the stub family over a fake card: a model of the folder loads from its
``config.pbtxt`` alone. ``tritonclient`` drives it the way the API's model control does
(``RepositoryIndex``, ``RepositoryModelLoad``/``Unload``, ``ModelReady``, ``ModelConfig``), so the
Python callers can be tested against the engine and need no fake model server.

Run with ``pytest -m native tests/native``.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import pytest_asyncio
from tritonclient.grpc import aio
from tritonclient.utils import InferenceServerException

from .test_native_process import run_once


if TYPE_CHECKING:
    from .conftest import StartEngine

pytestmark = [pytest.mark.native, pytest.mark.asyncio(loop_scope='function')]

TRACKED = Path(__file__).resolve().parents[2] / 'models'
DETECTOR = 'yolov11_small_trt_end2end'
ENCODER = 'pe_crop_encoder'


def repository_of(root: Path, *names: str) -> Path:
    """A model folder holding the tracked ``config.pbtxt`` of each name and a version ``1``."""
    for name in names:
        (root / name / '1').mkdir(parents=True)
        shutil.copy(TRACKED / name / 'config.pbtxt', root / name / 'config.pbtxt')
    return root


@pytest_asyncio.fixture
async def client(start: StartEngine, tmp_path: Path) -> Any:
    folder = repository_of(tmp_path / 'models', DETECTOR, ENCODER)
    engine = await start({'OP_FRAME_ENGINE_MODEL_DIR': str(folder)})
    opened = aio.InferenceServerClient(engine.target)
    yield opened
    await opened.close()


async def states(client: Any) -> dict[str, str]:
    index = await client.get_model_repository_index(as_json=True)
    return {m['name']: m.get('state', '') for m in index['models']}


async def test_a_model_is_listed_loaded_ready_configured_and_unloaded(client: Any) -> None:
    assert await states(client) == {DETECTOR: 'UNAVAILABLE', ENCODER: 'UNAVAILABLE'}
    assert not await client.is_model_ready(DETECTOR)

    await client.load_model(DETECTOR)
    assert await client.is_model_ready(DETECTOR)
    assert await states(client) == {DETECTOR: 'READY', ENCODER: 'UNAVAILABLE'}
    config = await client.get_model_config(DETECTOR, as_json=True)
    assert config['config']['name'] == DETECTOR

    # a loaded model must be unloaded before it is loaded again; an unload of one that is not
    # loaded is accepted (the API sends it before every reload)
    with pytest.raises(InferenceServerException, match='unload it first'):
        await client.load_model(DETECTOR)
    await client.unload_model(DETECTOR)
    await client.unload_model(ENCODER)
    assert not await client.is_model_ready(DETECTOR)
    assert (await states(client))[DETECTOR] == 'UNAVAILABLE'


async def test_an_unknown_model_is_not_found(client: Any) -> None:
    with pytest.raises(InferenceServerException, match='unknown model'):
        await client.load_model('no_such_model')


async def test_the_preload_list_loads_at_start_and_a_refused_model_refuses_the_start(
    start: StartEngine, binary: Path, tmp_path: Path
) -> None:
    folder = repository_of(tmp_path / 'models', DETECTOR, ENCODER)
    engine = await start(
        {'OP_FRAME_ENGINE_MODEL_DIR': str(folder), 'OP_FRAME_ENGINE_PRELOAD': ENCODER}
    )
    opened = aio.InferenceServerClient(engine.target)
    try:
        assert await states(opened) == {DETECTOR: 'UNAVAILABLE', ENCODER: 'READY'}
    finally:
        await opened.close()

    refused = run_once(
        binary,
        ['--pipeline', 'stub'],
        {
            'OP_FRAME_ENGINE_MODEL_DIR': str(folder),
            'OP_FRAME_ENGINE_PRELOAD': 'no_such_model',
        },
    )
    assert refused.returncode != 0
    assert 'preload no_such_model' in refused.stderr
