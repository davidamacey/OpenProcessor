"""The real engine of a harness stack, reached from the test host through the two ports
``docker/test/compose.real-engine.yml`` publishes on loopback: ``op.vision`` through ``clients/python``,
``ModelInfer`` through the product's own engine client, and the engine's metrics.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from openprocessor_vision import VisionClient

from src.clients import frame_engine
from src.config.engine_client import CLIENT_VAR, SECRET_FILE_VAR
from src.config.frame_engine import URL_VAR

from .conftest import VERIFY_DATA_DIR, compose


if TYPE_CHECKING:
    from collections.abc import Iterator

    import numpy as np

    from src.domain.frame_engine_wire import EnginePlan


CLIENT = 'openprocessor'
#: One call of a test: a first load and a full A4 page are well inside it.
CALL_S = 90.0


def photos(variable: str, count: int) -> list[tuple[str, bytes]]:
    """The first ``count`` public ``.jpg`` photos of the folder ``variable`` names; fails without them."""
    folder = os.environ.get(variable)
    if not folder:
        pytest.fail(f'{variable} is not set: a folder of public .jpg photos')
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in ('.jpg', '.jpeg'))
    if not files:
        pytest.fail(f'{variable}={folder} holds no .jpg photo')
    return [(p.name, p.read_bytes()) for p in files[:count]]


@dataclass(frozen=True)
class Engine:
    """``address`` is the engine's gRPC port and ``metrics_url`` its metrics, both on loopback."""

    address: str
    metrics_url: str
    client: VisionClient

    def tensor_route(
        self, photo: bytes, plan: EnginePlan, boxes: np.ndarray | None = None
    ) -> frame_engine.EngineAnswer:
        """``ModelInfer`` for one photo, sent as the product sends it."""

        async def call() -> frame_engine.EngineAnswer:
            pool = await frame_engine.open_pool(pool_size=1, max_concurrent=1)
            try:
                return await frame_engine.process(pool, photo, plan, boxes, deadline_s=CALL_S)
            finally:
                await pool.close()

        answer = asyncio.run(call())
        assert answer.ok, f'{answer.status} {answer.branches}'
        return answer

    def gauges(self, name: str, **labels: str) -> float:
        """The sum of the series of ``name`` that carry ``labels``."""
        text = httpx.get(self.metrics_url, timeout=10.0).raise_for_status().text
        wanted = [f'{key}="{value}"' for key, value in labels.items()]
        total = 0.0
        for line in text.splitlines():
            series, _, value = line.rpartition(' ')
            if series.partition('{')[0] == name and all(w in series for w in wanted):
                total += float(value)
        return total


def _published(port: int) -> str:
    address = compose('port', 'frame-engine', str(port)).stdout.strip()
    host, _, number = address.rpartition(':')
    assert host == '127.0.0.1', f'the engine port {port} is not published on loopback: {address!r}'
    assert number.isdigit(), address
    return address


def open_engine() -> Iterator[Engine]:
    """The engine of the stack, signed in as the harness's own client. Sets the variables the product's
    engine client reads and puts them back."""
    secret = VERIFY_DATA_DIR / 'secrets' / 'engine' / 'clients' / CLIENT
    address = _published(8001)
    metrics = f'http://{_published(8002)}/metrics'
    with pytest.MonkeyPatch.context() as env:
        env.setenv(URL_VAR, address)
        env.setenv(CLIENT_VAR, CLIENT)
        env.setenv(SECRET_FILE_VAR, str(secret))
        with VisionClient(address, CLIENT, secret, queue_class='interactive') as client:
            yield Engine(address, metrics, client)


def capability(engine: Engine, task: Any, model: str = '') -> Any:
    """The ``ModelCapability`` of ``model`` for ``task`` (empty: the task's default model)."""
    from openprocessor_vision import pb

    answer = engine.client.stub.Capabilities(pb.CapabilitiesRequest(), timeout=CALL_S)
    found = [
        entry
        for served in answer.tasks
        if served.task == task
        for entry in served.models
        if (entry.model.name == model if model else entry.default_model)
    ]
    assert len(found) == 1, f'no model {model or "(default)"} for task {task}: {answer.tasks}'
    return found[0]
