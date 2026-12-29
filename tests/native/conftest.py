"""Fixtures of the native tests: the release binary and a factory that starts the engine."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from typing import TYPE_CHECKING, Any

import pytest
import pytest_asyncio

from .engines import RustEngine, Settings, build_binary


if TYPE_CHECKING:
    from pathlib import Path


StartEngine = Callable[..., Awaitable[RustEngine]]


@pytest.fixture(scope='session')
def binary() -> Path:
    return build_binary()


@pytest_asyncio.fixture
async def start(binary: Path, tmp_path: Path) -> AsyncIterator[StartEngine]:
    """``await start(max_in_flight=1, ...)``: an engine on free ports, stopped (by the exact
    process it started) when the test ends. ``args`` are more arguments of the binary."""
    started: list[RustEngine] = []

    async def make(
        extra_env: dict[str, str] | None = None, args: tuple[str, ...] = (), **settings: Any
    ) -> RustEngine:
        config = Settings(**settings)
        engine = RustEngine(binary, tmp_path, config, extra_env, args)
        started.append(engine)
        await engine.wait_started()
        return engine

    yield make
    for engine in started:
        await engine.stop()
