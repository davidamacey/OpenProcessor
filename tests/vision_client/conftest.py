from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from ._engine import Engine, recording_engine, secret_file


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture
def engine() -> Iterator[Engine]:
    running = recording_engine().start()
    yield running
    running.stop()


@pytest.fixture
def secret(tmp_path: Path) -> Path:
    return secret_file(tmp_path)
