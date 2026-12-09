"""The engine fixture of the model-control tests: a real gRPC front on a model repository on disk."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from clients._engine_server import CLIP_TEXT, PE_IMAGE, PE_TEXT, YOLO, Engine, Running
from clients._model_repo import write_model

from src.clients import model_server


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Running]:
    """An engine serving the yolo and clip families; ``pe`` stays on Triton."""
    write_model(tmp_path, YOLO, 'yolo26')
    write_model(tmp_path, CLIP_TEXT, 'clip_text')
    write_model(tmp_path, PE_IMAGE, 'pe')
    write_model(tmp_path, PE_TEXT, 'pe')
    running = Running(Engine({YOLO: '', CLIP_TEXT: '', PE_IMAGE: '', PE_TEXT: ''}))
    monkeypatch.setenv('OP_FRAME_ENGINE_URL', running.url)
    monkeypatch.setenv('OP_TRITON_MODEL_REPO', str(tmp_path))
    monkeypatch.setenv(model_server.NATIVE_FAMILIES_ENV, 'yolo,clip')
    monkeypatch.setenv('OP_TRITON_ON_DEMAND', 'true')
    monkeypatch.setenv('OP_TRITON_PRELOAD', 'unrelated_model')
    model_server._family_cache.clear()
    yield running
    running.stop()
