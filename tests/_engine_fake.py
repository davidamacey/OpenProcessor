"""A fake frame engine for the route tests: records each call and answers recorded tensors."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from src.clients import frame_engine
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.suppression import SuppressionSettings
from src.services import engine_inference


if TYPE_CHECKING:
    import pytest


WIDTH, HEIGHT = 200, 100
SCALE, PAD_W, PAD_H = 3.2, 0.0, 160.0  # a 200 x 100 photo in a 640 letterbox


def letterbox_box(nx1: float, ny1: float, nx2: float, ny2: float) -> list[float]:
    """A normalized box as the detector reports it: pixels of the letterboxed input."""
    return [
        nx1 * WIDTH * SCALE + PAD_W,
        ny1 * HEIGHT * SCALE + PAD_H,
        nx2 * WIDTH * SCALE + PAD_W,
        ny2 * HEIGHT * SCALE + PAD_H,
    ]


def detect_outputs(boxes: list[list[float]], scores: list[float], classes: list[int]) -> dict:
    return {
        engine_out.DET_BOXES: np.array([letterbox_box(*b) for b in boxes], np.float32).reshape(
            -1, 4
        ),
        engine_out.DET_SCORES: np.array(scores, np.float32),
        engine_out.DET_CLASSES: np.array(classes, np.int32),
        engine_out.LETTERBOX: np.array([SCALE, PAD_W, PAD_H]),
        engine_out.BLUR_SUMS: np.zeros((len(boxes) + 1, 3), np.int64),
        engine_out.BOX_EXPOSURE: np.zeros((len(boxes) + 1, 3), np.int64),
    }


def unit(width: int, rows: int = 1, seed: int = 0) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=(rows, width)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def face_outputs(n: int) -> dict:
    boxes = np.array([[20, 10, 60, 50]] * n, np.float32)
    return {
        engine_out.FACE_BOXES: boxes,
        engine_out.FACE_SCORES: np.full(n, 0.9, np.float32),
        engine_out.FACE_LANDMARKS: np.tile(np.arange(10, dtype=np.float32) + 10, (n, 1)),
        engine_out.FACE_BLUR_SUMS: np.zeros((n, 3), np.int64),
        engine_out.FACE_OVERFLOW: np.zeros(1, np.int32),
        engine_out.FACE_EMBEDDINGS: unit(512, n, seed=3),
        engine_out.FACE_EMBEDDED: np.ones(n, np.bool_),
    }


def ocr_outputs(texts: list[str], det: float = 0.9, rec: float = 0.95) -> dict:
    n = len(texts)
    return {
        engine_out.OCR_QUADS: np.tile(
            np.array([10, 10, 50, 10, 50, 20, 10, 20], np.float32), (n, 1)
        ),
        engine_out.OCR_TEXTS: np.array([t.encode() for t in texts], dtype=object),
        engine_out.OCR_SCORES: np.full(n, rec, np.float32),
        engine_out.OCR_CHAR_MIN: np.full(n, rec, np.float32),
        engine_out.OCR_DET_SCORES: np.full(n, det, np.float32),
        engine_out.OCR_OVERFLOW: np.zeros(1, np.int32),
    }


class FakeEngine:
    """``frame_engine.process`` replaced: ``outputs`` is answered for every call, ``calls`` kept."""

    def __init__(self) -> None:
        self.outputs: dict[str, Any] = {}
        self.status = wire.STATUS_OK
        self.branch_states: dict[str, tuple[wire.BranchState, str]] = {}
        self.error: Exception | None = None
        self.calls: list[tuple[Any, wire.EnginePlan, np.ndarray | None]] = []
        self.deadlines: list[float | None] = []

    async def process(
        self,
        pool: Any,
        photo: Any,
        plan: wire.EnginePlan,
        boxes: np.ndarray | None = None,
        *,
        deadline_s: float | None = None,
    ) -> frame_engine.EngineAnswer:
        self.calls.append((photo, plan, boxes))
        self.deadlines.append(deadline_s)
        if self.error is not None:
            raise self.error
        branches: dict[str, tuple[wire.BranchState, str]] = dict.fromkeys(
            plan.reported(), ('ok', '')
        )
        branches.update(self.branch_states)
        out = {engine_out.SIZE: np.array([WIDTH, HEIGHT], np.int32), **self.outputs}
        return frame_engine.EngineAnswer(self.status, wire.GPU, branches, out)


class HoldsEveryModel:
    """The model control of the fake engine: every model a call asks for is resident."""

    def __init__(self, *_args: object) -> None:
        pass

    async def is_ready(self, _name: str) -> bool:
        return True

    async def index(self) -> list[dict[str, str]]:
        """It names no model: the tests that read the list use a real fake front."""
        return []


def install(monkeypatch: pytest.MonkeyPatch) -> FakeEngine:
    """Put a fake engine in place of the real one for this test."""
    fake = FakeEngine()
    monkeypatch.setattr(frame_engine, 'process', fake.process)
    monkeypatch.setattr('src.clients.engine_control.EngineControl', HoldsEveryModel)
    monkeypatch.setattr('src.app.resources.get_frame_engine_pool', lambda: object())

    async def detector(
        model: str, suppression: SuppressionSettings | None = None
    ) -> wire.DetectorSpec:
        return wire.DetectorSpec(model, 640, 114, suppression or SuppressionSettings())

    monkeypatch.setattr(engine_inference, 'detector_spec', detector)
    monkeypatch.setattr('src.utils.class_names.get_class_names', lambda _m: {0: 'cat', 1: 'dog'})
    return fake
