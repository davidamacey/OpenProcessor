"""A fake frame engine for the route tests: records each call and answers recorded tensors."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from src.clients import frame_engine
from src.domain import frame_engine_wire as wire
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
        wire.DET_BOXES: np.array([letterbox_box(*b) for b in boxes], np.float32).reshape(-1, 4),
        wire.DET_SCORES: np.array(scores, np.float32),
        wire.DET_CLASSES: np.array(classes, np.int32),
        wire.LETTERBOX: np.array([SCALE, PAD_W, PAD_H]),
        wire.BLUR_SUMS: np.zeros((len(boxes) + 1, 3), np.int64),
    }


def unit(width: int, rows: int = 1, seed: int = 0) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=(rows, width)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def face_outputs(n: int) -> dict:
    boxes = np.array([[20, 10, 60, 50]] * n, np.float32)
    return {
        wire.FACE_BOXES: boxes,
        wire.FACE_SCORES: np.full(n, 0.9, np.float32),
        wire.FACE_LANDMARKS: np.tile(np.arange(10, dtype=np.float32) + 10, (n, 1)),
        wire.FACE_BLUR_SUMS: np.zeros((n, 3), np.int64),
        wire.FACE_OVERFLOW: np.zeros(1, np.int32),
        wire.FACE_EMBEDDINGS: unit(512, n, seed=3),
        wire.FACE_EMBEDDED: np.ones(n, np.bool_),
    }


def ocr_outputs(texts: list[str], det: float = 0.9, rec: float = 0.95) -> dict:
    n = len(texts)
    return {
        wire.OCR_QUADS: np.tile(np.array([10, 10, 50, 10, 50, 20, 10, 20], np.float32), (n, 1)),
        wire.OCR_TEXTS: np.array([t.encode() for t in texts], dtype=object),
        wire.OCR_SCORES: np.full(n, rec, np.float32),
        wire.OCR_CHAR_MIN: np.full(n, rec, np.float32),
        wire.OCR_DET_SCORES: np.full(n, det, np.float32),
        wire.OCR_OVERFLOW: np.zeros(1, np.int32),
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
        out = {wire.SIZE: np.array([WIDTH, HEIGHT], np.int32), **self.outputs}
        return frame_engine.EngineAnswer(self.status, wire.GPU, branches, out)


def install(monkeypatch: pytest.MonkeyPatch) -> FakeEngine:
    """Put a fake engine in place of the real one for this test."""
    fake = FakeEngine()
    monkeypatch.setattr(frame_engine, 'process', fake.process)
    monkeypatch.setattr('src.app.resources.get_frame_engine_pool', lambda: object())

    async def detector(model: str, **_: Any) -> wire.DetectorSpec:
        return wire.DetectorSpec(model, 640, 114)

    monkeypatch.setattr(engine_inference, 'detector_spec', detector)
    monkeypatch.setattr('src.utils.class_names.get_class_names', lambda _m: {0: 'cat', 1: 'dog'})
    return fake


class ScriptedProducts:
    """``engine_inference.core_products`` replaced for the core ingest tests: each photo has a
    scripted ``yolo`` (detections, ``image_embedding``, size), ``face`` and ``ocr`` answer; only the
    parts the call asks for are returned. ``fail`` maps a photo to the exception it raises and
    ``faces_error`` to the reason its face stage fails with. ``calls`` keeps (photo, asked)."""

    def __init__(
        self,
        script: dict[Any, dict[str, Any]],
        *,
        fail: dict[Any, Exception] | None = None,
        faces_error: dict[Any, str] | None = None,
    ) -> None:
        self.script = script
        self.fail = fail or {}
        self.faces_error = faces_error or {}
        self.calls: list[tuple[Any, tuple[str, ...]]] = []

    async def __call__(
        self,
        photo: Any,
        route: str,
        *,
        detect: bool = True,
        frame: bool = False,
        crops: bool = False,
        faces: bool = False,
        face_embed: bool = False,
        ocr: bool = False,
        **_: Any,
    ) -> engine_inference.CoreProducts:
        asked = tuple(
            name
            for name, on in (
                ('detect', detect),
                ('embed_frame', frame),
                ('embed_crops', crops),
                ('faces', faces),
                ('face_embed', face_embed),
                ('ocr', ocr),
            )
            if on
        )
        self.calls.append((photo, asked))
        if photo in self.fail:
            raise self.fail[photo]
        scripted = self.script[photo]
        yolo = scripted.get('yolo', {})
        shape = yolo.get('orig_shape') or (yolo.get('image_height', 0), yolo.get('image_width', 0))
        keys = ('num_dets', 'boxes', 'scores', 'classes', 'normalized_boxes', 'box_embeddings')
        detection = {k: yolo[k] for k in keys if k in yolo} if detect else None
        vector = (
            np.array(yolo['image_embedding'], np.float32)
            if frame and 'image_embedding' in yolo
            else None
        )
        return engine_inference.CoreProducts(
            width=shape[1],
            height=shape[0],
            detection=detection,
            frame=vector,
            faces=scripted.get('face') if faces else None,
            faces_error=self.faces_error.get(photo) if faces else None,
            ocr=scripted.get('ocr') if ocr else None,
        )


def install_scripted(
    monkeypatch: pytest.MonkeyPatch,
    script: dict[Any, dict[str, Any]],
    *,
    fail: dict[Any, Exception] | None = None,
    faces_error: dict[Any, str] | None = None,
) -> ScriptedProducts:
    """Put a scripted ``core_products`` in place for this test."""
    scripted = ScriptedProducts(script, fail=fail, faces_error=faces_error)
    monkeypatch.setattr(engine_inference, 'core_products', scripted)
    return scripted
