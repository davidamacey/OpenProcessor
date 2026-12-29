"""A fake frame engine for the ingest tests: the pool on the engine's address, answering each photo
as the engine would (``src/clients/frame_engine.py`` runs for real in between).

``register`` tells the fake the size of a photo's bytes; ``gates`` holds a photo's answer until the
test releases it (so a test can order the engine's answers against the writes).
"""

from __future__ import annotations

import io
import json
import struct
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from curation.engine_answer import DEFAULT_CANVAS, Pose, Rotated, engine_answer, failed_answer
from curation.ingest_fakes import _make_service
from src.clients import photo_path_keys
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from src.domain.storage_keys import python_key


if TYPE_CHECKING:
    import asyncio
    from collections.abc import Sequence


class _Result:
    def __init__(self, outputs: dict[str, np.ndarray]) -> None:
        self.outputs = outputs

    def as_numpy(self, name: str) -> np.ndarray | None:
        return self.outputs.get(name)


def _one_bytes(inp: Any) -> bytes:
    """The one element of a BYTES input (KServe: a 4-byte length, then the bytes)."""
    raw = inp._raw_content
    (n,) = struct.unpack_from('<I', raw)
    return bytes(raw[4 : 4 + n])


def _photo_bytes(inp: Any) -> bytes:
    """The photo of the request: the ``image`` bytes, or the file a ``source`` input names (the
    engine reads it by its key)."""
    if inp.name() == wire.SOURCE:
        key = json.loads(_one_bytes(inp))['key']
        return photo_path_keys.key_path(python_key(key)).read_bytes()
    return _one_bytes(inp)


def _source_key(inp: Any) -> str | None:
    """The key a ``source`` input names (``None`` for bytes sent as ``image``)."""
    return json.loads(_one_bytes(inp))['key'] if inp.name() == wire.SOURCE else None


def _derived_spec(raw: bytes) -> wire.DerivedSpec:
    body = json.loads(raw)
    return wire.DerivedSpec(
        project_key=int(body['dir'].split('/')[1]),
        image_id=body['image_id'],
        crops=body['crops'],
        cuts=tuple(
            wire.CutSpec(tuple(c['box']), c['pad'], c['min_side'], c['max_side'])
            for c in body['cuts']
        ),
        renditions=tuple(body['renditions']),
    )


def _decoded_size(data: bytes) -> tuple[int, int] | None:
    try:
        with Image.open(io.BytesIO(data)) as image:
            return image.size
    except (OSError, ValueError):
        return None


def _text(value: str) -> np.ndarray:
    return np.array([value.encode()], dtype=np.object_)


def engine_result(
    plan: wire.EnginePlan,
    width: int,
    height: int,
    status: str = 'ok',
    jpeg: bytes = b'\xff\xd8crop',
    failed_branch: str | None = None,
    route: str = 'gpu',
    det_class: int = 1,
    embed_dim: int = 3,
    derived: wire.DerivedSpec | None = None,
    detections: np.ndarray | None = None,
    box_count: int | None = None,
    det_source: np.ndarray | None = None,
    detector_errors: list[dict[str, object]] | None = None,
    frame: int | None = 1,
    poses: Sequence[Pose] | None = None,
    classified: Sequence[tuple[int, float] | None] | None = None,
    rotated: Sequence[Rotated] | None = None,
) -> _Result:
    """The tensors of one answer as the client reads them (the text ones as one BYTES element)."""
    answer = (
        failed_answer(plan, status)
        if status != 'ok'
        else engine_answer(
            plan,
            width,
            height,
            jpeg=jpeg,
            failed_branch=failed_branch,
            route=route,
            det_class=det_class,
            embed_dim=embed_dim,
            derived=derived,
            detections=detections,
            box_count=box_count,
            det_source=det_source,
            detector_errors=detector_errors,
            frame=frame,
            poses=poses,
            classified=classified,
            rotated=rotated,
        )
    )
    return _Result(
        {
            engine_out.STATUS: _text(answer.status),
            engine_out.DECODE_ROUTE: _text(answer.decode_route),
            engine_out.BRANCH_STATUS: _text(wire.encode_branch_status(answer.branches)),
            **{
                name: np.array(value, dtype=np.object_)
                if name
                in (engine_out.CROP_JPEGS, engine_out.DERIVED_NAMES, engine_out.DETECTOR_ERRORS)
                else np.asarray(value)
                for name, value in answer.outputs.items()
            },
        }
    )


class Engine:
    """The pool on the frame engine's address."""

    def __init__(self, status: str, sizes: dict[bytes, tuple[int, int]]) -> None:
        self.status = status
        self.sizes = sizes
        self.calls: list[dict[str, Any]] = []
        self.ready = True
        self.readiness_probes = 0
        self.probe_errors: list[Exception] = []  # raised by the next probes, in order
        self.failed_branch: str | None = None
        self.raises: Exception | None = None
        self.route = 'gpu'
        self.gates: dict[bytes, asyncio.Event] = {}
        self.answered: list[bytes] = []
        # a test that sends real files: the photo's size is read from its bytes (undecodable
        # bytes are no image), so the tests need not register each one
        self.read_sizes = False
        self.embed_dim = 3
        self.det_class = 1
        #: rows ``x1, y1, x2, y2, score, class`` in canvas pixels answered to a ``detect`` plan
        #: (``None``: the one fixed detection)
        self.detections: np.ndarray | None = None
        #: the detector index of each row of ``detections`` (``None``: all the main detector's)
        self.det_source: np.ndarray | None = None
        #: failed later detectors, ``{"detector": 2, "error": "..."}``
        self.detector_errors: list[dict[str, object]] | None = None
        #: the orientation frame answered (``None``: an answer without one)
        self.frame: int | None = 1
        #: the people answered to a ``pose`` plan (``None``: the one fixed person)
        self.poses: Sequence[Pose] | None = None
        #: the rotated boxes answered to an ``obb`` plan (``None``: the one fixed box)
        self.rotated: Sequence[Rotated] | None = None
        #: The ``classify_crops`` answer per crop row (:func:`curation.engine_answer.engine_answer`).
        self.classified: Sequence[tuple[int, float] | None] | None = None

    async def probe_model_ready(
        self, model: str, *, channel: int = 0, timeout: float | None = None
    ) -> bool:
        assert model == wire.MODEL_NAME
        self.readiness_probes += 1
        if self.probe_errors:
            raise self.probe_errors.pop(0)
        return self.ready

    async def infer(self, model: str, inputs: list, outputs: list, **_k: Any) -> _Result:
        assert model == wire.MODEL_NAME
        data = _photo_bytes(inputs[0])
        named = {inp.name(): inp for inp in inputs}
        derived = _derived_spec(_one_bytes(named[wire.DERIVED])) if wire.DERIVED in named else None
        plan = wire.parse_plan(
            _one_bytes(named[wire.PLAN]),
            has_boxes=wire.BOXES in named,
            derived_work=derived is not None and bool(derived.cuts or derived.renditions),
        )
        self.calls.append(
            {
                'nbytes': len(data),
                'plan': plan,
                'derived': derived,
                'boxes': named[wire.BOXES].shape()[0] if wire.BOXES in named else None,
                'key': _source_key(inputs[0]),
            }
        )
        if self.raises is not None:
            raise self.raises
        gate = self.gates.get(data)
        if gate is not None:
            await gate.wait()
        size = self.sizes.get(data) or (_decoded_size(data) if self.read_sizes else None)
        if size is None:  # bytes nobody registered are no image
            return engine_result(plan, 0, 0, 'corrupt')
        w, h = size
        self.answered.append(data)
        return engine_result(
            plan,
            w,
            h,
            self.status,
            failed_branch=self.failed_branch,
            route=self.route,
            embed_dim=self.embed_dim,
            det_class=self.det_class,
            derived=derived,
            detections=self.detections,
            det_source=self.det_source,
            detector_errors=self.detector_errors,
            frame=self.frame,
            poses=self.poses,
            classified=self.classified,
            rotated=self.rotated,
            box_count=named[wire.BOXES].shape()[0] if wire.BOXES in named else None,
        )


class PlantedBoxEngine(Engine):
    """An engine whose one detection is ``box``, as fractions of the detector's square canvas (the
    fake frame engine detector's "box of the network input"): the ingest takes the letterbox of the photo
    back out, so a non-square photo sees the box shifted and clipped by its padding."""

    def __init__(self, box: tuple[float, float, float, float] = (0.1, 0.1, 0.5, 0.5)) -> None:
        super().__init__('ok', {})
        self.read_sizes = True
        self.box = box

    async def infer(self, model: str, inputs: list, outputs: list, **kw: Any) -> _Result:
        x1, y1, x2, y2 = (v * DEFAULT_CANVAS for v in self.box)
        self.detections = np.array([[x1, y1, x2, y2, 0.9, self.det_class]], np.float32)
        return await super().infer(model, inputs, outputs, **kw)


class DetectionsEngine(Engine):
    """An engine whose detections are the ones a test sets, at any time, on a fake model pool
    (``frame_engine.detections``: fractions of the ``net`` pixel network input)."""

    def __init__(self, model_server: Any, net: int) -> None:
        super().__init__('ok', {})
        self.read_sizes = True
        self.model_server = model_server
        self.net = net

    async def infer(self, model: str, inputs: list, outputs: list, **kw: Any) -> _Result:
        self.detections = np.array(
            [
                [x1 * self.net, y1 * self.net, x2 * self.net, y2 * self.net, score, cls]
                for x1, y1, x2, y2, score, cls in self.model_server.detections
            ],
            np.float32,
        ).reshape(-1, 6)
        return await super().infer(model, inputs, outputs, **kw)


def engine_service(tmp_path: Any, *, status: str = 'ok', **service_kwargs: Any):
    """``(service, the frame engine, engine, sizes)``: the ingest service with the engine on."""
    svc, model_server = _make_service(**service_kwargs)
    sizes: dict[bytes, tuple[int, int]] = {}
    engine = Engine(status, sizes)
    svc.frame_engine = engine
    model_server.loaded = []

    async def is_model_ready(model: str) -> bool:
        return model in model_server.loaded

    async def load_model(model: str) -> None:
        model_server.loaded.append(model)

    async def load_models(models: list[str], **_kept: object) -> None:
        for model in models:
            await model_server.load_model(model)

    model_server.is_model_ready = is_model_ready
    model_server.load_model = load_model
    svc.load_models = load_models
    return svc, model_server, engine, sizes


def register(sizes: dict[bytes, tuple[int, int]], data: bytes, size: tuple[int, int]) -> bytes:
    sizes[data] = size
    return data
