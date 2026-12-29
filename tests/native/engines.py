"""The engine the contract tests drive, and what its stub pipeline answers.

:class:`RustEngine` starts the release binary ``op-frame-engine --pipeline stub`` on free ports.
A photo whose bytes start with ``stub:`` is a list of ``key=value`` words (``fail=``, ``hold_ms=``,
``stage=``, ``status=``; ``engine/crates/frame_engine/src/stub.rs``), so one case makes the engine fail,
hold a request or refuse a photo.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import grpc
import httpx
import numpy as np
from fixtures.seed_timeout import setup_budget
from tritonclient.grpc import InferInput, service_pb2, service_pb2_grpc
from tritonclient.utils import serialize_byte_tensor

from scripts.codegen.frame_engine_colour_goldens import centre_box
from src.domain import (
    colours as colour_domain,
    frame_engine_outputs as engine_out,
    frame_engine_wire as wire,
)
from src.domain.image_geometry import letterbox_geometry, undo_letterbox
from tests._sharpness_grid import grid_rects, grid_shape


ROOT = Path(__file__).resolve().parents[2]
TARGET = Path(os.environ.get('CARGO_TARGET_DIR', ROOT / 'engine' / 'target'))
BUILD_TIMEOUT_S = 1800.0
START_TIMEOUT_S = 30.0
STOP_TIMEOUT_S = 15.0
DETECTIONS = 2


def build_binary(package: str = 'frame_engine', binary: str = 'op-frame-engine') -> Path:
    """The release binary ``binary`` of the crate ``package``, built when ``cargo`` is on the path (an
    up-to-date build is a no-op); CI builds it in the step before. A missing binary fails the tests, it
    never skips them."""
    cargo = shutil.which('cargo') or str(Path.home() / '.cargo' / 'bin' / 'cargo')
    if Path(cargo).exists():
        # a compile is no part of the first test's time: it has its own limit, and ends at it with cargo named
        with setup_budget(BUILD_TIMEOUT_S + 60):
            done = subprocess.run(  # fixed argument list, no shell
                [cargo, 'build', '--release', '--locked', '-p', package],
                cwd=ROOT / 'engine',  # rustup picks the toolchain from engine/rust-toolchain.toml here
                capture_output=True, text=True, timeout=BUILD_TIMEOUT_S, check=False,
            )  # fmt: skip
        if done.returncode != 0:
            raise RuntimeError(f'cargo build failed:\n{done.stdout}\n{done.stderr}')
    path = TARGET / 'release' / binary
    if not path.is_file():
        raise RuntimeError(f'{path} is missing: build the release profile first')
    return path


def script(**words: Any) -> bytes:
    """An image that steers the stub: ``script(fail='overload', hold_ms=300)``."""
    return b'stub:' + ','.join(f'{k}={v}' for k, v in words.items()).encode()


def free_ports(n: int) -> list[int]:
    sockets = [socket.socket() for _ in range(n)]
    try:
        for s in sockets:
            s.bind(('127.0.0.1', 0))
        return [s.getsockname()[1] for s in sockets]
    finally:
        for s in sockets:
            s.close()


# ----------------------------------------------------------------------------- what the stub answers


STUB_SIZE = (96, 64)
#: The orientation the stub answers as the frame of its photo: it decodes nothing, so stored order.
STUB_FRAME = 1
ENCODER_DIM = 1024
FACE_DIM = 512
_FRAME_BOXES = [(0.1, 0.1, 0.5, 0.6), (0.5, 0.3, 0.9, 0.9)]
_FACE_BOXES = [(8.0, 8.0, 40.0, 40.0), (48.0, 16.0, 88.0, 56.0)]


def _vectors(rows: int, dim: int) -> np.ndarray:
    """The stub's vectors: row ``r``, column ``c`` is +1 when ``c + r`` is even, else -1."""
    return np.where(
        (np.arange(dim)[None, :] + np.arange(rows)[:, None]) % 2 == 0, 1.0, -1.0
    ).astype(np.float32)


def _landmarks(x1: float, y1: float, x2: float, y2: float) -> list[float]:
    """Five landmarks around the centre of a face box, as ``face_tensor`` in ``stub.rs`` places them."""
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return [cx - 4, cy - 4, cx + 4, cy - 4, cx, cy, cx - 3, cy + 6, cx + 3, cy + 6]


def _sums_row(pixels: int) -> list[int]:
    return [pixels, 8 * pixels, 100 * pixels]


def _exposure_row(pixels: int) -> list[int]:
    """The stub's exposure counts of a rectangle (``exposure_of`` in ``stub.rs``): one grey value in
    16 dark and one in 32 bright."""
    return [pixels, pixels // 16, pixels // 32]


def _quality_row() -> list[int]:
    """The stub's ``quality_sums`` row (``quality_tensor`` in ``stub.rs``): the blur sums of its
    frame, then its exposure counts."""
    pixels = STUB_SIZE[0] * STUB_SIZE[1]
    return [pixels, *_sums_row(pixels)[1:], *_exposure_row(pixels)[1:]]


def _colour_rows() -> list[list[int]]:
    """The stub's ``colour_counts`` rows (``colour_tensor`` in ``stub.rs``): half red, half blue, in the
    whole picture and in its centre box, nothing unnamed."""
    x0, x1, y0, y1 = centre_box(*STUB_SIZE)

    def row(pixels: int) -> list[int]:
        out = [0] * colour_domain.CLASSES
        out[colour_domain.index_of('red')] = pixels // 2
        out[colour_domain.index_of('blue')] = pixels - pixels // 2
        return out

    return [row(STUB_SIZE[0] * STUB_SIZE[1]), row((x1 - x0) * (y1 - y0))]


def _grid() -> np.ndarray:
    """The stub's ``sharpness_grid`` (``grid_tensor`` in ``stub.rs``): the blur sums of each cell of
    its frame's grid."""
    rows, cols = grid_shape(*STUB_SIZE)
    cells = [_sums_row((x2 - x1) * (y2 - y1)) for x1, y1, x2, y2 in grid_rects(*STUB_SIZE)]
    return np.array(cells, np.int64).reshape(rows, cols, 3)


def _detect_tensors(input_size: int) -> dict[str, Any]:
    """``detections`` of the stub: the boxes in letterboxed canvas pixels, the letterbox, and the
    blur and exposure rows of the frame and of each box's rectangle, as ``geometry.rs`` and
    ``detect.rs`` do."""
    w, h = STUB_SIZE
    lb = letterbox_geometry(w, h, input_size)
    scale, pad_w, pad_h = lb.scale, lb.pad_w, lb.pad_h
    boxes = np.array(
        [
            [
                x1 * w * scale + pad_w,
                y1 * h * scale + pad_h,
                x2 * w * scale + pad_w,
                y2 * h * scale + pad_h,
            ]
            for x1, y1, x2, y2 in _FRAME_BOXES
        ],
        np.float32,
    )
    areas = [w * h]
    for box in boxes:
        bx1, by1, bx2, by2 = (float(v) for v in box)
        x1, y1, x2, y2 = undo_letterbox((bx1, by1, bx2, by2), scale, (pad_w, pad_h))
        rx1, rx2 = (min(max(round(v), 0), w) for v in (x1, x2))
        ry1, ry2 = (min(max(round(v), 0), h) for v in (y1, y2))
        areas.append((rx2 - rx1) * (ry2 - ry1) if rx2 > rx1 and ry2 > ry1 else 0)
    return {
        engine_out.DET_BOXES: boxes,
        engine_out.LETTERBOX: np.array([scale, pad_w, pad_h], np.float64),
        engine_out.DET_LETTERBOX: np.array([[scale, pad_w, pad_h]], np.float64),
        engine_out.BLUR_SUMS: np.array([_sums_row(a) if a else [0, 0, 0] for a in areas], np.int64),
        engine_out.BOX_EXPOSURE: np.array(
            [_exposure_row(a) if a else [0, 0, 0] for a in areas], np.int64
        ),
    }


def _ocr_quad() -> np.ndarray:
    """The stub's quad per OCR line (``ocr_quads`` in ``engine/crates/frame_engine/src/stub.rs``): the 10% to
    90% rectangle of the stub frame in frame pixels, corners clockwise from the top left, in f32."""
    w, h = (np.float32(v) for v in STUB_SIZE)
    lo, hi = np.float32(0.1), np.float32(0.9)
    return np.array([lo * w, lo * h, hi * w, lo * h, hi * w, hi * h, lo * w, hi * h], np.float32)


def stub_outputs(plan: wire.EnginePlan, rows: int) -> dict[str, Any]:
    """The tensors the stub gives for ``plan`` (``engine/crates/frame_engine/src/stub.rs``): ``rows`` is the
    number of stored boxes, or the two detections; arrays, and lists of bytes for BYTES."""
    n, d = rows, DETECTIONS
    detect = _detect_tensors(plan.detector.input_size) if plan.detector is not None else {}
    every: dict[str, Any] = {
        engine_out.DET_SCORES: np.full(d, 0.9, np.float32),
        engine_out.DET_CLASSES: np.array([1, 2], np.int32),
        engine_out.DET_SOURCE: np.zeros(d, np.int32),
        engine_out.DETECTOR_ERRORS: [b'[]'],
        engine_out.REGION_BOXES: np.tile(np.array([0.1, 0.1, 0.9, 0.9], np.float64), (n, 1)),
        engine_out.REGION_SCORES: np.full(n, 0.9, np.float64),
        engine_out.REGION_CLASSES: np.zeros(n, np.int32),
        engine_out.REGION_COUNTS: np.ones(n, np.int32),
        engine_out.WHOLE_EMBEDDING: _vectors(1, ENCODER_DIM)[0],
        engine_out.CROP_EMBEDDINGS: _vectors(n, ENCODER_DIM),
        engine_out.CROP_EMBEDDED: np.ones(n, np.bool_),
        engine_out.CROP_JPEGS: [b'\xff\xd8' + str(r).encode() for r in range(n)],
        engine_out.FACE_OVERFLOW: np.zeros(1, np.int32),
        engine_out.OCR_QUADS: np.tile(_ocr_quad(), (d, 1)),
        engine_out.OCR_TEXTS: [b'STOP', 'caf\u00e9'.encode()],
        engine_out.OCR_SCORES: np.full(d, 0.9, np.float32),
        engine_out.OCR_CHAR_MIN: np.full(d, 0.8, np.float32),
        engine_out.OCR_DET_SCORES: np.full(d, 0.7, np.float32),
        engine_out.OCR_OVERFLOW: np.zeros(1, np.int32),
        engine_out.DERIVATIVE_JPEGS: [b'\xff\xd8' + r.name.encode() for r in plan.derivatives],
        engine_out.QUALITY_SUMS: np.array([_quality_row()], np.int64),
        engine_out.COLOUR_COUNTS: np.array(_colour_rows(), np.int64),
        engine_out.SHARPNESS_GRID: _grid(),
    }
    every.update(detect)
    every.update(_face_tensors(plan))
    every.update(_expression_tensors(plan))
    out: dict[str, Any] = {
        engine_out.SIZE: np.array(STUB_SIZE, np.int32),
        engine_out.FRAME: np.array([STUB_FRAME], np.int32),
    }
    out.update({name: every[name] for name in wire.expected_outputs(plan)})
    return out


#: SCRFD's landmarks inside its box (``TEMPLATE`` in ``engine/crates/frame_engine/src/branches/faces/region.rs``).
_FACE_TEMPLATE = [(0.264, 0.387), (0.708, 0.382), (0.483, 0.577), (0.323, 0.753), (0.671, 0.749)]


def _area_f32(b: tuple[float, float, float, float]) -> np.float32:
    """A box's area as ``stub.rs`` computes it, in float32."""
    x1, y1, x2, y2 = (np.float32(v) for v in b)
    return np.float32((x2 - x1) * (y2 - y1))


def _face_tensors(plan: wire.EnginePlan) -> dict[str, Any]:
    """The stub's two faces at 0.9, then one template face per ``faces.regions`` box at 0 (``stub_faces``
    in ``stub.rs``): the box in frame pixels, the template's five points in it."""
    w, h = STUB_SIZE
    faces = [(0.9, b, _landmarks(*b)) for b in _FACE_BOXES]
    for x1, y1, x2, y2 in plan.faces.regions if plan.faces is not None else ():
        f32 = np.float32
        bx1, by1, bx2, by2 = f32(x1 * w), f32(y1 * h), f32(x2 * w), f32(y2 * h)
        bw, bh = bx2 - bx1, by2 - by1
        points = [
            float(v) for tx, ty in _FACE_TEMPLATE for v in (bx1 + f32(tx) * bw, by1 + f32(ty) * bh)
        ]
        faces.append((0.0, (float(bx1), float(by1), float(bx2), float(by2)), points))
    n = len(faces)
    return {
        engine_out.FACE_BOXES: np.array([f[1] for f in faces], np.float32),
        engine_out.FACE_SCORES: np.array([f[0] for f in faces], np.float32),
        engine_out.FACE_LANDMARKS: np.array([f[2] for f in faces], np.float32),
        engine_out.FACE_BLUR_SUMS: np.array(
            [_sums_row(int(_area_f32(b))) for _, b, _ in faces], np.int64
        ),
        engine_out.FACE_EMBEDDINGS: _vectors(n, FACE_DIM),
        engine_out.FACE_EMBEDDED: np.ones(n, np.bool_),
    }


def _expression_tensors(plan: wire.EnginePlan) -> dict[str, Any]:
    """One row per face (the plan's ``given`` faces, else the stub's faces): ``[0.25, 0.75]`` for a face
    with the detector's points, NaN (not judged) for one without (``expression_tensor`` in ``stub.rs``)."""
    given = plan.expressions.given if plan.expressions is not None else None
    if given is not None:
        judged = [g.landmarks is not None for g in given]
    else:
        judged = [True] * len(_face_tensors(plan)[engine_out.FACE_SCORES])
    rows = [[0.25, 0.75] if j else [np.nan, np.nan] for j in judged]
    return {
        engine_out.FACE_EXPRESSIONS: np.array(rows, np.float32).reshape(-1, 2),
        engine_out.FACE_EXPRESSED: np.array(judged, np.bool_),
    }


def raw_of(name: str, value: Any) -> bytes:
    """The ``raw_output_contents`` element of a tensor."""
    if engine_out.OUTPUT_DATATYPES[name] == 'BYTES':
        return bytes(serialize_byte_tensor(np.array(list(value), dtype=np.object_)).item())
    return np.ascontiguousarray(value, dtype=_NUMPY[engine_out.OUTPUT_DATATYPES[name]]).tobytes()


def shape_of(name: str, value: Any) -> list[int]:
    if engine_out.OUTPUT_DATATYPES[name] == 'BYTES':
        return [len(value)]
    return list(np.asarray(value).shape)


_NUMPY = {
    'FP64': np.float64,
    'FP32': np.float32,
    'INT32': np.int32,
    'INT64': np.int64,
    'BOOL': np.bool_,
}


# ----------------------------------------------------------------------------- the engine


@dataclass
class Settings:
    max_in_flight: int = 8
    request_deadline: float = 1.0
    max_message_mib: int = 64
    drain_seconds: float = 5.0


def _sample_map(text: str, family: str, label: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith(f'{family}{{{label}="'):
            head, value = line.rsplit(' ', 1)
            out[head.split('"')[1]] = float(value)
    return out


class RustEngine:
    """The release binary in stub mode on free ports, stopped by the exact process it started."""

    target: str

    def __init__(
        self,
        binary: Path,
        tmp: Path,
        settings: Settings,
        extra_env: dict[str, str] | None = None,
        args: tuple[str, ...] = (),
    ) -> None:
        self.channel: grpc.aio.Channel | None = None
        port, metrics = free_ports(2)
        self.target = f'127.0.0.1:{port}'
        self.metrics_url = f'http://127.0.0.1:{metrics}/metrics'
        self.not_ready_file = tmp / f'not-ready-{port}'
        self.log = tmp / f'engine-{port}.log'
        env = {
            'PATH': os.environ.get('PATH', ''),
            'OP_FRAME_ENGINE_PORT': str(port),
            'OP_FRAME_ENGINE_METRICS_PORT': str(metrics),
            'OP_FRAME_ENGINE_MAX_IN_FLIGHT': str(settings.max_in_flight),
            'OP_FRAME_ENGINE_REQUEST_DEADLINE_SECONDS': str(settings.request_deadline),
            'OP_FRAME_ENGINE_CALL_TIMEOUT_SECONDS': str(min(15.0, settings.request_deadline)),
            'OP_FRAME_ENGINE_MAX_MESSAGE_MIB': str(settings.max_message_mib),
            'OP_FRAME_ENGINE_DRAIN_SECONDS': str(settings.drain_seconds),
            'OP_FRAME_ENGINE_HEALTH_SECONDS': '0.1',
            **(extra_env or {}),
        }
        self._log = self.log.open('wb')
        self.proc = subprocess.Popen(  # the release binary of this checkout, a fixed argument list
            [str(binary), '--pipeline', 'stub', '--stub-not-ready-file', str(self.not_ready_file), *args],
            env=env, stdout=self._log, stderr=subprocess.STDOUT,
        )  # fmt: skip

    def stub(self) -> service_pb2_grpc.GRPCInferenceServiceStub:
        """A raw KServe stub on its own channel, unlimited message sizes."""
        if self.channel is None:
            self.channel = grpc.aio.insecure_channel(
                self.target,
                options=[
                    ('grpc.max_send_message_length', -1),
                    ('grpc.max_receive_message_length', -1),
                ],
            )
        return service_pb2_grpc.GRPCInferenceServiceStub(self.channel)

    async def close_channel(self) -> None:
        if self.channel is not None:
            await self.channel.close()
            self.channel = None

    def output(self) -> str:
        return self.log.read_text(errors='replace')

    async def wait_started(self) -> None:
        end = time.monotonic() + START_TIMEOUT_S
        while time.monotonic() < end:
            if self.proc.poll() is not None:
                raise AssertionError(
                    f'the engine exited with {self.proc.returncode}:\n{self.output()}'
                )
            try:
                reply = await self.stub().ServerLive(service_pb2.ServerLiveRequest(), timeout=1.0)
            except grpc.aio.AioRpcError:
                await asyncio.sleep(0.05)
                continue
            if reply.live:
                return
        raise AssertionError(
            f'the engine did not start within {START_TIMEOUT_S} s:\n{self.output()}'
        )

    async def wait_model_ready(self, want: bool, *, timeout: float = 10.0) -> None:
        """Until ``ModelReady`` answers ``want`` (the health tick has probed), bounded."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            reply = await self.stub().ModelReady(
                service_pb2.ModelReadyRequest(name=wire.MODEL_NAME)
            )
            if reply.ready == want:
                return
            await asyncio.sleep(0.05)
        raise AssertionError(f'ModelReady did not turn {want} within {timeout} s')

    async def set_ready(self, ready: bool) -> None:
        if ready:
            self.not_ready_file.unlink(missing_ok=True)
        else:
            self.not_ready_file.write_bytes(b'')
        await self.wait_model_ready(ready)

    async def begin_drain(self) -> None:
        self.proc.send_signal(signal.SIGTERM)

    async def _scrape(self) -> str:
        async with httpx.AsyncClient(timeout=5.0) as http:
            return (await http.get(self.metrics_url)).text

    async def deadlines(self) -> dict[str, float]:
        return _sample_map(await self._scrape(), 'op_frame_engine_request_deadlines_total', 'stage')

    async def overloads(self) -> dict[str, float]:
        return _sample_map(await self._scrape(), 'op_frame_engine_overloads_total', 'cause')

    async def in_flight(self) -> int:
        for line in (await self._scrape()).splitlines():
            if line.startswith('op_frame_engine_in_flight '):
                return int(float(line.split()[1]))
        raise AssertionError('the metrics hold no op_frame_engine_in_flight')

    async def stop(self) -> None:
        await self.close_channel()
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                await asyncio.to_thread(self.proc.wait, STOP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                self.proc.kill()  # this Popen's own pid
                await asyncio.to_thread(self.proc.wait, STOP_TIMEOUT_S)
        self._log.close()


# ----------------------------------------------------------------------------- requests

DETECTOR = {'model': 'det', 'input_size': 640, 'letterbox_fill': 114}
EMBED = {'model': 'pe', 'size': 336}
CROP_EMBED = {'model': 'pe_crop', 'size': 224, 'batch': 32}
FACES = {'detector': 'scrfd', 'input_size': 640, 'recogniser': 'arcface', 'batch': 32,
         'score_min': 0.5, 'nms': 0.4, 'max_faces': 128}  # fmt: skip
OCR = {
    'detector': 'ocr_det',
    'recogniser': 'ocr_rec',
    'batch': 16,
    'max_lines': 128,
    'det_side': 736,
}
PHOTO = b'\xff\xd8photo'


def plan_text(branches: list[str], **over: Any) -> str:
    body: dict[str, Any] = {'version': 1, 'branches': branches, 'crops': 'none', **over}
    for branch, key, spec in (
        ('detect', 'detector', DETECTOR), ('embed_frame', 'embed', EMBED),
        ('embed_crops', 'crop_embed', CROP_EMBED), ('faces', 'faces', FACES), ('ocr', 'ocr', OCR),
    ):  # fmt: skip
        if branch in branches:
            body.setdefault(key, spec)
    return json.dumps(body)


INGEST = plan_text(['detect', 'embed_frame', 'embed_crops'], crops='inline')
FRAME = plan_text(['detect', 'embed_frame'])


def inputs(image: bytes, plan: str, boxes: np.ndarray | None = None) -> list[InferInput]:
    made = []
    for name, value in ((wire.IMAGE, image), (wire.PLAN, plan.encode())):
        tensor = InferInput(name, [1], 'BYTES')
        tensor.set_data_from_numpy(np.array([value], dtype=np.object_))
        made.append(tensor)
    if boxes is not None:
        tensor = InferInput(wire.BOXES, list(boxes.shape), 'FP64')
        tensor.set_data_from_numpy(boxes)
        made.append(tensor)
    return made
