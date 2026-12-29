"""GPU tier: the frame engine's ``faces`` and ``face_embed`` branches against the reference path.

The reference is InsightFace ``v0.7`` (``SCRFD.detect`` + ``norm_crop`` + ``ArcFaceONNX``) run on the
CPU around the served uint8 models, called as tensor models: OpenCV decode, the letterbox (top-left,
``cv2.resize``), the same anchor decode and NMS (``tests/gpu/scrfd.py``, numpy), ``cv2.warpAffine`` to the
ArcFace template. The uint8 builds apply the source graphs' normalisations (``(x - 127.5) / 128`` and
``(x - 127.5) / 127.5``) in the graph, so their RGB planes are the same input as the reference's float blobs. The FP32
pair (``scrfd_10g_bnkps``, ``arcface_w600k_r50``) is not served natively (plan 00 section 5.2): every native
session reads uint8 planes and refuses its float input by name. The engine decodes with nvJPEG, resamples
and warps on the GPU and calls its uint8 builds. For a face reduced to 112 pixels the engine
averages ``n x n`` bilinear taps per output pixel (an area filter; the reference samples once and
aliases), so its oracle there is the same warp at ``n x 112`` reduced by ``INTER_AREA``.

The engine under test is the native one, through ``OP_TEST_FRAME_ENGINE_GRPC``.

Run (needs the engine and its model server with the uint8 builds):

    OP_TEST_MODEL_GRPC=127.0.0.1:4731 OP_TEST_FRAME_ENGINE_GRPC=127.0.0.1:4744 \\
    OP_TEST_FACE_DETECTOR=<uint8 SCRFD> OP_TEST_FACE_RECOGNISER=<uint8 ArcFace> \\
    OP_TEST_FACE_IMAGES=<dir of public JPEGs with faces> \\
        .venv/bin/python -m pytest tests/gpu/test_gpu_faces.py -q --no-cov -m gpu

A missing setting or an unreachable server FAILS these tests; they are never skipped.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from src.config.engine_client import engine_headers
from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire
from tests.gpu import alignment, scrfd


pytestmark = pytest.mark.gpu

SAMPLE = Path(__file__).resolve().parents[1] / 'fixtures' / 'sample_image.jpg'
#: the models the module calls, loaded first when the engine did not preload them (conftest.py): the engine's uint8
#: builds, which the plan and the reference both call (an unset name fails the test that reads it)
ENGINE_MODELS = (
    os.environ.get('OP_TEST_FACE_DETECTOR', ''),
    os.environ.get('OP_TEST_FACE_RECOGNISER', ''),
)
N_IMAGES = 40
BOX_ATOL_PX = 1.0  # same detector at the same size: decode and resample differences only
COSINE_P01_MIN = 0.995  # the F1 gate, against the oracle of each face
#: A candidate's score, engine against reference. nvJPEG and the GPU bilinear give the detector
#: other pixels than OpenCV, which moves its FP16 scores (steps of 2**-11 near 0.9): over the 40
#: tiled photos of RR12 the median gap was one step, the largest 0.0093 (19 steps).
SCORE_ATOL = 0.02
SCORE_MIN, NMS, MAX_FACES = 0.5, 0.4, 128
#: ``max_faces`` of the plan that returns every candidate (``nms`` 1.0 suppresses nothing)
ALL_CANDIDATES = 100_000
#: detector passes per engine call (`PASSES_PER_CALL` in engine/crates/frame_engine/src/branches/faces/mod.rs)
PASSES_PER_CALL = 8


def _env(name: str) -> str:
    value = os.environ.get(name, '')
    if not value:
        pytest.fail(f'{name} is not set (docstring)')
    return value


@pytest.fixture(scope='module')
def clients() -> tuple[Any, Any]:
    import tritonclient.grpc as grpcclient

    return (
        grpcclient.InferenceServerClient(_env('OP_TEST_MODEL_GRPC')),
        grpcclient.InferenceServerClient(_env('OP_TEST_FRAME_ENGINE_GRPC')),
    )


def _faces_plan(**extra: float) -> str:
    faces = {
        'detector': _env('OP_TEST_FACE_DETECTOR'),
        'input_size': 640,
        'recogniser': _env('OP_TEST_FACE_RECOGNISER'),
        'batch': 32,
        'score_min': SCORE_MIN,
        'nms': NMS,
        'max_faces': MAX_FACES,
        **extra,
    }
    return json.dumps({'version': 1, 'branches': ['faces', 'face_embed'], 'crops': 'none',
                       'faces': faces})  # fmt: skip


def _engine(client: Any, data: bytes, plan: str | None = None) -> dict[str, Any]:
    import tritonclient.grpc as grpcclient

    inputs = []
    for name, value in ((wire.IMAGE, data), (wire.PLAN, (plan or _faces_plan()).encode())):
        inp = grpcclient.InferInput(name, [1], 'BYTES')
        inp.set_data_from_numpy(np.array([value], dtype=np.object_))
        inputs.append(inp)
    res = client.infer(wire.MODEL_NAME, inputs, client_timeout=120, headers=engine_headers())
    assert res.as_numpy(engine_out.STATUS)[0].decode() == 'ok'
    states = wire.decode_branch_status(res.as_numpy(engine_out.BRANCH_STATUS)[0])
    assert states == {'faces': ('ok', ''), 'face_embed': ('ok', '')}
    names = (*engine_out.BRANCH_OUTPUTS['faces'], *engine_out.BRANCH_OUTPUTS['face_embed'])
    return {n: res.as_numpy(n) for n in names}


def _aligned(img: np.ndarray, lmk: np.ndarray) -> np.ndarray:
    """The reference's ``norm_crop``, or for a reduced face the area-filtered warp: the warp at
    ``n x 112`` (each big pixel at the centre of one of the ``n x n`` taps) then ``INTER_AREA``."""
    fwd = alignment.estimate(lmk)
    _, taps, _ = alignment.warp_params(lmk[None])
    n = int(taps[0])
    if n == 1:
        return cv2.warpAffine(img, fwd, (112, 112), borderValue=0.0)
    big = n * fwd
    big[:, 2] += (n - 1) / 2
    wide = cv2.warpAffine(img, big, (112 * n, 112 * n), borderValue=0.0)
    return cv2.resize(wide, (112, 112), interpolation=cv2.INTER_AREA)


def _decode(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert img is not None
    return img


def _ref_candidates(
    client: Any, img: np.ndarray, tiles: dict[str, int] | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every pass's detections at ``SCORE_MIN`` in source pixels, before NMS: scores, boxes and
    landmarks ``[n, 5, 2]``. ``tiles`` (``coarse``, ``tile_side``, ``overlap`` of the plan) adds the
    passes the engine adds: the frame in a square of ``coarse`` pixels and, above ``tile_side``,
    overlapping windows of the frame scaled to that side."""
    import tritonclient.grpc as grpcclient

    h, w = img.shape[:2]
    passes = [scrfd.whole_pass(w, h, 640)]
    if tiles:
        passes.append(scrfd.whole_pass(w, h, min(tiles['coarse'], 640)))
        if max(w, h) > tiles['tile_side']:
            passes += scrfd.tile_passes(w, h, 640, tiles['tile_side'] / max(w, h), tiles['overlap'])
    canvases = []
    for p in passes:
        scaled = cv2.resize(img, p.scaled)
        left, top, ww, wh = p.window
        canvas = np.zeros((640, 640, 3), np.uint8)
        canvas[:wh, :ww] = scaled[top : top + wh, left : left + ww]
        canvases.append(canvas[:, :, ::-1].transpose(2, 0, 1))
    # the engine's calls of PASSES_PER_CALL passes, so a batch-dependent answer compares like with like
    parts = []
    for at in range(0, len(passes), PASSES_PER_CALL):
        planes = np.ascontiguousarray(np.stack(canvases[at : at + PASSES_PER_CALL]))
        inp = grpcclient.InferInput('images', list(planes.shape), 'UINT8')
        inp.set_data_from_numpy(planes)
        res = client.infer(
            _env('OP_TEST_FACE_DETECTOR'), [inp], client_timeout=60, headers=engine_headers()
        )
        for i, p in enumerate(passes[at : at + PASSES_PER_CALL]):
            outs = {n: res.as_numpy(n)[i] for n in scrfd.OUTPUT_NAMES}
            parts.append(scrfd.to_source(p, w, h, *scrfd.decode(outs, 640, 640, SCORE_MIN)))
    return (
        np.concatenate([q[0] for q in parts]).astype(np.float32),
        np.concatenate([q[1] for q in parts]).astype(np.float32),
        np.concatenate([q[2] for q in parts]).astype(np.float32),
    )


def _ref_vectors(client: Any, img: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Unit ArcFace vectors of the faces at ``landmarks`` ``[n, 5, 2]``: the reference warp
    (``_aligned``) and the recogniser."""
    import tritonclient.grpc as grpcclient

    if not len(landmarks):
        return np.zeros((0, 512), np.float32)
    crops = np.stack([_aligned(img, k) for k in landmarks])
    x = np.ascontiguousarray(crops[:, :, :, ::-1].transpose(0, 3, 1, 2))
    recogniser = _env('OP_TEST_FACE_RECOGNISER')
    # a crowd photo has more faces than the model's batch: the engine chunks, so the reference does
    step = int(
        client.get_model_config(recogniser, headers=engine_headers()).config.max_batch_size
    ) or len(x)
    rows = []
    for i in range(0, len(x), step):
        inp = grpcclient.InferInput('images', list(x[i : i + step].shape), 'UINT8')
        inp.set_data_from_numpy(np.ascontiguousarray(x[i : i + step]))
        rows.append(
            client.infer(recogniser, [inp], client_timeout=60, headers=engine_headers()).as_numpy(
                'output'
            )
        )
    v = np.concatenate(rows)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _engine_vectors(out: dict[str, Any]) -> np.ndarray:
    """One row per engine face, zeros for a face the engine did not embed."""
    ev = np.zeros((len(out[engine_out.FACE_BOXES]), 512), np.float32)
    if out[engine_out.FACE_EMBEDDED].any():
        ev[out[engine_out.FACE_EMBEDDED]] = out[engine_out.FACE_EMBEDDINGS]
    return ev


def _unmatched(
    boxes: np.ndarray, scores: np.ndarray, other_boxes: np.ndarray, other_scores: np.ndarray
) -> list[str]:
    """The candidates scored ``SCORE_MIN + SCORE_ATOL`` or more that have no candidate on the
    other side within ``BOX_ATOL_PX`` and ``SCORE_ATOL``. Below that floor a candidate's twin may
    fall under ``SCORE_MIN`` on the other side, so its absence proves nothing.

    Measured in RR13: the 8 x 11 px face at x 980, y 288 of
    ``12_Group_Group_12_Group_Group_12_179.jpg`` scores 0.500488 on the reference (OpenCV pixels)
    and 0.499512 on the engine (nvJPEG and GPU bilinear pixels) under the ``rust`` executor, one
    FP16 step (2**-11) on each side of ``SCORE_MIN``, and 0.500000 under ``tensorrt``; the two
    boxes agree within 0.03 px. Over the 444 faces of the 40 photos that pair up at
    ``score_min`` 0.3, the score gap is 0.00049 at the median, 0.0059 at the 99th percentile and
    0.0115 at most, under either executor, inside ``SCORE_ATOL``."""
    out = []
    for b, s in zip(boxes, scores, strict=True):
        if s < SCORE_MIN + SCORE_ATOL:
            continue
        near = np.abs(other_boxes.reshape(-1, 4) - b).max(axis=1, initial=0.0) <= BOX_ATOL_PX
        if not near.any() or np.abs(other_scores[near] - s).min() > SCORE_ATOL:
            out.append(f'{np.round(b, 2).tolist()} at {s:.4f}')
    return out


def test_a_photo_without_a_face_answers_no_face(clients: tuple[Any, Any]) -> None:
    out = _engine(clients[1], SAMPLE.read_bytes())
    assert out[engine_out.FACE_BOXES].shape == (0, 4)
    assert out[engine_out.FACE_EMBEDDINGS].shape[0] == 0
    assert out[engine_out.FACE_OVERFLOW].tolist() == [0]


def test_faces_and_vectors_agree_with_the_reference(clients: tuple[Any, Any]) -> None:
    """The default plan (the whole frame, no tiles) against the reference, checked as
    :func:`_agrees_with_the_reference` says. Catches a colour swap, a normalisation off the
    reference, a shifted letterbox or warp, a filter that is not the area average, an NMS order or
    threshold, and a dropped face.

    Neither answer is compared with the other face by face. A face near ``SCORE_MIN`` is in one
    answer and not the other (RR13, ``_unmatched``), and inside one pass two overlapping candidates
    more than ``BOX_ATOL_PX`` apart can score within one FP16 step, so NMS may keep one on each
    side. Over the 40 photos the six closest such pairs are all within one step (4.9e-4): the
    engine's candidate at 0.658691 on ``12_Group_Group_12_Group_Group_12_249.jpg`` ties its
    suppressor exactly under both executors, as do reference candidates on ``_315`` and ``_519``
    (``rust``) and on ``_434`` and ``_578`` (``tensorrt``)."""
    _agrees_with_the_reference(clients, None)


#: Every pass kind: the whole frame, a coarse square and, above 640 pixels, tiles (so WIDER FACE's
#: 1024-pixel photos are tiled too).
TILED = {'coarse': 320, 'tile_side': 640, 'overlap': 64}


def test_tiled_faces_and_vectors_agree_with_the_reference(clients: tuple[Any, Any]) -> None:
    """A tiled plan against the reference (the same coarse square and tiles), checked as
    :func:`_agrees_with_the_reference` says. Catches a tile grid, an edge drop, a per-axis scale,
    a coarse pass mapped back at the wrong scale, an NMS order or threshold, and a warp that is
    not the reference's.

    The answer is not compared with the reference's answer box by box: across passes NMS keeps
    the best score, and one face seen by two passes can score within one FP16 step in both. On
    ``12_Group_Group_12_Group_Group_12_253.jpg`` (RR12) the face at x 772, y 41 scores 0.887207
    in the whole pass and 0.888184 in the coarse one on the reference (OpenCV pixels), 0.887695
    and 0.887207 on the engine (nvJPEG and GPU bilinear pixels): each pass's box agrees within
    0.05 px, but the coarse box wins on one side and the whole-frame box, 7.25 px taller, on the
    other. The FP32 source model on the CPU puts the two at 0.887287 and 0.887658, 3.7e-4 apart,
    under one FP16 step (4.9e-4): which pass wins such a tie is the pixels' rounding, not the
    engine's logic, so the test checks the two well-conditioned halves the answer is made of."""
    _agrees_with_the_reference(clients, TILED)


def _agrees_with_the_reference(clients: tuple[Any, Any], tiles: dict[str, int] | None) -> None:
    """Under the plan of ``tiles`` (``None``: the whole frame only) the engine's candidates (every
    pass's detections before NMS, asked for with ``nms`` 1.0) and the reference's pair up within
    ``BOX_ATOL_PX`` and ``SCORE_ATOL`` on both sides, from the floor of :func:`_unmatched` up; the
    engine's answer is, to the bit, the reference NMS applied to the engine's own candidates; and
    each answered face has the reference vector at its landmarks (cosine first percentile)."""
    files = sorted(Path(_env('OP_TEST_FACE_IMAGES')).rglob('*.jpg'))[:N_IMAGES]
    assert files, 'OP_TEST_FACE_IMAGES has no JPEG'
    plan = _faces_plan(**(tiles or {}))
    every_plan = _faces_plan(**(tiles or {}), nms=1.0, max_faces=ALL_CANDIDATES)
    cosines: list[float] = []
    faces = 0
    for f in files:
        data = f.read_bytes()
        img = _decode(data)
        rs, rb, _ = _ref_candidates(clients[0], img, tiles)
        every = _engine(clients[1], data, every_plan)
        assert every[engine_out.FACE_OVERFLOW].tolist() == [0], f'{f.name}: candidates past the cap'
        es, eb = every[engine_out.FACE_SCORES], every[engine_out.FACE_BOXES]
        ek = every[engine_out.FACE_LANDMARKS].reshape(-1, 5, 2)
        missing, extra = _unmatched(rb, rs, eb, es), _unmatched(eb, es, rb, rs)
        assert not missing, f'{f.name}: reference candidates the engine lacks: {missing[:5]}'
        assert not extra, f'{f.name}: engine candidates the reference lacks: {extra[:5]}'

        out = _engine(clients[1], data, plan)
        want = scrfd.merge([(es, eb, ek)], NMS, MAX_FACES)
        np.testing.assert_array_equal(out[engine_out.FACE_BOXES], want.boxes, err_msg=f.name)
        np.testing.assert_array_equal(out[engine_out.FACE_SCORES], want.scores, err_msg=f.name)
        np.testing.assert_array_equal(
            out[engine_out.FACE_LANDMARKS].reshape(-1, 5, 2), want.landmarks, err_msg=f.name
        )
        assert out[engine_out.FACE_OVERFLOW].tolist() == [want.overflow], f.name

        rv, ev = _ref_vectors(clients[0], img, want.landmarks), _engine_vectors(out)
        faces += len(rv)
        cosines += [float(a @ b) for a, b in zip(ev, rv, strict=True)]
    assert faces >= 10, f'only {faces} faces in {len(files)} photos'
    assert np.percentile(cosines, 1) >= COSINE_P01_MIN, sorted(cosines)[:5]
