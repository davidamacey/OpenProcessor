#!/usr/bin/env python3
"""Run fused detector engines over a pinned image set and save their raw detections.

``--arm detect`` / ``detect_scaleup`` use ``/detect``'s Ultralytics letterbox instead (output
files get the arm as a suffix), for the GPU-6 recall question.

Input for ``detector_quality.py``. The preprocessing is the product's own
(``letterbox_to_square``, fill 114, 640 px), so the boxes are what ingest sees
before the confidence floor. Each model is ``NAME:uint8`` (engine scales in the
graph), ``NAME:fp32`` (this script divides by 255) or ``NAME:gpu_decode`` (detector NAME run by
the ingest GPU decode, the frame engine at ``--engine-url``: it takes the encoded file, decodes and
letterboxes on the GPU and returns the detector rows with its letterbox). Needs ``tritonclient``,
``pillow`` and ``numpy`` (the API image has them); read-only against the frame engine.

    python scripts/bench/detector_capture.py --url 127.0.0.1:4961 \\
        --manifest scripts/datasets/manifests/coco_bench_2000.json \\
        --images /path/to/images --model det_old:fp32 --model det_u8:uint8 --out-dir dets/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
from PIL import Image


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench.letterbox import letterbox_to_square
from scripts.datasets import bench_set
from src.config.engine_client import engine_headers
from src.domain.image_geometry import undo_letterbox


ARMS = ('ingest', 'detect', 'detect_scaleup')
OUTPUTS = ('output0',)
NET = 640


def fused_detections(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The real detections of one image's fused ``[300, 6]`` tensor: boxes (letterbox pixels),
    scores and classes; zero-score padding rows are dropped."""
    real = rows[rows[:, 4] > 0.0]
    return real[:, :4], real[:, 4], real[:, 5]


def detect_letterbox(
    img: Image.Image, size: int, *, scaleup: bool
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """``POST /detect``'s preprocessing (``model_client.infer_fused_detector``): the
    Ultralytics ``LetterBox`` (cv2 resize, fill 114) with ``scaleup`` as given, and the scale
    and pad that method reports. ``scaleup=False`` is the product; ``True`` is the ingest-like
    arm that D-35 weighs; nothing else differs."""
    from ultralytics.data.augment import LetterBox

    rgb = np.asarray(img.convert('RGB'))
    h, w = rgb.shape[:2]
    out = cast(
        'np.ndarray', LetterBox(new_shape=(size, size), auto=False, scaleup=scaleup)(image=rgb)
    )
    scale = min(size / h, size / w)
    if not scaleup:
        scale = min(scale, 1.0)
    pad = ((size - round(w * scale)) / 2.0, (size - round(h * scale)) / 2.0)
    chw = np.ascontiguousarray(np.transpose(out, (2, 0, 1)))[None]
    return chw, float(scale), pad


def preprocess(img: Image.Image, arm: str) -> tuple[np.ndarray, float, tuple[float, float]]:
    if arm == 'ingest':
        return letterbox_to_square(img, NET)
    return detect_letterbox(img, NET, scaleup=arm == 'detect_scaleup')


def decode_row(
    boxes: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    scale: float,
    pad: tuple[float, float],
) -> list[list[float]]:
    """Detections in letterbox pixels mapped to the original image's pixels."""
    out: list[list[float]] = []
    for k in range(len(scores)):
        bx1, by1, bx2, by2 = (float(v) for v in boxes[k])
        x1, y1, x2, y2 = undo_letterbox((bx1, by1, bx2, by2), scale, pad)
        out.append([x1, y1, x2, y2, float(scores[k]), int(classes[k])])
    return out


def gpu_decode_row(client: Any, model: str, data: bytes) -> list[list[float]]:
    """One image through the frame engine with detector ``model`` (a detect-only plan at the
    ingest letterbox). An image it declines (it would take the CPU path in ingest) stops the
    capture: the comparison needs every image from the GPU decode."""
    import tritonclient.grpc as grpcclient

    from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire

    plan = wire.EnginePlan(
        branches=('detect',), detector=wire.DetectorSpec(model, NET, 114)
    ).to_json()
    inputs = []
    for name, value in ((wire.IMAGE, data), (wire.PLAN, plan.encode())):
        inp = grpcclient.InferInput(name, [1], 'BYTES')
        inp.set_data_from_numpy(np.array([value], dtype=np.object_))
        inputs.append(inp)
    result = client.infer(wire.MODEL_NAME, inputs, client_timeout=120, headers=engine_headers())
    status = result.as_numpy(engine_out.STATUS)[0]
    if status not in (b'ok', 'ok'):
        raise SystemExit(f'the frame engine declined an image: {status!r}')
    scale, pad_w, pad_h = (float(v) for v in result.as_numpy(engine_out.LETTERBOX))
    boxes = result.as_numpy(engine_out.DET_BOXES).reshape(-1, 4)
    return decode_row(
        boxes,
        result.as_numpy(engine_out.DET_SCORES),
        result.as_numpy(engine_out.DET_CLASSES),
        scale,
        (pad_w, pad_h),
    )


def run(args: argparse.Namespace) -> int:
    import tritonclient.grpc as grpcclient

    rows = bench_set.manifest_rows(Path(args.manifest))
    client = grpcclient.InferenceServerClient(args.url)
    engine = grpcclient.InferenceServerClient(args.engine_url) if args.engine_url else None
    specs: list[tuple[str, str]] = []
    for m in args.model:
        name, _, dtype = m.partition(':')
        if dtype not in ('uint8', 'fp32', 'gpu_decode'):
            raise SystemExit(f'--model {m!r}: dtype must be uint8, fp32 or gpu_decode')
        if dtype == 'gpu_decode' and engine is None:
            raise SystemExit('--model NAME:gpu_decode needs --engine-url (the frame engine)')
        if dtype == 'gpu_decode' and args.arm != 'ingest':
            raise SystemExit(
                '--arm detect* applies to uint8/fp32 only; gpu_decode is the ingest path'
            )
        specs.append((name, dtype))
    results: dict[str, dict[str, Any]] = {n: {} for n, _ in specs}
    step = args.batch
    for start in range(0, len(rows), step):
        chunk = rows[start : start + step]
        lets = []
        for r in chunk:
            img = Image.open(Path(args.images) / r['file_name']).convert('RGB')
            lets.append(preprocess(img, args.arm))
        batch = np.concatenate([chw for chw, _s, _p in lets], axis=0)
        for name, dtype in specs:
            if dtype == 'gpu_decode':
                for r in chunk:
                    data = (Path(args.images) / r['file_name']).read_bytes()
                    results[name][str(r['image_id'])] = gpu_decode_row(engine, name, data)
                continue
            data = batch if dtype == 'uint8' else batch.astype(np.float32) / np.float32(255.0)
            inp = grpcclient.InferInput('images', list(data.shape), dtype.upper())
            inp.set_data_from_numpy(data)
            res = client.infer(
                name,
                [inp],
                outputs=[grpcclient.InferRequestedOutput(o) for o in OUTPUTS],
                headers=engine_headers(),
            )
            fused = res.as_numpy('output0')
            for i, r in enumerate(chunk):
                _chw, scale, pad = lets[i]
                results[name][str(r['image_id'])] = decode_row(
                    *fused_detections(fused[i]), scale, pad
                )
        sys.stdout.write(f'{min(start + step, len(rows))}/{len(rows)}\n')
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, _ in specs:
        suffix = '' if args.arm == 'ingest' else f'.{args.arm}'
        (out_dir / f'{name}{suffix}.json').write_text(json.dumps(results[name]), encoding='utf-8')
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--url', required=True, help='Frame engine gRPC host:port')
    p.add_argument('--engine-url', help='frame engine gRPC host:port (the gpu_decode models)')
    p.add_argument('--manifest', required=True)
    p.add_argument('--images', required=True)
    p.add_argument('--model', action='append', required=True, metavar='NAME:uint8|fp32|gpu_decode')
    p.add_argument('--out-dir', required=True)
    p.add_argument(
        '--arm',
        choices=ARMS,
        default='ingest',
        help='preprocessing: ingest letterbox, /detect letterbox (scaleup off) or the same with scaleup on',
    )
    p.add_argument('--batch', type=int, default=16)
    return run(p.parse_args(argv))


if __name__ == '__main__':
    raise SystemExit(main())
