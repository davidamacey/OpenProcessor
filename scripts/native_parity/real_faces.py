#!/usr/bin/env python3
"""Inputs, references and judgements of the real-weights face parity runs (plan section 7, rungs 3 and 4).

    real_faces.py wider      --out DIR --wider DIR [--count 200] [--hw 384x640]   # WIDER FACE val, letterboxed to 640 or a rect
    real_faces.py lfw        --out DIR --lfw DIR --npz lfw.npz [--count 1500]   # aligned 112 x 112 faces
    real_faces.py ort-scrfd  --model scrfd.onnx --input DIR/wider640 --out ref.npz
    real_faces.py judge-scrfd   --ref ref.npz --input DIR/wider640 --fp32 PREFIX32 --fp16 PREFIX16
    real_faces.py judge-arcface --input DIR/lfw112 --fp32 PREFIX32 --fp16 PREFIX16

``PREFIX*`` is the ``OP_REAL_OUT`` of ``faces_rs/tests/real_model_gpu.rs`` (``<prefix>.b8.f32`` is every run in a
batch of 8, ``<prefix>.b1.f32`` every image alone). A raw head file holds, per image and per level of stride 8, 16
and 32, the scores, the box distances (four per anchor, in strides) and the key point offsets (ten per anchor).

The SCRFD decode is insightface's (``scrfd.py``: anchor centres at ``(x * stride, y * stride)``, two anchors per
cell, a box is the centre plus or minus its four distances times the stride, score threshold 0.5, non-maximum
suppression at IoU 0.4). The task metric is the recall of WIDER FACE val faces by size, judged on the letterboxed
image the model sees, with a paired bootstrap over images between the FP32 and FP16 runs.

Docs read: ONNX Runtime 1.30 ``InferenceSession``, OpenCV ``cv2.resize`` (``INTER_AREA``), WIDER FACE annotation
format (``wider_face_split/readme.txt``), NumPy ``random.Generator.integers``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.native_parity._common import GateInputError, parse_hw


STRIDES = (8, 16, 32)
ANCHORS = 2
SCORE_THRESHOLD = 0.5
NMS_IOU = 0.4
MATCH_IOU = 0.5
LETTERBOX_FILL = 114
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


class FacesInputError(RuntimeError):
    """An input the run cannot use."""


def _read_rgb(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as img:
        return np.asarray(img.convert('RGB'))


def _write_family(out: Path, name: str, planes: np.ndarray, meta: dict[str, Any]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f'{name}.u8').write_bytes(planes.tobytes())
    meta = {'n': len(planes), 'h': planes.shape[2], 'w': planes.shape[3], **meta}
    (out / f'{name}.json').write_text(json.dumps(meta) + '\n')
    print(f'{name}: {len(planes)} x 3 x {planes.shape[2]} x {planes.shape[3]}')


def _read_family(base: Path) -> tuple[np.ndarray, dict[str, Any]]:
    meta = json.loads(base.with_suffix('.json').read_text())
    raw = np.fromfile(base.with_suffix('.u8'), dtype=np.uint8)
    return raw.reshape(meta['n'], 3, meta['h'], meta['w']), meta


# ---- inputs ---------------------------------------------------------------------------------------------


def _wider_annotations(split: Path) -> list[tuple[str, np.ndarray]]:
    """``(image path, [[x, y, w, h, blur, expression, illumination, invalid, occlusion, pose], ..])`` in file order."""
    lines = (split / 'wider_face_val_bbx_gt.txt').read_text().splitlines()
    rows, at = [], 0
    while at < len(lines):
        name, count = lines[at], int(lines[at + 1])
        # A file with no face still has one all-zero line.
        take = max(count, 1)
        boxes = np.array(
            [[float(v) for v in line.split()] for line in lines[at + 2 : at + 2 + take]]
        )
        rows.append((name, boxes[:count]))
        at += 2 + take
    return rows


def _fit(h: int, w: int, hw: tuple[int, int]) -> tuple[float, int, int, int, int]:
    """``(scale, new height, new width, top, left)`` of an ``h x w`` photo letterboxed into ``hw``: one scale,
    the margin of each axis split on that axis (the engine's ``letterbox_rect``)."""
    scale = min(hw[0] / h, hw[1] / w)
    nh, nw = round(h * scale), round(w * scale)
    return scale, nh, nw, (hw[0] - nh) // 2, (hw[1] - nw) // 2


def wider(args: argparse.Namespace) -> None:
    import cv2

    hw = parse_hw(args.hw)
    root = args.wider
    rows = _wider_annotations(root / 'wider_face_split')
    # Every k-th photo so the set spans the 61 event folders.
    step = max(len(rows) // args.count, 1)
    chosen = rows[::step][: args.count]
    planes, sources, gt = [], [], []
    for name, boxes in chosen:
        rgb = _read_rgb(root / 'WIDER_val' / 'images' / name)
        h, w = rgb.shape[:2]
        scale, nh, nw, top, left = _fit(h, w, hw)
        canvas = np.full((*hw, 3), LETTERBOX_FILL, dtype=np.uint8)
        canvas[top : top + nh, left : left + nw] = cv2.resize(
            rgb, (nw, nh), interpolation=cv2.INTER_AREA
        )
        planes.append(canvas.transpose(2, 0, 1))
        sources.append(name)
        faces = []
        for x, y, bw, bh, blur, _expression, _illumination, invalid, _occlusion, _pose in boxes:
            if invalid or bw < 1 or bh < 1:
                continue
            faces.append(
                [
                    x * scale + left,
                    y * scale + top,
                    (x + bw) * scale + left,
                    (y + bh) * scale + top,
                    blur,
                ]
            )
        gt.append(faces)
    name = 'wider640' if hw == (640, 640) else f'wider{hw[0]}x{hw[1]}'
    _write_family(
        args.out, name, np.ascontiguousarray(np.stack(planes)), {'sources': sources, 'gt': gt}
    )


def lfw(args: argparse.Namespace) -> None:
    import cv2

    data = np.load(args.npz, allow_pickle=True)
    files, identity = data['files'], data['identity']
    face_img, landmarks, score = data['face_img'], data['landmarks'], data['score']
    best: dict[int, int] = {}
    for face, img in enumerate(face_img):
        if int(img) not in best or score[face] > score[best[int(img)]]:
            best[int(img)] = face
    by_person: dict[str, list[int]] = {}
    for img, face in sorted(best.items()):
        by_person.setdefault(str(identity[img]), []).append(face)
    # People with at least two photos, so a probe has a true match in the gallery.
    keep = [(p, faces) for p, faces in sorted(by_person.items()) if len(faces) >= 2]
    chosen: list[tuple[str, int]] = []
    for person, faces in keep:
        chosen.extend((person, f) for f in faces[:5])
        if len(chosen) >= args.count:
            break
    chosen = chosen[: args.count]
    planes, who = [], []
    for person, face in chosen:
        rgb = _read_rgb(args.lfw / str(files[face_img[face]]))
        # The landmarks are fractions of the photo's width and height.
        points = np.asarray(landmarks[face], dtype=np.float32).reshape(5, 2) * np.array(
            [rgb.shape[1], rgb.shape[0]], dtype=np.float32
        )
        matrix, _ = cv2.estimateAffinePartial2D(points, ARCFACE_TEMPLATE, method=cv2.LMEDS)
        crop = cv2.warpAffine(rgb, matrix, (112, 112), flags=cv2.INTER_LINEAR)
        planes.append(crop.transpose(2, 0, 1))
        who.append(person)
    _write_family(args.out, 'lfw112', np.ascontiguousarray(np.stack(planes)), {'identity': who})


# ---- references and decoding ----------------------------------------------------------------------------


def ort_scrfd(args: argparse.Namespace) -> None:
    """ONNX Runtime CPU FP32 on the raw-head graph, in the file layout of ``real_model_gpu.rs``."""
    import onnxruntime as ort

    planes, _ = _read_family(args.input)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(args.model), options, providers=['CPUExecutionProvider'])
    name = session.get_inputs()[0].name

    per_image = []
    names = [o.name for o in session.get_outputs()]
    for image in planes:
        x = ((image.astype(np.float32) - 127.5) / 128.0)[None]
        got = dict(zip(names, session.run(names, {name: x}), strict=True))
        # The exported graph's outputs have numeric names. The shipped layout is the three scores, the three
        # boxes and the three key points, each by growing stride: the width of a head and its row count say
        # which is which.
        rows = sorted(got.values(), key=lambda g: (g.shape[-1], -g.shape[0]))
        if [g.shape[-1] for g in rows] != [1] * 3 + [4] * 3 + [10] * 3:
            raise FacesInputError(
                f'not the nine raw heads of the detector: {[g.shape for g in rows]}'
            )
        # The engine's file is level by level: scores, boxes and key points of stride 8, then of 16, then of 32.
        per_image.append(
            np.concatenate(
                [rows[kind * 3 + level].reshape(-1) for level in range(3) for kind in range(3)]
            )
        )
    np.savez(args.out, heads=np.stack(per_image).astype('<f4'))
    print(f'{len(per_image)} images, {per_image[0].size} values each')


def _split(flat: np.ndarray, hw: tuple[int, int]) -> list[dict[str, Any]]:
    """The three levels of one image's flattened heads."""
    levels, at = [], 0
    for stride in STRIDES:
        cells = (hw[0] // stride) * (hw[1] // stride) * ANCHORS
        level: dict[str, Any] = {'stride': stride}
        for kind, width in (('scores', 1), ('boxes', 4), ('points', 10)):
            level[kind] = flat[at : at + cells * width].reshape(cells, width)
            at += cells * width
        levels.append(level)
    return levels


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of one box ``a`` against rows ``b`` (``x1 y1 x2 y2``)."""
    w = np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0])
    h = np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1])
    inter = np.clip(w, 0, None) * np.clip(h, 0, None)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return np.asarray(inter / np.maximum(union, 1e-9))


def decode(flat: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """Faces ``[x1, y1, x2, y2, score]`` after the score threshold and non-maximum suppression."""
    boxes, scores = [], []
    for level in _split(flat, hw):
        stride = level['stride']
        width = hw[1] // stride
        cells = np.arange(len(level['scores'])) // ANCHORS
        cx, cy = (cells % width) * stride, (cells // width) * stride
        d = level['boxes'] * stride
        box = np.stack([cx - d[:, 0], cy - d[:, 1], cx + d[:, 2], cy + d[:, 3]], axis=1)
        keep = level['scores'][:, 0] >= SCORE_THRESHOLD
        boxes.append(box[keep])
        scores.append(level['scores'][keep, 0])
    box, score = np.concatenate(boxes), np.concatenate(scores)
    order = np.argsort(-score, kind='stable')
    kept: list[int] = []
    suppressed = np.zeros(len(order), dtype=bool)
    for i, at in enumerate(order):
        if suppressed[i]:
            continue
        kept.append(int(at))
        rest = order[i + 1 :]
        suppressed[i + 1 :] |= _iou(box[at], box[rest]) > NMS_IOU
    return np.concatenate([box[kept], score[kept, None]], axis=1) if kept else np.zeros((0, 5))


# ---- judgements ------------------------------------------------------------------------------------------


def _load_heads(prefix: Path, suffix: str, n: int) -> np.ndarray:
    raw = np.fromfile(f'{prefix}.{suffix}.f32', dtype='<f4')
    return raw.reshape(n, -1)


def _match(ref: np.ndarray, got: np.ndarray, floor: float) -> tuple[list[float], int, int]:
    """IoU of each reference face at ``floor`` or above with its best candidate, and the unmatched counts."""
    ref = ref[ref[:, 4] >= floor]
    got = got[got[:, 4] >= floor]
    ious: list[float] = []
    taken: set[int] = set()
    for face in ref:
        if len(got) == 0:
            ious.append(0.0)
            continue
        overlap = _iou(face[:4], got[:, :4])
        for j in taken:
            overlap[j] = -1.0
        best = int(np.argmax(overlap))
        if overlap[best] >= MATCH_IOU:
            ious.append(float(overlap[best]))
            taken.add(best)
        else:
            ious.append(0.0)
    return ious, sum(i == 0.0 for i in ious), len(got) - len(taken)


def _recall(faces: np.ndarray, truth: list[list[float]], minimum: float) -> tuple[int, int]:
    found = total = 0
    for x1, y1, x2, y2, _blur in truth:
        if min(x2 - x1, y2 - y1) < minimum:
            continue
        total += 1
        if len(faces) and _iou(np.array([x1, y1, x2, y2]), faces[:, :4]).max() >= MATCH_IOU:
            found += 1
    return found, total


def _bootstrap(
    per_image_a: np.ndarray, per_image_b: np.ndarray, resamples: int = 10_000
) -> tuple[float, float, float]:
    """Difference of recalls ``b - a`` (found, total per image) with a 95 % interval over images."""
    rng = np.random.default_rng(14)
    n = len(per_image_a)

    def recall(counts: np.ndarray, index: np.ndarray) -> float:
        picked = counts[index].sum(axis=0)
        return float(picked[0] / max(picked[1], 1))

    full = np.arange(n)
    diff = recall(per_image_b, full) - recall(per_image_a, full)
    draws = np.array(
        [
            recall(per_image_b, i) - recall(per_image_a, i)
            for i in (rng.integers(0, n, n) for _ in range(resamples))
        ]
    )
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(diff), float(low), float(high)


def _size_class(side: float) -> str:
    """The size class of a face by its shorter side in input pixels."""
    if side < 32:
        return 'under 32 px'
    return '32 to 64 px' if side < 64 else '64 px and more'


def judge_scrfd(args: argparse.Namespace) -> int:
    planes, meta = _read_family(args.input)
    hw = (meta['h'], meta['w'])
    n = len(planes)
    ref = np.load(args.ref)['heads']
    runs = {'fp32': args.fp32, 'fp16': args.fp16}
    detections: dict[str, list[np.ndarray]] = {'ort': [decode(ref[i], hw) for i in range(n)]}
    failed = False
    for label, prefix in runs.items():
        if prefix is None:
            continue
        b8, b1 = _load_heads(prefix, 'b8', n), _load_heads(prefix, 'b1', n)
        same = bool(np.array_equal(b8, b1))
        print(f'{label}: batch of 8 equals alone, bit for bit: {same}')
        failed |= not same
        # Per head tensor, in stride units: the largest absolute difference to ONNX Runtime.
        for level_ref, level_got in zip(_split_all(ref, hw), _split_all(b8, hw), strict=True):
            for kind in ('scores', 'boxes', 'points'):
                print(
                    f'  {label} stride {level_ref["stride"]:>2} {kind:<6} max abs vs ORT '
                    f'{np.abs(level_ref[kind] - level_got[kind]).max():.3e}'
                )
        detections[label] = [decode(b8[i], hw) for i in range(n)]
        found = missed = extra = 0
        worst, steps = 1.0, 0.0
        by_size: dict[str, list[float]] = {}
        for r, g in zip(detections['ort'], detections[label], strict=True):
            ious, lost, spare = _match(r, g, SCORE_THRESHOLD)
            found += len(ious) - lost
            missed += lost
            extra += spare
            worst = min([worst, *[i for i in ious if i > 0]])
            for face in r:
                near = _iou(face[:4], g[:, :4]) if len(g) else np.zeros(0)
                if len(near) and near.max() >= MATCH_IOU:
                    steps = max(steps, abs(float(g[int(near.argmax()), 4]) - float(face[4])))
                    side = min(face[2] - face[0], face[3] - face[1])
                    by_size.setdefault(_size_class(float(side)), []).append(float(near.max()))
        print(
            f'  {label} faces vs ORT at score {SCORE_THRESHOLD}: found {found}, missing {missed}, extra {extra}, '
            f'min box IoU {worst:.4f}, max score difference {steps:.2e}'
        )
        for name, ious in sorted(by_size.items()):
            print(
                f'    faces of {name}: {len(ious)}, box IoU min {min(ious):.4f}, '
                f'1st percentile {np.percentile(ious, 1):.4f}, median {np.median(ious):.5f}'
            )
    for minimum in (40, 96):
        counts = {
            label: np.array(
                [_recall(f, truth, minimum) for f, truth in zip(faces, meta['gt'], strict=True)]
            )
            for label, faces in detections.items()
        }
        line = ', '.join(
            f'{label} {c[:, 0].sum()}/{c[:, 1].sum()} = {c[:, 0].sum() / max(c[:, 1].sum(), 1):.4f}'
            for label, c in counts.items()
        )
        print(f'WIDER val recall of faces of at least {minimum} px: {line}')
        if 'fp32' in counts and 'fp16' in counts:
            diff, low, high = _bootstrap(counts['fp32'], counts['fp16'])
            print(
                f'  FP16 minus FP32 recall {diff:+.4f}, 95 % interval ({low:+.4f}, {high:+.4f}) over {n} images'
            )
    return 1 if failed else 0


def _split_all(heads: np.ndarray, hw: tuple[int, int]) -> list[dict[str, Any]]:
    """The levels of every image of input size ``hw``, concatenated per tensor."""
    per = [_split(row, hw) for row in heads]
    return [
        {
            'stride': STRIDES[k],
            **{
                kind: np.concatenate([p[k][kind] for p in per])
                for kind in ('scores', 'boxes', 'points')
            },
        }
        for k in range(len(STRIDES))
    ]


def judge_arcface(args: argparse.Namespace) -> int:
    _, meta = _read_family(args.input)
    who = np.array(meta['identity'])
    n = len(who)
    fp32 = _load_heads(args.fp32, 'b8', n)
    fp16 = _load_heads(args.fp16, 'b8', n)
    alone = _load_heads(args.fp16, 'b1', n)
    print(f'fp16 batch of 8 equals alone, bit for bit: {bool(np.array_equal(fp16, alone))}')

    def unit(x: np.ndarray) -> np.ndarray:
        return np.asarray(x / np.linalg.norm(x, axis=1, keepdims=True))

    a, b = unit(fp32), unit(fp16)
    cosine = (a * b).sum(axis=1)
    print(
        f'cosine of each face, FP16 against FP32: min {cosine.min():.7f}, median {np.median(cosine):.7f} ({n} faces)'
    )

    def ranking(e: np.ndarray) -> np.ndarray:
        sim = e @ e.T
        np.fill_diagonal(sim, -2.0)
        return np.argsort(-sim, axis=1, kind='stable')

    r32, r16 = ranking(a), ranking(b)
    top1 = (r32[:, 0] == r16[:, 0]).mean()
    top10 = np.mean([set(r32[i, :10]) == set(r16[i, :10]) for i in range(n)])
    same_order = np.mean([np.array_equal(r32[i, :10], r16[i, :10]) for i in range(n)])
    print(
        f'ranking of the other {n - 1} faces: same nearest {top1:.4f}, same ten nearest {top10:.4f}, same order of ten {same_order:.4f}'
    )
    for label, order in (('fp32', r32), ('fp16', r16)):
        print(f'  {label} rank-1 identification {np.mean(who[order[:, 0]] == who):.4f}')
    return 0 if cosine.min() >= 0.9999 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('wider')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--wider', type=Path, required=True)
    p.add_argument('--count', type=int, default=200)
    p.add_argument(
        '--hw', default='640x640', help='HxW of the input: 640x640 or a rect of the shape set'
    )
    p.set_defaults(run=wider)
    p = sub.add_parser('lfw')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--lfw', type=Path, required=True)
    p.add_argument('--npz', type=Path, required=True)
    p.add_argument('--count', type=int, default=1500)
    p.set_defaults(run=lfw)
    p = sub.add_parser('ort-scrfd')
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.set_defaults(run=ort_scrfd)
    p = sub.add_parser('judge-scrfd')
    p.add_argument('--ref', type=Path, required=True)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--fp32', type=Path)
    p.add_argument('--fp16', type=Path)
    p.set_defaults(run=judge_scrfd)
    p = sub.add_parser('judge-arcface')
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--fp32', type=Path, required=True)
    p.add_argument('--fp16', type=Path, required=True)
    p.set_defaults(run=judge_arcface)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.run(args) or 0)
    except (FacesInputError, GateInputError) as error:
        print(f'error: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
