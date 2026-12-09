#!/usr/bin/env python3
"""Judge the files a real-weights harness wrote against the FP32 reference of ``real_oracle.py`` (plan section 7, rung 3).

    real_compare.py yolo   --ref ref/yolo26s-seg.npz --prefix out/yolo26s-seg.fp32 --task segment
    real_compare.py embed  --ref ref/mci.npz --cand out/mci.f32 --dim 512 [--alone out/mci.b1.f32]
    real_compare.py ocr_det --ref ref/det.npz --cand out/det.f32
    real_compare.py ocr_rec --ref ref/rec.npz --cand out/rec.f32 --alone out/rec.b1.f32 --dictionary dict.txt

``embed``, ``ocr_det`` and ``ocr_rec`` are judged by the ``native`` profile of ``scripts/bench/parity_gates.json``
through ``compare.py``'s own metrics (the bars live only there). ``yolo`` rows are matched to the reference's by
class and box overlap; the rung-3 detection bars (box 1e-3 px, score 1e-4, same keep set) apply to ``detect`` and
the same boxes and scores to ``segment`` and ``pose``; the mask and key point figures have no bar in the profile
yet and are printed as measured. The exit code is 1 when a profile check fails, 2 when an input is unusable.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.native_parity import compare
from scripts.native_parity._common import GateInputError, load_npz, load_profile


SCORES = (0.25, 0.05)
MAX_ROWS = 300
MASKS = 16
MATCH_IOU = 0.9


def _f32(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype='<f4')


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0.0) * max(h, 0.0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def match(
    ref: np.ndarray, got: np.ndarray, floor: float
) -> tuple[list[tuple[int, int, float]], int, int]:
    """Pairs ``(ref row, got row, IoU)`` of rows at or above ``floor``, matched by class and best overlap."""
    ref_rows = [i for i in range(len(ref)) if ref[i, 4] >= floor]
    got_rows = [j for j in range(len(got)) if got[j, 4] >= floor]
    taken: set[int] = set()
    pairs = []
    for i in ref_rows:
        best, best_iou = None, MATCH_IOU
        for j in got_rows:
            if j in taken or int(got[j, 5]) != int(ref[i, 5]):
                continue
            iou = _iou(ref[i, :4], got[j, :4])
            if iou >= best_iou:
                best, best_iou = j, iou
        if best is not None:
            taken.add(best)
            pairs.append((i, best, best_iou))
    return pairs, len(ref_rows) - len(pairs), len(got_rows) - len(pairs)


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int(np.logical_or(a, b).sum())
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)


def yolo_report(ref: dict[str, np.ndarray], prefix: str, task: str) -> dict[str, float]:
    got_rows = _f32(Path(f'{prefix}.f32')).reshape(-1, MAX_ROWS, 6)
    n = len(got_rows)
    ref_rows = ref['rows'][:n]
    masks = Path(f'{prefix}.masks.u8')
    got_masks = np.fromfile(masks, dtype=np.uint8) if masks.exists() else None
    kpts = Path(f'{prefix}.kpts.f32')
    got_kpts = _f32(kpts).reshape(n, MAX_ROWS, -1) if kpts.exists() else None
    out: dict[str, float] = {}
    for floor in SCORES:
        found = missing = extra = 0
        box = score = mask_flip = kpt_xy = kpt_vis = 0.0
        min_iou = mask_iou = 1.0
        for k in range(n):
            pairs, lost, added = match(ref_rows[k], got_rows[k], floor)
            missing, extra, found = missing + lost, extra + added, found + len(pairs)
            for i, j, iou in pairs:
                min_iou = min(min_iou, iou)
                box = max(box, float(np.abs(ref_rows[k, i, :4] - got_rows[k, j, :4]).max()))
                score = max(score, abs(float(ref_rows[k, i, 4] - got_rows[k, j, 4])))
                if task == 'segment' and got_masks is not None and i < MASKS and j < MASKS:
                    h, w = ref['masks'].shape[2:]
                    mine = got_masks.reshape(n, MASKS, h, w)[k, j]
                    theirs = ref['masks'][k, i]
                    mask_iou = min(mask_iou, _mask_iou(mine > 0, theirs > 0))
                    mask_flip = max(
                        mask_flip, float((mine > 0).ravel().__xor__((theirs > 0).ravel()).mean())
                    )
                if task == 'pose' and got_kpts is not None:
                    want = ref['keypoints'][k, i]
                    have = got_kpts[k, j].reshape(want.shape)
                    kpt_xy = max(kpt_xy, float(np.abs(want[:, :2] - have[:, :2]).max()))
                    if want.shape[1] == 3:
                        kpt_vis = max(kpt_vis, float(np.abs(want[:, 2] - have[:, 2]).max()))
        tag = f's{floor:g}'
        out |= {
            f'{tag}.rows_found': found,
            f'{tag}.rows_missing': missing,
            f'{tag}.rows_extra': extra,
            f'{tag}.min_iou': min_iou,
            f'{tag}.box_max_abs_px': box,
            f'{tag}.score_max_abs': score,
        }
        if task == 'segment':
            out |= {f'{tag}.mask_iou_min': mask_iou, f'{tag}.mask_pixels_differing_max': mask_flip}
        if task == 'pose':
            out |= {f'{tag}.kpt_xy_max_abs_px': kpt_xy, f'{tag}.kpt_visibility_max_abs': kpt_vis}
    alone = Path(f'{prefix}b1.f32')
    if alone.exists():  # the first image run alone against the same image in the batch
        first = _f32(alone).reshape(-1, MAX_ROWS, 6)[0]
        out['bi1.first_image_rows_bit_identical'] = float(bit_identity(got_rows[0], first))
    return out


def bit_identity(whole: np.ndarray, alone: np.ndarray) -> bool:
    return whole.shape == alone.shape and bool(
        (whole.view(np.uint32) == alone.view(np.uint32)).all()
    )


def embed_report(ref: np.ndarray, cand: np.ndarray, alone: np.ndarray | None) -> dict[str, float]:
    metrics = compare.metrics_embed({'vectors': ref}, {'vectors': cand})
    metrics['max_abs'] = float(np.abs(ref.astype(np.float64) - cand).max())
    if alone is not None:
        metrics['batch_equals_alone_bits'] = float(bit_identity(cand, alone))
    return metrics


def ctc_texts(probs: np.ndarray, blank: int = 0) -> np.ndarray:
    """Greedy CTC reading (collapse repeats, drop blanks) of ``[N, T, C]`` as strings of class ids."""
    best = probs.argmax(-1)
    texts = []
    for row in best:
        ids = [int(c) for k, c in enumerate(row) if c != blank and (k == 0 or c != row[k - 1])]
        texts.append(' '.join(map(str, ids)))
    return np.array(texts)


def judge(family: str, metrics: dict[str, float], only: set[str] | None = None) -> int:
    """The profile's checks of ``family`` (``only``: those on these metrics) against ``metrics``."""
    profile = load_profile()
    if only is not None:
        profile = {**profile, 'checks': [c for c in profile['checks'] if c.get('metric') in only]}
    rows = compare.evaluate(profile, family, {k: v for k, v in metrics.items() if '.' in k})
    for row in rows:
        print(row)
    return 1 if any(not row['pass'] for row in rows) else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    y = sub.add_parser('yolo')
    y.add_argument('--ref', type=Path, required=True)
    y.add_argument('--prefix', required=True)
    y.add_argument('--task', choices=('detect', 'segment', 'pose'), required=True)
    for name in ('embed', 'ocr_det', 'ocr_rec'):
        p = sub.add_parser(name)
        p.add_argument('--ref', type=Path, required=True)
        p.add_argument('--cand', type=Path, required=True)
        p.add_argument('--alone', type=Path)
        p.add_argument('--key', default='out0')
        if name == 'embed':
            p.add_argument('--dim', type=int, required=True)
        if name == 'ocr_rec':
            p.add_argument('--classes', type=int, required=True)
            p.add_argument(
                '--softmax',
                action='store_true',
                help='the engine writes logits, the reference probabilities',
            )
    args = parser.parse_args(argv)
    try:
        ref = load_npz(args.ref)
        if args.command == 'yolo':
            for key, value in yolo_report(ref, args.prefix, args.task).items():
                print(f'{key} {value:.6g}')
            return 0
        want = ref[args.key].astype(np.float64)
        cand = _f32(args.cand)
        alone = _f32(args.alone) if args.alone else None
        if args.command == 'embed':
            want, cand = want.reshape(-1, args.dim), cand.reshape(-1, args.dim)
            metrics = embed_report(
                want, cand, alone.reshape(-1, args.dim) if alone is not None else None
            )
            for key, value in metrics.items():
                print(f'{key} {value:.8g}')
            return judge('embed', metrics)
        if args.command == 'ocr_det':
            cand = cand.reshape(want.shape)
            metrics = {'ocr_det.map_max_abs': float(np.abs(want - cand).max())}
            # The detector's cut is 0.3 (DB thresh): pixels on the other side in the engine's map. The
            # profile's box-identity check needs the DB decode of both maps, which this tool does not run.
            metrics['pixels_over_threshold_differing'] = float(((want > 0.3) != (cand > 0.3)).sum())
            metrics['pixels_over_1e-4'] = float((np.abs(want - cand) > 1e-4).sum())
            if alone is not None:
                metrics['batch_equals_alone_bits'] = float(
                    bit_identity(cand.astype('<f4'), alone.reshape(want.shape))
                )
            for key, value in metrics.items():
                print(f'{key} {value:.8g}')
            return judge('ocr_det', metrics, only={'ocr_det.map_max_abs'})
        cand = cand.reshape(want.shape[0], want.shape[1], args.classes)
        raw_cand = cand
        if args.softmax:
            e = np.exp(cand.astype(np.float64) - cand.max(-1, keepdims=True))
            cand = (e / e.sum(-1, keepdims=True)).astype(np.float32)
        golden = {'logits': want, 'texts': ctc_texts(want)}
        metrics = compare.metrics_ocr_rec(golden, {'logits': cand, 'texts': ctc_texts(cand)})
        if alone is not None:
            metrics['batch_equals_alone_bits'] = float(
                bit_identity(raw_cand.astype('<f4'), alone.reshape(raw_cand.shape))
            )
        for key, value in metrics.items():
            print(f'{key} {value:.8g}')
        return judge('ocr_rec', metrics)
    except (GateInputError, OSError, KeyError, ValueError) as exc:
        print(f'INPUT ERROR: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
