#!/usr/bin/env python3
"""Judge the files a real-weights harness wrote against the FP32 reference of ``real_oracle.py`` (plan section 7, rung 3).

    real_compare.py yolo   --ref ref/yolo26s-seg.npz --prefix out/yolo26s-seg.fp32 --task segment
    real_compare.py yolo   --ref ref/yolo26s-obb.npz --prefix out/yolo26s-obb.fp16 --task obb --precision fp16
    real_compare.py embed  --ref ref/mci.npz --cand out/mci.f32 --dim 512 [--alone out/mci.b1.f32]
    real_compare.py ocr_det --ref ref/det.npz --cand out/det.f32
    real_compare.py ocr_rec --ref ref/rec.npz --cand out/rec.f32 --alone out/rec.b1.f32 --dictionary dict.txt

    real_compare.py scrfd  --ref ref/scrfd.npz --cand out/scrfd --hw 640x640    # <cand>.b8.f32 and <cand>.b1.f32
    real_compare.py ocr_fp16 --set set/ --out out/ --network det|rec           # the FP16 form against the FP32 one
    real_compare.py ocr_set  --set set/ --a out32/ --b out16/ --network det|rec   # the same, on a prepared set

``embed``, ``ocr_det``, ``ocr_rec`` and ``scrfd`` are judged by the ``native`` profile of
``scripts/bench/parity_gates.json`` through ``compare.py``'s own metrics (the bars live only there), and so is
``yolo``: its rows are matched to the reference's by class and box overlap; the rung-3 detection bars (box 1e-3 px,
score 1e-4, same keep set) apply to ``detect`` and the same boxes and scores to ``segment`` and ``pose``; the mask and
key point figures have no bar in the profile yet, are printed as measured and only where the run wrote them, and an
FP16 judge says ``no bar`` for each. ``obb`` rows are matched by class and
rotated overlap and held to the same box and score bars (the angle has no bar; the overlap of two near-equal rotated
boxes carries OpenCV's rounding, so ``iou_keep`` is not applied to it); ``classify`` probabilities are held to the
detection score bar, and the best class of every image must be the reference's. ``--precision fp16`` compares an FP16
run with the same FP32 reference against the ``fp16_checks`` of the ``native`` profile for the task; a task with none
is measured and not judged (exit 2). A batch that does not equal each row alone bit for bit fails the ``bi1`` check.
A reference without a row at score 0.25 compares nothing and is an input error. ``ocr_fp16`` judges the native FP16
form of an OCR network against the bar of ``engine/kernels/precision_bars.toml`` and says what the ``rust`` value of
that file's ``[auto]`` table makes of it. Under ``fp32`` a measured miss is printed as ``MEASURED MISS`` and is the
expected outcome, a met bar is noted (exit 0 both). Under ``evidence`` the measurement is reported, and the judge
fails (exit 1) only when ``contracts/json/precision_accuracy.json`` holds no full passing row set of the network on
the ``rust`` executor. The exit code is 1 when a check fails, 2 when an input is unusable.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Callable


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.codegen import _precision_rows as evidence_rows
from scripts.native_parity import compare
from scripts.native_parity._common import GateInputError, load_npz, load_profile, parse_hw


SCORES = (0.25, 0.05)
MAX_ROWS = 300
OBB_COLUMNS = 7  # x y w h score class angle
MASKS = 16
MATCH_IOU = 0.9
CONFIDENT = 0.5  # a row this sure with no partner is its own figure
SCORE_DELTA = 0.02  # a matched row within it kept its score (the precision profile's P-box)
# The figures a matched pair adds beyond box and score, at their value when nothing differs.
TASK_FIGURES: dict[str, dict[str, float]] = {
    'segment': {'mask_iou_min': 1.0, 'mask_pixels_differing_max': 0.0},
    'pose': {'kpt_xy_max_abs_px': 0.0, 'kpt_visibility_max_abs': 0.0},
    'obb': {'angle_max_abs_rad': 0.0},
}
PRECISION_BARS = _REPO_ROOT / 'engine' / 'kernels' / 'precision_bars.toml'
EVIDENCE = _REPO_ROOT / 'contracts' / 'json' / 'precision_accuracy.json'
DB_THRESHOLD = 0.3


def _f32(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype='<f4')


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0.0) * max(h, 0.0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def _rotated_iou(a: np.ndarray, b: np.ndarray) -> float:
    """The overlap of two oriented rows (angle in radians), by OpenCV's ``rotatedRectangleIntersection``."""
    import cv2

    first, second = (
        (
            (float(r[0]), float(r[1])),
            (float(r[2]), float(r[3])),
            math.degrees(float(r[6])),
        )
        for r in (a, b)
    )
    _, points = cv2.rotatedRectangleIntersection(first, second)
    inter = 0.0 if points is None else float(cv2.contourArea(cv2.convexHull(points)))
    union = float(a[2] * a[3] + b[2] * b[3]) - inter
    return inter / union if union > 0 else 0.0


def match(
    ref: np.ndarray,
    got: np.ndarray,
    floor: float,
    overlap: Callable[[np.ndarray, np.ndarray], float] = _iou,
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
            iou = overlap(ref[i], got[j])
            if iou >= best_iou:
                best, best_iou = j, iou
        if best is not None:
            taken.add(best)
            pairs.append((i, best, best_iou))
    return pairs, len(ref_rows) - len(pairs), len(got_rows) - len(pairs)


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int(np.logical_or(a, b).sum())
    return 1.0 if union == 0 else float(np.logical_and(a, b).sum() / union)


def _task_figures(
    task: str, ref: dict[str, np.ndarray], got: dict[str, np.ndarray], at: tuple[int, int, int]
) -> dict[str, float]:
    """The ``TASK_FIGURES`` of one matched pair: image, reference row, engine row."""
    k, i, j = at
    if task == 'obb':
        return {'angle_max_abs_rad': abs(float(ref['rows'][k, i, 6] - got['rows'][k, j, 6]))}
    if task == 'segment' and 'masks' in got and i < MASKS and j < MASKS:
        mine, theirs = got['masks'][k, j] > 0, ref['masks'][k, i] > 0
        return {
            'mask_iou_min': _mask_iou(mine, theirs),
            'mask_pixels_differing_max': float((mine ^ theirs).mean()),
        }
    if task == 'pose' and 'keypoints' in got:
        want = ref['keypoints'][k, i]
        have = got['keypoints'][k, j].reshape(want.shape)
        figures = {'kpt_xy_max_abs_px': float(np.abs(want[:, :2] - have[:, :2]).max())}
        if want.shape[1] == 3:
            figures['kpt_visibility_max_abs'] = float(np.abs(want[:, 2] - have[:, 2]).max())
        return figures
    return {}


def _read_run(ref: dict[str, np.ndarray], prefix: str, task: str) -> dict[str, np.ndarray]:
    """The files a writer left under ``prefix``: the rows, and the masks or key points where it wrote them."""
    width = OBB_COLUMNS if task == 'obb' else 6
    got = {'rows': _f32(Path(f'{prefix}.f32')).reshape(-1, MAX_ROWS, width)}
    n = len(got['rows'])
    masks, kpts = Path(f'{prefix}.masks.u8'), Path(f'{prefix}.kpts.f32')
    if task == 'segment' and masks.exists():
        got['masks'] = np.fromfile(masks, dtype=np.uint8).reshape(n, MASKS, *ref['masks'].shape[2:])
    if task == 'pose' and kpts.exists():
        got['keypoints'] = _f32(kpts).reshape(n, MAX_ROWS, -1)
    return got


def _confident_unmatched(rows: np.ndarray, matched: set[int]) -> int:
    return sum(1 for i in range(len(rows)) if rows[i, 4] >= CONFIDENT and i not in matched)


def yolo_report(ref: dict[str, np.ndarray], prefix: str, task: str) -> dict[str, float]:
    if task == 'classify':
        return classify_report(ref, prefix)
    got = _read_run(ref, prefix, task)
    n = len(got['rows'])
    overlap = _rotated_iou if task == 'obb' else _iou
    # A rotated overlap carries OpenCV's rounding: the keep set of an oriented image is its pairing alone.
    iou_keep = 0.0 if task == 'obb' else load_profile()['iou_keep']
    ref_rows = ref['rows'][:n]
    out: dict[str, float] = {}
    for floor in SCORES:
        found = missing = extra = identical_images = matched_images = confident = close = 0
        box = score = 0.0
        min_iou = 1.0
        figures: dict[str, float] = {}  # only what a matched pair measured
        for k in range(n):
            pairs, lost, added = match(ref_rows[k], got['rows'][k], floor, overlap)
            missing, extra, found = missing + lost, extra + added, found + len(pairs)
            confident += _confident_unmatched(ref_rows[k], {i for i, _, _ in pairs})
            confident += _confident_unmatched(got['rows'][k], {j for _, j, _ in pairs})
            matched_images += int(lost == 0 and added == 0)
            # the keep set of the image: every reference row found, none extra, each at the profile's IoU
            identical_images += int(
                lost == 0 and added == 0 and all(iou >= iou_keep for _, _, iou in pairs)
            )
            for i, j, iou in pairs:
                min_iou = min(min_iou, iou)
                box = max(box, float(np.abs(ref_rows[k, i, :4] - got['rows'][k, j, :4]).max()))
                moved = abs(float(ref_rows[k, i, 4] - got['rows'][k, j, 4]))
                score, close = max(score, moved), close + int(moved <= SCORE_DELTA)
                for key, value in _task_figures(task, ref, got, (k, i, j)).items():
                    worse = min if key.endswith('_min') else max
                    figures[key] = worse(figures.get(key, TASK_FIGURES[task][key]), value)
        tag = f's{floor:g}'
        out |= {
            f'{tag}.rows_found': found,
            f'{tag}.rows_missing': missing,
            f'{tag}.rows_extra': extra,
            f'{tag}.min_iou': min_iou,
            f'{tag}.box_max_abs_px': box,
            f'{tag}.score_max_abs': score,
            f'{tag}.score_close_share': close / max(found, 1),
            f'{tag}.keep_identical_share': identical_images / max(n, 1),
            f'{tag}.images_all_matched_share': matched_images / max(n, 1),
            f'{tag}.unmatched_confident': confident,
        }
        out |= {f'{tag}.{key}': value for key, value in figures.items()}
    alone = Path(f'{prefix}b1.f32')
    if alone.exists():  # the first image run alone against the same image in the batch
        first = _f32(alone).reshape(-1, *got['rows'].shape[1:])[0]
        out['bi1.first_image_rows_bit_identical'] = float(bit_identity(got['rows'][0], first))
    return out


def classify_report(ref: dict[str, np.ndarray], prefix: str) -> dict[str, float]:
    """A classifier's probabilities ``[n, classes]`` against the reference's."""
    want = ref['rows'].astype(np.float32)
    values = _f32(Path(f'{prefix}.f32'))
    if values.size != want.size:
        raise GateInputError(f'{prefix}.f32 holds {values.size} values, the reference {want.shape}')
    got = values.reshape(want.shape)
    best_want, best_got = (np.argsort(-p, axis=1, kind='stable')[:, :5] for p in (want, got))
    out = {
        'prob_max_abs': float(np.abs(want - got).max()),
        'top1_identical_share': float((best_want[:, 0] == best_got[:, 0]).mean()),
        'top5_identical_share': float((best_want == best_got).all(axis=1).mean()),
    }
    alone = Path(f'{prefix}b1.f32')
    if alone.exists():
        out['bi1.first_image_rows_bit_identical'] = float(bit_identity(got[0], _f32(alone)))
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


def _judge_first_image(report: dict[str, float]) -> int:
    """BI-1 of the first image, where the run alone was written."""
    if 'bi1.first_image_rows_bit_identical' not in report:
        return 0
    batch = {'bi1.batch_identical_share': report['bi1.first_image_rows_bit_identical']}
    return judge('bi1', batch, only=set(batch))


def _require_rows(report: dict[str, float]) -> None:
    if report['s0.25.rows_found'] + report['s0.25.rows_missing'] == 0:
        raise GateInputError('the reference holds no row at score 0.25: nothing was compared')


def judge_yolo(report: dict[str, float]) -> int:
    """The detection bars on the rows at score 0.25 (the product's floor) and BI-1 of the first image."""
    _require_rows(report)
    at = {
        'detect.box_max_abs': report['s0.25.box_max_abs_px'],
        'detect.score_max_abs': report['s0.25.score_max_abs'],
        'detect.keep_identical_share': report['s0.25.keep_identical_share'],
    }
    return judge('detect', at) | _judge_first_image(report)


def judge_classify(report: dict[str, float]) -> int:
    """A class probability is held to the detection score bar, the best class to its keep bar; BI-1."""
    at = {
        'detect.score_max_abs': report['prob_max_abs'],
        'detect.keep_identical_share': report['top1_identical_share'],
    }
    return judge('detect', at, only=set(at)) | _judge_first_image(report)


def judge_fp16(report: dict[str, float], task: str) -> int:
    """An FP16 run against the FP32 reference: BI-1, then the ``fp16_checks`` of the ``native`` profile whose family
    is the task, on the figures at score 0.25 (a classifier's: on all of its figures). A check names a figure as
    ``fp16.<figure>``. A task with no check is not judged, which is an input error and never a pass."""
    if task != 'classify':
        _require_rows(report)
    failed = _judge_first_image(report)
    prefix = '' if task == 'classify' else 's0.25.'
    figures = {
        f'fp16.{key.removeprefix(prefix)}': value
        for key, value in report.items()
        if key.startswith(prefix) and not key.startswith('bi1.')
    }
    checks = load_profile().get('fp16_checks', [])
    if not any(check.get('family') == task for check in checks):
        raise GateInputError(
            f'the native profile of parity_gates.json has no fp16_checks for {task!r}: '
            'the figures above are measured, not judged'
        )
    rows = compare.evaluate({'checks': checks}, task, figures)
    for row in rows:
        print(row)
    _print_unbarred(figures, task, {row['metric'] for row in rows})
    return failed | int(any(not row['pass'] for row in rows))


def _print_unbarred(figures: dict[str, float], task: str, judged: set[str]) -> None:
    """Each figure of the task (mask, key point, angle) that no check judged: named as having no bar, so that a
    passing verdict is never read as covering it."""
    for name in TASK_FIGURES.get(task, {}):
        metric = f'fp16.{name}'
        if metric in judged:
            continue
        found = (
            f'{figures[metric]:.6g}, measured, not judged'
            if metric in figures
            else 'not measured in this run'
        )
        print(f'{metric}: no bar ({found})')


def judge_batch_identity(alone: float | None) -> int:
    """BI-1: a batch equals each row alone bit for bit (not judged where no run alone was given)."""
    if alone is None:
        return 0
    metrics = {'bi1.batch_identical_share': alone}
    return judge('bi1', metrics, only=set(metrics))


def judge(family: str, metrics: dict[str, float], only: set[str] | None = None) -> int:
    """The profile's checks of ``family`` (``only``: those on these metrics) against ``metrics``."""
    profile = load_profile()
    if only is not None:
        profile = {**profile, 'checks': [c for c in profile['checks'] if c.get('metric') in only]}
    rows = compare.evaluate(profile, family, {k: v for k, v in metrics.items() if '.' in k})
    for row in rows:
        print(row)
    return 1 if any(not row['pass'] for row in rows) else 0


def scrfd_report(ref: np.ndarray, prefix: Path, hw: tuple[int, int]) -> dict[str, float]:
    """The nine raw head tensors of ``real_faces.py ort-scrfd`` against the run's files, in the profile's units: scores
    as they are, box distances times the stride (input pixels). Key points are printed, no bar."""
    from scripts.native_parity import real_faces

    n = len(ref)
    got = _f32(Path(f'{prefix}.b8.f32')).reshape(n, -1)
    if got.shape != ref.shape:
        raise GateInputError(f'{prefix}.b8.f32 holds {got.shape}, the reference {ref.shape}')
    out = {'scrfd.score_max_abs': 0.0, 'scrfd.box_max_abs': 0.0, 'scrfd.points_max_abs_px': 0.0}
    for want, have in zip(
        real_faces._split_all(ref, hw), real_faces._split_all(got, hw), strict=True
    ):
        stride = want['stride']
        for kind, key, scale in (
            ('scores', 'scrfd.score_max_abs', 1.0),
            ('boxes', 'scrfd.box_max_abs', float(stride)),
            ('points', 'scrfd.points_max_abs_px', float(stride)),
        ):
            out[key] = max(out[key], float(np.abs(want[kind] - have[kind]).max()) * scale)
    alone = Path(f'{prefix}.b1.f32')
    if alone.exists():
        out['batch_equals_alone_bits'] = float(bit_identity(got, _f32(alone).reshape(n, -1)))
    return out


def _collapse(idx: np.ndarray) -> np.ndarray:
    """The class ids a CTC reading keeps of one row of best classes: repeats collapsed, the blank (0) dropped."""
    kept = [int(c) for k, c in enumerate(idx) if c != 0 and (k == 0 or c != idx[k - 1])]
    return np.array(kept, dtype=np.int64)


def _read_best(path: Path, rows: int) -> np.ndarray:
    """The best classes ``[rows, steps]`` of a ``.best`` file (``i32`` classes, then ``f32`` probabilities)."""
    raw = np.fromfile(path, dtype='<i4')
    return raw[: raw.size // 2].reshape(rows, -1)


def ocr_fp16_report(set_dir: Path, out: Path) -> dict[str, float]:
    """The OCR check set of ``ppocr_rs``'s ``fp16_real_gpu`` writer: the detector's FP16 maps binarised at the DB
    threshold against the FP32 mask (IoU per image, lowest), and the share of lines whose CTC reading is the same."""
    manifest = json.loads((set_dir / 'manifest.json').read_text())
    worst, images = 1.0, 0
    for item in manifest['det']:
        stem = f'det_{item["h"]}x{item["w"]}'
        a = _f32(out / f'{stem}.fp32.f32').reshape(item['n'], -1) > DB_THRESHOLD
        b = _f32(out / f'{stem}.fp16.f32').reshape(item['n'], -1) > DB_THRESHOLD
        images += item['n']
        for k in range(item['n']):
            worst = min(worst, _mask_iou(a[k], b[k]))
    same = lines = 0
    for item in manifest['rec']:
        a = _read_best(out / f'rec_{item["w"]}.fp32.best', item['n'])
        b = _read_best(out / f'rec_{item["w"]}.fp16.best', item['n'])
        for k in range(item['n']):
            same += int(np.array_equal(_collapse(a[k]), _collapse(b[k])))
        lines += item['n']
    if images == 0 or lines == 0:
        raise GateInputError(f'{set_dir}: the set holds no detector images or no recogniser lines')
    return {
        'ocr_det.fp16_mask_iou_min': worst,
        'ocr_rec.fp16_text_identical_share': same / lines,
        'det_images': float(images),
        'rec_lines': float(lines),
    }


def ocr_set_report(set_dir: Path, a: Path, b: Path, network: str) -> float:
    """The FP16 run ``b`` of the prepared set of the ``ocr_accuracy_device`` writer against its FP32 run ``a``: the
    lowest IoU of the detector's masks binarised at the DB threshold, or the share of recogniser lines whose CTC
    reading (class ids) is the same."""
    manifest = json.loads((set_dir / 'manifest.json').read_text())
    if manifest['kind'] != network:
        raise GateInputError(f'{set_dir}: a {manifest["kind"]} set, not a {network} set')
    worst, same, lines = 1.0, 0, 0
    for item in manifest['items']:
        if network == 'det':
            shape = (item['n'], -1)
            ma = _f32(a / f'{item["file"]}.map.f32').reshape(shape) > DB_THRESHOLD
            mb = _f32(b / f'{item["file"]}.map.f32').reshape(shape) > DB_THRESHOLD
            worst = min([worst, *(_mask_iou(x, y) for x, y in zip(ma, mb, strict=True))])
        else:
            ia = np.fromfile(a / f'{item["file"]}.idx.i32', dtype='<i4').reshape(item['n'], -1)
            ib = np.fromfile(b / f'{item["file"]}.idx.i32', dtype='<i4').reshape(item['n'], -1)
            same += sum(
                int(np.array_equal(_collapse(x), _collapse(y))) for x, y in zip(ia, ib, strict=True)
            )
            lines += item['n']
    if network == 'det':
        return worst
    if lines == 0:
        raise GateInputError(f'{set_dir}: the set holds no lines')
    return same / lines


def judge_ocr_set(set_dir: Path, a: Path, b: Path, network: str) -> int:
    bars = tomllib.loads(PRECISION_BARS.read_text())
    measured = ocr_set_report(set_dir, a, b, network)
    bar = (
        bars['ocr_det']['mask_iou_min']
        if network == 'det'
        else bars['ocr_rec']['text_identical_share_min']
    )
    return judge_fp16_gate(
        f'ocr_{network}',
        measured,
        bar,
        bars['auto'][f'ocr_{network}']['rust'],
        ' (prepared set)',
    )


def _has_rust_row_set(network: str) -> bool:
    """Whether the committed evidence lets ``auto`` serve ``network`` at FP16 on the ``rust`` executor."""
    try:
        doc = json.loads(EVIDENCE.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise GateInputError(f'{EVIDENCE}: {error}') from error
    if problems := evidence_rows.file_problems(doc):
        raise GateInputError(f'{EVIDENCE}: {problems[0]}')
    return bool(evidence_rows.passing_cases(doc['entries'], doc['agreement'], network, 'rust'))


def judge_fp16_gate(network: str, measured: float, bar: float, auto: str, of: str = '') -> int:
    """The measurement of the ``rust`` executor's FP16 form against the bar, and against what ``auto`` serves there.

    ``auto`` is the ``rust`` value of the network in the ``[auto]`` table. ``fp32``: a miss is the expected outcome
    (``MEASURED MISS``), a met bar is a note. ``evidence``: the measurement is reported and the committed evidence
    decides, because this bar is one of agreement with FP32 and the evidence holds the accuracy.
    """
    if auto not in ('fp32', 'evidence'):
        raise GateInputError(
            f'{PRECISION_BARS.name} [auto] {network}: {auto!r} is not fp32 or evidence'
        )
    met = measured >= bar
    print(f'fp16 {network}{of}: measured {measured:.6f} against the bar {bar}; auto: {auto}')
    if auto == 'fp32':
        if met:
            print('  NOTE: the native FP16 form meets the bar while auto keeps FP32')
        else:
            print(
                '  MEASURED MISS: the FP16 form is below the bar, so auto serves FP32 '
                '(a named fp16 still runs it)'
            )
        return 0
    print('  meets the bar' if met else '  MEASURED MISS: the FP16 form is below the agreement bar')
    if _has_rust_row_set(network):
        return 0
    print(f'  FAIL: auto goes by the evidence and {EVIDENCE.name} has no full passing row set')
    return 1


def judge_ocr_fp16(set_dir: Path, out: Path, network: str) -> int:
    bars = tomllib.loads(PRECISION_BARS.read_text())
    report = ocr_fp16_report(set_dir, out)
    for key, value in report.items():
        print(f'{key} {value:.8g}')
    key, bar = {
        'det': ('ocr_det.fp16_mask_iou_min', bars['ocr_det']['mask_iou_min']),
        'rec': ('ocr_rec.fp16_text_identical_share', bars['ocr_rec']['text_identical_share_min']),
    }[network]
    return judge_fp16_gate(
        f'ocr_{network}', report[key], bar, bars['auto'][f'ocr_{network}']['rust']
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    y = sub.add_parser('yolo')
    y.add_argument('--ref', type=Path, required=True)
    y.add_argument('--prefix', required=True)
    y.add_argument(
        '--task', choices=('detect', 'segment', 'pose', 'obb', 'classify'), required=True
    )
    y.add_argument(
        '--precision', choices=('fp32', 'fp16'), default='fp32', help='of the run judged'
    )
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
    s = sub.add_parser('scrfd')
    s.add_argument('--ref', type=Path, required=True)
    s.add_argument('--cand', type=Path, required=True, help='the OP_REAL_OUT prefix of the run')
    s.add_argument('--hw', required=True)
    f = sub.add_parser('ocr_fp16')
    f.add_argument('--set', type=Path, required=True)
    f.add_argument('--out', type=Path, required=True)
    f.add_argument('--network', choices=('det', 'rec'), required=True)
    o = sub.add_parser('ocr_set')
    o.add_argument('--set', type=Path, required=True)
    o.add_argument('--a', type=Path, required=True, help='the FP32 run of the writer')
    o.add_argument('--b', type=Path, required=True, help='the FP16 run of the writer')
    o.add_argument('--network', choices=('det', 'rec'), required=True)
    return parser


def _print(metrics: dict[str, float], fmt: str = '.8g') -> None:
    for key, value in metrics.items():
        print(f'{key} {value:{fmt}}')


def _run_scrfd(args: argparse.Namespace) -> int:
    metrics = scrfd_report(np.load(args.ref)['heads'], args.cand, parse_hw(args.hw))
    _print(metrics, '.6g')
    return judge('scrfd', metrics) | judge_batch_identity(metrics.get('batch_equals_alone_bits'))


def _run_embed(args: argparse.Namespace, want: np.ndarray, cand: np.ndarray) -> int:
    alone = _f32(args.alone).reshape(-1, args.dim) if args.alone else None
    metrics = embed_report(want.reshape(-1, args.dim), cand.reshape(-1, args.dim), alone)
    _print(metrics)
    return judge('embed', metrics) | judge_batch_identity(metrics.get('batch_equals_alone_bits'))


def _run_ocr_det(args: argparse.Namespace, want: np.ndarray, cand: np.ndarray) -> int:
    cand = cand.reshape(want.shape)
    metrics = {'ocr_det.map_max_abs': float(np.abs(want - cand).max())}
    # The detector's cut is 0.3 (DB thresh): pixels on the other side in the engine's map. The
    # profile's box-identity check needs the DB decode of both maps, which this tool does not run.
    metrics['pixels_over_threshold_differing'] = float(((want > 0.3) != (cand > 0.3)).sum())
    metrics['pixels_over_1e-4'] = float((np.abs(want - cand) > 1e-4).sum())
    if args.alone:
        metrics['batch_equals_alone_bits'] = float(
            bit_identity(cand.astype('<f4'), _f32(args.alone).reshape(want.shape))
        )
    _print(metrics)
    return judge('ocr_det', metrics, only={'ocr_det.map_max_abs'}) | judge_batch_identity(
        metrics.get('batch_equals_alone_bits')
    )


def _run_ocr_rec(args: argparse.Namespace, want: np.ndarray, cand: np.ndarray) -> int:
    cand = cand.reshape(want.shape[0], want.shape[1], args.classes)
    raw_cand = cand
    if args.softmax:
        e = np.exp(cand.astype(np.float64) - cand.max(-1, keepdims=True))
        cand = (e / e.sum(-1, keepdims=True)).astype(np.float32)
    golden = {'logits': want, 'texts': ctc_texts(want)}
    metrics = compare.metrics_ocr_rec(golden, {'logits': cand, 'texts': ctc_texts(cand)})
    if args.alone:
        metrics['batch_equals_alone_bits'] = float(
            bit_identity(raw_cand.astype('<f4'), _f32(args.alone).reshape(raw_cand.shape))
        )
    _print(metrics)
    return judge('ocr_rec', metrics) | judge_batch_identity(metrics.get('batch_equals_alone_bits'))


def _run_yolo(args: argparse.Namespace, ref: dict[str, np.ndarray]) -> int:
    report = yolo_report(ref, args.prefix, args.task)
    _print(report, '.6g')
    if args.precision == 'fp16':
        return judge_fp16(report, args.task)
    return judge_classify(report) if args.task == 'classify' else judge_yolo(report)


def dispatch(args: argparse.Namespace) -> int:
    if args.command == 'ocr_set':
        return judge_ocr_set(args.set, args.a, args.b, args.network)
    if args.command == 'ocr_fp16':
        return judge_ocr_fp16(args.set, args.out, args.network)
    if args.command == 'scrfd':
        return _run_scrfd(args)
    ref = load_npz(args.ref)
    if args.command == 'yolo':
        return _run_yolo(args, ref)
    want, cand = ref[args.key].astype(np.float64), _f32(args.cand)
    run = {'embed': _run_embed, 'ocr_det': _run_ocr_det, 'ocr_rec': _run_ocr_rec}[args.command]
    return run(args, want, cand)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return dispatch(args)
    except (GateInputError, OSError, KeyError, ValueError) as exc:
        print(f'INPUT ERROR: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
