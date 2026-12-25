#!/usr/bin/env python3
"""OCR accuracy at FP32 against FP16 on public scene-text data: prepare inputs, judge the model's answers.

The models run in the Rust harness ``engine/crates/frame_engine/tests/ocr_accuracy_device.rs`` (one executor,
``rust`` or ``trt``, one precision, one set); this script is the rest, so every arm sees the same bytes in and is judged
by the same code out. The preprocessing is PaddleOCR's (and the live plan's: detector side 736 on the shorter side, at
most 1920, bilinear; the detector's DB boxes come from the engine's own Rust post-process inside the harness).

    PY=.venv/bin/python
    $PY scripts/bench/ocr_precision_accuracy.py prep-det    --photos P --out SET           # COCO-Text photos
    $PY scripts/bench/ocr_precision_accuracy.py prep-crops  --parquet svt.parquet ic13.parquet --out SET
    $PY scripts/bench/ocr_precision_accuracy.py shapes      SET [SET ...]                  # for the engine build
    #   harness: OP_OCRACC_EXECUTOR=rust|trt OP_OCRACC_PRECISION=fp32|fp16 OP_OCRACC_KIND=det|rec
    #            OP_OCRACC_IN=SET OP_OCRACC_OUT=OUT  cargo test ... --test ocr_accuracy_device
    $PY scripts/bench/ocr_precision_accuracy.py prep-lines  --photos P --det-set SET --det-out OUT --out SET2
    $PY scripts/bench/ocr_precision_accuracy.py score-crops --set SET --out OUT --truth svt=..   --dictionary D
    $PY scripts/bench/ocr_precision_accuracy.py score-photos --det-set SET --det-out OUT \\
        --line-set SET2 --rec-out OUT2 --coco-text COCO_Text.json --dictionary D

    $PY scripts/bench/ocr_precision_accuracy.py map-diff --det-set SET --a OUT_A --b OUT_B   # detector maps
    $PY scripts/bench/ocr_precision_accuracy.py rec-agree --set SET --a OUT_A --b OUT_B --dictionary D
    $PY scripts/bench/ocr_precision_accuracy.py report --results DIR                       # markdown tables

Subcommands print one JSON object; ``score-*`` also take ``--json-out``. The metrics and their protocols are in
``_ocr_precision_metrics.py``. Public data only (COCO-Text, SVT, ICDAR 2013); nothing is read from a private set.
Recogniser inputs are padded to a width of ``REC_WIDTHS`` (a TensorRT engine has one profile per width), the same for
every arm, so absolute scores sit a little under the product's own batch widths while the comparison between arms
is unchanged.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import _ocr_precision_metrics as metrics, _ocr_precision_report as report
from scripts.research.copy_text_ocr.score import KIT


#: The live plan's detector resize (``tests/ocr_served_shapes.rs::live_plan``).
DET_SIDE, DET_MAX = 736, 1920  # limit type 'min': the shorter side is raised to 736
DET_CHUNK = 16
#: The detector canvases (a TensorRT engine has one profile per size, and each costs minutes to build): the photo, resized as
#: the live plan does, sits top left on the smallest one that holds it, the rest the mean colour (zero after the
#: network's normalisation). The same for every arm.
DET_CANVASES = tuple(
    sorted(
        {(736, w) for w in (736, 992, 1120, 1344, 1920)}
        | {(h, 736) for h in (992, 1120, 1344, 1920)}
    )
)
DET_FILL = (104, 116, 124)  # the ImageNet mean, BGR
REC_HEIGHT = 48
REC_BATCH = 16
REC_PAD = 128
#: The recogniser widths a batch is padded to (each one profile of a TensorRT engine).
REC_WIDTHS = (320, 480, 640, 960, 1280, 1600, 2048)
TALL = 1.5  # PaddleOCR turns a line a quarter turn when height / width reaches this


# ---------------------------------------------------------------------------- inputs


def det_size(h: int, w: int) -> tuple[int, int]:
    """``DetResizeForTest`` for limit ``min`` (``branches/ocr/lines.rs::det_size``)."""
    ratio = DET_SIDE / min(h, w) if min(h, w) < DET_SIDE else 1.0
    rh, rw = int(h * ratio), int(w * ratio)
    if max(rh, rw) > DET_MAX:
        shrink = DET_MAX / max(rh, rw)
        rh, rw = int(rh * shrink), int(rw * shrink)
    return (max(32, round(rh / 32) * 32), max(32, round(rw / 32) * 32))


def det_canvas(rh: int, rw: int) -> tuple[int, int]:
    return min((c for c in DET_CANVASES if c[0] >= rh and c[1] >= rw), key=lambda c: c[0] * c[1])


def planar(images: list[np.ndarray]) -> bytes:
    """``N`` BGR images of one size as planar ``uint8`` (``N * 3 * H * W``)."""
    return np.stack(images).transpose(0, 3, 1, 2).tobytes()


def write_set(out: Path, kind: str, items: list[dict[str, Any]]) -> None:
    (out / 'manifest.json').write_text(json.dumps({'kind': kind, 'items': items}))


def read_photo(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise ValueError(f'{path}: not a readable photo')
    return np.asarray(img)


def prep_det(photos: Path, out: Path) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    groups: dict[tuple[int, int], list[tuple[str, np.ndarray, tuple[int, int]]]] = {}
    for path in sorted(photos.glob('*.jpg')):
        img = read_photo(path)
        h, w = img.shape[:2]
        rh, rw = det_size(h, w)
        ch, cw = det_canvas(rh, rw)
        canvas = np.empty((ch, cw, 3), np.uint8)
        canvas[:] = DET_FILL
        canvas[:rh, :rw] = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)
        # the harness maps the map back to the "photo" it is told of: the canvas's share of the resized photo
        groups.setdefault((ch, cw), []).append(
            (path.name, canvas, (round(w * cw / rw), round(h * ch / rh)))
        )
    items = []
    for (rh, rw), rows in sorted(groups.items()):
        for k in range(0, len(rows), DET_CHUNK):
            chunk = rows[k : k + DET_CHUNK]
            name = f'det_{rh}x{rw}_{k // DET_CHUNK}.u8'
            (out / name).write_bytes(planar([r[1] for r in chunk]))
            items.append(
                {
                    'file': name,
                    'h': rh,
                    'w': rw,
                    'n': len(chunk),
                    'dest': [list(r[2]) for r in chunk],
                    'names': [r[0] for r in chunk],
                }
            )
    write_set(out, 'det', items)
    return {'photos': sum(i['n'] for i in items), 'shapes': len(groups), 'files': len(items)}


def line_ratio(img: np.ndarray) -> float:
    return float(img.shape[1] / img.shape[0])


def rotate_crop(img: np.ndarray, quad: list[list[int]]) -> np.ndarray:
    """PaddleOCR's ``get_rotate_crop_image``: the quadrilateral warped flat, a tall line turned a quarter."""
    pts = np.asarray(quad, np.float32)
    w = int(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3])))
    h = int(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2])))
    std = np.asarray([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    flat = cv2.warpPerspective(
        img,
        cv2.getPerspectiveTransform(pts, std),
        (w, h),
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_CUBIC,
    )
    return np.rot90(flat) if h / w >= TALL else flat


def rec_batches(
    crops: list[tuple[Any, np.ndarray]], out: Path, prefix: str
) -> list[dict[str, Any]]:
    """Write recogniser batches: lines grouped by the narrowest width of ``REC_WIDTHS`` that holds them, 48 rows
    high, padded right with 128. Each item lists the ids of its lines in order."""
    by_width: dict[int, list[tuple[Any, np.ndarray]]] = {}
    for ident, img in crops:
        need = min(math.ceil(REC_HEIGHT * line_ratio(img)), REC_WIDTHS[-1])
        width = next(w for w in REC_WIDTHS if w >= need)
        by_width.setdefault(width, []).append((ident, img))
    items = []
    for width, rows in sorted(by_width.items()):
        for k in range(0, len(rows), REC_BATCH):
            chunk = rows[k : k + REC_BATCH]
            canvases = []
            for _, img in chunk:
                rw = min(math.ceil(REC_HEIGHT * line_ratio(img)), width)
                canvas = np.full((REC_HEIGHT, width, 3), REC_PAD, np.uint8)
                canvas[:, :rw] = cv2.resize(img, (rw, REC_HEIGHT), interpolation=cv2.INTER_LINEAR)
                canvases.append(canvas)
            name = f'{prefix}_{width}_{k // REC_BATCH}.u8'
            (out / name).write_bytes(planar(canvases))
            items.append(
                {
                    'file': name,
                    'h': REC_HEIGHT,
                    'w': width,
                    'n': len(chunk),
                    'ids': [c[0] for c in chunk],
                }
            )
    return items


def prep_crops(parquets: list[Path], out: Path) -> dict[str, Any]:
    import polars as pl
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    crops, truth = [], {}
    for path in parquets:
        name = path.name.split('_')[0]
        frame = pl.read_parquet(path)
        for i, row in enumerate(frame.iter_rows(named=True)):
            ident = f'{name}:{i}'
            rgb = np.asarray(Image.open(io.BytesIO(row['image']['bytes'])).convert('RGB'))
            crops.append((ident, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)))
            truth[ident] = row['text']
    items = rec_batches(crops, out, 'rec')
    write_set(out, 'rec', items)
    (out / 'truth.json').write_text(json.dumps(truth))
    return {'crops': len(crops), 'files': len(items)}


def prep_lines(photos: Path, det_set: Path, det_out: Path, out: Path) -> dict[str, Any]:
    """Cut the lines of one detector arm's boxes from the full-resolution photos into recogniser batches."""
    out.mkdir(parents=True, exist_ok=True)
    crops, lines = [], {}
    for item in json.loads((det_set / 'manifest.json').read_text())['items']:
        boxes = json.loads((det_out / f'{item["file"]}.boxes.json').read_text())
        for name, found in zip(item['names'], boxes, strict=True):
            img = read_photo(photos / name)
            for k, line in enumerate(found):
                ident = f'{name}#{k}'
                crops.append((ident, rotate_crop(img, line['quad'])))
                lines[ident] = line
    items = rec_batches(crops, out, 'line')
    write_set(out, 'rec', items)
    (out / 'lines.json').write_text(json.dumps(lines))
    return {'lines': len(crops), 'files': len(items)}


def shapes(sets: list[Path]) -> list[dict[str, Any]]:
    """The shapes each set needs, one object per kind, for ``export/trt/build_engines.py --needed`` lines."""
    found: dict[str, set[tuple[int, int]]] = {'det': set(), 'rec': set()}
    for path in sets:
        manifest = json.loads((path / 'manifest.json').read_text())
        found[manifest['kind']].update((i['h'], i['w']) for i in manifest['items'])
    return [{'kind': k, 'shapes': sorted(v)} for k, v in found.items() if v]


# ---------------------------------------------------------------------------- answers


def dictionary(path: Path) -> list[str]:
    """The recogniser's classes: the blank, the dictionary's lines, the space (``branches/ocr/ctc.rs``)."""
    lines = path.read_text(encoding='utf-8').replace('\r\n', '\n').replace('\r', '\n').split('\n')
    if lines and lines[-1] == '':
        lines.pop()
    return ['blank', *lines, ' ']


def ctc_text(classes: list[str], idx: np.ndarray) -> str:
    out, prev = [], 0
    for i in idx.tolist():
        if i not in (0, prev) and 0 <= i < len(classes):
            out.append(classes[i])
        prev = i
    return ''.join(out)


def read_batches(set_dir: Path, rec_out: Path, classes: list[str]) -> dict[Any, str]:
    texts: dict[Any, str] = {}
    for item in json.loads((set_dir / 'manifest.json').read_text())['items']:
        idx = np.fromfile(rec_out / f'{item["file"]}.idx.i32', np.int32).reshape(item['n'], -1)
        for ident, row in zip(item['ids'], idx, strict=True):
            texts[ident] = ctc_text(classes, row)
    return texts


def score_crops(args: argparse.Namespace) -> dict[str, Any]:
    truth = json.loads((args.set / 'truth.json').read_text())
    texts = read_batches(args.set, args.out, dictionary(args.dictionary))
    result: dict[str, Any] = {}
    for name in sorted({k.split(':')[0] for k in truth}):
        ids = [k for k in truth if k.startswith(f'{name}:')]
        rec = metrics.recognition([texts[i] for i in ids], [truth[i] for i in ids])
        result[name] = rec
    ids = list(truth)
    result['all'] = metrics.recognition([texts[i] for i in ids], [truth[i] for i in ids])
    return result


def rec_agreement(args: argparse.Namespace) -> dict[str, Any]:
    """How many lines two recogniser runs over one set read as the same string (exact, then letters and digits only)."""
    classes = dictionary(args.dictionary)
    a = read_batches(args.set, args.a, classes)
    b = read_batches(args.set, args.b, classes)
    differing = [(k, a[k], b[k]) for k in a if a[k] != b[k]]
    return {
        'lines': len(a),
        'identical': 1 - len(differing) / max(len(a), 1),
        'identical_normalised': sum(metrics.normalised(a[k]) == metrics.normalised(b[k]) for k in a)
        / max(len(a), 1),
        'examples': differing[:8],
    }


def coco_text_truth(path: Path, names: list[str]) -> dict[str, dict[str, Any]]:
    """Per photo: the care words (legible, English), the lines they form, and every other region (do not care)."""
    data = json.loads(path.read_text())
    truth = {}
    for name in names:
        image_id = str(int(Path(name).stem))
        words, dont = [], []
        for ann_id in data['imgToAnns'][image_id]:
            ann = data['anns'][str(ann_id)]
            x, y, w, h = ann['bbox']
            box = [x, y, x + w, y + h]
            if ann['legibility'] == 'legible' and ann['language'] == 'english':
                words.append({'box': box, 'text': ann['utf8_string']})
            else:
                dont.append(box)
        truth[name] = {'words': words, 'lines': KIT['group_lines'](words), 'dont_care': dont}
    return truth


def textocr_truth(path: Path, names: list[str]) -> dict[str, dict[str, Any]]:
    """Per photo, as :func:`coco_text_truth`, from TextOCR v0.1: every word is annotated, and ``.`` marks an
    illegible one, which is a do-not-care region here."""
    data = json.loads(path.read_text())
    truth = {}
    for name in names:
        words, dont = [], []
        for ann_id in data['imgToAnns'].get(Path(name).stem, []):
            ann = data['anns'][ann_id]
            x, y, w, h = ann['bbox']
            box = [x, y, x + w, y + h]
            if ann['utf8_string'] == '.':
                dont.append(box)
            else:
                words.append({'box': box, 'text': ann['utf8_string']})
        truth[name] = {'words': words, 'lines': KIT['group_lines'](words), 'dont_care': dont}
    return truth


def judge_photo(
    dets: list[dict[str, Any]], texts: list[str], truth: dict[str, Any]
) -> dict[str, Any]:
    """One photo's detection and end-to-end counts against its words and its lines."""
    dont = [metrics.box_quad(b) for b in truth['dont_care']]
    out: dict[str, Any] = {}
    for level, regions in (('word', truth['words']), ('line', truth['lines'])):
        quads = [metrics.box_quad(r['box']) for r in regions]
        match = metrics.match_detections(dets, quads, dont)
        correct = len(match['matched'])
        out[level] = {
            'correct': correct,
            'counted': len(dets) - len(match['ignored']),
            'regions': len(regions),
        }
        if level == 'line':
            same = sum(
                metrics.normalised(texts[d]) == metrics.normalised(regions[g]['text'])
                for d, g in match['matched'].items()
            )
            out[level].update(e2e_correct=same)
    words = [w for w in truth['words'] if metrics.normalised(w['text'])]
    read = [metrics.word_read(w['box'], w['text'], dets, texts) for w in words]
    out['words_read'] = read
    return out


def score_photos(args: argparse.Namespace) -> dict[str, Any]:
    classes = dictionary(args.dictionary)
    texts = read_batches(args.line_set, args.rec_out, classes)
    names: list[str] = []
    boxes: dict[str, list[dict[str, Any]]] = {}
    for item in json.loads((args.det_set / 'manifest.json').read_text())['items']:
        found = json.loads((args.det_out / f'{item["file"]}.boxes.json').read_text())
        names += item['names']
        boxes.update(zip(item['names'], found, strict=True))
    truth = coco_text_truth(args.coco_text, sorted(names))
    totals = {
        lv: {'correct': 0, 'counted': 0, 'regions': 0, 'e2e_correct': 0} for lv in ('word', 'line')
    }
    verdicts: list[bool] = []
    for name in sorted(names):
        dets = boxes[name]
        read = [texts[f'{name}#{k}'] for k in range(len(dets))]
        one = judge_photo(dets, read, truth[name])
        for level, total in totals.items():
            for key, value in one[level].items():
                total[key] += value
        verdicts += one['words_read']
    result: dict[str, Any] = {
        'photos': len(names),
        'lines_found': sum(len(b) for b in boxes.values()),
    }
    for level, t in totals.items():
        result[f'det_{level}'] = metrics.prf(t['correct'], t['counted'], t['regions']) | {
            'regions': t['regions']
        }
    e2e = totals['line']
    result['e2e_line'] = metrics.prf(e2e['e2e_correct'], e2e['counted'], e2e['regions'])
    result['e2e_word_acc'] = sum(verdicts) / max(len(verdicts), 1)
    result['e2e_words'] = len(verdicts)
    result['words_read'] = verdicts
    return result


# ---------------------------------------------------------------------------- cli


def emit(result: Any, json_out: Path | None) -> None:
    text = json.dumps(result, indent=1)
    if json_out:
        json_out.write_text(text)
        result = (
            {k: v for k, v in result.items() if not isinstance(v, list)}
            if isinstance(result, dict)
            else result
        )
    print(json.dumps(result) if json_out else text)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split('\n', maxsplit=1)[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prep-det', help='detector inputs from a folder of .jpg photos')
    p.add_argument('--photos', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('prep-crops', help='recogniser inputs from word-crop parquet files')
    p.add_argument('--parquet', type=Path, nargs='+', required=True)
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('prep-lines', help="recogniser inputs from one detector arm's boxes")
    p.add_argument('--photos', type=Path, required=True)
    p.add_argument('--det-set', type=Path, required=True)
    p.add_argument('--det-out', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('shapes', help='the input shapes of prepared sets, per network kind')
    p.add_argument('sets', type=Path, nargs='+')
    p = sub.add_parser(
        'score-crops', help='word accuracy and CER of a recogniser run over word crops'
    )
    p.add_argument('--set', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--dictionary', type=Path, required=True)
    p.add_argument('--json-out', type=Path)
    p = sub.add_parser('rec-agree', help='share of lines two recogniser runs of one set read alike')
    p.add_argument('--set', type=Path, required=True)
    p.add_argument('--a', type=Path, required=True)
    p.add_argument('--b', type=Path, required=True)
    p.add_argument('--dictionary', type=Path, required=True)
    p = sub.add_parser('map-diff', help="how far two detector runs' maps and DB masks are apart")
    p.add_argument('--det-set', type=Path, required=True)
    p.add_argument('--a', type=Path, required=True)
    p.add_argument('--b', type=Path, required=True)
    p = sub.add_parser('report', help='markdown tables from the score files of a results folder')
    p.add_argument('--results', type=Path, required=True)
    p = sub.add_parser('score-photos', help='detection and end-to-end scores on COCO-Text photos')
    p.add_argument('--det-set', type=Path, required=True)
    p.add_argument('--det-out', type=Path, required=True)
    p.add_argument('--line-set', type=Path, required=True)
    p.add_argument('--rec-out', type=Path, required=True)
    p.add_argument('--coco-text', type=Path, required=True)
    p.add_argument('--dictionary', type=Path, required=True)
    p.add_argument('--json-out', type=Path)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    json_out = getattr(args, 'json_out', None)
    if args.cmd == 'prep-det':
        result: Any = prep_det(args.photos, args.out)
    elif args.cmd == 'prep-crops':
        result = prep_crops(args.parquet, args.out)
    elif args.cmd == 'prep-lines':
        result = prep_lines(args.photos, args.det_set, args.det_out, args.out)
    elif args.cmd == 'shapes':
        result = shapes(args.sets)
    elif args.cmd == 'score-crops':
        result = score_crops(args)
    elif args.cmd == 'rec-agree':
        result = rec_agreement(args)
    elif args.cmd == 'map-diff':
        items = json.loads((args.det_set / 'manifest.json').read_text())['items']
        result = report.mask_agreement(
            args.a,
            args.b,
            [i['file'] for i in items],
            {i['file']: (i['h'], i['w'], i['n']) for i in items},
        )
    elif args.cmd == 'report':
        print(
            '\n\n'.join(
                f(args.results)
                for f in (report.recognition_table, report.detection_table, report.e2e_table)
            )
        )
        return 0
    else:
        result = score_photos(args)
    emit(result, json_out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
