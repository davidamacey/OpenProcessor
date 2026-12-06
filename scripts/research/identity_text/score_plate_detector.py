"""Score the trained plate detector against the registered bars (run R-DET).

    python -I score_plate_detector.py score --weights best.pt --dataset <set> --openalpr <root> --out <dir> --device 0
    python -I score_plate_detector.py correct <dir>/aggregates.json --checked 200 --confirmed 31

``score`` predicts at confidence 0.001, fits the floor on the validation cuts, applies it to the test cuts, the test
frames and the OpenALPR photos, writes ``aggregates.json`` (numbers and identifiers only) and, for the false-positive
check, the seeded sample of test-cut false positives as sheets under ``<dir>/fp_check/`` (``fp_sample.json`` lists them). ``correct`` adds the
corrected precision once the two hosted-model passes are tallied. Protocol and bars:
``docs/research/identity_text_detector_eval.md``. Predictions run through Ultralytics
(https://docs.ultralytics.com/modes/predict/). ``aggregates.json`` holds numbers and identifiers only; the sample
of image ids is a separate file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.identity_text import detector_scoring as ds, score


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

PREDICT_CONF = 0.001
MAX_DET = 300
# Ultralytics runs a list source as ONE batch (its `batch` argument is not applied to a list), so a split of
# thousands of images needs thousands of images of GPU memory at once; predict in fixed chunks instead.
PREDICT_CHUNK = 16
OPENALPR_BAR = 0.95
BAR_RECALL = 0.90
BAR_PRECISION = 0.90


def _size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as im:
        return im.size


def image_ids(dataset: Path, split: str, kind: str) -> list[str]:
    """Stored ids of a split: ``cuts`` have a ``_c<k>`` suffix, ``frames`` do not."""
    ids = sorted(p.stem for p in (dataset / 'images' / split).glob('*.jpg'))
    is_cut = [('_c' in i) for i in ids]
    return [i for i, c in zip(ids, is_cut, strict=True) if c == (kind == 'cuts')]


def truths_of(dataset: Path, split: str, image_id: str) -> list[ds.Truth]:
    width, height = _size(dataset / 'images' / split / f'{image_id}.jpg')
    text = (dataset / 'labels' / split / f'{image_id}.txt').read_text(encoding='utf-8')
    return [
        ds.Truth(b, ds.seen_height(b[3] - b[1], width, height) >= ds.READABLE_PX)
        for b in ds.yolo_boxes(text, width, height)
    ]


def score_split(
    dataset: Path,
    split: str,
    kind: str,
    predict: Callable[[Sequence[Path]], dict[Path, list[ds.Pred]]],
) -> tuple[list[ds.Outcome], int, dict[str, list[ds.Outcome]]]:
    """All outcomes of a split part, the eligible truth count and the outcomes per image id."""
    ids = image_ids(dataset, split, kind)
    paths = [dataset / 'images' / split / f'{i}.jpg' for i in ids]
    preds = predict(paths)
    outcomes: list[ds.Outcome] = []
    per_image: dict[str, list[ds.Outcome]] = {}
    n_eligible = 0
    for image_id, path in zip(ids, paths, strict=True):
        m = ds.match_image(preds.get(path, []), truths_of(dataset, split, image_id))
        outcomes += m.outcomes
        per_image[image_id] = m.outcomes
        n_eligible += m.n_eligible
    return outcomes, n_eligible, per_image


def ultralytics_predictor(
    weights: Path, device: str
) -> Callable[[Sequence[Path]], dict[Path, list[ds.Pred]]]:
    from ultralytics import YOLO

    model: Any = YOLO(str(weights))

    def predict(paths: Sequence[Path]) -> dict[Path, list[ds.Pred]]:
        out: dict[Path, list[ds.Pred]] = {}
        for start in range(0, len(paths), PREDICT_CHUNK):
            chunk = paths[start : start + PREDICT_CHUNK]
            results = model.predict(
                [str(p) for p in chunk], conf=PREDICT_CONF, imgsz=ds.DETECTOR_IMGSZ, max_det=MAX_DET,
                device=device, verbose=False,
            )  # fmt: skip
            for path, r in zip(chunk, results, strict=True):
                out[path] = [
                    ds.Pred(float(c), (float(b[0]), float(b[1]), float(b[2]), float(b[3])))
                    for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), strict=True)
                ]
        return out

    return predict


def openalpr_recall(
    root: Path, floor: float, predict: Callable[[Sequence[Path]], dict[Path, list[ds.Pred]]]
) -> dict[str, Any]:
    """Recall of the hand boxes of the OpenALPR photos at the floor (the registered 16 px eligibility)."""
    from scripts.research.identity_text import read_plates

    rows: list[tuple[Path, ds.Truth]] = []
    for region in read_plates.REGIONS:
        folder = root / 'endtoend' / region
        for txt in sorted(folder.glob('*.txt')):
            name, x, y, w, h, _text = txt.read_text().strip().split('\t')
            photo = read_plates.photo_path(folder, name)
            width, height = _size(photo)
            box = (float(x), float(y), float(x) + float(w), float(y) + float(h))
            rows.append(
                (photo, ds.Truth(box, ds.seen_height(float(h), width, height) >= ds.READABLE_PX))
            )
    preds = predict([p for p, _ in rows])
    outcomes: list[ds.Outcome] = []
    n_eligible = 0
    for photo, truth in rows:
        m = ds.match_image([p for p in preds.get(photo, []) if p.conf >= floor], [truth])
        outcomes += m.outcomes
        n_eligible += m.n_eligible
    s = ds.score_at(outcomes, n_eligible, 0.0)
    return {'photos': len(rows), 'ineligible': len(rows) - n_eligible, 'recall': s['recall'], 'bar': OPENALPR_BAR,
            'met': s['recall']['rate'] >= OPENALPR_BAR}  # fmt: skip


def write_sheets(dataset: Path, picked: dict[str, ds.Box], out: Path) -> None:
    """One sheet per sampled false positive: the cut with the predicted box drawn (``<image id>__<k>``)."""
    from PIL import Image, ImageDraw

    out.mkdir(parents=True, exist_ok=True)
    for key, box in picked.items():
        with Image.open(dataset / 'images' / 'test' / f'{key.rsplit("__", 1)[0]}.jpg') as im:
            canvas = im.convert('RGB')
        ImageDraw.Draw(canvas).rectangle(box, outline=(255, 0, 0), width=3)
        canvas.save(out / f'{key}.jpg', quality=90)


def false_positive_boxes(per_image: dict[str, list[ds.Outcome]], floor: float) -> dict[str, ds.Box]:
    return {
        f'{image_id}__{k}': o.box
        for image_id, outcomes in sorted(per_image.items())
        for k, o in enumerate(x for x in outcomes if x.kind == 'fp' and x.conf >= floor and x.box)
        if o.box
    }


def run_score(args: argparse.Namespace) -> dict[str, Any]:
    predict = ultralytics_predictor(args.weights, args.device)
    val, val_n, _ = score_split(args.dataset, 'validation', 'cuts', predict)
    floor = ds.fit_floor(val, val_n)
    args.out.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {'floor': floor, 'validation_cuts_eligible': val_n}
    if floor is None:
        result['met'] = {'bar1': False, 'bar2': False}
    else:
        parts = {}
        for kind in ('cuts', 'frames'):
            outcomes, n_eligible, per_image = score_split(args.dataset, 'test', kind, predict)
            parts[kind] = ds.score_at(outcomes, n_eligible, floor)
            if kind == 'cuts':
                fps = false_positive_boxes(per_image, floor)
                sample = ds.sample_false_positives(list(fps))
                write_sheets(args.dataset, {k: fps[k] for k in sample}, args.out / 'fp_check')
                result['false_positive_cuts'] = {'fp_total': len(fps), 'sampled': len(sample)}
                (args.out / 'fp_sample.json').write_text(json.dumps(sample))
        result['test'] = parts
        result['openalpr'] = openalpr_recall(args.openalpr, floor, predict)
        cuts = parts['cuts']
        result['met'] = {
            'bar1_raw': cuts['recall']['rate'] >= BAR_RECALL
            and cuts['precision']['rate'] >= BAR_PRECISION,
            'bar2': result['openalpr']['met'],
        }
    score.write_aggregates(args.out / 'aggregates.json', result, root=args.out)
    return result


def run_correct(args: argparse.Namespace) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(args.aggregates.read_text())
    cuts = result['test']['cuts']
    c = ds.corrected_precision(cuts['tp'], cuts['fp'], args.checked, args.confirmed)
    result['corrected'] = {**c, 'checked': args.checked, 'confirmed_real': args.confirmed}
    result['met']['bar1'] = cuts['recall']['rate'] >= BAR_RECALL and c['corrected'] >= BAR_PRECISION
    score.write_aggregates(args.aggregates, result, root=args.aggregates.parent)
    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('score')
    s.add_argument('--weights', required=True, type=Path)
    s.add_argument('--dataset', required=True, type=Path)
    s.add_argument('--openalpr', required=True, type=Path)
    s.add_argument('--out', required=True, type=Path)
    s.add_argument('--device', default='0')
    s.set_defaults(run=run_score)
    c = sub.add_parser('correct')
    c.add_argument('aggregates', type=Path)
    c.add_argument('--checked', required=True, type=int)
    c.add_argument('--confirmed', required=True, type=int)
    c.set_defaults(run=run_correct)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = args.run(args)
    print(json.dumps(result.get('met', {})))
    return 0


if __name__ == '__main__':
    sys.exit(main())
