"""R2: run one arm over the research sets and save the raw rows and the kit scores.

``--arm B --sets <dir> --out results`` writes ``results/raw/B/<set>.jsonl`` (one row per photo: width, height,
every line with its pixel polygon, text, recognition score and detector score, the detector count and the
overflow past the line cap) and ``results/B_<set>.json`` (kit totals and per-photo counts, the arm's parameters).
The cap is applied after detection as the engine's ``settle`` does: keep the highest detector scores, then
restore reading order. Run under ``CUDA_VISIBLE_DEVICES=<one card>``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import arms
from evaluate import evaluate, load_truth


SETS = ('T100', 'T300', 'C400')


def row_from_result(
    res: Any, file: str, width: int, height: int, det: arms.Probe
) -> dict[str, Any]:
    import numpy as np

    polys = [np.asarray(p) for p in res['rec_polys']]
    lines = [
        {
            'text': text,
            'poly': poly.tolist(),
            'score': float(score),
            'det_score': det.scores.get(poly.astype(np.int32).tobytes()),
        }
        for text, score, poly in zip(res['rec_texts'], res['rec_scores'], polys, strict=True)
    ]
    return {
        'file': file,
        'width': width,
        'height': height,
        'n_det': len(lines) + det.overflow,
        'overflow': det.overflow,
        'lines': lines,
    }


def run_set(ocr: Any, set_dir: Path, raw_path: Path, limit: int | None) -> float:
    import cv2

    truth = load_truth(set_dir)
    files = sorted(truth)[:limit]
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with raw_path.open('w') as out:
        for file in files:
            image = cv2.imread(
                str(set_dir / 'photos' / file)
            )  # decoded with the EXIF turn, as the pipeline would
            if image is None:
                print(f'unreadable {file}', file=sys.stderr)
                continue
            height, width = image.shape[:2]
            for probe in ocr.probes.values():
                probe.reset()
            res = ocr.predict(image)[0]
            out.write(
                json.dumps(row_from_result(res, file, width, height, ocr.probes['det'])) + '\n'
            )
    return time.perf_counter() - start


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm', required=True, choices=sorted(arms.ARMS))
    ap.add_argument('--base', default=None, choices=sorted(arms.ARMS))
    ap.add_argument('--label', default=None, help='results name (default: the arm name)')
    ap.add_argument('--sets', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--only', nargs='*', default=list(SETS))
    ap.add_argument(
        '--limit', type=int, default=None, help='first N photos of each set (smoke test)'
    )
    args = ap.parse_args()
    params = arms.resolve(args.arm, args.base)
    label = args.label or args.arm
    ocr = arms.build_pipeline(params)
    import paddle

    for name in args.only:
        raw = args.out / 'raw' / label / f'{name}.jsonl'
        seconds = run_set(ocr, args.sets / name, raw, args.limit)
        rows = [json.loads(line) for line in raw.read_text().splitlines()]
        result = evaluate(rows, load_truth(args.sets / name))
        result['arm'] = {'name': args.arm, 'base': args.base, **params}
        result['wall_seconds'] = seconds
        result['peak_vram_allocated_mb'] = paddle.device.cuda.max_memory_allocated() / 2**20
        result['peak_vram_reserved_mb'] = paddle.device.cuda.max_memory_reserved() / 2**20
        (args.out / f'{label}_{name}.json').write_text(json.dumps(result))
        t = result['totals']
        print(
            f'{label} {name}: lines {t["lines_found"]}/{t["lines_total"]} = {t["lines_share"]:.3f} '
            f'words {t["words_share"]:.3f} over-merge {t["over_merge_rate"]:.3f} '
            f'overflow {t["overflow"]} {seconds:.0f}s, vram {result["peak_vram_allocated_mb"]:.0f} MB'
        )


if __name__ == '__main__':
    main()
