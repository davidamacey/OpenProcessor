#!/usr/bin/env python3
"""Compare the saved answers of the FP16 arm with the FP32 arm: noise floor, agreement, and accuracy where a set has truth.

The arms are the answers of ``ocr_precision_run.py``, one folder per arm and one ``.jsonl`` per set:

    RUN/answers/{fp32_run1,fp32_run2,fp32_run3_reversed,fp16_run1,fp16_run2_reversed}/
        {cocotext400,textocr400,coco200,large*}.jsonl

The large photos are every ``large*.jsonl`` of an arm, split into those where FP32 finds lines and those where it
finds none. Writes ``RUN/results/summary.json`` (what ``ocr_precision_rows.py`` reads) and the pairs and the lines
only one arm found.

    .venv/bin/python scripts/bench/ocr_precision_compare.py --run RUN --coco-text COCO_Text.json \\
        --textocr TextOCR_0.1_val.json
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

from scripts.bench import _ocr_precision_metrics as m, ocr_precision_accuracy as acc


FP32, FP16 = 'fp32_run1', 'fp16_run1'
NOISE_RUNS = ((FP32, 'fp32_run2'), (FP32, 'fp32_run3_reversed'), (FP16, 'fp16_run2_reversed'))
SETS = ('large', 'cocotext400', 'textocr400', 'coco200')
HEIGHTS = (
    (0, 16, 'under 16'),
    (16, 32, '16 to 32'),
    (32, 64, '32 to 64'),
    (64, 1e9, '64 and more'),
    (32, 1e9, 'above 32 (sum)'),
)
SIZES = (
    (0, 8, 'under 8 MP'),
    (8, 14, '8 to 14 MP'),
    (14, 18, '14 to 18 MP'),
    (18, 1e9, '18 MP and more'),
)
#: Both readings score a "sure" line at least this.
SURE = 0.5
ACCURACY_SCORES = ('det_word_hmean', 'det_line_hmean', 'e2e_line_hmean', 'e2e_word_accuracy')

Rows = dict[str, dict[str, Any]]


def load(answers: Path, arm: str, name: str) -> Rows:
    """One set's answers of one arm by file."""
    pattern = 'large*.jsonl' if name == 'large' else f'{name}.jsonl'
    paths = sorted((answers / arm).glob(pattern))
    if not paths:
        raise SystemExit(f'no answers {pattern} in {answers / arm}')
    rows = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
    return {r['file']: r for r in rows}


def same_photos(a: Rows, b: Rows, what: str) -> None:
    """Two arms compared photo by photo hold the same photos."""
    if odd := sorted(set(a) ^ set(b)):
        raise SystemExit(f'{what}: {len(odd)} photos are in one arm only, first {odd[0]}')


def text_height(line: dict[str, Any]) -> float:
    """The shorter side of the line's box in pixels of the photo as it was sent (mean of the two opposite sides)."""
    q = np.asarray(line['quad'])
    side = [float(np.linalg.norm(q[i] - q[(i + 1) % 4])) for i in range(4)]
    return min((side[0] + side[2]) / 2, (side[1] + side[3]) / 2)


def tokens(row: dict[str, Any]) -> set[str]:
    """The words of three or more letters or digits of one answer: what a search sees."""
    words = {m.normalised(t) for line in row['lines'] for t in line['text'].split()}
    return {w for w in words if len(w) >= 3}


def covered(line: dict[str, Any], others: list[dict[str, Any]]) -> bool:
    """At least half of the box lies on boxes of the other arm: the text was found, as another box."""
    area = m._area(line['quad'])
    return area > 0 and sum(m._intersection(line['quad'], o['quad']) for o in others) / area >= 0.5


def match_photo(
    name: str, ra: dict[str, Any], rb: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """One photo's lines matched between the arms (IoU 0.5), and the lines only one arm found."""
    la, lb = ra['lines'], rb['lines']
    mp = ra['size'][0] * ra['size'][1] / 1e6
    found = m.match_detections(lb, [x['quad'] for x in la], [])['matched']
    pairs = [
        {
            'file': name,
            'mp': mp,
            'height': text_height(la[i]),
            'iou': m.quad_iou(la[i]['quad'], lb[j]['quad']),
            'quad': la[i]['quad'],
            'quad_b': lb[j]['quad'],
            'a': la[i]['text'],
            'b': lb[j]['text'],
            'a_rec': la[i]['rec'],
            'b_rec': lb[j]['rec'],
            'a_det': la[i]['score'],
            'b_det': lb[j]['score'],
            'edits': m.levenshtein(la[i]['text'], lb[j]['text']),
        }
        for j, i in found.items()
    ]
    single = [
        {
            'file': name,
            'mp': mp,
            'arm': arm,
            'height': text_height(x),
            'quad': x['quad'],
            'text': x['text'],
            'rec': x['rec'],
            'det': x['score'],
            'covered': covered(x, other),
        }
        for arm, own, other, used in (
            ('fp32', la, lb, set(found.values())),
            ('fp16', lb, la, set(found)),
        )
        for k, x in enumerate(own)
        if k not in used
    ]
    return pairs, single


def photo_counts(a: Rows, b: Rows, names: list[str]) -> dict[str, int]:
    """What the arms' answers share, photo by photo."""
    rows = [(a[n], b[n]) for n in names]
    words = [(tokens(x), tokens(y)) for x, y in rows]
    none = [y for x, y in rows if not x['lines']]
    more = sum(len(y['lines']) > len(x['lines']) for x, y in rows)
    fewer = sum(len(y['lines']) < len(x['lines']) for x, y in rows)
    return {
        'photos': len(names),
        'fp32_lines': sum(len(x['lines']) for x, _ in rows),
        'fp16_lines': sum(len(y['lines']) for _, y in rows),
        'photos_fp32_none': len(none),
        'fp16_lines_where_fp32_none': sum(len(y['lines']) for y in none),
        'photos_line_count_differs': more + fewer,
        'photos_fp16_more': more,
        'photos_fp16_fewer': fewer,
        'photos_same_boxes_and_text': sum(
            [(v['quad'], v['text']) for v in x['lines']]
            == [(v['quad'], v['text']) for v in y['lines']]
            for x, y in rows
        ),
        'photos_same_texts': sum(
            sorted(v['text'] for v in x['lines']) == sorted(v['text'] for v in y['lines'])
            for x, y in rows
        ),
        'words3_fp32': sum(len(x) for x, _ in words),
        'words3_fp32_also_fp16': sum(len(x & y) for x, y in words),
        'words3_fp16': sum(len(y) for _, y in words),
        'words3_fp16_also_fp32': sum(len(x & y) for x, y in words),
    }


def spread(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """How far the matched lines' scores and boxes moved."""
    diff = np.asarray([p['b_rec'] - p['a_rec'] for p in pairs] or [0.0])
    det = np.asarray([p['b_det'] - p['a_det'] for p in pairs] or [0.0])
    iou = [p['iou'] for p in pairs]
    return {
        'iou_median': float(np.median(iou)) if iou else None,
        'iou_p1': float(np.percentile(iou, 1)) if iou else None,
        'rec_diff_mean': float(diff.mean()),
        'rec_diff_pct': dict(
            zip(
                ('p1', 'p5', 'p50', 'p95', 'p99'),
                np.percentile(diff, [1, 5, 50, 95, 99]).round(4).tolist(),
                strict=True,
            )
        ),
        'rec_diff_over_0.05': float((np.abs(diff) > 0.05).mean()),
        'rec_diff_max': float(np.abs(diff).max()),
        'det_diff_abs_p99': float(np.percentile(np.abs(det), 99)),
    }


def one_arm_only(single: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    own = [s for s in single if s['arm'] == arm]
    return {
        f'{arm}_only': len(own),
        f'{arm}_only_no_counterpart': sum(not s['covered'] for s in own),
        f'{arm}_only_rec50': sum(s['rec'] >= SURE for s in own),
        f'{arm}_only_no_counterpart_rec50': sum(s['rec'] >= SURE and not s['covered'] for s in own),
        f'{arm}_only_det_median': float(np.median([s['det'] for s in own])) if own else None,
    }


def summary(pairs: list[dict[str, Any]], single: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(pairs)
    na = n + sum(s['arm'] == 'fp32' for s in single)
    nb = n + sum(s['arm'] == 'fp16' for s in single)
    if not na and not nb:
        return {'fp32_lines': 0, 'fp16_lines': 0}
    chars = sum(len(p['a']) for p in pairs)
    equal = sum(p['a'] == p['b'] for p in pairs)
    return {
        'fp32_lines': na,
        'fp16_lines': nb,
        'matched': n,
        'fp32_matched_share': n / na if na else None,
        'fp16_matched_share': n / nb if nb else None,
        **one_arm_only(single, 'fp32'),
        **one_arm_only(single, 'fp16'),
        'same_quad_share': sum(p['quad'] == p['quad_b'] for p in pairs) / n if n else None,
        'equal_text': equal,
        'equal_text_share': equal / n if n else None,
        'equal_normalised_share': sum(m.normalised(p['a']) == m.normalised(p['b']) for p in pairs)
        / n
        if n
        else None,
        'cer': sum(p['edits'] for p in pairs) / chars if chars else None,
        'chars': chars,
        **spread(pairs),
    }


def compare(
    a: Rows, b: Rows, names: list[str]
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """One set's table, its matched pairs and its lines only one arm found."""
    pairs: list[dict[str, Any]] = []
    single: list[dict[str, Any]] = []
    for name in names:
        matched, alone = match_photo(name, a[name], b[name])
        pairs += matched
        single += alone

    def within(key: str, table: tuple[tuple[float, float, str], ...]) -> dict[str, Any]:
        return {
            label: summary(
                [p for p in pairs if lo <= p[key] < hi], [s for s in single if lo <= s[key] < hi]
            )
            for lo, hi, label in table
        }

    result = {
        **photo_counts(a, b, names),
        'all': summary(pairs, single),
        'sure': summary(
            [p for p in pairs if min(p['a_rec'], p['b_rec']) >= SURE],
            [s for s in single if s['rec'] >= SURE],
        ),
        'by_height': within('height', HEIGHTS),
        'by_size': within('mp', SIZES),
        'overflow_photos': {
            'fp32': sum(a[n]['overflow'] > 0 for n in names),
            'fp16': sum(b[n]['overflow'] > 0 for n in names),
        },
        'same_size_and_route': sum(
            a[n]['size'] == b[n]['size'] and a[n]['route'] == b[n]['route'] for n in names
        ),
    }
    return result, pairs, single


def noise(answers: Path, x: str, y: str, name: str) -> dict[str, Any]:
    """Two runs of one arm: what differs without the precision changing."""
    a, b = load(answers, x, name), load(answers, y, name)
    same_photos(a, b, f'{name}: {x} and {y}')
    differ = [k for k in a if a[k] != b[k]]

    def boxed(row: dict[str, Any]) -> list[tuple[Any, str]]:
        return [(v['quad'], v['text']) for v in row.get('lines', [])]

    texts = [k for k in a if boxed(a[k]) != boxed(b[k])]
    top = max(
        (
            abs(p['rec'] - q['rec'])
            for k in differ
            if k not in texts
            for p, q in zip(a[k].get('lines', []), b[k].get('lines', []), strict=True)
        ),
        default=0.0,
    )
    return {
        'photos': len(a),
        'lines': sum(len(v.get('lines', [])) for v in a.values()),
        'photos_not_identical': len(differ),
        'photos_other_box_or_text': len(texts),
        'largest_score_change': top,
        'examples': (texts or differ)[:5],
    }


def _counts(rows: list[dict[str, Any]]) -> np.ndarray:
    """Per photo: word correct, counted, regions; line correct, counted, regions, read; words read, words."""
    return np.asarray(
        [
            [
                r['word']['correct'],
                r['word']['counted'],
                r['word']['regions'],
                r['line']['correct'],
                r['line']['counted'],
                r['line']['regions'],
                r['line']['e2e_correct'],
                sum(r['words_read']),
                len(r['words_read']),
            ]
            for r in rows
        ],
        float,
    )


def _scores(counts: np.ndarray) -> np.ndarray:
    """The four scores of summed counts; hmean = 2 * correct / (counted + regions), the number ``prf`` gives."""
    s = counts.sum(axis=-2)
    return np.stack(
        [
            2 * s[..., 0] / (s[..., 1] + s[..., 2]),
            2 * s[..., 3] / (s[..., 4] + s[..., 5]),
            2 * s[..., 6] / (s[..., 4] + s[..., 5]),
            s[..., 7] / s[..., 8],
        ],
        axis=-1,
    )


def line_errors(a: Rows, b: Rows, truth: dict[str, Any], names: list[str]) -> dict[str, Any]:
    """Character errors against the truth lines both arms found (IoU 0.5)."""
    edits, chars = {'fp32': 0, 'fp16': 0}, 0
    for n in names:
        quads = [m.box_quad(r['box']) for r in truth[n]['lines']]
        dont = [m.box_quad(r) for r in truth[n]['dont_care']]
        hit = {
            arm: {
                g: rows[n]['lines'][d]['text']
                for d, g in m.match_detections(rows[n]['lines'], quads, dont)['matched'].items()
            }
            for arm, rows in (('fp32', a), ('fp16', b))
        }
        for g in hit['fp32'].keys() & hit['fp16'].keys():
            want = m.normalised(truth[n]['lines'][g]['text'])
            chars += len(want)
            for arm in edits:
                edits[arm] += m.levenshtein(m.normalised(hit[arm][g]), want)
    cer = {k: v / chars if chars else 0.0 for k, v in edits.items()}
    return cer | {
        'chars': chars,
        'kept': m.ratio_to(cer['fp32'], cer['fp16'], lower_is_better=True),
    }


def accuracy(a: Rows, b: Rows, truth: dict[str, Any], names: list[str]) -> dict[str, Any]:
    """The protocol of ``score_photos`` for both arms, with a bootstrap over photos for each difference."""
    judged = {
        arm: [
            acc.judge_photo(rows[n]['lines'], [x['text'] for x in rows[n]['lines']], truth[n])
            for n in names
        ]
        for arm, rows in (('fp32', a), ('fp16', b))
    }
    ca, cb = _counts(judged['fp32']), _counts(judged['fp16'])
    sa, sb = _scores(ca), _scores(cb)
    rng = np.random.default_rng(0)
    pick = rng.integers(0, len(names), (m.BOOTSTRAP_RESAMPLES, len(names)))
    delta = _scores(cb[pick]) - _scores(ca[pick])
    low, high = np.percentile(delta, [2.5, 97.5], axis=0)
    out: dict[str, Any] = {'photos': len(names)}
    for i, key in enumerate(ACCURACY_SCORES):
        kept = m.ratio_to(sa[i], sb[i])
        out[key] = {
            'fp32': sa[i],
            'fp16': sb[i],
            'kept': kept,
            'delta_points': 100 * (sb[i] - sa[i]),
            'delta_low': 100 * low[i],
            'delta_high': 100 * high[i],
            'meets_99': bool(m.meets_bar(kept)),
        }
    words = {arm: [v for r in judged[arm] for v in r['words_read']] for arm in judged}
    out['words_lost'] = sum(x and not y for x, y in zip(words['fp32'], words['fp16'], strict=True))
    out['words_gained'] = sum(
        y and not x for x, y in zip(words['fp32'], words['fp16'], strict=True)
    )
    out['line_cer_on_common_lines'] = line_errors(a, b, truth, names)
    return out


def compare_set(run: Path, name: str, result: dict[str, Any]) -> tuple[Rows, Rows, list[str]]:
    """One set's noise floor and tables into ``result``; returns both arms and the photos both answered."""
    answers, res = run / 'answers', run / 'results'
    for x, y in NOISE_RUNS:
        result['noise'][f'{name}: {x} vs {y}'] = noise(answers, x, y, name)
    a, b = load(answers, FP32, name), load(answers, FP16, name)
    same_photos(a, b, f'{name}: {FP32} and {FP16}')
    names = [n for n in a if a[n].get('ok') and b[n].get('ok')]
    groups = {name: names}
    if name == 'large':
        groups = {
            'large_text': [n for n in names if a[n]['lines']],
            'large_no_text': [n for n in names if not a[n]['lines']],
        }
    for group, files in groups.items():
        table, pairs, single = compare(a, b, files)
        result['sets'][group] = table
        (res / f'{group}_pairs.json').write_text(json.dumps(pairs, ensure_ascii=False))
        (res / f'{group}_single.json').write_text(json.dumps(single, ensure_ascii=False))
    return a, b, names


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or '').split('\n', maxsplit=1)[0])
    ap.add_argument('--run', type=Path, required=True, help='the folder that holds answers/')
    ap.add_argument('--coco-text', type=Path, required=True)
    ap.add_argument('--textocr', type=Path, required=True)
    args = ap.parse_args(argv)
    res = args.run / 'results'
    res.mkdir(exist_ok=True)
    result: dict[str, Any] = {'noise': {}, 'sets': {}, 'accuracy': {}, 'failed': {}}
    for folder in sorted((args.run / 'answers').iterdir()):
        for path in sorted(folder.glob('*.jsonl')):
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            result['failed'][f'{folder.name}/{path.stem}'] = [
                f'{r["file"]}: {r["status"]}' for r in rows if not r.get('ok')
            ]
    truths = {
        'cocotext400': lambda names: acc.coco_text_truth(args.coco_text, names),
        'textocr400': lambda names: acc.textocr_truth(args.textocr, names),
    }
    for name in SETS:
        a, b, names = compare_set(args.run, name, result)
        if name in truths:
            result['accuracy'][name] = accuracy(a, b, truths[name](names), names)
    path = res / 'summary.json'
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(f'written {path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
