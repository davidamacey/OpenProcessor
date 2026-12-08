"""Why labelled lines are missed: a line whose words were all found one by one (a split or glue problem), some of
its words found, or none found (the detector or the recogniser). Over T100 + T300, kit rule, no merge.

Run: ``python3 -I scripts/research/copy_text_ocr/miss_breakdown.py --results results --sets <sets dir> A B``
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import score
from evaluate import load_truth, read_rows


KEYS = ('found', 'all words found, line missed', 'some words found', 'no word found')


def inside(word: dict[str, Any], box: list[float]) -> bool:
    b: list[float] = word['box']
    return bool(
        b[0] >= box[0] - 1e-9
        and b[2] <= box[2] + 1e-9
        and b[1] >= box[1] - 1e-9
        and b[3] <= box[3] + 1e-9
    )


def breakdown(
    rows_by_set: dict[str, list[dict[str, Any]]], truths: dict[str, dict[str, Any]]
) -> dict[str, int]:
    counts = dict.fromkeys(KEYS, 0)
    for name, rows in rows_by_set.items():
        for row in rows:
            words = truths[name].get(row['file'])
            if not words:
                continue
            served = score.served_from_row(row)
            for line in score.group_lines(words):
                if score.found(line, served):
                    counts['found'] += 1
                    continue
                hits = [score.found(w, served) for w in words if inside(w, line['box'])]
                if hits and all(hits):
                    counts[KEYS[1]] += 1
                elif any(hits):
                    counts[KEYS[2]] += 1
                else:
                    counts[KEYS[3]] += 1
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', type=Path, required=True)
    ap.add_argument('--sets', type=Path, required=True)
    ap.add_argument('arms', nargs='+')
    args = ap.parse_args()
    truths = {s: load_truth(args.sets / s) for s in ('T100', 'T300')}
    for arm in args.arms:
        rows = {s: read_rows(args.results / 'raw' / arm / f'{s}.jsonl.gz') for s in truths}
        counts = breakdown(rows, truths)
        n = sum(counts.values())
        print(arm, n, {k: f'{v} ({v / n:.3f})' for k, v in counts.items()})


if __name__ == '__main__':
    main()
