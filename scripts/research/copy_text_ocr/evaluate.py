"""Score the saved raw OCR rows of one arm on one set, with or without the line merge (arm E)."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import score


def read_rows(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def evaluate(
    rows: list[dict[str, Any]], truth: dict[str, list[dict[str, Any]]], merge_k: float | None = None
) -> dict[str, Any]:
    """``{totals, per_photo}`` of the kit's rule over the rows; with ``merge_k`` the lines are merged first."""
    per_photo: dict[str, dict[str, Any]] = {}
    for row in rows:
        words = truth.get(row['file'])
        if not words:
            continue
        served = score.served_from_row(row)
        if merge_k is not None:
            import merge

            served = merge.merge_lines(served, merge_k, row['width'], row['height'])
        per_photo[row['file']] = score.score_photo(served, words, row['width'], row['height'])
        per_photo[row['file']]['overflow'] = row.get('overflow', 0)
    totals = score.total(per_photo)
    totals['overflow'] = sum(p['overflow'] for p in per_photo.values())
    return {'totals': totals, 'per_photo': per_photo}


def load_truth(set_dir: Path) -> dict[str, list[dict[str, Any]]]:
    truth: dict[str, list[dict[str, Any]]] = json.loads((set_dir / 'truth.json').read_text())
    return truth
