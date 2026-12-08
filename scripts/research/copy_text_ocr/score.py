"""Scoring for the copy-text OCR research run: the kit's own text rule, served-line conversion, over-merge, bootstrap.

The kit's functions (``normalised``, ``group_lines``, ``found`` and their constants) are loaded from
``scripts/bench/_eval_rows_intake.py`` by path, by parsing the file and running only those definitions, so there
is one copy of the rule and no product import (that module pulls in the whole bench client). A served line is
``{text, box, poly}``: the box is the polygon's axis-aligned box as fractions of the photo, clamped to [0, 1]
exactly as ``src/services/library/photo_text.py::text_line_wire`` does; ``poly`` keeps the pixel polygon.
"""

from __future__ import annotations
import __future__

import ast
import json
import math
import random
import re
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[3]
KIT_FILE = REPO / 'scripts' / 'bench' / '_eval_rows_intake.py'
KIT_NAMES = {
    'LINE_COVER',
    'SAME_LINE_OVERLAP',
    'SAME_LINE_GAP',
    'area',
    'overlap',
    'normalised',
    'group_lines',
    'found',
}
OVER_MERGE_OVERLAP = (
    0.5  # labelled lines share a row when they overlap this much of the shorter extent
)


def load_defs(path: Path, names: set[str], **extra: Any) -> dict[str, Any]:
    """The named top-level functions and constants of a kit file, run as written (nothing else is imported)."""
    tree = ast.parse(path.read_text())
    keep: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            keep.append(node)
        elif isinstance(node, ast.Assign):
            targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if targets & names:
                keep.append(node)
    module = ast.Module(body=keep, type_ignores=[])
    code = compile(module, str(path), 'exec', flags=__future__.annotations.compiler_flag)
    namespace: dict[str, Any] = {'re': re, 'random': random, 'json': json, **extra}
    exec(code, namespace)  # nosec B102  the repo's own kit file, only the named definitions
    missing = names - namespace.keys()
    if missing:
        raise RuntimeError(f'{path} no longer defines {sorted(missing)}')
    return namespace


KIT = load_defs(KIT_FILE, KIT_NAMES)
group_lines = KIT['group_lines']
found = KIT['found']
normalised = KIT['normalised']


def unit(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def served_line(
    text: str, poly: list[list[float]], width: int, height: int, score: float | None = None
) -> dict[str, Any] | None:
    """One OCR row as a served line; ``None`` when its box has no area inside the photo (cannot be drawn)."""
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    x1, y1 = unit(min(xs) / width), unit(min(ys) / height)
    x2, y2 = unit(max(xs) / width), unit(max(ys) / height)
    if not (x1 < x2 and y1 < y2) or not text.strip():
        return None
    return {'text': text, 'box': [x1, y1, x2, y2], 'poly': poly, 'score': score}


def served_from_row(raw: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for r in raw['lines']:
        line = served_line(r['text'], r['poly'], raw['width'], raw['height'], r.get('score'))
        if line is not None:
            out.append(line)
    return out


def normal_extent(box: list[float], width: int, height: int, angle: float) -> tuple[float, float]:
    """The interval a pixel box occupies along the unit normal of a line at ``angle`` degrees."""
    nx, ny = -math.sin(math.radians(angle)), math.cos(math.radians(angle))
    cx, cy = (box[0] + box[2]) * width / 2, (box[1] + box[3]) * height / 2
    half = (abs((box[2] - box[0]) * width * nx) + abs((box[3] - box[1]) * height * ny)) / 2
    centre = cx * nx + cy * ny
    return centre - half, centre + half


def line_angle(poly: list[list[float]]) -> float:
    """The text direction in degrees (-90, 90]: along the long side, as the product turns tall boxes."""
    (x0, y0), (x1, y1), _, (x3, y3) = poly[:4]
    top, left = math.hypot(x1 - x0, y1 - y0), math.hypot(x3 - x0, y3 - y0)
    dx, dy = (x1 - x0, y1 - y0) if top * 1.5 > left else (x3 - x0, y3 - y0)
    angle = math.degrees(math.atan2(dy, dx))
    if angle > 90:
        angle -= 180
    elif angle <= -90:
        angle += 180
    return angle


def is_over_merged(
    line: dict[str, Any], labelled: list[dict[str, Any]], width: int, height: int
) -> bool:
    """Whether a served line holds two whole labelled lines that do not share a row along its own normal."""
    inside = [item for item in labelled if found(item, [line])]
    if len(inside) < 2:
        return False
    angle = line_angle(line['poly']) if line.get('poly') else 0.0
    spans = [normal_extent(i['box'], width, height, angle) for i in inside]
    for i, (a0, a1) in enumerate(spans):
        for b0, b1 in spans[i + 1 :]:
            shared = min(a1, b1) - max(a0, b0)
            if shared < OVER_MERGE_OVERLAP * min(a1 - a0, b1 - b0):
                return True
    return False


def score_photo(
    served: list[dict[str, Any]], words: list[dict[str, Any]], width: int, height: int
) -> dict[str, Any]:
    labelled = group_lines(words)
    lines_found = sum(found(item, served) for item in labelled)
    words_found = sum(found(w, served) for w in words)
    over = sum(is_over_merged(s, labelled, width, height) for s in served)
    return {
        'lines_found': lines_found,
        'lines_total': len(labelled),
        'words_found': words_found,
        'words_total': len(words),
        'served': len(served),
        'over_merged': over,
    }


def total(per_photo: dict[str, dict[str, Any]]) -> dict[str, Any]:
    keys = ('lines_found', 'lines_total', 'words_found', 'words_total', 'served', 'over_merged')
    out: dict[str, Any] = {k: sum(p[k] for p in per_photo.values()) for k in keys}
    n = len(per_photo)
    out['photos'] = n
    out['lines_share'] = out['lines_found'] / out['lines_total']
    out['words_share'] = out['words_found'] / out['words_total']
    out['macro_lines_share'] = sum(
        p['lines_found'] / p['lines_total'] for p in per_photo.values() if p['lines_total']
    ) / max(1, sum(1 for p in per_photo.values() if p['lines_total']))
    out['over_merge_rate'] = out['over_merged'] / max(1, out['served'])
    out['served_per_photo'] = out['served'] / max(1, n)
    return out


def bootstrap_diff(
    arm: dict[str, dict[str, Any]],
    base: dict[str, dict[str, Any]],
    found_key: str,
    total_key: str,
    resamples: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Difference in share (arm minus base) with a 95 % percentile interval over photo resamples."""
    files = sorted(set(arm) & set(base))
    rng = random.Random(seed)

    def share(rows: dict[str, dict[str, Any]], pick: list[str]) -> float:
        num = sum(rows[f][found_key] for f in pick)
        den = sum(rows[f][total_key] for f in pick)
        return num / den if den else 0.0

    point = share(arm, files) - share(base, files)
    diffs = []
    for _ in range(resamples):
        pick = [files[rng.randrange(len(files))] for _ in files]
        diffs.append(share(arm, pick) - share(base, pick))
    diffs.sort()
    lo, hi = diffs[int(0.025 * resamples)], diffs[int(0.975 * resamples) - 1]
    return {'diff': point, 'lo': lo, 'hi': hi}
