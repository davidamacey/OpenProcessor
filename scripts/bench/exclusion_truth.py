"""The per-photo truth file of the exclusion evaluation: schema, reading and checking.

``library_eval_exclusion.py`` scores recall and false exclusion against what the photos really show, not
against the face nearest the photo centre. The truth is a JSONL file, one object per photo of the
manifest (``file`` is the manifest's file name), made by a visual check of each photo.

A photo of an excluded identity says what the identity's own face looks like in that photo:

* ``status`` ``face`` with ``box`` ``[x1, y1, x2, y2]`` (normalized, the identity's own face) and
  ``det_score`` (the detector's score of that face);
* ``status`` ``present_no_face``: the identity is there, but back turned, in profile, tiny;
* ``status`` ``absent``: the identity is not in the photo.

A photo of a kept identity has ``status`` ``kept`` and ``excluded_present``: the names of the excluded
identities that truly appear in it (``[]`` none, ``null`` not judged). ``null`` is the scoring's stricter
reading: no excluded identity present, so a hidden photo counts as a false exclusion; the number of photos not
judged is reported.

Every photo of an excluded identity needs a status. Boxes are normalized to the photo (EXIF orientation
applied) and must lie inside it. The clear-face recall class is the identity's own face passing the person
gate (``person_identity.passes_gate``: ``det_score`` and longest side in px), so a face without ``det_score``
cannot be scored. Other keys (``sheet``, ``n``) are ignored. The labelling helper
``exclusion_truth_sheets.py`` may leave ``"pick": <candidate number>`` instead of ``box``; its
``--validate --out`` step resolves it and fills ``det_score`` from the detected face.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path


FACE = 'face'
PRESENT_NO_FACE = 'present_no_face'
ABSENT = 'absent'
KEPT = 'kept'
EXCLUDED_STATUSES = (FACE, PRESENT_NO_FACE, ABSENT)
_EDGE = 1e-6  # a box may touch the photo's border within this much
_PROBLEMS_SHOWN = 5
_BOX_LEN = 4  # x1, y1, x2, y2

Box = tuple[float, float, float, float]
Candidates = dict[str, list[tuple[Box, float]]]  # per file: each detected face's box and score
MIN_CANDIDATE_IOU = (
    0.5  # a drawn box takes the detector score of the detected face it overlaps this much
)


@dataclass(frozen=True)
class Truth:
    """What one photo really shows (see the module docstring)."""

    status: str
    box: Box | None = None
    side_px: float | None = None  # the longest side of the face in px
    det_score: float | None = None
    excluded_present: frozenset[str] | None = None


class TruthError(Exception):
    """The truth file does not hold for the manifest; ``problems`` lists every defect."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__(problems[0])
        self.problems = problems

    def sentence(self) -> str:
        more = len(self.problems) - 1
        tail = f' (and {more} more)' if more else ''
        return f'the truth file is not valid: {self.problems[0]}{tail}'


def read_lines(path: Path) -> list[dict[str, Any]]:
    """The JSON objects of a JSONL file; a line that is not an object is a ``TruthError``."""
    out: list[dict[str, Any]] = []
    for number, text in enumerate(path.read_text().splitlines(), start=1):
        if not text.strip():
            continue
        try:
            row = json.loads(text)
        except json.JSONDecodeError:
            raise TruthError([f'line {number} is not JSON']) from None
        if not isinstance(row, dict):
            raise TruthError([f'line {number} is not an object'])
        out.append(row)
    return out


def oriented_size(path: Path) -> tuple[int, int]:
    """Width and height of an image as shown, with its EXIF orientation applied (the header only)."""
    from PIL import Image

    with Image.open(path) as image:
        width, height = image.size
        if image.getexif().get(0x0112) in (5, 6, 7, 8):
            width, height = height, width
    return width, height


def corners(values: Iterable[float]) -> Box:
    """Four numbers (a row of a stored extraction or a JSON list) as an ``x1, y1, x2, y2`` box."""
    x1, y1, x2, y2 = (float(v) for v in values)
    return (x1, y1, x2, y2)


def _box(value: Any) -> Box | None:
    if (
        isinstance(value, list)
        and len(value) == _BOX_LEN
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)
        and all(math.isfinite(v) for v in value)
    ):
        x1, y1, x2, y2 = (float(v) for v in value)
        if -_EDGE <= x1 < x2 <= 1 + _EDGE and -_EDGE <= y1 < y2 <= 1 + _EDGE:
            return (x1, y1, x2, y2)
    return None


def _side_px(box: Box, size: tuple[int, int]) -> float:
    return max((box[2] - box[0]) * size[0], (box[3] - box[1]) * size[1])


def iou(a: list[float] | Box, b: list[float] | Box) -> float:
    """Intersection over union of two normalized ``[x1, y1, x2, y2]`` boxes."""
    wide = max(min(a[2], b[2]) - max(a[0], b[0]), 0.0)
    high = max(min(a[3], b[3]) - max(a[1], b[1]), 0.0)
    both = wide * high
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both
    return both / union if union > 0 else 0.0


def _face(
    row: dict[str, Any], candidates: list[tuple[Box, float]] | None
) -> tuple[Box, float] | None:
    """The box and detector score of a ``face`` line: given, picked by number or taken from the face it overlaps."""
    raw, score = row.get('box'), row.get('det_score')
    pick = row.get('pick')
    if raw is None and isinstance(pick, int) and candidates and 1 <= pick <= len(candidates):
        raw, score = list(candidates[pick - 1][0]), candidates[pick - 1][1]
    box = _box(raw)
    if box is None:
        return None
    if score is None and candidates:
        best = max(candidates, key=lambda c: iou(c[0], box))
        score = best[1] if iou(best[0], box) >= MIN_CANDIDATE_IOU else None
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1:
        return None
    return box, float(score)


def _excluded_row(
    row: dict[str, Any],
    where: str,
    size_of: Callable[[str], tuple[int, int]],
    candidates: list[tuple[Box, float]] | None,
) -> tuple[Truth | None, dict[str, Any], str | None]:
    status = row.get('status')
    if status not in EXCLUDED_STATUSES:
        return None, {}, f'{where}: status must be one of {", ".join(EXCLUDED_STATUSES)}'
    if status != FACE:
        return Truth(status), {'file': row['file'], 'status': status}, None
    face = _face(row, candidates)
    if face is None:
        return (
            None,
            {},
            f'{where}: a face needs a box [x1, y1, x2, y2] inside the photo and its det_score',
        )
    box, score = face
    return (
        Truth(status, box, _side_px(box, size_of(row['file'])), score),
        {'file': row['file'], 'status': status, 'box': list(box), 'det_score': score},
        None,
    )


def _kept_row(
    row: dict[str, Any], where: str, excluded_names: set[str]
) -> tuple[Truth | None, dict[str, Any], str | None]:
    if row.get('status') != KEPT:
        return None, {}, f'{where}: a photo of a kept identity has status "{KEPT}"'
    present = row.get('excluded_present')
    if present is None:
        return Truth(KEPT), {'file': row['file'], 'status': KEPT, 'excluded_present': None}, None
    if not isinstance(present, list) or not set(present) <= excluded_names:
        return None, {}, f'{where}: excluded_present names an identity that is not excluded'
    names = sorted(set(present))
    return (
        Truth(KEPT, excluded_present=frozenset(names)),
        {'file': row['file'], 'status': KEPT, 'excluded_present': names},
        None,
    )


def check(
    lines: list[dict[str, Any]],
    photos: list[dict[str, Any]],
    size_of: Callable[[str], tuple[int, int]],
    candidates: Candidates | None = None,
) -> tuple[dict[str, Truth], list[dict[str, Any]], list[str]]:
    """Check ``lines`` against the manifest ``photos`` (each with ``file``, ``identity``, ``excluded``).

    Returns the truth by file, the lines in their final form (a ``pick`` among ``candidates`` resolved to
    its ``box``) and every problem: a photo labelled twice or not at all, an unknown file, a bad status
    for the photo's side, a box outside the photo."""
    by_file = {p['file']: p for p in photos}
    excluded_names = {p['identity'] for p in photos if p['excluded']}
    truth: dict[str, Truth] = {}
    final: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    for number, row in enumerate(lines, start=1):
        name = row.get('file')
        where = f'line {number}'
        if not isinstance(name, str) or name not in by_file:
            problems.append(f'{where}: file is not in the manifest')
        elif name in truth:
            problems.append(f'{where}: {name} is labelled twice')
        else:
            if by_file[name]['excluded']:
                got = _excluded_row(
                    row, where, size_of, candidates.get(name) if candidates else None
                )
            else:
                got = _kept_row(row, where, excluded_names)
            if got[2]:
                problems.append(got[2])
            elif got[0] is not None:
                truth[name] = got[0]
                final[name] = got[1]
    problems += [f'{p["file"]} has no line' for p in photos if p['file'] not in truth][
        :_PROBLEMS_SHOWN
    ]
    return truth, [final[p['file']] for p in photos if p['file'] in final], problems


def load_truth(
    path: Path, photos: list[dict[str, Any]], size_of: Callable[[str], tuple[int, int]]
) -> dict[str, Truth]:
    """The truth of every photo of the manifest, or a ``TruthError`` naming what is wrong."""
    truth, _, problems = check(read_lines(path), photos, size_of)
    if problems:
        raise TruthError(problems)
    return truth
