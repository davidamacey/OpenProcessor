#!/usr/bin/env python3
"""Subject-aware framing evaluation of the photo library (phase P2c, lane L-C5).

    python -I scripts/bench/library_eval_framing.py --project <slug> [--api http://localhost:4603]

Spec: ``30_p2c_create.md`` section 5.2, checks (a) and (b). Reads the first ``MEMORIES`` memories
(``GET {L}/memories``), each one's timeline (``GET {L}/memories/{memory_id}/timeline``) and the face boxes
of its photos (``GET {L}/photos/{photo_id}``), and projects the boxes through the timeline's rectangles.

Registered before any score (bars are never moved; one-sided 95 % Clopper-Pearson bounds from ``_eval_stats``):

* (a) ``CUT_FACES``: no grown face box whose side is at least ``MIN_FACE_SIDE_OUT_PX`` output pixels is cut
  by the frame edge in any of ``FRAMES_PER_SHOT`` frames of a shot (a hard zero) in at least ``MIN_MEMORIES``
  memories. A face box is "grown" as the spec says: ``GROW_UP`` of its height upward, ``GROW_SIDE`` of its
  width to each side. It is cut when the frame holds part of it but not all of it; one wholly outside the
  frame is not shown, so it is not cut.
* (b) ``MATCHED``: across a cut the subject centre moves at most ``CENTRE_MAX`` of the frame width and the
  subject height ratio stays within ``HEIGHT_RATIO``, on at least 0.90 of the pairs (lower bound at least
  0.86, at least 200 pairs). The subject is the union of the grown face boxes. The timeline does not mark
  its matched cuts, so a pair is two consecutive shots of one chapter (the second has no ``chapter_title``)
  joined by the transition ``cut``, both photos with a face.

A sample below its minimum exits 3; a missed bar exits 1. Only counts and rates are printed.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import pairwise
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench._eval_api import Bar, HttpApi, Reader, exit_code, judge, paged
from scripts.lib import api_auth


MEMORIES = 40
MIN_MEMORIES = 40
MIN_FACE_SIDE_OUT_PX = 24
FRAMES_PER_SHOT = 11
GROW_UP = 0.4
GROW_SIDE = 0.2
CENTRE_MAX = 0.05
HEIGHT_RATIO = (0.85, 1.18)
OUTPUT_PX = {
    'landscape_1080p': (1920, 1080),
    'portrait_1080p': (1080, 1920),
    'square_1080p': (1080, 1080),
}
CUT_FACES = Bar('face_boxes_cut', 0.0, 1.0, 'upper', 1, MIN_MEMORIES)
MATCHED = Bar('matched_cut_alignment', 0.90, 0.86, 'lower', 200)
EPS = 1e-6

Box = list[float]


def grow(box: Box) -> Box:
    """A face box grown to cover hair and chin, clamped to the photo."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return [
        max(x1 - GROW_SIDE * w, 0.0),
        max(y1 - GROW_UP * h, 0.0),
        min(x2 + GROW_SIDE * w, 1.0),
        y2,
    ]


def rect_at(motion: dict[str, Box], t: float) -> Box:
    a, b = motion['from'], motion['to']
    return [p + (q - p) * t for p, q in zip(a, b, strict=True)]


def is_cut(box: Box, rect: Box) -> bool:
    """The frame holds part of ``box`` but not all of it."""
    ix = min(box[2], rect[2]) - max(box[0], rect[0])
    iy = min(box[3], rect[3]) - max(box[1], rect[1])
    if ix <= EPS or iy <= EPS:
        return False
    inside = (
        box[0] >= rect[0] - EPS
        and box[1] >= rect[1] - EPS
        and box[2] <= rect[2] + EPS
        and box[3] <= rect[3] + EPS
    )
    return not inside


def shot_faces(boxes: list[Box], motion: dict[str, Box], preset: str) -> tuple[int, int]:
    """(boxes judged, boxes cut) of one shot: a box is judged when it is at least the minimum side in a frame."""
    out_w, out_h = OUTPUT_PX[preset]
    judged = cut = 0
    for box in map(grow, boxes):
        seen = hit = False
        for i in range(FRAMES_PER_SHOT):
            rect = rect_at(motion, i / (FRAMES_PER_SHOT - 1))
            rw, rh = rect[2] - rect[0], rect[3] - rect[1]
            side = max((box[2] - box[0]) / rw * out_w, (box[3] - box[1]) / rh * out_h)
            if side >= MIN_FACE_SIDE_OUT_PX:
                seen = True
                hit = hit or is_cut(box, rect)
        judged += seen
        cut += hit
    return judged, cut


def subject_in_frame(boxes: list[Box], rect: Box, preset: str) -> tuple[float, float, float]:
    """Centre x, centre y (both in frame widths) and height (frame heights) of the union of the grown boxes."""
    out_w, out_h = OUTPUT_PX[preset]
    grown = [grow(b) for b in boxes]
    x1, y1 = min(b[0] for b in grown), min(b[1] for b in grown)
    x2, y2 = max(b[2] for b in grown), max(b[3] for b in grown)
    rw, rh = rect[2] - rect[0], rect[3] - rect[1]
    cx = ((x1 + x2) / 2 - rect[0]) / rw
    cy = ((y1 + y2) / 2 - rect[1]) / rh
    return cx, cy * out_h / out_w, (y2 - y1) / rh


def pair_matches(a: tuple[float, float, float], b: tuple[float, float, float]) -> bool:
    centre = ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
    ratio = b[2] / a[2] if a[2] else 0.0
    return centre <= CENTRE_MAX and HEIGHT_RATIO[0] <= ratio <= HEIGHT_RATIO[1]


def measure(memories: list[dict[str, Any]], faces: dict[str, list[Box]]) -> dict[str, int]:
    """Counts over served timelines (``memories``) and the face boxes of their photos."""
    c = {'memories': len(memories), 'boxes': 0, 'cut': 0, 'pairs': 0, 'aligned': 0}
    for m in memories:
        preset, items = m['timeline']['preset'], m['timeline']['items']
        for item in items:
            judged, cut = shot_faces(faces.get(item['image_id'], []), item['motion'], preset)
            c['boxes'] += judged
            c['cut'] += cut
        for prev, nxt in pairwise(items):
            boxes_a, boxes_b = faces.get(prev['image_id']), faces.get(nxt['image_id'])
            if (
                nxt['chapter_title'] is not None
                or nxt['transition'] != 'cut'
                or not boxes_a
                or not boxes_b
            ):
                continue
            a = subject_in_frame(boxes_a, prev['motion']['to'], preset)
            b = subject_in_frame(boxes_b, nxt['motion']['from'], preset)
            c['pairs'] += 1
            c['aligned'] += pair_matches(a, b)
    return c


def collect(api: Reader) -> tuple[list[dict[str, Any]], dict[str, list[Box]]]:
    memories: list[dict[str, Any]] = []
    faces: dict[str, list[Box]] = {}
    for card in paged(api, '/library/memories', 'memories'):
        if len(memories) >= MEMORIES:
            break
        doc = api.get(f'/library/memories/{card["memory_id"]}/timeline')
        memories.append(doc)
        for item in doc['timeline']['items']:
            if item['image_id'] not in faces:
                detail = api.get(f'/library/photos/{item["image_id"]}')
                faces[item['image_id']] = [f['box'] for f in detail['faces']]
    return memories, faces


def score(api: Reader) -> tuple[dict[str, Any], int]:
    memories, faces = collect(api)
    c = measure(memories, faces)
    rows = [
        judge(CUT_FACES, c['cut'], c['boxes'], c['memories']),
        judge(MATCHED, c['aligned'], c['pairs'], c['memories']),
    ]
    return {'bars': rows, 'counts': c}, exit_code(rows)


def main(argv: list[str] | None = None, api: Reader | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--project', required=True)
    ap.add_argument('--api', default='http://localhost:4603')
    api_auth.add_api_key_argument(ap)
    args = ap.parse_args(argv)
    result, code = score(
        api or HttpApi(args.api, args.project, headers=api_auth.headers_for(args.api, args))
    )
    for row in result['bars']:
        print(
            f'{row["bar"]}: {row["verdict"]} (k {row["k"]}, n {row["n"]}, rate {row["rate"]}, '
            f'lower95 {row["lower95"]:.4f}, upper95 {row["upper95"]:.4f}, memories {row["identities"]})'
        )
    print(json.dumps(result['counts']))
    return code


if __name__ == '__main__':
    sys.exit(main())
