"""Faces of one photo that the thresholds alone would merge (run R1, step 3), and the sets the stack reads.

    python -I same_photo.py prepare <root> <out_set_dir> --pattern '*/*.jpg' [--pattern ...]
    python -I same_photo.py count <faces.npz> <out.json>

``prepare`` writes ``<out_set_dir>/labels.jsonl`` (absolute paths, the folder name as a stand-in identity) so that
``extract_embeddings.py`` can send a set without identity labels (WIDER FACE, the owner's library sample) to the stack.
``count`` reads the ``extract_embeddings.py`` output of a set and counts, with and without the same-photo rule, the face
pairs of one photo that end in one group; the pairs whose boxes overlap (one face detected twice) are counted apart.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.face_grouping import heldout as ho


FLOORS = (ho.AUTO, ho.REVIEW)
GATE_SCORE = 0.7
GATE_SIDE_PX = 40.0
DUPLICATE_IOU = 0.5


def gate_mask(
    score: np.ndarray, box: np.ndarray, width: np.ndarray, height: np.ndarray
) -> np.ndarray:
    """The product's quality gate for prototypes: detector score and longest box side in pixels."""
    side = np.maximum((box[:, 2] - box[:, 0]) * width, (box[:, 3] - box[:, 1]) * height)
    return np.asarray((score >= GATE_SCORE) & (side >= GATE_SIDE_PX))


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over union of paired ``[x1, y1, x2, y2]`` rows."""
    iw = np.clip(np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    inter = iw * ih
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return np.asarray(inter / np.maximum(area_a + area_b - inter, 1e-12))


def same_photo_in_one_group(group: np.ndarray, photo: np.ndarray) -> int:
    """Face pairs that share both a photo and a group."""
    n_photo = int(photo.max()) + 1 if len(photo) else 0
    _, counts = np.unique(group.astype(np.int64) * max(n_photo, 1) + photo, return_counts=True)
    return int((counts * (counts - 1) // 2).sum())


def raw_same_photo_pairs(
    x: np.ndarray, photo: np.ndarray, box: np.ndarray, floors: tuple[float, ...]
) -> dict[str, int]:
    """Face pairs of one photo at or above each cosine, and how many of them are one face found twice."""
    order = np.argsort(photo, kind='stable')
    bounds = np.flatnonzero(np.diff(photo[order])) + 1
    out = {f'at_{f}': 0 for f in floors} | {f'at_{f}_overlapping': 0 for f in floors}
    for rows in np.split(order, bounds):
        if len(rows) < 2:
            continue
        i, j = np.triu_indices(len(rows), k=1)
        sim = (x[rows] @ x[rows].T)[i, j]
        dup = box_iou(box[rows[i]], box[rows[j]]) > DUPLICATE_IOU
        for f in floors:
            hit = sim >= f
            out[f'at_{f}'] += int(hit.sum())
            out[f'at_{f}_overlapping'] += int((hit & dup).sum())
    return out


def count_faces(
    x: np.ndarray, photo: np.ndarray, box: np.ndarray, floors: tuple[float, ...] = FLOORS
) -> dict[str, Any]:
    """Raw same-photo pairs plus same-photo pairs in one group of the merge, rule off and on."""
    out: dict[str, Any] = {
        'faces': len(x),
        'photos_with_a_face': len(np.unique(photo)),
        'photos_with_two_or_more': int((np.bincount(photo) >= 2).sum()) if len(photo) else 0,
        'raw_pairs': raw_same_photo_pairs(x, photo, box, floors),
    }
    for f in floors:
        out[f'merged_at_{f}'] = {
            'rule_off': same_photo_in_one_group(ho.merge_average(x, f), photo),
            'rule_on': same_photo_in_one_group(ho.merge_average(x, f, photo), photo),
        }
    return out


def count(npz: Path) -> dict[str, Any]:
    z = np.load(npz)
    x = z['emb'].astype(np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    photo = z['face_img'].astype(np.int64)
    box = z['box'].astype(np.float64)
    gate = gate_mask(z['score'], box, z['width'][photo], z['height'][photo])
    return {
        'as_detected': count_faces(x, photo, box),
        'quality_gated': count_faces(x[gate], photo[gate], box[gate]),
    }


def prepare(root: Path, out_dir: Path, patterns: list[str]) -> int:
    files = sorted({p for pat in patterns for p in root.glob(pat)})
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [{'identity': p.parent.name, 'path': str(p.resolve())} for p in files]
    (out_dir / 'labels.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    print(f'{len(rows)} images listed', file=sys.stderr)
    return 0 if rows else 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p_prep = sub.add_parser('prepare')
    p_prep.add_argument('root', type=Path)
    p_prep.add_argument('out_set_dir', type=Path)
    p_prep.add_argument('--pattern', action='append', required=True)
    p_cnt = sub.add_parser('count')
    p_cnt.add_argument('npz', type=Path)
    p_cnt.add_argument('out', type=Path)
    args = ap.parse_args()
    if args.cmd == 'prepare':
        return prepare(args.root, args.out_set_dir, args.pattern)
    args.out.write_text(json.dumps(count(args.npz), indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
