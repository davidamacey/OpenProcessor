"""The centroid pass over the batch grouping's persons, scored on ``commons_faces`` (note follow-up, 2026-12-05).

    python -I centroid_pass.py <commons_faces.npz> <out.json> [--floors 0.45,0.50,0.55]

Runs the product's first pass (``merge_average`` at ``GROUPING_FLOOR`` with the same-photo rule, persons from
``MIN_PERSON_FACES``) on the gated faces of the stored detections, then the product's centroid pass
(``grouping.merged_persons``) at each floor. A Commons label is the depicts statement of the whole photo, so only a
face alone in its photo carries one: pairs of those faces in one person are counted correct or wrong. Separately it
reports the centroid cosine of every pair of first-pass persons that are both at least 90 % one identity, by different
identities (the impostor tail the floor must clear). Pure CPU, deterministic.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.domain import person_identity as rules
from src.domain.face_merge import merge_average
from src.services.face_identity import grouping
from src.services.face_identity.graph import face_edges


CLEAN_SHARE = 0.9


def pair_counts(groups: list[list[int]], label: dict[int, str]) -> dict[str, int]:
    """Pairs of labelled faces in one person: correct (one identity) and wrong."""
    correct = wrong = 0
    for rows in groups:
        ids = Counter(label[i] for i in rows if i in label)
        same = sum(n * (n - 1) // 2 for n in ids.values())
        total = sum(ids.values())
        correct += same
        wrong += total * (total - 1) // 2 - same
    return {'persons': len(groups), 'correct_pairs': correct, 'wrong_pairs': wrong}


def impostor_tail(
    x: np.ndarray, first: list[list[int]], identity: np.ndarray
) -> dict[str, float | int]:
    """Centroid cosines of person pairs that are each at least ``CLEAN_SHARE`` one identity, by different ones."""
    clean, owner = [], []
    for rows in first:
        top, n = Counter(identity[rows].tolist()).most_common(1)[0]
        if n >= CLEAN_SHARE * len(rows):
            clean.append(rows)
            owner.append(top)
    sums = np.stack([x[rows].sum(axis=0) for rows in clean])
    cent = sums / np.linalg.norm(sums, axis=1, keepdims=True)
    i, j = np.triu_indices(len(clean), 1)
    cos = np.einsum('ij,ij->i', cent[i], cent[j])
    other = np.asarray(owner)[i] != np.asarray(owner)[j]
    tail = cos[other]
    return {
        'clean_persons': len(clean),
        'impostor_pairs': int(other.sum()),
        'max': round(float(tail.max()), 4),
        'p99_99': round(float(np.percentile(tail, 99.99)), 4),
    }


def run(npz: Path, floors: list[float]) -> dict[str, Any]:
    with np.load(npz, allow_pickle=False) as z:
        img, box, score = z['face_img'], z['box'], z['score']
        width, height = z['width'][img], z['height'][img]
        emb, identity = z['emb'], z['identity']
    side = np.maximum((box[:, 2] - box[:, 0]) * width, (box[:, 3] - box[:, 1]) * height)
    rows = np.flatnonzero(
        [rules.passes_gate(float(s), round(float(p))) for s, p in zip(score, side, strict=True)]
    )
    x = emb[rows].astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    photo = img[rows].tolist()
    labels = merge_average(
        x, face_edges(x, rules.GROUPING_FLOOR), rules.GROUPING_FLOOR, photo=photo
    )
    first = [
        r for r in rules.group_members(labels.tolist()).values() if len(r) >= rules.MIN_PERSON_FACES
    ]
    alone = Counter(photo)
    label = {i: str(identity[p]) for i, p in enumerate(photo) if alone[p] == 1}
    face_identity = identity[img[rows]]
    out: dict[str, Any] = {
        'gated_faces': len(rows),
        'labelled_faces': len(label),
        'first_pass': pair_counts(first, label),
        'impostor_tail': impostor_tail(x, first, face_identity),
        'centroid_pass': {},
    }
    shipped = rules.PERSON_MERGE_COSINE
    try:
        for floor in floors:
            rules.PERSON_MERGE_COSINE = floor
            merged = grouping.merged_persons(x, first, photo, {}, {})
            out['centroid_pass'][f'{floor:.2f}'] = pair_counts(list(merged.values()), label)
    finally:
        rules.PERSON_MERGE_COSINE = shipped
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('npz', type=Path, help='commons_faces.npz (the stored detections)')
    ap.add_argument('out', type=Path, help='the JSON result')
    ap.add_argument('--floors', default='0.45,0.50,0.55', help='centroid floors, comma separated')
    args = ap.parse_args()
    result = run(args.npz, [float(f) for f in args.floors.split(',')])
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
