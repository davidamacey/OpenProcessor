"""Run R5 arm E: the MediaPipe Face Landmarker, the closed-eye and smile scores, their thresholds.

    eyes.py names   --model M.task --image IMG          prints the 52 score names of one face
    eyes.py cew     --model M.task --root CEW_DIR --out OUT.json [--limit N]
    eyes.py genki   --model M.task --root GENKI_DIR --out OUT.json [--limit N]

Pure functions (scores, thresholds, halves, face selection) need only numpy; the model is loaded
lazily. The Python IMAGE mode runs with no delegate set, so the default CPU path.
https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

BLINK_NAMES = ('eyeBlinkLeft', 'eyeBlinkRight')
SMILE_NAMES = ('mouthSmileLeft', 'mouthSmileRight')
MIN_PRECISION = 0.90
MIN_SIDE = 64
MAX_YAW = 0.35
# FaceMesh indices: outer eye corners and the nose tip.
EYE_CORNERS = (33, 263)
NOSE_TIP = 1
FRONTAL_LIMIT = 0.25
# FaceMesh eye contours as (corner, upper, upper, corner, lower, lower) for the eye aspect ratio
# of Soukupova and Cech (CVWW 2016).
EAR_EYES = ((33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380))


def closed_score(scores: Mapping[str, float]) -> float:
    """The lower of the two eye-blink scores: both eyes must look closed."""
    return min(scores[n] for n in BLINK_NAMES)


def eye_aspect_ratio(landmarks: Sequence[tuple[float, float]]) -> float:
    """Arm E1's closed score: minus the larger of the two eyes' aspect ratios (both eyes must
    look closed, as for the blendshape rule); higher means more closed."""

    def ear(idx: tuple[int, ...]) -> float:
        p1, p2, p3, p4, p5, p6 = (np.asarray(landmarks[i], dtype=np.float64) for i in idx)
        width = float(np.linalg.norm(p1 - p4))
        return (
            float(np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2 * width) if width else 0.0
        )

    return -max(ear(e) for e in EAR_EYES)


def smile_score(scores: Mapping[str, float]) -> float:
    """The mean of the two mouth-smile scores."""
    return sum(scores[n] for n in SMILE_NAMES) / len(SMILE_NAMES)


def frontal(landmarks: Sequence[tuple[float, float]], limit: float = FRONTAL_LIMIT) -> bool:
    """The nose tip lies within ``limit`` inter-ocular distances of the eye midpoint (x only)."""
    (xa, _), (xb, _) = landmarks[EYE_CORNERS[0]], landmarks[EYE_CORNERS[1]]
    iod = abs(xa - xb)
    return iod > 0 and abs(landmarks[NOSE_TIP][0] - (xa + xb) / 2) <= limit * iod


def select_faces(
    rows: Sequence[Mapping[str, Any]], *, min_side: int = MIN_SIDE, max_abs_yaw: float | None = None
) -> list[Mapping[str, Any]]:
    """Rows with a found face of at least ``min_side`` px and, when asked, ``|yaw|`` within the limit."""
    out = []
    for r in rows:
        if not r.get('found') or r['side_px'] < min_side:
            continue
        if max_abs_yaw is not None and abs(r['yaw']) > max_abs_yaw:
            continue
        out.append(r)
    return out


def halves(n: int, seed: int) -> tuple[list[int], list[int]]:
    """Two disjoint index halves of ``range(n)``; the same seed gives the same halves."""
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    return sorted(idx[: n // 2]), sorted(idx[n // 2 :])


def precision_recall(scores: np.ndarray, labels: np.ndarray, t: float) -> tuple[float, float]:
    """Predict positive when ``score >= t``; precision is 0 when nothing is predicted."""
    pred = scores >= t
    tp = int((pred & (labels == 1)).sum())
    predicted, actual = int(pred.sum()), int((labels == 1).sum())
    return (tp / predicted if predicted else 0.0, tp / actual if actual else 0.0)


def fit_closed_threshold(
    scores: Sequence[float], labels: Sequence[int], min_precision: float = MIN_PRECISION
) -> float | None:
    """The threshold with the highest recall at precision at least ``min_precision``; a tie
    goes to the higher threshold; None when no threshold reaches the precision."""
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels)
    best: tuple[float, float] | None = None
    for t in sorted({float(v) for v in s}):
        precision, recall = precision_recall(s, y, t)
        if precision >= min_precision and (best is None or (recall, t) >= best):
            best = (recall, t)
    return None if best is None else best[1]


def fit_smile_threshold(scores: Sequence[float], labels: Sequence[int]) -> float:
    """The threshold with the best accuracy; a tie goes to the higher threshold."""
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels)
    best = max((float(((s >= t) == (y == 1)).mean()), float(t)) for t in set(s.tolist()))
    return best[1]


def accuracy(scores: Sequence[float], labels: Sequence[int], t: float) -> float:
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels)
    return float(((s >= t) == (y == 1)).mean())


class Landmarker:
    """The Face Landmarker bundle in IMAGE mode, CPU, with blendshapes."""

    def __init__(self, model: Path, max_faces: int = 10) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=max_faces,
            output_face_blendshapes=True,
        )
        self._lm = vision.FaceLandmarker.create_from_options(options)

    def close(self) -> None:
        self._lm.close()

    def detect(
        self, rgb: np.ndarray, scale: float = 1.0, *, points: bool = False
    ) -> list[dict[str, Any]]:
        """One record per face: the box side in pixels (``scale`` maps this array to the photo),
        the frontal test, the 52 scores and the two scores of the rule; with ``points`` also the 478
        landmarks in pixels of this array."""
        h, w = rgb.shape[:2]
        image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)
        )
        res = self._lm.detect(image)
        faces = []
        for pts, shapes in zip(res.face_landmarks, res.face_blendshapes, strict=True):
            xy = [(p.x * w, p.y * h) for p in pts]
            xs, ys = [p[0] for p in xy], [p[1] for p in xy]
            scores = {c.category_name: float(c.score) for c in shapes}
            faces.append(
                {
                    'found': True,
                    'side_px': min(max(xs) - min(xs), max(ys) - min(ys)) * scale,
                    'frontal': frontal(xy),
                    'closed': closed_score(scores),
                    'ear': eye_aspect_ratio(xy),
                    'smile': smile_score(scores),
                    'scores': scores,
                    **({'points': xy} if points else {}),
                }
            )
        faces.sort(key=lambda f: -f['side_px'])
        return faces


def _largest(lm: Landmarker, path: Path) -> tuple[dict[str, Any], float]:
    with Image.open(path) as img:
        rgb = np.asarray(img.convert('RGB'))
    started = time.perf_counter()
    faces = lm.detect(rgb)
    ms = (time.perf_counter() - started) * 1000
    return (faces[0] if faces else {'found': False}), ms


def _summary(key: str, rows: list[dict[str, Any]], ms: list[float]) -> dict[str, Any]:
    return {
        'set': key,
        'n': len(rows),
        'found_share': sum(r['found'] for r in rows) / max(len(rows), 1),
        'median_ms_per_image': statistics.median(ms) if ms else None,
    }


def cew_rows(
    lm: Landmarker, root: Path, limit: int | None
) -> tuple[list[dict[str, Any]], list[float]]:
    """One row per CEW image (the landmarker's largest face) and the milliseconds per image."""
    rows: list[dict[str, Any]] = []
    ms: list[float] = []
    for label, folder in ((1, 'ClosedFace'), (0, 'OpenFace')):
        files = sorted(
            p
            for p in (root / 'dataset_B_FacialImages' / folder).iterdir()
            if p.suffix.lower() in {'.jpg', '.png'}
        )
        for path in files[: limit // 2 if limit else None]:
            rec, t = _largest(lm, path)
            rows.append({'closed_label': label, **{k: v for k, v in rec.items() if k != 'scores'}})
            ms.append(t)
    return rows, ms


def run_cew(lm: Landmarker, root: Path, limit: int | None) -> dict[str, Any]:
    """Every CEW face with its closed score; thresholds for 5 halving seeds, both directions."""
    rows, ms = cew_rows(lm, root, limit)
    usable = select_faces(rows)
    out = _summary('cew', rows, ms)
    out['names_used'] = [*BLINK_NAMES]
    out['usable'] = len(usable)
    out['not_found_share'] = 1 - out['found_share']
    out['seeds'] = [_closed_split(usable, seed) for seed in range(5)]
    out['full_threshold'] = fit_closed_threshold(
        [r['closed'] for r in usable], [r['closed_label'] for r in usable]
    )
    return out


def _closed_split(usable: Sequence[Mapping[str, Any]], seed: int) -> dict[str, Any]:
    a, b = halves(len(usable), seed)
    result: dict[str, Any] = {'seed': seed, 'directions': []}
    for fit, score in ((a, b), (b, a)):
        t = fit_closed_threshold(
            [usable[i]['closed'] for i in fit], [usable[i]['closed_label'] for i in fit]
        )
        s = np.asarray([usable[i]['closed'] for i in score])
        y = np.asarray([usable[i]['closed_label'] for i in score])
        p, r = precision_recall(s, y, t) if t is not None else (float('nan'), float('nan'))
        result['directions'].append(
            {'threshold': t, 'precision': p, 'recall': r, 'fit_n': len(fit), 'score_n': len(score)}
        )
    return result


def read_genki(root: Path) -> list[tuple[Path, int, float]]:
    """``(file, smile, yaw)`` for each line of ``labels.txt`` (line N is ``files/fileNNNN.jpg``)."""
    lines = (root / 'labels.txt').read_text().splitlines()
    out = []
    for n, line in enumerate(lines, start=1):
        smile, yaw, _pitch, _roll = line.split()
        out.append((root / 'files' / f'file{n:04d}.jpg', int(float(smile)), float(yaw)))
    return out


def run_genki(lm: Landmarker, root: Path, limit: int | None) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    ms: list[float] = []
    for path, smile, yaw in read_genki(root)[:limit]:
        rec, t = _largest(lm, path)
        rows.append(
            {'smile_label': smile, 'yaw': yaw, **{k: v for k, v in rec.items() if k != 'scores'}}
        )
        ms.append(t)
    usable = select_faces(rows, max_abs_yaw=MAX_YAW)
    out = _summary('genki4k', rows, ms)
    out['names_used'] = [*SMILE_NAMES]
    out['usable'] = len(usable)
    out['seeds'] = []
    for seed in range(5):
        a, b = halves(len(usable), seed)
        entry: dict[str, Any] = {'seed': seed, 'directions': []}
        for fit, score in ((a, b), (b, a)):
            t = fit_smile_threshold(
                [usable[i]['smile'] for i in fit], [usable[i]['smile_label'] for i in fit]
            )
            acc = accuracy(
                [usable[i]['smile'] for i in score], [usable[i]['smile_label'] for i in score], t
            )
            entry['directions'].append({'threshold': t, 'agreement': acc, 'score_n': len(score)})
        out['seeds'].append(entry)
    out['full_threshold'] = fit_smile_threshold(
        [r['smile'] for r in usable], [r['smile_label'] for r in usable]
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('names', 'cew', 'genki'):
        p = sub.add_parser(name)
        p.add_argument('--model', type=Path, required=True)
        if name == 'names':
            p.add_argument('--image', type=Path, required=True)
        else:
            p.add_argument('--root', type=Path, required=True)
            p.add_argument('--out', type=Path, required=True)
            p.add_argument('--limit', type=int, default=None)
    args = ap.parse_args(argv)
    lm = Landmarker(args.model)
    try:
        if args.cmd == 'names':
            with Image.open(args.image) as img:
                faces = lm.detect(np.asarray(img.convert('RGB')))
            sys.stdout.write(json.dumps(sorted(faces[0]['scores']) if faces else 'no face') + '\n')
            return 0
        result = (
            run_cew(lm, args.root, args.limit)
            if args.cmd == 'cew'
            else run_genki(lm, args.root, args.limit)
        )
    finally:
        lm.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, sort_keys=True))
    sys.stdout.write(json.dumps({k: v for k, v in result.items() if k != 'seeds'}) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
