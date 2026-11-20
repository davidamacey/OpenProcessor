"""Embed the faces a stored ``extract_embeddings.py`` run found with another face model (run R1, step 4).

    python -I candidate_model.py <in_dir> <out_dir> --model {arcface,sface} --weights <file.onnx> \
        --aligner <sface.onnx> [--sets lfw calfw cplfw] [--threads 16] [--limit-images N] [--check-cached]

For every set ``<in_dir>/<set>.npz`` and its images (``labels.jsonl`` paths, relative to ``<in_dir>/<set>/`` or absolute),
each stored face is aligned from its five stored landmarks and embedded; ``<out_dir>/<set>.npz`` is the input file with
``emb`` replaced, so it loads like the original (``datasets.load_set``). No stack is needed.

Alignment is ``cv2.FaceRecognizerSF.alignCrop`` (OpenCV's five-point similarity warp to the 112x112 ArcFace template),
the same for every model. ``arcface`` is the InsightFace family (``glintr100``, ``w600k_r50``) run with ONNX Runtime and the
InsightFace preprocessing ``(pixel - 127.5) / 127.5`` in RGB; ``sface`` is OpenCV Zoo's SFace through
``cv2.FaceRecognizerSF.feature``. ``--check-cached`` prints the mean cosine between the new vectors and the stored ones
(about 1.0 when the model is the one that made the stored vectors: it proves the alignment and preprocessing).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


SIZE = 112
BATCH = 64


def face_rows(box: np.ndarray, landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """OpenCV's 15-column face rows (x, y, w, h, five landmark points, score) from normalised boxes and landmarks."""
    scale_x, scale_y = float(width), float(height)
    out = np.zeros((len(box), 15), dtype=np.float32)
    out[:, 0] = box[:, 0] * scale_x
    out[:, 1] = box[:, 1] * scale_y
    out[:, 2] = (box[:, 2] - box[:, 0]) * scale_x
    out[:, 3] = (box[:, 3] - box[:, 1]) * scale_y
    out[:, 4:14:2] = landmarks[:, 0::2] * scale_x
    out[:, 5:14:2] = landmarks[:, 1::2] * scale_y
    out[:, 14] = 1.0
    return out


def arcface_blob(crops: list[np.ndarray]) -> np.ndarray:
    """InsightFace input: BGR crops to an RGB float blob scaled to [-1, 1]."""
    return np.asarray(
        cv2.dnn.blobFromImages(crops, 1.0 / 127.5, (SIZE, SIZE), (127.5, 127.5, 127.5), swapRB=True)
    )


def l2_normalise(v: np.ndarray) -> np.ndarray:
    out = np.asarray(v, dtype=np.float32)
    return np.asarray(out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9))


def make_embedder(
    model: str, weights: Path, threads: int
) -> tuple[Callable[[list[np.ndarray]], np.ndarray], int]:
    """``embed(aligned_crops) -> (n, width)`` and the vector width."""
    if model == 'sface':
        rec = cv2.FaceRecognizerSF.create(str(weights), '')

        def sface(crops: list[np.ndarray]) -> np.ndarray:
            return l2_normalise(np.concatenate([rec.feature(c) for c in crops]))

        return sface, int(rec.feature(np.zeros((SIZE, SIZE, 3), np.uint8)).shape[1])
    ort.set_default_logger_severity(3)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(weights), opts, providers=['CPUExecutionProvider'])
    name = sess.get_inputs()[0].name

    def arcface(crops: list[np.ndarray]) -> np.ndarray:
        return l2_normalise(sess.run(None, {name: arcface_blob(crops)})[0])

    return arcface, int(sess.get_outputs()[0].shape[-1])


def image_paths(in_dir: Path, name: str, n: int) -> list[Path]:
    rows = (in_dir / name / 'labels.jsonl').read_text().splitlines()
    return [(in_dir / name) / json.loads(r)['path'] for r in rows[:n]]


def aligned_crops(
    aligner: cv2.FaceRecognizerSF,
    path: Path,
    z: dict[str, np.ndarray],
    img_idx: int,
    rows: np.ndarray,
) -> list[np.ndarray]:
    """The 112x112 aligned crop of every stored face of one image."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f'cannot read image {img_idx} of the set')
    height, width = img.shape[:2]
    if (width, height) != (int(z['width'][img_idx]), int(z['height'][img_idx])):
        raise RuntimeError(f'image {img_idx}: size differs from the stored size')
    faces = face_rows(z['box'][rows], z['landmarks'][rows], width, height)
    return [aligner.alignCrop(img, f) for f in faces]


def embed_set(
    z: dict[str, np.ndarray],
    paths: list[Path],
    aligner: cv2.FaceRecognizerSF,
    embed: Callable[[list[np.ndarray]], np.ndarray],
    dim: int,
) -> np.ndarray:
    """Vectors for every stored face of one set, in the stored row order (crops batched across images)."""
    face_img = z['face_img']
    out = np.zeros((len(face_img), dim), dtype=np.float32)
    pending_rows: list[int] = []
    pending: list[np.ndarray] = []

    def flush() -> None:
        if pending:
            out[np.array(pending_rows)] = embed(pending)
            pending.clear()
            pending_rows.clear()

    for img_idx, rows in _by_image(face_img, np.argsort(face_img, kind='stable')):
        pending += aligned_crops(aligner, paths[img_idx], z, img_idx, rows)
        pending_rows += rows.tolist()
        if len(pending) >= BATCH:
            flush()
    flush()
    return out


def _by_image(face_img: np.ndarray, order: np.ndarray) -> Iterator[tuple[int, np.ndarray]]:
    bounds = np.flatnonzero(np.diff(face_img[order])) + 1
    for rows in np.split(order, bounds):
        if len(rows):
            yield int(face_img[rows[0]]), rows


def head(z: dict[str, np.ndarray], n_images: int) -> dict[str, np.ndarray]:
    """The first ``n_images`` images of a stored run (the dry run): their rows only."""
    keep = z['face_img'] < n_images
    out = dict(z)
    for key in ('face_img', 'box', 'landmarks', 'score', 'quality', 'emb'):
        out[key] = z[key][keep]
    for key in ('files', 'identity', 'width', 'height'):
        out[key] = z[key][:n_images]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('in_dir', type=Path)
    ap.add_argument('out_dir', type=Path)
    ap.add_argument('--model', choices=('arcface', 'sface'), required=True)
    ap.add_argument('--weights', type=Path, required=True)
    ap.add_argument('--aligner', type=Path, required=True)
    ap.add_argument('--sets', nargs='+', default=['lfw', 'calfw', 'cplfw'])
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--limit-images', type=int, default=None)
    ap.add_argument('--check-cached', action='store_true')
    args = ap.parse_args()
    embed, dim = make_embedder(args.model, args.weights, args.threads)
    aligner = cv2.FaceRecognizerSF.create(str(args.aligner), '')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.sets:
        z = dict(np.load(args.in_dir / f'{name}.npz'))
        if args.limit_images is not None:
            z = head(z, args.limit_images)
        paths = image_paths(args.in_dir, name, len(z['files']))
        emb = embed_set(z, paths, aligner, embed, dim)
        if args.check_cached:
            cos = (
                (l2_normalise(z['emb']) * emb).sum(axis=1) if emb.shape == z['emb'].shape else None
            )
            print(
                name,
                'mean cosine to stored vectors:',
                None if cos is None else float(cos.mean()),
                file=sys.stderr,
            )
        np.savez_compressed(args.out_dir / f'{name}.npz', **{**z, 'emb': emb})
        print(f'{name}: {len(paths)} images, {len(emb)} faces, width {dim}', file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
