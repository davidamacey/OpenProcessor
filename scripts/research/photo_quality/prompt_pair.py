"""Run R5 arm P: the phrase-pair quality score on the PE vectors.

CLIP-IQA (arXiv 2207.12396, section 2.1, equations 2 and 3): the cosine of the picture with each
of two opposite phrases, a softmax over the two. The paper's equation has no scale; here the
softmax runs over ``scale * cosine`` with the PE checkpoint's own learned logit scale. A photo's
score is the mean over the pairs. Written from the paper; no code of any IQA package is used.

    PYTHONPATH=. prompt_pair.py parity --paths P.txt   checks the open_clip image tower against ``pe_frame``
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Sequence

# Registered in docs/research/photo_quality_eval.md before any scoring.
PAIRS = (
    ('a beautiful photo', 'an ugly photo'),
    ('a high quality photo', 'a low quality photo'),
    ('a sharp photo', 'a blurry photo'),
    ('a well exposed photo', 'a badly exposed photo'),
    ('a well composed photo', 'a badly composed photo'),
)
CHECKPOINT = 'hf-hub:timm/PE-Core-L-14-336'
MIN_PARITY_COSINE = 0.99


def _unit(x: np.ndarray) -> np.ndarray:
    v = np.asarray(x, dtype=np.float64)
    return np.asarray(v / np.linalg.norm(v, axis=-1, keepdims=True), dtype=np.float64)


def pair_scores(images: np.ndarray, pos: np.ndarray, neg: np.ndarray, scale: float) -> np.ndarray:
    """Per image and pair: the softmax weight of the good phrase, shape ``(N, pairs)``."""
    img = _unit(images)
    a = scale * img @ _unit(pos).T
    b = scale * img @ _unit(neg).T
    return np.asarray(1.0 / (1.0 + np.exp(b - a)), dtype=np.float64)


def photo_scores(images: np.ndarray, pos: np.ndarray, neg: np.ndarray, scale: float) -> np.ndarray:
    """The mean over the pairs of each image's pair score."""
    return np.asarray(pair_scores(images, pos, neg, scale).mean(axis=1), dtype=np.float64)


def encode_pairs(device: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Unit text vectors of the good and bad phrases and the checkpoint's logit scale."""
    import open_clip
    import torch

    model, _ = open_clip.create_model_from_pretrained(CHECKPOINT, device=device)
    tok = open_clip.get_tokenizer(CHECKPOINT)
    with torch.inference_mode():
        good = model.encode_text(tok([p for p, _ in PAIRS]).to(device), normalize=True)
        bad = model.encode_text(tok([n for _, n in PAIRS]).to(device), normalize=True)
    return good.float().cpu().numpy(), bad.float().cpu().numpy(), float(model.logit_scale.exp())


def parity(paths: Sequence[str], device: str) -> float:
    """The smallest cosine between the open_clip image vector and the ``pe_frame`` vector."""
    import open_clip
    import torch

    from scripts.research.fine_grained import models
    from scripts.research.near_dup import encode

    enc = models.load('s_pe_core', device)
    model, _ = open_clip.create_model_from_pretrained(CHECKPOINT, device=device)
    spec = models.SPECS['s_pe_core']
    mean = torch.tensor(spec.mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(spec.std, device=device).view(1, 3, 1, 1)
    worst = 1.0
    for batch in encode.batches(list(paths), 'pe_frame', 8, 4):
        ours = enc.encode(batch)
        x = torch.from_numpy(batch).to(device).permute(0, 3, 1, 2).float() / 255
        with torch.inference_mode():
            theirs = model.encode_image((x - mean) / std, normalize=True).float().cpu().numpy()
        worst = min(worst, float((ours * theirs).sum(axis=1).min()))
    return worst


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('cmd', choices=['parity'])
    ap.add_argument('--paths', type=Path, required=True)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args(argv)
    paths = [ln for ln in args.paths.read_text().splitlines() if ln]
    worst = parity(paths, args.device)
    sys.stdout.write(f'smallest cosine over {len(paths)} photos: {worst:.4f}\n')
    return 0 if worst >= MIN_PARITY_COSINE else 1


if __name__ == '__main__':
    raise SystemExit(main())
