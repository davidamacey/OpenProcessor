"""Run R5 arm H: the LAION improved aesthetic predictor as the last tie-break.

A 5-layer MLP on the L2-normalised CLIP ViT-L/14 (OpenAI weights, QuickGELU as those weights need) image embedding; weights file
``sac+logos+ava1-l14-linearMSE.pth`` of https://github.com/christophschuhmann/improved-aesthetic-predictor
(repository licence Apache-2.0). The layer sizes are those of that repository's ``simple_inference.py``.

    head.py --paths P.txt --weights W.pth --out OUT.npy [--device cuda]
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image


if TYPE_CHECKING:
    from collections.abc import Sequence

SIZES = (768, 1024, 128, 64, 16, 1)
DROPOUTS = (0.2, 0.2, 0.1)


def build_head() -> Any:
    from torch import nn

    layers: list[Any] = []
    for i, (a, b) in enumerate(itertools.pairwise(SIZES)):
        layers.append(nn.Linear(a, b))
        if i < len(DROPOUTS):
            layers.append(nn.Dropout(DROPOUTS[i]))
    return nn.Sequential(*layers)


def load_head(weights: Path, device: str) -> Any:
    import torch

    head = build_head()
    state = torch.load(weights, map_location='cpu', weights_only=True)
    head.load_state_dict({k.removeprefix('layers.'): v for k, v in state.items()})
    return head.to(device).train(False)


def scores(paths: Sequence[str], weights: Path, device: str, batch: int = 32) -> np.ndarray:
    """One aesthetic score per path (the head's raw output, about 1 to 10)."""
    import open_clip
    import torch

    model, _, preprocess = open_clip.create_model_and_transforms(
        'ViT-L-14', pretrained='openai', device=device, force_quick_gelu=True
    )
    head = load_head(weights, device)
    out: list[np.ndarray] = []
    for start in range(0, len(paths), batch):
        images = []
        for p in paths[start : start + batch]:
            with Image.open(p) as img:
                img.draft('RGB', (448, 448))
                images.append(preprocess(img.convert('RGB')))
        with torch.inference_mode():
            emb = model.encode_image(torch.stack(images).to(device), normalize=True)
            out.append(head(emb.float()).squeeze(1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--paths', type=Path, required=True)
    ap.add_argument('--weights', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args(argv)
    paths = [ln for ln in args.paths.read_text().splitlines() if ln]
    s = scores(paths, args.weights, args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, s)
    sys.stdout.write(f'{len(paths)} scores, range {s.min():.2f} to {s.max():.2f}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
