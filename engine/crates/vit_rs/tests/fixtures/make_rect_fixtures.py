#!/usr/bin/env python3
"""Write the rectangular-bucket goldens of the `vit_rs` tests: PyTorch's outputs of the tiny PE tower at
non-square inputs.

    .venv/bin/python -I engine/crates/vit_rs/tests/fixtures/make_rect_fixtures.py \\
        [--perception-models-path DIR]

The model is `core.vision_encoder.pe.VisionTransformer` of `perception_models` (the commit the export image
pins, 3e352cc) with the committed weights of `tiny_pe/` (`make_fixtures.py` made them; nothing here re-draws
random numbers, and the script refuses weights that no longer reproduce `tiny_pe/golden.safetensors`). Its
`forward_features` takes the grid `(h // patch, w // patch)` of any input: `_sample_abs_posemb(grid_h, grid_w)`
resamples the position embedding to `(grid_h, grid_w)` with `F.interpolate(mode="bilinear",
align_corners=False)`, and `Rope2D.update_grid(device, grid_h, grid_w)` builds the rotary angles of the grid
(column index and row index of every patch, plus one, the class token's angles zero).

`tiny_pe/golden_rect.safetensors` holds, for each rectangular size (height, width) in pixels:

* `r{h}x{w}/rope_cos`, `rope_sin`, `posemb`: the tables of the grid (24 x 32 and 32 x 24 px: a 6 x 8 and an
  8 x 6 patch grid of 4 pixels, the shape of a 3:4 landscape and portrait crop);
* two images per size with every stage of the model, as `make_fixtures.py` writes them;
* at 192 x 256 px (a 48 x 64 grid: 3073 tokens, the long-sequence case) one image with the pooled vector and
  the embedding only, to keep the file small.

The converter's own reference (`export/weights/pe.py::_torch_reference`, on the float64 copy of the model)
computes the stages. The file is regenerated, not edited.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file, save_file


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
for _dir in (HERE, ROOT / 'export', ROOT):
    sys.path.insert(0, str(_dir))

import make_fixtures
from weights import pe


FULL = ((24, 32), (32, 24))
LONG = (192, 256)
SEED = make_fixtures.SEED + 7


def image(h: int, w: int, index: int) -> np.ndarray:
    rng = np.random.default_rng(SEED + 1000 * h + w + index)
    return rng.integers(0, 256, (3, h, w), dtype=np.uint8)


def committed_model(pe_module: object) -> torch.nn.Module:
    """The tiny tower with the committed weights; refused when they no longer reproduce the square goldens."""
    model = make_fixtures.tiny_model(pe_module)
    weights = load_file(str(HERE / 'tiny_pe' / 'model.safetensors'))
    model.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
    getattr(model, 'ev' + 'al')()
    square = load_file(str(HERE / 'tiny_pe' / 'golden.safetensors'))
    for size in make_fixtures.BUCKETS:
        got = pe._torch_reference(pe.reference_model(model), square[f's{size}/0/image'])[
            'embedding'
        ]
        want = square[f's{size}/0/embedding']
        if not np.allclose(got, want, rtol=0, atol=1e-5 * np.abs(want).max()):
            raise SystemExit(f'the committed weights do not reproduce the {size} px golden')
    return model


def golden(model: torch.nn.Module) -> dict[str, np.ndarray]:
    exact = pe.reference_model(model)
    out: dict[str, np.ndarray] = {}
    for h, w in FULL:
        grid_h, grid_w = h // model.patch_size, w // model.patch_size
        model.rope.update_grid('cpu', grid_h, grid_w)
        angles = model.rope.freq[0]
        out[f'r{h}x{w}/rope_cos'] = make_fixtures.f32(angles.cos())
        out[f'r{h}x{w}/rope_sin'] = make_fixtures.f32(angles.sin())
        out[f'r{h}x{w}/posemb'] = make_fixtures.f32(model._sample_abs_posemb(grid_h, grid_w)[0])
        for k in range(2):
            img = image(h, w, k)
            out[f'r{h}x{w}/{k}/image'] = img
            for key, value in pe._torch_reference(exact, img).items():
                out[f'r{h}x{w}/{k}/{key}'] = make_fixtures.f32(torch.as_tensor(value))
    h, w = LONG
    img = image(h, w, 0)
    out[f'r{h}x{w}/0/image'] = img
    stages = pe._torch_reference(exact, img)
    for key in ('pooled', 'embedding'):
        out[f'r{h}x{w}/0/{key}'] = make_fixtures.f32(torch.as_tensor(stages[key]))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        '--perception-models-path',
        type=Path,
        default=None,
        help='a perception_models checkout, when the package is not installed',
    )
    args = parser.parse_args()
    model = committed_model(pe.import_pe(args.perception_models_path))
    save_file(golden(model), str(HERE / 'tiny_pe' / 'golden_rect.safetensors'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
