#!/usr/bin/env python3
"""Write the synthetic fixtures of the CLIP-family tests of `vit_rs`: tiny towers and PyTorch's outputs.

    PYTHONPATH=DIR_WITH_MOBILECLIP_AND_TIMM .venv/bin/python \\
        engine/crates/vit_rs/tests/fixtures/make_clip_fixtures.py [--perception-models-path DIR]

Three towers, each the real class of its source library at a small size with random weights and norm statistics
(`tiny_clip.py`), never a real checkpoint:

- `tiny_mci/`: a MobileCLIP image tower (`FastViT`, widths 8 to 64, four stages, the last attention, squeeze-excite
  in the last two downsamplings and in the head, a 96 px input) converted by `export/weights/mobileclip.py`
  (reparameterisation, batch norm and layer-scale folds included, verified at 1e-4 against the unfolded model);
- `tiny_mc_text/`: the MobileCLIP text tower (non-causal, a fixed context of 16), converted by the same module;
- `tiny_pe_text/`: PE's text tower (causal, variable length up to 16), converted by `export/weights/pe_text.py`.

Each folder holds `model.safetensors`, `model.json` and `golden.safetensors`: the unfolded source model's output at
every stage for two inputs (images as `uint8` planes, stages as `[pixels][channels]`; token-id rows, stages as
`[tokens][width]`), the pooled vector and the L2-normalised embedding. The folders are regenerated, not edited:
the Rust tests refuse a changed file by its digest.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
for _dir in (HERE, ROOT / 'export', ROOT):
    sys.path.insert(0, str(_dir))

import tiny_clip
from weights import clip_text, common, mci_forward, mobileclip, pe, pe_text


SOURCE = common.SourceEntry(name='tiny.pt', url='https://example.test/tiny.pt', sha256='0' * 64)
SEED = 20260808


def _nhwc(stage: np.ndarray) -> np.ndarray:
    """A stage `[C, H, W]` as the engine lays it out, `[H * W][C]`."""
    c = stage.shape[0]
    return np.ascontiguousarray(stage.reshape(c, -1).T, dtype=np.float32)


def write_image(out: Path) -> None:
    model = tiny_clip.tiny_image(SEED)
    src = mobileclip.image_from_model(model, SOURCE, 'tiny', tiny_clip.IMAGE_SIZE)
    rng = np.random.default_rng(SEED)
    size = tiny_clip.IMAGE_SIZE
    yy, xx = np.indices((size, size))
    # Noise, and a structured picture (colour ramps and a bright square), so the two embeddings differ.
    ramp = np.stack([xx * 255 // size, yy * 255 // size, (xx + yy) * 255 // (2 * size)])
    ramp[:, size // 4 : size // 2, size // 4 : size // 2] = 250
    images = {
        'img0': rng.integers(0, 256, (3, size, size), np.uint8),
        'img1': ramp.astype(np.uint8),
    }
    mobileclip.convert_image(src, out, 'tiny-mci', 1)
    mobileclip.verify_image(out, src, 'tiny-mci', 1, images)
    golden: dict[str, np.ndarray] = {}
    for name, pixels in images.items():
        golden[f'{name}.pixels'] = pixels
        for key, value in mobileclip._source_stages(model, pixels).items():
            golden[f'{name}.{key}'] = _nhwc(value) if value.ndim == 3 else value.astype(np.float32)
    save_file(golden, str(out / 'golden.safetensors'))
    assert set(mci_forward.stage_names(src.spec)) <= {k.split('.', 1)[1] for k in golden}


def write_text(out: Path, src: clip_text.TextLoaded, name: str, converter: str) -> None:
    clip_text.convert(src, out, name, converter, {}, 1)
    clip_text.verify(out, src, name, 1)
    golden: dict[str, np.ndarray] = {}
    for n, ids in enumerate(clip_text.synthetic_ids(src.spec, seed=SEED)):
        golden[f'row{n}.ids'] = ids.astype(np.int64)
        for key, value in src.stages(ids).items():
            golden[f'row{n}.{key}'] = np.ascontiguousarray(value, dtype=np.float32)
    save_file(golden, str(out / 'golden.safetensors'))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--perception-models-path', type=Path, default=None)
    args = parser.parse_args()
    write_image(HERE / 'tiny_mci')
    write_text(
        HERE / 'tiny_mc_text',
        mobileclip.text_from_model(tiny_clip.tiny_mobileclip_text(SEED), SOURCE, 'tiny'),
        'tiny-mc-text',
        'mobileclip',
    )
    module = pe.import_pe(args.perception_models_path)
    write_text(
        HERE / 'tiny_pe_text',
        pe_text.from_model(tiny_clip.tiny_pe_text(module, SEED), SOURCE, 'tiny'),
        'tiny-pe-text',
        'pe_text',
    )


if __name__ == '__main__':
    main()
