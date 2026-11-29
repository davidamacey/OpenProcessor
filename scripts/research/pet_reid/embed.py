"""Vectors per arm for the pet re-identification run (RQ3 of chapter 10). One GPU run.

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 FG_MOBILECLIP_CKPT=<ckpt> \
      python -I scripts/research/pet_reid/embed.py --crops <crops.jsonl> --out <dir> [--keys ARM:VARIANT ...]

Writes ``<out>/<set>__<arm>__<variant>.npy`` (float32, unit norm, one row per row of that set in ``crops.jsonl``) and
``<out>/embed_meta.json`` (revisions, versions, settings). A key whose file exists is skipped, so a stopped run resumes.

Each model is loaded the way its own page says, and fed two input rules (docs/research/pet_reid_eval.md): ``letterbox``
(the product's crop rule, the bar's row) and ``card`` (the page's own resize, information). Pages read on 2026-11-29:

* A_pe_crop / A_pe_frame / A_mobileclip_frame: the product's spaces (``examples/embedding/catalog.tsv``); loaded through
  ``scripts/research/fine_grained/models.py`` (timm ``vit_pe_core_large_patch14_336.fb``; MobileCLIP2-S2 checkpoint).
* B_dinov2_large: https://huggingface.co/facebook/dinov2-large (Apache-2.0); transformers ``AutoModel``, the CLS token
  after the final layer norm is ``pooler_output``; the processor resizes the short edge to 256 (bicubic), centre-crops 224,
  ImageNet mean and std (``preprocessor_config.json``).
* C_pet_recognition_large: https://huggingface.co/open-noodle/pet-recognition-large (Apache-2.0); ONNX input ``input``
  float32 [N,3,224,224] RGB ImageNet mean and std, output ``embedding`` [N,512] unit norm; crop the box, resize 224x224.
* D_megadescriptor_l384: https://huggingface.co/BVRA/MegaDescriptor-L-384 (CC BY-NC 4.0, numbers only); timm
  ``create_model('hf-hub:BVRA/MegaDescriptor-L-384', pretrained=True)``; the page's transform: Resize (384, 384),
  ToTensor, Normalize 0.5 / 0.5 (its ``config.json`` says ImageNet statistics; the page's example is followed).
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.fine_grained.preprocess import centre, letterbox
from scripts.research.pet_reid import crops, score


if TYPE_CHECKING:
    from collections.abc import Callable

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
HALF = (0.5, 0.5, 0.5)
BATCH = 64
CHUNK = 128

REV_DINOV2 = '47b73eefe95e8d44ec3623f8890bd894b6ea2d6c'
REV_PET = 'cff7cf1559cb99596273f26f1eaae117327d8eb1'
REV_MEGA = '33b3c6f4ee0c386a4126cc3dcd23843920613fa1'
PET_ONNX = 'recognition/model.onnx'


@dataclass(frozen=True)
class Arm:
    name: str
    page: str
    licence: str
    size: int
    variants: tuple[str, ...]
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    weights: str


ARMS = {
    a.name: a
    for a in (
        Arm(
            'A_pe_crop',
            'examples/embedding/catalog.tsv',
            'Apache-2.0',
            336,
            ('letterbox',),
            HALF,
            HALF,
            'timm vit_pe_core_large_patch14_336.fb (about 1.3 GB)',
        ),
        Arm(
            'A_pe_frame',
            'examples/embedding/catalog.tsv',
            'Apache-2.0',
            336,
            ('centre',),
            HALF,
            HALF,
            'the same PE weights as A_pe_crop',
        ),
        Arm(
            'A_mobileclip_frame',
            'examples/embedding/catalog.tsv',
            'Apple research licence',
            256,
            ('centre',),
            (0.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            'MobileCLIP2-S2 checkpoint in FG_MOBILECLIP_CKPT (about 0.1 GB)',
        ),
        Arm(
            'B_dinov2_large',
            'https://huggingface.co/facebook/dinov2-large',
            'Apache-2.0',
            224,
            ('letterbox', 'card'),
            IMAGENET_MEAN,
            IMAGENET_STD,
            f'facebook/dinov2-large@{REV_DINOV2[:8]} model.safetensors (1.22 GB)',
        ),
        Arm(
            'C_pet_recognition_large',
            'https://huggingface.co/open-noodle/pet-recognition-large',
            'Apache-2.0',
            224,
            ('letterbox', 'card'),
            IMAGENET_MEAN,
            IMAGENET_STD,
            f'open-noodle/pet-recognition-large@{REV_PET[:8]} {PET_ONNX} (1.22 GB)',
        ),
        Arm(
            'D_megadescriptor_l384',
            'https://huggingface.co/BVRA/MegaDescriptor-L-384',
            'CC BY-NC 4.0 (numbers only)',
            384,
            ('letterbox', 'card'),
            HALF,
            HALF,
            f'BVRA/MegaDescriptor-L-384@{REV_MEGA[:8]} pytorch_model.bin (1.94 GB)',
        ),
    )
}


# ------------------------------------------------------------------ input rules


def card_input(arm: str, img: Image.Image) -> np.ndarray:
    """HWC uint8 square resized the way the model's own page does it (the ``card`` rule)."""
    rgb = img.convert('RGB')
    if arm == 'B_dinov2_large':
        w, h = rgb.size
        scale = 256 / min(w, h)
        resized = rgb.resize(
            (max(256, round(w * scale)), max(256, round(h * scale))), Image.Resampling.BICUBIC
        )
        left, top = (resized.width - 224) // 2, (resized.height - 224) // 2
        return np.asarray(resized.crop((left, top, left + 224, top + 224)))
    if arm == 'C_pet_recognition_large':
        return np.asarray(rgb.resize((224, 224), Image.Resampling.BICUBIC))
    if arm == 'D_megadescriptor_l384':
        return np.asarray(rgb.resize((384, 384), Image.Resampling.BILINEAR))
    raise ValueError(f'arm {arm!r} has no card rule')


def input_rule(arm: str, variant: str) -> Callable[[Image.Image], np.ndarray]:
    size = ARMS[arm].size
    if variant == 'letterbox':
        return lambda im: letterbox(im, size)
    if variant == 'centre':
        return lambda im: centre(im, size)
    if variant == 'card':
        return lambda im: card_input(arm, im)
    raise ValueError(f'unknown variant {variant!r}')


def imagenet_chw(batch_hwc: np.ndarray) -> np.ndarray:
    """uint8 BHWC to float32 BCHW normalised with the ImageNet statistics (arm C's ONNX input)."""
    scaled = batch_hwc.astype(np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    return np.ascontiguousarray(((scaled - mean) / std).transpose(0, 3, 1, 2), dtype=np.float32)


# ------------------------------------------------------------------ models


class OnnxEncoder:
    """Arm C: the repository's ONNX file on ONNX Runtime (CUDA provider, CPU fallback)."""

    def __init__(self, path: str) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(
            path, providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )

    def encode(self, batch_hwc_uint8: np.ndarray) -> np.ndarray:
        out = self.session.run(['embedding'], {'input': imagenet_chw(batch_hwc_uint8)})[0]
        return np.asarray(
            out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9), dtype=np.float32
        )


def load_encoder(arm: str, device: str) -> Any:
    from scripts.research.fine_grained import models as fg

    if arm in ('A_pe_crop', 'A_pe_frame'):
        return fg.load('s_pe_core', device)
    if arm == 'A_mobileclip_frame':
        return fg.load('s_mobileclip2', device)
    spec = ARMS[arm]
    fg_spec = fg.Spec(arm, spec.size, spec.mean, spec.std, spec.page)
    if arm == 'B_dinov2_large':
        from transformers import AutoModel

        model = (
            AutoModel.from_pretrained('facebook/dinov2-large', revision=REV_DINOV2)
            .to(device)
            .train(False)
        )
        return fg.Encoder(fg_spec, lambda x: model(pixel_values=x).pooler_output, device)
    if arm == 'C_pet_recognition_large':
        from huggingface_hub import hf_hub_download

        return OnnxEncoder(
            hf_hub_download('open-noodle/pet-recognition-large', PET_ONNX, revision=REV_PET)
        )
    if arm == 'D_megadescriptor_l384':
        import timm

        model = (
            timm.create_model('hf-hub:BVRA/MegaDescriptor-L-384', pretrained=True)
            .to(device)
            .train(False)
        )
        return fg.Encoder(fg_spec, model, device)
    raise ValueError(f'unknown arm {arm!r}')


def model_of(arm: str) -> str:
    """The arm whose weights serve ``arm``: the two PE arms share one model."""
    return 'A_pe_crop' if arm == 'A_pe_frame' else arm


def all_keys() -> list[str]:
    return [f'{a.name}:{v}' for a in ARMS.values() for v in a.variants]


# ------------------------------------------------------------------ the run


def run(crops_path: Path, out: Path, keys: list[str], device: str, threads: int, limit: int) -> int:
    out.mkdir(parents=True, exist_ok=True)
    rows = [
        json.loads(line) for line in crops_path.read_text(encoding='utf-8').splitlines() if line
    ]
    by_set: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_set.setdefault(r['set'], []).append(r)
    encoders: dict[str, Any] = {}
    for set_name, all_rows in by_set.items():
        set_rows = all_rows[:limit] if limit else all_rows
        todo = [k for k in keys if not (out / f'{set_name}__{k.replace(":", "__")}.npy').exists()]
        if not todo:
            continue
        for k in todo:
            model = model_of(k.split(':')[0])
            if model not in encoders:
                encoders[model] = load_encoder(model, device)
        rules = {k: input_rule(*k.split(':')) for k in todo}
        acc: dict[str, list[np.ndarray]] = {k: [] for k in todo}

        def prepare(
            row: dict[str, Any], rules: dict[str, Callable[[Image.Image], np.ndarray]] = rules
        ) -> dict[str, np.ndarray]:
            img = crops.open_crop(row)
            return {k: fn(img) for k, fn in rules.items()}

        with ThreadPoolExecutor(threads) as pool:
            for lo in range(0, len(set_rows), CHUNK):
                prepared = list(pool.map(prepare, set_rows[lo : lo + CHUNK]))
                for k in todo:
                    stack = np.stack([p[k] for p in prepared])
                    for b in range(0, len(stack), BATCH):
                        acc[k].append(
                            encoders[model_of(k.split(':')[0])].encode(stack[b : b + BATCH])
                        )
        for k in todo:
            np.save(out / f'{set_name}__{k.replace(":", "__")}.npy', np.concatenate(acc[k]))
    from huggingface_hub import list_repo_files

    card_files = list_repo_files('open-noodle/pet-recognition-large', revision=REV_PET)
    meta = {
        'arm_c_repository_files': card_files,
        'arm_c_training_split_file': score.find_training_split(card_files),
        'revisions': {
            'dinov2_large': REV_DINOV2,
            'pet_recognition_large': REV_PET,
            'megadescriptor': REV_MEGA,
        },
        'keys': keys,
        'sets': {s: len(r) for s, r in by_set.items()},
    }
    (out / 'embed_meta.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--crops', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument(
        '--keys', nargs='+', default=all_keys(), help='ARM:VARIANT (default: every arm and rule)'
    )
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0, help='first N rows per set (a smoke test)')
    a = ap.parse_args()
    return run(a.crops, a.out, a.keys, a.device, a.threads, a.limit)


if __name__ == '__main__':
    raise SystemExit(main())
