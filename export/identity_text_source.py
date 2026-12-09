"""The identity text line reader's published source: its pinned files and the config its weights must agree with.

The reader is ``cct-s-v2-global-model`` of ``fast-plate-ocr`` 1.1.0 (code MIT; the publisher does
not state the weights' training data, see ATTRIBUTION.md). The package's hub downloads the two
files below from the release ``arg-plates`` of ``ankandrew/cnn-ocr-lp`` (``fast_plate_ocr/inference/
hub.py``, ``BASE_URL``); ``download`` fetches them the same way, pinned by SHA-256. The converter
(``weights/identity_text.py``) turns the graph into the engine's safetensors pair.

``check_config`` refuses a model config that differs from ``EXPECTED_CONFIG``, which a test keeps
equal to the constants of ``src/services/engine_inference.py`` the engine carries.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any

import requests


if TYPE_CHECKING:
    from pathlib import Path


# The release the package's hub downloads from (BASE_URL + "/arg-plates/<file>").
SOURCE_BASE = 'https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates'
SOURCE_FILES: dict[str, str] = {
    'cct_s_v2_global.onnx': '384bbbd2cea3ef54761d3df70822ef3a349ee1a112aeafddbe0e3ba06bc6e47b',
    'cct_s_v2_global_plate_config.yaml': (
        '0335c74a305173bb6f393efed0fde03cadeaa0b649ed8e19f431016d8232d0a6'
    ),
}
ONNX_FILE = 'cct_s_v2_global.onnx'
CONFIG_FILE = 'cct_s_v2_global_plate_config.yaml'
DOWNLOAD_TIMEOUT_S = 120

MODEL_NAME = 'identity_text_reader'
SLOTS = 10
# What the engine's plan carries (``engine_inference.LINE_READER_*``); the model's own config must say
# the same, and the engine always writes RGB planes, so the colour mode and the stretch are fixed.
EXPECTED_CONFIG: dict[str, Any] = {
    'img_height': 64,
    'img_width': 128,
    'alphabet': '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_',
    'pad_char': '_',
    'max_plate_slots': SLOTS,
    'image_color_mode': 'rgb',
    'keep_aspect_ratio': False,
    'interpolation': 'linear',
}


def check_config(config: dict[str, Any]) -> None:
    """Raise ``ValueError`` naming every key of ``EXPECTED_CONFIG`` the model's config differs in."""
    wrong = [
        f'{key}: model says {config.get(key)!r}, the engine plan says {want!r}'
        for key, want in EXPECTED_CONFIG.items()
        if config.get(key) != want
    ]
    if wrong:
        raise ValueError('the model config differs from the engine plan: ' + '; '.join(wrong))


def load_config(path: Path) -> dict[str, Any]:
    """The model's config as a mapping (``yaml.safe_load``)."""
    import yaml

    with path.open(encoding='utf-8') as f:
        loaded = yaml.safe_load(f)
    if not isinstance(loaded, dict):
        raise ValueError(f'{path}: not a mapping')
    return loaded


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def download(work_dir: Path) -> None:
    """Fetch ``SOURCE_FILES`` into ``work_dir`` unless a file with the pinned digest is there.

    Raises:
        ValueError: a downloaded file does not have its pinned SHA-256 (it is not kept).
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    for name, pinned in SOURCE_FILES.items():
        target = work_dir / name
        if target.exists() and sha256_of(target) == pinned:
            continue
        partial = target.with_suffix(target.suffix + '.part')
        with (
            requests.get(f'{SOURCE_BASE}/{name}', stream=True, timeout=DOWNLOAD_TIMEOUT_S) as r,
            partial.open('wb') as out,
        ):
            r.raise_for_status()
            for block in r.iter_content(1 << 20):
                out.write(block)
        if (got := sha256_of(partial)) != pinned:
            partial.unlink()
            raise ValueError(f'{name}: SHA-256 {got} is not the pinned {pinned}')
        partial.replace(target)
