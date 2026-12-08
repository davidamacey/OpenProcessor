"""The product's own plate-text rules, loaded without the product's package imports.

Today's reader is the product's dominant-text selection (``src/services/detection/region_text.py``)
over OCR lines, and a reading is compared on the product's ``text_norm`` (``src/domain/region_text.py``).
One copy: both are loaded from the repository file, not rewritten here. They are loaded by path because
``src/services/__init__.py`` imports the whole service layer, which the run's small venv does not hold; the
two files themselves use only the standard library and ``src.domain``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[3]


def _plate_profile() -> Path:
    found = sorted((REPO_ROOT / 'examples' / 'region_profiles').glob('*plate*.json'))
    if len(found) != 1:
        raise FileNotFoundError(
            f'expected one plate region profile in examples/region_profiles, found {len(found)}'
        )
    return found[0]


def _load(dotted: str, rel: str) -> ModuleType:
    if dotted in sys.modules:
        return sys.modules[dotted]
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    spec = importlib.util.spec_from_file_location(dotted, REPO_ROOT / rel)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load {rel}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[dotted] = module
    spec.loader.exec_module(module)
    return module


def region_text() -> ModuleType:
    """``src.services.detection.region_text`` (``OcrLine``, ``DominantTextConfig``, ``read_dominant_text``)."""
    return _load('src.services.detection.region_text', 'src/services/detection/region_text.py')


def normalize(text: str) -> str:
    """The product's ``text_norm`` of a reading."""
    from src.domain.region_text import normalize as product_normalize

    return product_normalize(text)


def dominant_config(min_confidence: float | None = None) -> Any:
    """``DominantTextConfig`` built from the public plate region profile (the product's plate settings).

    ``min_confidence`` overrides the profile's floor: the run reads with 0.0 so that every reading is
    scored and the floor becomes one point on the risk-coverage curve."""
    rt = region_text()
    from src.domain.text_consensus import TextNormalizer

    profile = json.loads(_plate_profile().read_text())
    norm = TextNormalizer(uppercase=profile['text_uppercase'], charset=profile['text_charset'])
    return rt.DominantTextConfig(
        min_height_ratio=profile['text_min_height_ratio'],
        border_margin=profile['text_border_margin'],
        normalizer=norm,
        join=profile['text_join'],
        len_min=profile['text_len_min'],
        len_max=profile['text_len_max'],
        stopwords=frozenset(n for n in (norm.normalize(w) for w in profile['text_stopwords']) if n),
        min_confidence=profile['text_min_confidence'] if min_confidence is None else min_confidence,
    )
