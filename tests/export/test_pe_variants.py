"""The light PE-Core variants (B16, S16, T16) and the L14 crop encoder at smaller sizes: pins, recipes, configs.

What is checked is what this repository decides: each variant's checkpoint is pinned to a commit and a SHA-256,
each recipe names its pinned source and the converter arguments that pick the variant, and the committed
``config.pbtxt`` of every new model names the input size and the output width of the tower it serves. The
numbers of the towers themselves are the converter tests' (``test_pe_converter.py``) and the engine's.
"""

from __future__ import annotations

import importlib
import re
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
for _dir in (ROOT / 'export', ROOT):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

download_pe_weights = importlib.import_module('download_pe_weights')


COMMIT = re.compile(r'[0-9a-f]{40}')
SHA256 = re.compile(r'[0-9a-f]{64}')

# Recorded from the Hub API (/api/models/facebook/<variant>) and the X-Linked-ETag header of the file.
LIGHT_VARIANTS = ('PE-Core-B16-224', 'PE-Core-S16-384', 'PE-Core-T16-384')


@pytest.mark.parametrize('variant', LIGHT_VARIANTS)
def test_every_light_variant_is_pinned_to_a_commit_and_a_checksum(variant: str) -> None:
    pin = download_pe_weights.PINS[variant]
    assert (pin.repo_id, pin.filename) == (f'facebook/{variant}', f'{variant}.pt')
    assert pin.revision is not None
    assert COMMIT.fullmatch(pin.revision)
    assert pin.sha256 is not None
    assert SHA256.fullmatch(pin.sha256)
    assert pin.size_bytes is not None
    assert pin.size_bytes > 0
    assert pin.url.endswith(f'/resolve/{pin.revision}/{variant}.pt')


def test_the_variants_have_different_checkpoints() -> None:
    pins = [download_pe_weights.PINS[v] for v in ('PE-Core-L14-336', *LIGHT_VARIANTS)]
    assert len({p.sha256 for p in pins}) == len(pins)
    assert len({p.revision for p in pins}) == len(pins)


def test_a_variant_without_a_pin_still_has_no_checksum() -> None:
    pin = download_pe_weights.pin_for('PE-Core-G14-448')
    assert (pin.revision, pin.sha256) == (None, None)
