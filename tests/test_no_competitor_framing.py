"""The product never presents itself as a copy of, or "like", another photo app (owner decision, 12 December 2026).

Using another project's open-source code is fine with its attribution, and the importer that reads an Immich library
states a fact about a data source; neither is competitor framing. This scans the product paths for the framing phrases.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Final

import pytest


ROOT: Final = Path(__file__).resolve().parents[1]
PRODUCT_PATHS: Final = (
    'src',
    'frontend/src',
    'frontend/e2e',
    'engine',
    'docs-site/docs',
    'README.md',
)
FRAMING: Final = re.compile(
    r"like[ _-]immich|immich[ _-]like|follows? immich|immich'?s? (?:scrubber|timeline)", re.I
)
# This file names the phrases it scans for; the migration must name the stored value it rewrites.
ALLOWED: Final = frozenset(
    {
        'tests/test_no_competitor_framing.py',
        'src/db/migrations/versions/0081_photo_library_preset.py',
    }
)


def _tracked() -> list[str]:
    out = subprocess.run(
        ['git', 'ls-files', '-z', '--', *PRODUCT_PATHS],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [p for p in out.split('\0') if p and p not in ALLOWED]


def test_no_product_path_frames_the_app_as_like_another_app() -> None:
    hits = []
    for rel in _tracked():
        path = ROOT / rel
        if not path.is_file() or path.suffix in {
            '.png',
            '.jpg',
            '.webp',
            '.ico',
            '.woff2',
            '.lock',
        }:
            continue
        for n, line in enumerate(path.read_text(errors='ignore').splitlines(), 1):
            if FRAMING.search(line):
                hits.append(f'{rel}:{n}: {line.strip()[:120]}')
    if hits:
        pytest.fail('competitor framing in product paths:\n' + '\n'.join(hits))
