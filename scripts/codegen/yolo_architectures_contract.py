#!/usr/bin/env python3
"""Render ``contracts/json/yolo_architectures.json``: the box-detector architectures the engine serves.

``SERVED_ARCHITECTURES`` in ``src/domain/model_families.py`` stays the one definition. The API and the export
worker refuse an upload whose converted manifest names another architecture (``family_not_served``); the Rust
crate ``yolors`` builds a template for exactly these names (``arch::spec::ARCHITECTURES``), and its test
``tests/served_architectures.rs`` reads this file with ``include_str!`` and fails when the two lists differ.
Python never reads the file at run time: ``contracts/`` is in neither the API nor the export image.

``--check`` exits 1 when the committed file differs from what the constant renders (a pre-commit hook).

Usage:

    python3 scripts/codegen/yolo_architectures_contract.py          # write
    python3 scripts/codegen/yolo_architectures_contract.py --check  # drift check
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'contracts' / 'json' / 'yolo_architectures.json'
SCRIPT_REL = 'scripts/codegen/yolo_architectures_contract.py'
SOURCE_REL = 'src/domain/model_families.py'


def render() -> str:
    """The file's text for the constant as it stands."""
    sys.path.insert(0, str(ROOT))
    from src.domain.model_families import SERVED_ARCHITECTURES  # stdlib-only module

    document = {
        'generated_by': SCRIPT_REL,
        'source': SOURCE_REL,
        'architectures': list(SERVED_ARCHITECTURES),
    }
    return json.dumps(document, indent=2) + '\n'


def main(argv: list[str] | None = None) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _case_file import run

    code: int = run(argv, doc=__doc__, script=SCRIPT_REL, out=OUT, render=render)
    return code


if __name__ == '__main__':
    sys.exit(main())
