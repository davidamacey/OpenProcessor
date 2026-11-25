#!/usr/bin/env python3
"""Render ``contracts/json/raw_formats.json``: the camera RAW names, one list for both languages.

``src/domain/raw_formats.py`` names the files that may be a camera RAW (by suffix) and the Rust front
decides by ExifTool's ``File:FileType`` (``native/op_media/src/preview.rs``, ``RAW_FILE_TYPES``). The
two lists are the same names, the types in upper case: a suffix the front does not know would be
listed by the library and then refused as "not a RAW", and a type the library does not list would
never be read. ``native/op_media/tests/raw_formats.rs`` holds the Rust list to this file and
``tests/domain/test_raw_formats.py`` holds the Python one.

Usage:

    python3 scripts/codegen/raw_formats_contract.py          # write
    python3 scripts/codegen/raw_formats_contract.py --check  # drift check
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from _case_file import run


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'contracts' / 'json' / 'raw_formats.json'
SCRIPT = 'scripts/codegen/raw_formats_contract.py'
SOURCES = ['src/domain/raw_formats.py']


def render() -> str:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.domain import raw_formats

    document = {
        'generated_by': SCRIPT,
        'sources': SOURCES,
        'raw_suffixes': list(raw_formats.RAW_SUFFIXES),
        'raw_file_types': [s.removeprefix('.').upper() for s in raw_formats.RAW_SUFFIXES],
        'tiff_suffixes': list(raw_formats.TIFF_SUFFIXES),
    }
    return json.dumps(document, indent=2) + '\n'


def main(argv: list[str] | None = None) -> int:
    # the sibling module is found at run time, not by mypy: the annotation types its answer
    status: int = run(argv, doc=__doc__, script=SCRIPT, out=OUT, render=render)
    return status


if __name__ == '__main__':
    sys.exit(main())
