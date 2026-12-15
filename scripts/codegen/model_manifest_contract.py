#!/usr/bin/env python3
"""Render ``contracts/json/model_manifest_v1.json``: the JSON Schema of a converted model's ``model.json``.

The weight converters (``export/weights/common.py``) write the manifest and the native engine reads it;
this file is the schema both are held to. It is generated from the pydantic model, so the two cannot drift.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'contracts' / 'json' / 'model_manifest_v1.json'


def render() -> str:
    from weights.common import ModelManifest

    schema = ModelManifest.model_json_schema()
    schema['$schema'] = 'https://json-schema.org/draft/2020-12/schema'
    schema['$id'] = 'model_manifest_v1'
    return json.dumps(schema, indent=2, sort_keys=True) + '\n'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='fail if the schema file is stale')
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))  # the converters import src.utils
    sys.path.insert(0, str(ROOT / 'export'))
    text = render()
    if args.check:
        if not OUT.exists() or OUT.read_text(encoding='utf-8') != text:
            sys.stderr.write(
                f'{OUT.relative_to(ROOT)} is stale: run scripts/codegen/model_manifest_contract.py\n'
            )
            return 1
        return 0
    OUT.write_text(text, encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
