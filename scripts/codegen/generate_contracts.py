#!/usr/bin/env python3
"""Regenerate (or ``--check``) every committed API contract under ``contracts/``.

Runs, in order:

* ``export_region_status_to_ts.py`` -> ``contracts/ts/regionStatus.ts``
* ``export_api_contracts.py``       -> ``contracts/json/item_wire.json``,
  ``contracts/ts/itemWire.ts``, ``contracts/ts/classSources.ts``,
  ``contracts/openapi/curation.json``, ``contracts/openapi/core.json``,
  ``contracts/json/frame_engine_v1.json``,
  ``contracts/json/frame_engine_plan_cases.json``,
  ``contracts/json/frame_engine_source_cases.json``
* ``derived_key_cases.py``          -> ``contracts/json/derived_key_cases.json``
* ``retired_env_contract.py``       -> ``contracts/json/retired_env.json``
* ``yolo_architectures_contract.py`` -> ``contracts/json/yolo_architectures.json``
* ``front_routes_contract.py``      -> ``contracts/json/front_routes.json``
* ``maintenance_contract.py``       -> ``contracts/json/maintenance_file.json``
* ``precision_accuracy_contract.py`` -> ``contracts/json/precision_accuracy.json``
* ``video_engine_stubs.py``         -> ``src/clients/_video_engine_pb/`` (the video engine's gRPC stubs)
* ``vision_spaces.py``              -> ``contracts/json/vision_spaces.json``

Usage:

    python3 scripts/codegen/generate_contracts.py          # or: make contracts
    python3 scripts/codegen/generate_contracts.py --check  # or: make contracts-check
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from types import ModuleType


_HERE = Path(__file__).resolve().parent


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f'_contracts_{name}', _HERE / f'{name}.py')
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load {name}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--check', action='store_true', help='Do not write; exit 1 on drift.')
    args = parser.parse_args(argv)
    flag = ['--check'] if args.check else []

    # Run every one even if an earlier one fails so one invocation reports all drift.
    region_rc = _load('export_region_status_to_ts').main(flag)
    api_rc = _load('export_api_contracts').main(flag)
    derived_rc = _load('derived_key_cases').main(flag)
    retired_rc = _load('retired_env_contract').main(flag)
    front_rc = _load('front_routes_contract').main(flag)
    maintenance_rc = _load('maintenance_contract').main(flag)
    precision_rc = _load('precision_accuracy_contract').main(flag)
    yolo_rc = _load('yolo_architectures_contract').main(flag)
    stubs_rc = _load('video_engine_stubs').main(flag)
    vision_rc = _load('vision_spaces').main(flag)
    failed = (
        region_rc
        or api_rc
        or derived_rc
        or retired_rc
        or front_rc
        or maintenance_rc
        or precision_rc
        or yolo_rc
        or stubs_rc
        or vision_rc
    )
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
