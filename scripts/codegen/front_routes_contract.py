#!/usr/bin/env python3
"""Render ``contracts/json/front_routes.json``: the routes the Rust front serves itself.

Those routes are not in the Python OpenAPI contract, so the docs check
(``scripts/docs/check_docs_vs_code.py``) and the frontend's endpoint catalog both need the list.
The Rust sources are the definition: the public routes are the ``.route(<path>, <method>(...))``
calls of the files in ``SOURCES`` (``routes::probes`` is ``health::routes``; the upload route is
mounted by ``op_api::upload`` from ``op_ingest``, and the shared album's two upload routes are
``op_api``'s ``upload/share.rs``). A path is a string literal or a ``const`` of the same file. A method helper this script does not know is an error, never a guess.

Usage:

    python3 scripts/codegen/front_routes_contract.py          # write
    python3 scripts/codegen/front_routes_contract.py --check  # drift check
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from _case_file import run


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'contracts' / 'json' / 'front_routes.json'
SCRIPT = 'scripts/codegen/front_routes_contract.py'
SOURCES = (
    'engine/crates/op_api/src/health.rs',
    'engine/crates/op_ingest/src/upload/mod.rs',
    'engine/crates/op_api/src/upload/share.rs',
)

_METHODS = {'get': 'GET', 'get_only': 'GET', 'post': 'POST', 'put': 'PUT', 'delete': 'DELETE'}
_CONST = re.compile(r'const\s+(\w+)\s*:\s*&str\s*=\s*"([^"]+)"\s*;')
_ROUTE = re.compile(r'\.route\(\s*(?:"([^"]+)"|(\w+))\s*,\s*(\w+)\(')


def parse_routes(source: str) -> list[tuple[str, str]]:
    """``(METHOD, path)`` of every ``.route`` call in one Rust file, in file order."""
    constants = dict(_CONST.findall(source))
    found: list[tuple[str, str]] = []
    for literal, name, helper in _ROUTE.findall(source):
        if helper not in _METHODS:
            raise ValueError(f'route helper {helper!r} is not one of {sorted(_METHODS)}')
        path = literal or constants.get(name)
        if path is None:
            raise ValueError(f'route path {name!r} is not a string const of its file')
        found.append((_METHODS[helper], path))
    return found


def render() -> str:
    """The file's text for the sources as they stand."""
    routes = sorted({r for rel in SOURCES for r in parse_routes((ROOT / rel).read_text('utf-8'))})
    document = {
        'generated_by': SCRIPT,
        'sources': list(SOURCES),
        'routes': [{'method': m, 'path': p} for m, p in routes],
    }
    return json.dumps(document, indent=2, ensure_ascii=False) + '\n'


def main(argv: list[str] | None = None) -> int:
    code: int = run(argv, doc=__doc__, script=SCRIPT, out=OUT, render=render)
    return code


if __name__ == '__main__':
    sys.exit(main())
