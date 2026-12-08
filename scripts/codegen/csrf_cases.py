#!/usr/bin/env python3
"""Cases for the cross-site request rule (chapter 13, ``src/core/csrf.py``).

Writes ``contracts/json/csrf_cases.json``: a request (method, the two headers the rule reads, whether
it carries the session cookie, whether it is a public sign-in POST) and whether the rule lets it proceed.
The Rust front's upload pair forwards ``Origin``, ``Sec-Fetch-Site`` and ``Cookie`` and applies the same
rule; ``engine/crates/op_api`` is held to this file case by case. The allowed origins are fixed here (the product's
own loopback ports and one public origin), so the file does not depend on a server's settings.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'contracts' / 'json' / 'csrf_cases.json'

ALLOWED_ORIGINS = ('https://photos.example.test', 'http://localhost:5184', 'http://127.0.0.1:4603')
ORIGINS = (
    None,
    'https://photos.example.test',
    'http://localhost:5184',
    'http://localhost:9999',
    'https://evil.example.test',
    'http://photos.example.test',
    'null',
    '',
)
FETCH_SITES = (None, 'same-origin', 'none', 'same-site', 'cross-site')
METHODS = ('POST', 'DELETE', 'GET', 'OPTIONS')


def render() -> str:
    from src.core.csrf import request_allowed

    cases = []
    for method, origin, site, cookie, public_post in itertools.product(
        METHODS, ORIGINS, FETCH_SITES, (True, False), (True, False)
    ):
        headers = {k: v for k, v in (('origin', origin), ('sec-fetch-site', site)) if v is not None}
        cases.append(
            {
                'method': method,
                'headers': headers,
                'has_cookie': cookie,
                'public_auth_post': public_post,
                'allowed': request_allowed(
                    method,
                    headers,
                    ALLOWED_ORIGINS,
                    has_cookie=cookie,
                    public_auth_post=public_post,
                ),
            }
        )
    lines = ',\n'.join(json.dumps(case, sort_keys=True) for case in cases)
    return f'{{"allowed_origins": {json.dumps(list(ALLOWED_ORIGINS))}, "cases": [\n{lines}\n]}}\n'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='fail if the case file is stale')
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    text = render()
    if args.check:
        if not OUT.exists() or OUT.read_text(encoding='utf-8') != text:
            sys.stderr.write(
                f'{OUT.relative_to(ROOT)} is stale: run scripts/codegen/csrf_cases.py\n'
            )
            return 1
        return 0
    OUT.write_text(text, encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
