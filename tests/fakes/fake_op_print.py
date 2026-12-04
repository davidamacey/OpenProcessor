#!/usr/bin/env python3
"""A stand-in for ``op-print`` in unit tests: the JSON file named by ``--document`` or ``--list`` says what to do.

``{"mode": "ok", "report": {...}}`` prints the report and writes the output (the argv as JSON);
``error`` prints one JSON error and exits 2; ``garbage`` prints text that is no JSON and exits 1;
``crash`` exits 139 with nothing on stdout; ``sleep`` sleeps; ``big`` prints more bytes than any report;
``stderr`` writes a long stderr and exits 1. ``ground`` has no spec file: it answers every region of its
request with a grid of 0.25 and appends one line to ``<request>.calls``. Stdlib only, so it runs under the
scrubbed environment.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


PATH = Path(__file__).resolve()


def _arg(name: str) -> str:
    return sys.argv[sys.argv.index(name) + 1]


def ground() -> int:
    request = Path(_arg('--request'))
    regions = json.loads(request.read_text())['regions']
    with request.with_name(request.name + '.calls').open('a') as calls:
        calls.write(f'{len(regions)}\n')
    cells = [[0.25] * (r['cols'] * r['rows']) for r in regions]
    sys.stdout.write(json.dumps({'cells': cells}) + '\n')
    return 0


def main() -> int:
    source = _arg('--document') if '--document' in sys.argv else _arg('--list')
    spec = json.loads(Path(source).read_text())
    mode = spec['mode']
    if mode == 'ok':
        out = Path(_arg('--output'))
        if sys.argv[1] == 'pdf':
            out.write_text(json.dumps(sys.argv[1:]))
        else:
            (out / 'argv.json').write_text(json.dumps(sys.argv[1:]))
        sys.stdout.write(json.dumps(spec['report']) + '\n')
        return 0
    if mode == 'error':
        sys.stdout.write(json.dumps({'error': spec['error']}) + '\n')
        return 2
    if mode == 'garbage':
        sys.stdout.write('thread panicked at src/main.rs\n')
        return 1
    if mode == 'crash':
        return 139
    if mode == 'sleep':
        time.sleep(30)
        return 0
    if mode == 'big':
        sys.stdout.write('{"pages": ' + '1' * 5_000_000 + '}\n')
        return 0
    if mode == 'stderr':
        sys.stderr.write('x' * 200_000 + 'END\n')
        return 1
    return 3


if __name__ == '__main__':
    sys.exit(ground() if sys.argv[1] == 'ground' else main())
