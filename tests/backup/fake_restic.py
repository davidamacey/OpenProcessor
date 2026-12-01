#!/usr/bin/env python3
"""A stand-in for the restic binary, driven by a scenario file next to the "repository".

The tests make ``RESTIC_REPOSITORY`` a folder. The fake reads ``scenario.json`` there (a mapping from the
sub-command, ``argv[1]``, to what that call does), appends one line per call to ``calls.jsonl`` (the argument
list and every ``RESTIC_*``, ``AWS_*`` and ``PG*`` variable it was given) and plays the scenario back:

    {"backup": {"exit": 3, "stdout": [{...}, "raw text"], "stderr": [{...}], "sleep": 0,
                "ignore_term": false, "write_target": "bytes for --target"}}

Objects are written as JSON lines, strings as they are. It reads only the standard library.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path


def main() -> int:
    repo = Path(os.environ['RESTIC_REPOSITORY'])
    argv = sys.argv[1:]
    env = {k: v for k, v in os.environ.items() if k.startswith(('RESTIC_', 'AWS_', 'PG'))}
    with (repo / 'calls.jsonl').open('a', encoding='utf-8') as log:
        log.write(json.dumps({'argv': argv, 'env': env}) + '\n')
    step = json.loads((repo / 'scenario.json').read_text(encoding='utf-8')).get(argv[0], {})
    if step.get('ignore_term'):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    for stream, key in ((sys.stderr, 'stderr'), (sys.stdout, 'stdout')):
        for item in step.get(key, []):
            stream.write((item if isinstance(item, str) else json.dumps(item)) + '\n')
            stream.flush()
    if 'big_line' in step:
        sys.stdout.write('x' * step['big_line'] + '\n')
        sys.stdout.flush()
    if 'write_target' in step:
        target = argv[argv.index('--target') + 1]
        Path(target).write_text(step['write_target'], encoding='utf-8')
    if step.get('sleep'):
        time.sleep(step['sleep'])
    return int(step.get('exit', 0))


if __name__ == '__main__':
    raise SystemExit(main())
