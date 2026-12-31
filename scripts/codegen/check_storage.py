#!/usr/bin/env python3
"""New code may not fill a drive or hide where data lives.

Counted per file and kind:

* ``tmp-path``: a fixed ``/tmp/...`` path in a script, Python file or Makefile, or mounted by a compose file. Use the
  run's own temp folder (``mktemp``, ``tempfile``, ``${TMPDIR:-/tmp}``). A path inside a container is not counted.
* ``data-fallback``: a compose volume whose folder setting falls back to a fixed path. A wrong setting then starts an
  empty database. Use a named volume as the default, or ``${NAME:?set it}``.
* ``rm-keeps-volumes``: ``docker rm`` without ``-v`` leaves the container's unnamed volumes behind.
* ``pytest-retention``: a pytest configuration without ``tmp_path_retention_policy``, so passed tests keep their files.
* ``pytest-temproot``: pytest is configured and no tracked file sets ``PYTEST_DEBUG_TEMPROOT`` or ``--basetemp``.

A folder of one server in a tracked file is found by check_naming_leaks.py. Comment lines are not counted. A line that needs one of these says why: ``storage-ok: <reason>``.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))

import _baseline


REPO_ROOT = Path(__file__).resolve().parents[2]


BASELINE = REPO_ROOT / 'scripts' / 'codegen' / 'baselines' / 'storage.txt'

SCRIPT = re.compile(r'\.(sh|bash|py)$|(^|/)Makefile$')
COMPOSE = re.compile(r'(^|/)(docker-)?compose[^/]*\.ya?ml$')
CODE = re.compile(
    r'\.(sh|bash|py|ya?ml|toml|ts|js|mjs|svelte|rs|go|json|example)$|(^|/)(Makefile|[^/]*Dockerfile[^/]*)$'
)
PYTEST_CONFIG = re.compile(r'(^|/)(pyproject\.toml|pytest\.ini|tox\.ini|setup\.cfg)$')
PYTEST_SECTION = re.compile(r'^\[(tool\.pytest(\.ini_options)?|pytest|tool:pytest)\]', re.M)

COMMENT = re.compile(r'^\s*(#|//|\*)')
ALLOWED = re.compile(r'storage-ok:\s*\S')
TMP_PATH = re.compile(r'(?<![\w./}-])/tmp/[\w.${*-]')
TMP_MOUNT = re.compile(r"^\s*-\s*[\"']?/tmp/[^:]+:/|source:\s*[\"']?/tmp/")
DATA_FALLBACK = re.compile(r"(^\s*-\s*[\"']?|source:\s*[\"']?)\$\{\w+:?-/")
DOCKER_RM = re.compile(r"\bdocker[\"',\s]+(container[\"',\s]+)?rm\b(?P<args>[^|;&)\]]*)")
VOLUME_FLAG = re.compile(r"(^|[\s\"'])(-[a-zA-Z]*v[a-zA-Z]*|--volumes)\b")
TEMPROOT = re.compile(r'PYTEST_DEBUG_TEMPROOT|--basetemp')


def line_kinds(rel: str, line: str) -> list[str]:
    kinds = []
    if (SCRIPT.search(rel) and TMP_PATH.search(line)) or (
        COMPOSE.search(rel) and TMP_MOUNT.search(line)
    ):
        kinds.append('tmp-path')
    if COMPOSE.search(rel) and DATA_FALLBACK.search(line):
        kinds.append('data-fallback')
    if SCRIPT.search(rel) and any(
        not VOLUME_FLAG.search(m['args']) for m in DOCKER_RM.finditer(line)
    ):
        kinds.append('rm-keeps-volumes')
    return kinds


def scan(root: Path) -> tuple[dict[str, int], list[str]]:
    listed = subprocess.run(  # nosec B603 B607  fixed argv, git from PATH
        ['git', 'ls-files', '-z'], cwd=root, capture_output=True, text=True, check=True
    ).stdout.split('\0')
    found: dict[str, int] = {}
    broken: list[str] = []
    configs: list[str] = []
    temproot = False
    for rel in listed:
        is_config = PYTEST_CONFIG.search(rel) is not None
        if not (CODE.search(rel) or is_config) or not (root / rel).is_file():
            continue
        try:
            text = (root / rel).read_text(encoding='utf-8')
        except UnicodeDecodeError:
            broken.append(rel)
            continue
        if is_config and PYTEST_SECTION.search(text):
            configs.append(rel)
            if 'tmp_path_retention_policy' not in text:
                found[f'{rel}::pytest-retention'] = 1
        for line in text.splitlines():
            if COMMENT.match(line) or ALLOWED.search(line):
                continue
            temproot = temproot or TEMPROOT.search(line) is not None
            for kind in line_kinds(rel, line):
                key = f'{rel}::{kind}'
                found[key] = found.get(key, 0) + 1
    if configs and not temproot:
        found[f'{configs[0]}::pytest-temproot'] = 1
    return found, broken


def main(argv: list[str] | None = None) -> int:
    status: int = _baseline.run_scan_ratchet(
        argv,
        doc=__doc__,
        baseline_path=BASELINE,
        repo_root=REPO_ROOT,
        scan=scan,
        unit='storage problem(s)',
        unreadable='not UTF-8, cannot be read',
        failure='a file writes to a fixed place or keeps what it should remove (see --help for each kind)',
    )
    return status


if __name__ == '__main__':
    raise SystemExit(main())
