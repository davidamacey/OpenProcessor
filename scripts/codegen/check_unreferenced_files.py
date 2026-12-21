#!/usr/bin/env python3
"""Pre-commit guard: no tracked file that nothing reaches.

A file is *reached* when its name is written in a file that is itself reached: a script a Makefile
target, hook, CI job, doc or another reached script calls; a fixture a test loads; a doc an index or
a link points to; an example a doc or loader names. The roots are every tracked file outside the
candidate areas (source, tests, frontend, engine, root configs, CI, the Makefile and the compose
files), so the check follows a chain: a script only a dead doc names is dead too.

Candidates are the resource areas ``scripts docs docker examples deploy monitoring config_templates
data export`` (``CANDIDATES``). Never candidates, by the owner's
rule that research and benchmark data stay for the paper: ``docs/benchmarks/`` and
``scripts/research/``.

A name matches as a whole token (``foo.sh``; for ``.py`` files the module name ``foo``, so an
``import foo`` or ``python -m pkg.foo`` counts). The scan errs towards silence, never towards a false
alarm. CHANGELOGs, the attribution list, lock files and the parity ledger are not read as
references: they record history, they do not use a file; nor does the allow-list, which names the files it excuses.

Files a tool or a loader reaches without writing their name (a helm chart's layout, a language file
picked by code, a ``.gitkeep``) are listed in ``unreferenced_allowlist.txt`` as
``glob<TAB>reason``. The list can only shrink: an entry that matches no tracked file, or only files
that are reached, fails.
"""

from __future__ import annotations

import argparse
import fnmatch
import functools
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
import _ast_scan


REPO_ROOT = Path(__file__).resolve().parents[2]
ALLOWLIST_PATH = REPO_ROOT / 'scripts' / 'codegen' / 'unreferenced_allowlist.txt'

CANDIDATES = re.compile(
    r'^(?:scripts|docs|docker|examples|deploy|monitoring|config_templates'
    r'|data|export)/'
)
KEPT_FOR_THE_PAPER = ('docs/benchmarks/', 'scripts/research/')
NOT_A_REFERENCE = re.compile(
    r'(?:^|/)(?:CHANGELOG[^/]*|ATTRIBUTION\.md|package-lock\.json|Cargo\.lock|\.test_durations)$'
    r'|^tests/parity/ledger/|^scripts/codegen/unreferenced_allowlist\.txt$'
)
MAX_BYTES = 3_000_000
_TOKEN = re.compile(r'[\w.\-]+')


def is_candidate(rel: str) -> bool:
    return CANDIDATES.match(rel) is not None and not rel.startswith(KEPT_FOR_THE_PAPER)


def reference_key(rel: str) -> str:
    """The token that names ``rel`` in another file."""
    path = Path(rel)
    return path.stem if rel.endswith('.py') else path.name


def _tokens(text: str) -> set[str]:
    found: set[str] = set()
    for raw in set(_TOKEN.findall(text)):
        token = raw.strip('.-')
        found.add(token)
        if '.' in token:
            found.update(part for part in token.split('.') if part)
    return found


def _names_in(root: Path, wanted: frozenset[str], rel: str) -> frozenset[str]:
    """The wanted tokens one file writes."""
    if NOT_A_REFERENCE.search(rel):
        return frozenset()
    path = root / rel
    try:
        if path.stat().st_size > MAX_BYTES:
            return frozenset()
        text = path.read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError):
        return frozenset()
    return wanted & _tokens(text)


def reached(root: Path, files: list[str]) -> set[str]:
    """Every candidate file that is reached from a root, by the names in the files that are reached."""
    keys = {rel: reference_key(rel) for rel in files if is_candidate(rel)}
    named = _ast_scan.map_files(functools.partial(_names_in, root, frozenset(keys.values())), files)
    named_in: dict[str, set[str]] = defaultdict(set)
    for rel, tokens in zip(files, named, strict=True):
        for token in tokens:
            named_in[token].add(rel)
    alive = {rel for rel in files if not is_candidate(rel)}
    pending = dict(keys)
    changed = True
    while changed:
        changed = False
        for rel, key in list(pending.items()):
            if any(src != rel and src in alive for src in named_in.get(key, ())):
                alive.add(rel)
                del pending[rel]
                changed = True
    return alive


def load_allowlist(path: Path) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    if not path.exists():
        return entries
    for lineno, raw in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1):
        if not raw.strip() or raw.lstrip().startswith('#'):
            continue
        parts = raw.split('\t')
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            msg = f'{path}:{lineno}: expected "glob<TAB>reason" with a reason: {raw!r}'
            raise ValueError(msg)
        entries.append((parts[0].strip(), parts[1].strip()))
    return entries


def check(root: Path, allowlist: Path) -> list[str]:
    files = _ast_scan.tracked_files(root)
    alive = reached(root, files)
    unreached = sorted(rel for rel in files if is_candidate(rel) and rel not in alive)
    missed = set(unreached)
    entries = load_allowlist(allowlist)
    errors: list[str] = []
    covered: set[str] = set()
    for glob, _reason in entries:
        matches = [rel for rel in files if fnmatch.fnmatchcase(rel, glob)]
        hit = [rel for rel in matches if rel in missed]
        if not matches:
            errors.append(f'{glob}: allow-list entry matches no tracked file (delete the line)')
        elif not hit:
            errors.append(f'{glob}: every file it names is reached now (delete the line)')
        covered.update(hit)
    errors.extend(
        f'{rel}: nothing reaches this file. Delete it, link it from where it belongs, or add it to '
        'scripts/codegen/unreferenced_allowlist.txt with the reason a tool or loader reaches it.'
        for rel in unreached
        if rel not in covered
    )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=REPO_ROOT)
    parser.add_argument('--allowlist', type=Path, default=ALLOWLIST_PATH)
    args = parser.parse_args(argv)
    try:
        errors = check(args.root, args.allowlist)
    except (ValueError, subprocess.CalledProcessError) as exc:
        sys.stderr.write(f'ERROR: {exc}\n')
        return 1
    if errors:
        sys.stderr.write('ERROR: unreferenced files.\n')
        for line in errors:
            sys.stderr.write(f'  {line}\n')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
