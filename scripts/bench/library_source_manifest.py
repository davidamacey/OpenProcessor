#!/usr/bin/env python3
"""Checksum manifest of a source tree, taken before and after a write path.

    library_source_manifest.py snapshot FOLDER OUT.json
    library_source_manifest.py compare BEFORE.json AFTER.json

``snapshot`` writes the path, size and SHA-256 of every file below FOLDER (symlinks are not
followed). ``compare`` prints every added, removed and changed file and exits 1 on any
difference. The chapter gate runs the pair around edits, export, trash and send to project.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def snapshot(folder: Path) -> dict[str, dict[str, int | str]]:
    """``{relative path: {size, sha256}}`` of every regular file below ``folder``."""
    if not folder.is_dir():
        raise SystemExit(f'not a folder: {folder}')
    return {
        p.relative_to(folder).as_posix(): {'size': p.stat().st_size, 'sha256': sha256_file(p)}
        for p in sorted(folder.rglob('*'))
        if p.is_file() and not p.is_symlink()
    }


def diff(
    before: dict[str, dict[str, int | str]], after: dict[str, dict[str, int | str]]
) -> list[str]:
    """One line per added, removed or changed file; empty when the trees are identical."""
    lines = [f'removed {k}' for k in sorted(before.keys() - after.keys())]
    lines += [f'added {k}' for k in sorted(after.keys() - before.keys())]
    lines += [f'changed {k}' for k in sorted(before.keys() & after.keys()) if before[k] != after[k]]
    return lines


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('snapshot')
    s.add_argument('folder', type=Path)
    s.add_argument('out', type=Path)
    c = sub.add_parser('compare')
    c.add_argument('before', type=Path)
    c.add_argument('after', type=Path)
    args = p.parse_args(argv)
    if args.cmd == 'snapshot':
        snap = snapshot(args.folder)
        args.out.write_text(json.dumps(snap, indent=1, sort_keys=True) + '\n', encoding='utf-8')
        print(f'{len(snap)} files')
        return 0
    lines = diff(json.loads(args.before.read_text()), json.loads(args.after.read_text()))
    for line in lines:
        print(line)
    print('IDENTICAL' if not lines else f'DIFFERENT: {len(lines)}')
    return 1 if lines else 0


if __name__ == '__main__':
    sys.exit(main())
