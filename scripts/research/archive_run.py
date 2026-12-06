#!/usr/bin/env python3
"""Archive one raw research run with a checksum manifest.

    archive_run.py <run_dir> --class public|private --dest <root> [--dry-run]

Copies the run to ``<dest>/<run id>/``, writes ``MANIFEST.json`` (relative path, size and SHA-256 of every
file, the run id, the source commit, the date and the class), then reads the copy back and checks every
hash. It deletes nothing: the local copy stays until the owner asks for a cleanup by name.

Fail closed (exit 2, nothing written) when:
  * ``--dest`` is not a mount point;
  * ``--class private`` and ``--dest`` is inside the public root, the public root is inside ``--dest``, or the
    two are equal (all compared after ``Path.resolve``, so a symlinked alias does not slip through);
  * the roots file is missing or unreadable for a private run;
  * the run contains a symlink, or ``<dest>/<run id>`` already exists.

The public and private roots come from a local git-ignored TOML file (default
``artifacts_local/research/ARCHIVE_ROOTS.toml``, keys ``public`` and ``private``), so no private path is ever
in the tracked tree.

Docs used: pathlib (Path.resolve, Path.is_relative_to), os.path.ismount, hashlib.file_digest, tomllib,
argparse and logging, all in the Python 3.12 standard library documentation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path


log = logging.getLogger('archive_run')

MANIFEST = 'MANIFEST.json'
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOTS = REPO_ROOT / 'artifacts_local' / 'research' / 'ARCHIVE_ROOTS.toml'
BUF = 1 << 20


class RefusedError(Exception):
    """The archive request is unsafe or ambiguous; nothing was written."""


def is_mount(path: Path) -> bool:
    return os.path.ismount(path)


def sha256_of(path: Path) -> str:
    with path.open('rb') as fh:
        return hashlib.file_digest(fh, 'sha256').hexdigest()


def _overlap(a: Path, b: Path) -> bool:
    return a.is_relative_to(b) or b.is_relative_to(a)


def load_public_root(roots_file: Path) -> Path:
    try:
        with roots_file.open('rb') as fh:
            data = tomllib.load(fh)
        return Path(str(data['public'])).resolve()
    except (OSError, KeyError, tomllib.TOMLDecodeError) as exc:
        raise RefusedError(
            f'roots file {roots_file} unusable ({exc!r}); private archive refused'
        ) from exc


def check_dest(dest: Path, cls: str, roots_file: Path) -> Path:
    dest = dest.resolve()
    if not dest.is_dir() or not is_mount(dest):
        raise RefusedError(f'destination {dest} is not an existing mount point')
    if cls == 'private' and _overlap(dest, load_public_root(roots_file)):
        raise RefusedError(f'private destination {dest} overlaps the public root')
    return dest


def list_files(run_dir: Path) -> list[Path]:
    files: list[Path] = []
    for base, dirs, names in os.walk(run_dir, followlinks=False):
        for entry in [*dirs, *names]:
            if (Path(base) / entry).is_symlink():
                raise RefusedError(f'symlink in run: {Path(base) / entry}')
        files.extend(Path(base) / n for n in names)
    return sorted(files)


def source_commit() -> str:
    try:
        out = subprocess.run(  # nosec B603 B607  fixed argv list, no shell, git on PATH
            ['git', '-C', str(REPO_ROOT), 'rev-parse', 'HEAD'],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return 'unknown'
    return out.stdout.strip()


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open('rb') as fi, dst.open('xb') as fo:
        while chunk := fi.read(BUF):
            fo.write(chunk)


def verify_copy(copy_dir: Path) -> list[str]:
    """Return the problems found reading the archived copy back against its manifest (empty when clean)."""
    manifest = json.loads((copy_dir / MANIFEST).read_text())
    problems: list[str] = []
    listed = set()
    for entry in manifest['files']:
        listed.add(entry['path'])
        path = copy_dir / entry['path']
        if not path.is_file():
            problems.append(f'missing {entry["path"]}')
        elif path.stat().st_size != entry['size'] or sha256_of(path) != entry['sha256']:
            problems.append(f'mismatch {entry["path"]}')
    on_disk = {p.relative_to(copy_dir).as_posix() for p in list_files(copy_dir)} - {MANIFEST}
    problems.extend(f'unlisted {name}' for name in sorted(on_disk - listed))
    return problems


def archive(run_dir: Path, cls: str, dest: Path, roots_file: Path, *, dry_run: bool) -> str | None:
    run_dir = run_dir.resolve()
    if not run_dir.is_dir():
        raise RefusedError(f'run directory {run_dir} not found')
    dest = check_dest(dest, cls, roots_file)
    target = dest / run_dir.name
    if target.exists():
        raise RefusedError(f'{target} already exists')
    files = list_files(run_dir)
    entries = [
        {
            'path': f.relative_to(run_dir).as_posix(),
            'size': f.stat().st_size,
            'sha256': sha256_of(f),
        }
        for f in files
    ]
    log.info('%s: %d files to %s (class %s)', run_dir.name, len(entries), target, cls)
    if dry_run:
        return None
    manifest = {
        'run_id': run_dir.name,
        'class': cls,
        'source_commit': source_commit(),
        'date': datetime.now(UTC).isoformat(timespec='seconds'),
        'files': entries,
    }
    for f in files:
        copy_file(f, target / f.relative_to(run_dir))
    manifest_path = target / MANIFEST
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    problems = verify_copy(target)
    if problems:
        raise RefusedError(f'read-back check failed, copy left for inspection: {problems[:5]}')
    return sha256_of(manifest_path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.split('\n\n')[0], formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument('run_dir', type=Path)
    ap.add_argument('--class', dest='cls', choices=['public', 'private'], required=True)
    ap.add_argument('--dest', type=Path, required=True, help='archive root (must be a mount point)')
    ap.add_argument(
        '--roots-file',
        type=Path,
        default=DEFAULT_ROOTS,
        help='local TOML with public and private roots',
    )
    ap.add_argument('--dry-run', action='store_true', help='run every check, write nothing')
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    try:
        digest = archive(args.run_dir, args.cls, args.dest, args.roots_file, dry_run=args.dry_run)
    except RefusedError as exc:
        log.error('refused: %s', exc)
        return 2
    if digest:
        log.info('archived; manifest SHA-256 %s', digest)
        sys.stdout.write(digest + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
