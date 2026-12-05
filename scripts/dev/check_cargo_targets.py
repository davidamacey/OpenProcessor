#!/usr/bin/env python3
"""Report Rust build output that is in the wrong place. Reads only; never deletes.

Fails (exit 1, one line per finding) when:
  1. <git common dir>/native-target exists (build output inside .git);
  2. a folder <scratch>/<name> exists whose name is not the folder name of a worktree of the
     repository (an orphan left by a removed worktree). Plain files and --ignore names are skipped.
     --scratch defaults to `git config --get op.cargoScratch`; when unset, this check is skipped.
Warns (a failure only with --strict) when a worktree's native/target has not changed for more than
--max-idle-days (default 3).
Exit 2 on a usage error or when git fails (fail closed).

Cargo's own setting is CARGO_TARGET_DIR (https://doc.rust-lang.org/cargo/reference/environment-variables.html);
scripts/dev/native_cargo.sh sets it from op.cargoScratch.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


EXIT_FINDINGS = 1
EXIT_USAGE = 2
SECONDS_PER_DAY = 86400


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(  # nosec B603 B607  fixed argv list, no shell
        ['git', '-C', str(repo), *args],
        capture_output=True, text=True, timeout=30, check=False,
    )  # fmt: skip
    if done.returncode != 0:
        raise SystemExit(
            f'check_cargo_targets: git {" ".join(args)} failed in {repo}: {done.stderr.strip()}'
        )
    return done.stdout.strip()


def _worktrees(repo: Path) -> list[Path]:
    out = _git(repo, 'worktree', 'list', '--porcelain')
    return [
        Path(line.split(' ', 1)[1]) for line in out.splitlines() if line.startswith('worktree ')
    ]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--repo', type=Path, default=Path.cwd(), help='a checkout of the repository (default: cwd)'
    )
    parser.add_argument(
        '--scratch',
        type=Path,
        help='parent of the per-checkout build folders (default: git config op.cargoScratch)',
    )
    parser.add_argument(
        '--ignore',
        action='append',
        default=[],
        metavar='NAME',
        help='scratch folder name to skip (repeatable)',
    )
    parser.add_argument(
        '--max-idle-days',
        type=float,
        default=3.0,
        help='idle age that makes a worktree native/target a warning',
    )
    parser.add_argument(
        '--strict', action='store_true', help='count idle native/target warnings as failures'
    )
    return parser


def _scratch_from_config(repo: Path) -> Path | None:
    done = subprocess.run(  # nosec B603 B607  fixed argv list, no shell
        ['git', '-C', str(repo), 'config', '--get', 'op.cargoScratch'],
        capture_output=True, text=True, timeout=30, check=False,
    )  # fmt: skip
    value = done.stdout.strip()
    return Path(value) if done.returncode == 0 and value else None


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    repo: Path = args.repo
    if not repo.is_dir():
        print(f'check_cargo_targets: not a folder: {repo}', file=sys.stderr)
        return EXIT_USAGE
    try:
        common = Path(_git(repo, 'rev-parse', '--path-format=absolute', '--git-common-dir'))
        worktrees = _worktrees(repo)
    except SystemExit as exc:
        print(exc, file=sys.stderr)
        return EXIT_USAGE
    scratch: Path | None = args.scratch or _scratch_from_config(repo)

    findings: list[str] = []
    warnings: list[str] = []
    if (common / 'native-target').exists():
        findings.append(f'{common / "native-target"}: build output inside .git')
    if scratch is not None and scratch.is_dir():
        live = {tree.name for tree in worktrees}
        findings.extend(
            f'{entry}: no worktree of this repository has this folder name'
            for entry in sorted(scratch.iterdir())
            if entry.is_dir() and entry.name not in live and entry.name not in args.ignore
        )
    now = time.time()
    for tree in worktrees:
        target = tree / 'native' / 'target'
        if target.is_dir() and now - target.stat().st_mtime > args.max_idle_days * SECONDS_PER_DAY:
            warnings.append(f'warning: {target}: idle for more than {args.max_idle_days:g} days')

    for line in findings + warnings:
        print(line)
    return EXIT_FINDINGS if findings or (warnings and args.strict) else 0


if __name__ == '__main__':
    sys.exit(main())
