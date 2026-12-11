#!/usr/bin/env python3
"""Merge guard: one kernel writer per wave (plan 11 section 2.1).

Two lanes that both change the GPU kernels leave a text merge of generated files (PTX, cubins, hash
manifests, the embed module) that nobody trusts, so every area is rebuilt: 20 to 30 minutes, four
times in the 10-11 Dec waves. The rule keeps that from happening.

    scripts/codegen/check_kernel_writer.py --lane lane/NAME --integration int/v080 --kernel-lane NAME

The coordinator runs it before every ``git merge --no-ff lane/NAME`` into the integration branch (the
repo has no merge script, so this is the documented command). It exits 1 when the lane changed a kernel
path and either

1. the lane is not the wave's kernel lane (``--kernel-lane``, or ``OP_KERNEL_LANE`` in the environment;
   the name is taken from the wave's lane table, the one place it is written), or
2. a kernel path changed on the integration branch since the lane's merge base.

A lane that changes no kernel path always passes. On a failure the message says what to do: rebase the
lane onto the integration branch and rebuild the kernels there (``docker/kernel-builder/run.sh``), or
send the change to the kernel lane; never merge the generated files as text.

Kernel paths (``engine/kernels/`` holds the ``op-nn-kernels`` crate, its manifests and tolerances):
see :data:`KERNEL_PATHS`. Standard library only.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
GIT_TIMEOUT_S = 60

KERNEL_PATHS = re.compile(
    r'^engine/(?:'
    r'kernels/'
    r'|crates/gpu_kernels_ptx_[a-z0-9]+/'
    r'|crates/frame_engine_cubins/'
    r'|crates/frame_engine/kernels/'
    r'|crates/gpu_nn/src/kernels/embedded\.rs$'
    r')'
)


class GitError(RuntimeError):
    """A git call the check needs failed."""


def git(repo: Path, *args: str) -> str:
    try:
        done = subprocess.run(  # nosec B603 B607  fixed argv, no shell; git from PATH
            ['git', *args],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
            timeout=GIT_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        raise GitError(f'git {" ".join(args)} timed out') from exc
    if done.returncode != 0:
        raise GitError(f'git {" ".join(args)} failed: {done.stderr.strip()}')
    return done.stdout


def changed_kernel_paths(repo: Path, old: str, new: str) -> list[str]:
    out = git(repo, 'diff', '--name-only', '--no-ext-diff', '-z', old, new, '--')
    return sorted(p for p in out.split('\0') if p and KERNEL_PATHS.match(p))


def lane_short_name(branch: str) -> str:
    return branch.removeprefix('refs/heads/').removeprefix('lane/')


def check(repo: Path, lane: str, integration: str, kernel_lane: str | None) -> list[str]:
    """The reasons the merge must not go ahead; empty when it may."""
    base = git(repo, 'merge-base', integration, lane).strip()
    lane_paths = changed_kernel_paths(repo, base, lane)
    if not lane_paths:
        return []
    problems = []
    shown = ', '.join(lane_paths[:5]) + (
        f' and {len(lane_paths) - 5} more' if len(lane_paths) > 5 else ''
    )
    if kernel_lane is None or lane_short_name(lane) != lane_short_name(kernel_lane):
        named = (
            f'the kernel lane of this wave is {kernel_lane!r}'
            if kernel_lane
            else 'no kernel lane is named'
        )
        problems.append(
            f'{lane} changed kernel paths ({shown}) but {named}. Only the kernel lane may change kernels '
            f'(plan 11 section 2.1): drop the kernel change from this lane and ask the kernel lane for it.'
        )
    moved = changed_kernel_paths(repo, base, integration)
    if moved:
        shown_moved = ', '.join(moved[:5]) + (
            f' and {len(moved) - 5} more' if len(moved) > 5 else ''
        )
        problems.append(
            f'kernel paths changed on {integration} since the merge base of {lane} ({shown_moved}). '
            f'Do not text-merge generated files: rebase {lane} onto {integration}, rebuild the kernels there '
            f'(docker/kernel-builder/run.sh), commit the result, then merge.'
        )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='Fail a merge when a lane changed kernel paths and is not the wave kernel lane, or when the '
        'integration branch changed kernel paths since the lane forked (plan 11 section 2.1).',
    )
    parser.add_argument('--lane', required=True, help='the lane branch (lane/NAME)')
    parser.add_argument(
        '--integration', required=True, help='the integration branch it merges into'
    )
    parser.add_argument(
        '--kernel-lane',
        default=os.environ.get('OP_KERNEL_LANE') or None,
        help="the wave's kernel lane, from the wave's lane table (default: $OP_KERNEL_LANE; none means no lane may change kernels)",
    )
    parser.add_argument(
        '--repo-root', type=Path, default=REPO_ROOT, help='the repository (default: this checkout)'
    )
    args = parser.parse_args(argv)
    try:
        problems = check(args.repo_root, args.lane, args.integration, args.kernel_lane)
    except GitError as exc:
        print(f'check_kernel_writer: {exc}', file=sys.stderr)
        return 2
    for problem in problems:
        print(f'check_kernel_writer: {problem}', file=sys.stderr)
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
