#!/usr/bin/env python3
"""Health of the combined ``api`` container of the home layout, and a one-line report per member.

The container runs several members under s6-overlay (``docker/app/s6-rc.d/``): the front, uvicorn, two
Celery workers, the beat and, with the curation tier, two stream workers. Docker keeps one health state
per container and never restarts an unhealthy one, so the ``HEALTHCHECK`` answers what the services that
depend on ``api`` need and nothing more:

* default: ``front`` and ``api-py`` are up under s6 and ``op-server health --path /`` succeeds, which asks
  the front and, through it, the Python API. A worker or the beat that is down does not make the container
  unhealthy (s6 restarts it by itself, and an AND of every member would only block ``docker compose up``);
* ``--members``: one line per member (its s6 state and uptime, ``off (tier)`` for a stream worker whose
  tier is not installed, the pool check of each Celery worker, the age of the beat's schedule file), for
  ``./openprocessor status``. It exits 1 when a member that should run is down or fails its check.

``/command`` is not on the image's ``PATH``, so s6 programs are called by their absolute path
(docs/design/v080_rust/07_deployment_layouts_plan.md sections 3.2 and 3.3). ``s6-svstat -o up,ready,updownfor``
prints three words: https://skarnet.org/software/s6/s6-svstat.html
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path


S6_SVSTAT = '/command/s6-svstat'
SERVICE_DIR = Path('/run/service')

# What the container's health means: the two members the dependents of `api` talk to.
REQUIRED = ('front', 'api-py')
# Every member in the order `./openprocessor status` prints them.
MEMBERS = ('front', 'api-py', 'worker', 'worker-fast', 'beat', 'curation-detection', 'curation-vlm')
# The members that run only when the curation tier is installed (OP_HOME_CURATION is non-empty).
TIER_MEMBERS = ('curation-detection', 'curation-vlm')
# The Celery workers whose pool is asked (`--hostname <member>@%h`, scripts/healthcheck/celery_pool_healthcheck.py).
CELERY_MEMBERS = ('worker', 'worker-fast')
TIER_ENV = 'OP_HOME_CURATION'

# The same file `jobs-beat` checks in the split layout: a beat that never wrote its schedule file, or wrote
# it more than this long ago, is not alive.
BEAT_DIR = Path('/run/beat')
BEAT_SCHEDULE_PATTERN = 'celerybeat-schedule*'
BEAT_MAX_AGE_S = 300

# Inside Docker's 10 s health timeout: the front's probe waits this long for the Python API through it.
FRONT_PROBE_TIMEOUT_S = 8
POOL_CHECK = Path(__file__).resolve().with_name('celery_pool_healthcheck.py')
# The pool check stops itself after 12 s (PROBE_DEADLINE_S there); this is its outer bound.
POOL_CHECK_TIMEOUT_S = 14
SVSTAT_TIMEOUT_S = 5

Runner = Callable[..., subprocess.CompletedProcess[str]]


@dataclass(frozen=True, slots=True)
class MemberState:
    """What ``s6-svstat -o up,ready,updownfor`` says about one member."""

    up: bool
    ready: bool
    seconds: int


class HealthcheckError(RuntimeError):
    """A probe could not be run or read: the container is not healthy."""


def _run(argv: Sequence[str], timeout: float, run: Runner) -> subprocess.CompletedProcess[str]:
    try:
        return run(argv, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        msg = f'{argv[0]}: {type(exc).__name__}: {exc}'
        raise HealthcheckError(msg) from exc


def member_state(member: str, run: Runner = subprocess.run) -> MemberState:
    """The s6 state of ``member``; raises :class:`HealthcheckError` when it cannot be read."""
    done = _run(
        [S6_SVSTAT, '-o', 'up,ready,updownfor', str(SERVICE_DIR / member)], SVSTAT_TIMEOUT_S, run
    )
    words = done.stdout.split()
    if done.returncode != 0 or len(words) != 3 or {words[0], words[1]} - {'true', 'false'}:
        msg = f'{member}: s6-svstat gave exit {done.returncode}, {done.stdout.strip()!r}, {done.stderr.strip()!r}'
        raise HealthcheckError(msg)
    try:
        seconds = int(words[2])
    except ValueError as exc:
        msg = f'{member}: s6-svstat gave an uptime that is not a number: {words[2]!r}'
        raise HealthcheckError(msg) from exc
    return MemberState(up=words[0] == 'true', ready=words[1] == 'true', seconds=seconds)


def front_answers(run: Runner = subprocess.run) -> tuple[bool, str]:
    """``op-server health --path /``: the front is up and the Python API answers through it."""
    done = _run(
        ['op-server', 'health', '--path', '/', '--timeout-s', str(FRONT_PROBE_TIMEOUT_S)],
        FRONT_PROBE_TIMEOUT_S + 1,
        run,
    )
    return done.returncode == 0, (done.stderr or done.stdout).strip()


def check(run: Runner = subprocess.run) -> tuple[bool, str]:
    """The container's health: ``front`` and ``api-py`` up and the front answering ``/``."""
    for member in REQUIRED:
        state = member_state(member, run)
        if not state.up:
            return False, f'{member} is down'
    answered, why = front_answers(run)
    return answered, '' if answered else f'the front did not answer /: {why}'


def tier_installed(environ: dict[str, str] | None = None) -> bool:
    """Whether the curation tier's stream workers run (``OP_HOME_CURATION`` is non-empty)."""
    return bool((os.environ if environ is None else environ).get(TIER_ENV, '').strip())


def pool_line(member: str, run: Runner = subprocess.run) -> tuple[bool, str]:
    """The Celery pool check of one worker, as its own probe reports it."""
    done = _run([sys.executable, str(POOL_CHECK), member], POOL_CHECK_TIMEOUT_S, run)
    text = (done.stdout or done.stderr).strip()
    return done.returncode == 0, f'pool {"ok" if done.returncode == 0 else "FAILED"}: {text}'


def beat_line(now: float | None = None) -> tuple[bool, str]:
    """The beat's schedule file age: fresh means the beat is ticking."""
    files = list(BEAT_DIR.glob(BEAT_SCHEDULE_PATTERN))
    if not files:
        return False, 'no schedule file yet'
    age = (time.time() if now is None else now) - max(f.stat().st_mtime for f in files)
    return age < BEAT_MAX_AGE_S, f'schedule file {age:.0f}s old'


def members_report(
    run: Runner = subprocess.run, environ: dict[str, str] | None = None
) -> tuple[bool, list[str]]:
    """``(all fine, one line per member)``. A member off by tier is fine."""
    tier_on = tier_installed(environ)
    fine = True
    lines: list[str] = []
    for member in MEMBERS:
        if member in TIER_MEMBERS and not tier_on:
            lines.append(f'{member}: off (tier)')
            continue
        try:
            state = member_state(member, run)
        except HealthcheckError as exc:
            fine = False
            lines.append(f'{member}: unknown ({exc})')
            continue
        if not state.up:
            fine = False
            lines.append(f'{member}: down')
            continue
        detail = [f'up {state.seconds}s']
        if member in REQUIRED and not state.ready:
            fine = False
            detail.append('not ready')
        extra: tuple[bool, str] | None = None
        if member in CELERY_MEMBERS:
            extra = pool_line(member, run)
        elif member == 'beat':
            extra = beat_line()
        if extra is not None:
            fine = fine and extra[0]
            detail.append(extra[1])
        lines.append(f'{member}: {", ".join(detail)}')
    return fine, lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n', maxsplit=1)[0])
    parser.add_argument(
        '--members',
        action='store_true',
        help='print one line per member instead of checking health',
    )
    args = parser.parse_args(argv)
    try:
        if args.members:
            fine, lines = members_report()
            sys.stdout.write('\n'.join(lines) + '\n')
            return 0 if fine else 1
        healthy, why = check()
    except HealthcheckError as exc:
        sys.stderr.write(f'{exc}\n')
        return 1
    if not healthy:
        sys.stderr.write(f'{why}\n')
    return 0 if healthy else 1


if __name__ == '__main__':
    sys.exit(main())
