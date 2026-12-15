#!/usr/bin/env python3
"""``rebuild_states`` over a whole project, split over processes by key range (the gate's rebuild).

The seed and the rebuild part both refold the project. One process folds about 350 items a second, so at
1,000,000 items a rebuild is three quarters of an hour and at 10,000,000 it is hours. ``rebuild_states``
takes ``after_key`` and ``through_key`` (inclusive), so :func:`refold` cuts the project's item keys into
``CH2_REBUILD_PROCS`` ranges of equal item count and runs one child process per range (this file with
``--fold-range``); the children's outcomes are added. A photo that straddles two ranges is folded by both,
the photo lock serialises them and the second writes nothing. With one range the fold runs in this process.

Each child prints a progress line every ``PROGRESS_EVERY_CHUNKS`` chunks on stderr, labelled with its range,
and one JSON outcome on stdout. A child asks the kernel to end it when its parent does (the gate's
``timeout`` kills the parent), so no writer outlives a killed rebuild part.

Usage (internal, started by :func:`refold`):

    python scripts/validation/ch2_fold_ranges.py --fold-range <project uuid> <after key> <through key|-> <label>
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ch2_seed_rows as seed


PROCS_ENV: Final = 'CH2_REBUILD_PROCS'
PROCS_CAP: Final = 8
"""The default number of processes is the CPU count, at most this (the host is shared)."""
PROGRESS_EVERY_CHUNKS: Final = 50
"""One progress line per this many chunks of ``rebuild_states`` (``CHUNK_ITEMS`` items each)."""
CHUNK_ITEMS: Final = 1000
"""``src.services.record.rebuild.CHUNK_ITEMS``: a range smaller than a chunk is not worth a process."""
PR_SET_PDEATHSIG: Final = 1


# ---------------------------------------------------------------- pure helpers


def rebuild_procs(env: Mapping[str, str] | None = None, cpus: int | None = None) -> int:
    """``CH2_REBUILD_PROCS``, else the CPU count capped at :data:`PROCS_CAP`.

    Raises:
        seed.GateScriptError: the variable is not a positive integer.
    """
    env = os.environ if env is None else env
    raw = env.get(PROCS_ENV)
    if raw is None or not raw.strip():
        return max(1, min(cpus if cpus is not None else (os.cpu_count() or 1), PROCS_CAP))
    if not raw.strip().isdigit() or int(raw) < 1:
        raise seed.GateScriptError(f'{PROCS_ENV} must be a positive integer, not {raw!r}')
    return int(raw)


def processes_for(items: int, wanted: int) -> int:
    """At most ``wanted`` processes, and never more than there are chunks to fold."""
    return max(1, min(wanted, -(-items // CHUNK_ITEMS)))


def split_ranges(upper_bounds: Sequence[int]) -> list[tuple[int, int | None]]:
    """``(after_key, through_key)`` per range from the ascending inclusive upper bound of each group.

    The ranges are disjoint and cover every key above 0; the last has no upper bound.
    """
    ranges: list[tuple[int, int | None]] = []
    after = 0
    for bound in upper_bounds[:-1]:
        ranges.append((after, bound))
        after = bound
    ranges.append((after, None))
    return ranges


def combine(outcomes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The outcome of the whole walk from those of its ranges."""
    return {
        'rows_written': sum(o['rows_written'] for o in outcomes),
        'items_seen': sum(o['items_seen'] for o in outcomes),
        'last_key': max(o['last_key'] for o in outcomes),
        'finished': all(o['finished'] for o in outcomes),
    }


def progress_line(seen: int, total: int, written: int, now: datetime, label: str = '') -> str:
    return f'rebuild_states{label} {seen}/{total} items, {written} state rows written ({now:%H:%M:%S})\n'


class Progress:
    """``on_chunk`` of ``rebuild_states``: a line every ``every`` chunks, on stderr."""

    def __init__(
        self,
        total: int,
        every: int = PROGRESS_EVERY_CHUNKS,
        write: Callable[[str], object] = sys.stderr.write,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        label: str = '',
    ) -> None:
        self.total, self.every, self.write, self.clock, self.label = (
            total,
            every,
            write,
            clock,
            label,
        )
        self.chunks = 0

    async def __call__(self, outcome: Any) -> None:
        self.chunks += 1
        if self.chunks % self.every == 0:
            self.write(
                progress_line(
                    outcome.items_seen, self.total, outcome.rows_written, self.clock(), self.label
                )
            )


# ---------------------------------------------------------------- the fold of one range


async def fold_range(
    project: uuid.UUID, after: int, through: int | None, label: str = ''
) -> dict[str, Any]:
    """``rebuild_states`` over the keys in ``(after, through]``, in this process, with progress lines."""
    from sqlalchemy import text

    from src.services.record.context import fold_context
    from src.services.record.rebuild import rebuild_states

    async with seed.project_session(project) as session:
        context = await fold_context(session, project)
        total = (
            await session.execute(
                text(
                    'SELECT count(*) FROM items WHERE project_id = :project AND item_key > :after '
                    'AND (CAST(:through AS bigint) IS NULL OR item_key <= :through)'
                ),
                {'project': project, 'after': after, 'through': through},
            )
        ).scalar_one()
    outcome = await rebuild_states(
        lambda: seed.project_session(project),
        project,
        context,
        after_key=after,
        through_key=through,
        on_chunk=Progress(total, label=label),
    )
    sys.stderr.write(
        progress_line(outcome.items_seen, total, outcome.rows_written, datetime.now(UTC), label)
    )
    return {
        'rows_written': outcome.rows_written,
        'items_seen': outcome.items_seen,
        'last_key': outcome.last_key,
        'finished': outcome.finished,
    }


async def _item_count(project: uuid.UUID) -> int:
    from sqlalchemy import text

    async with seed.project_session(project) as session:
        return int(
            (
                await session.execute(
                    text('SELECT count(*) FROM items WHERE project_id = :project'),
                    {'project': project},
                )
            ).scalar_one()
        )


async def _bounds(project: uuid.UUID, procs: int) -> list[int]:
    """The inclusive upper item key of each of ``procs`` groups of equal size (one scan of the primary
    key; ``ntile`` is the window function that cuts it)."""
    from sqlalchemy import text

    async with seed.project_session(project) as session:
        rows = await session.execute(
            text(
                'SELECT max(item_key) FROM (SELECT item_key, ntile(:procs) OVER (ORDER BY item_key) AS part '
                'FROM items WHERE project_id = :project) cut GROUP BY part ORDER BY part'
            ),
            {'project': project, 'procs': procs},
        )
        return [r[0] for r in rows]


async def _run_child(
    project: uuid.UUID, after: int, through: int | None, label: str
) -> dict[str, Any]:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        str(Path(__file__).resolve()),
        '--fold-range',
        str(project),
        str(after),
        '-' if through is None else str(through),
        label,
        stdout=asyncio.subprocess.PIPE,
    )
    try:
        stdout, _ = await process.communicate()
    finally:
        if process.returncode is None:  # cancelled by a sibling's failure: no writer is left behind
            process.kill()
            await process.wait()
    if process.returncode != 0:
        raise seed.GateScriptError(
            f'the fold of keys above {after}{label} failed (exit {process.returncode})'
        )
    folded: dict[str, Any] = json.loads(stdout.decode().strip().splitlines()[-1])
    return folded


async def refold(project: uuid.UUID, procs: int | None = None) -> Any:
    """``rebuild_states`` over the whole project in ``procs`` key ranges (default :func:`rebuild_procs`);
    the combined :class:`~src.services.record.rebuild.RebuildOutcome`."""
    from src.services.record.rebuild import RebuildOutcome

    wanted = rebuild_procs() if procs is None else procs
    total = await _item_count(project)
    count = processes_for(total, wanted)
    ranges = split_ranges(await _bounds(project, count)) if count > 1 else [(0, None)]
    if len(ranges) == 1:
        done = await fold_range(project, 0, None)
    else:
        sys.stderr.write(f'rebuild_states in {len(ranges)} key ranges\n')
        async with asyncio.TaskGroup() as group:
            tasks = [
                group.create_task(_run_child(project, after, through, f'[{n}/{len(ranges)}]'))
                for n, (after, through) in enumerate(ranges, 1)
            ]
        done = combine([t.result() for t in tasks])
        sys.stderr.write(
            progress_line(done['items_seen'], total, done['rows_written'], datetime.now(UTC))
        )
    return RebuildOutcome(**done)


# ---------------------------------------------------------------- child entry


def _die_with_the_parent() -> None:
    """Ask Linux to send SIGTERM when the parent process ends (``prctl(PR_SET_PDEATHSIG)``)."""
    if sys.platform != 'linux':
        return
    import ctypes

    ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGTERM)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        '--fold-range',
        nargs=4,
        metavar=('PROJECT', 'AFTER', 'THROUGH', 'LABEL'),
        required=True,
        help='fold the item keys above AFTER up to THROUGH inclusive ("-": no bound) and print the outcome',
    )
    args = parser.parse_args(argv)
    project_arg, after, through, label = args.fold_range
    _die_with_the_parent()
    seed.bind_gate_actor('fold a key range of the gate rows')
    from src.db.engine import run_with_engine

    outcome = asyncio.run(
        run_with_engine(
            fold_range(
                uuid.UUID(project_arg), int(after), None if through == '-' else int(through), label
            ),
            'op-ch2-fold',
        )
    )
    sys.stdout.write(json.dumps(outcome) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
