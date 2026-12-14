#!/usr/bin/env python3
"""Chapter 2 acceptance step 5: several processes write the same objects under load (plan 15c section 4).

The parent starts ``--processes`` child processes (default 4: two API-like and two worker-like writers; each
has its own engine, as a server process has). Every child writes ``--ops`` human ``class_set`` claims through
``src.services.record.apply.apply`` (the one write path) to items drawn at random from the same
``--objects`` first items of the project, so the writers collide on the same rows and locks. Then the
parent checks:

  1. no lost claim: every claim a child was told it appended is in ``claims`` (and none twice);
  2. no state row differs from a fresh fold: ``apply`` with ``photo_scope`` over the touched items writes
     no state row;
  3. every ``_now`` view equals its ``GROUP BY``: ``rebuild_tallies`` corrects no key.

Nothing here times anything; the run is bounded by ``--ops`` and a child timeout. Exit 0 green, 1 a check
failed, 2 a usage error.

Usage: python scripts/validation/ch2_two_process_load.py --project <slug> [--processes 4] [--ops 200] [--objects 500]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import subprocess  # nosec B404  the children are this script, started with a list and no shell
import sys
import uuid
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final


if TYPE_CHECKING:
    from collections.abc import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ch2_seed_rows as seed


CHILD_TIMEOUT_S: Final = 1800
CHUNK: Final = 1000
ACTOR: Final = 'ch2-load'
BOX: Final = (0.1, 0.1, 0.5, 0.5)


def acked_missing(acked: Sequence[str], stored: Sequence[str]) -> tuple[list[str], list[str]]:
    """``(lost, duplicated)``: operations told as appended that are not stored, and stored more than once."""
    duplicated = sorted(op for op, n in Counter(stored).items() if n > 1)
    lost = sorted(set(acked) - set(stored))
    return lost, duplicated


def split_work(objects: Sequence[int], processes: int, seed_value: int) -> list[list[int]]:
    """The object order each process draws from: the same objects, a different shuffle per process."""
    return [
        random.Random(seed_value * 1000 + n).sample(list(objects), len(objects))
        for n in range(processes)
    ]


async def _write(project: uuid.UUID, order: list[int], ops: int, worker: int) -> list[str]:
    from src.domain.claim_kinds import ActorKind, ClaimKind, SubjectKind
    from src.domain.claim_payloads import ClassSet
    from src.domain.claims import ClaimDraft, Subject
    from src.domain.wire_ids import to_wire
    from src.services.record.apply import apply
    from src.services.record.context import fold_context

    async with seed.project_session(project) as session:
        context = await fold_context(session, project)
    from sqlalchemy import text

    async with seed.project_session(project) as session:
        rows = (
            await session.execute(
                text('SELECT item_key, photo_key, crop_id FROM items WHERE item_key = ANY(:k)'),
                {'k': order},
            )
        ).all()
    info = {r.item_key: (r.photo_key, to_wire(r.crop_id)) for r in rows}
    acked: list[str] = []
    for n in range(ops):
        key = order[n % len(order)]
        photo, crop = info[key]
        op = str(uuid.uuid4())
        klass = (worker + n) % seed.CLASS_COUNT
        draft = ClaimDraft(
            ActorKind.HUMAN, f'{ACTOR}-{worker}', op, ClaimKind.CLASS_SET,
            Subject(SubjectKind.ITEM, photo_key=photo, crop_id=crop, bbox=BOX, frame=1),
            ClassSet(
                class_name=seed.class_name(klass), class_id_hint=klass, label_source='human',
                via='single', labeler=f'{ACTOR}-{worker}',
            ),
        )  # fmt: skip
        async with seed.project_session(project) as session:
            outcome = await apply(
                session, project, claims=[draft], item_keys=[key], context=context
            )
        if outcome.appended:
            acked.append(op)
    return acked


def _child(slug: str, objects: int, ops: int, worker: int) -> int:
    from src.db.engine import run_with_engine

    with seed.connect_super() as sa:
        conn = seed.raw_of(sa)
        project = seed.project_id_of(conn, slug)
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT item_key FROM items WHERE project_id = %s ORDER BY item_key LIMIT %s',
                (project, objects),
            )
        ]
    order = split_work(keys, worker + 1, 1)[-1]
    acked = asyncio.run(
        run_with_engine(_write(project, order, ops, worker), f'op-ch2-load-{worker}')
    )
    sys.stdout.write(json.dumps({'acked': acked, 'touched': sorted(set(order[:ops]))}) + '\n')
    return 0


async def _fresh_fold(project: uuid.UUID, touched: list[int]) -> tuple[int, dict[int, int]]:
    from src.services.record.apply import apply
    from src.services.record.context import fold_context

    async with seed.project_session(project) as session:
        context = await fold_context(session, project)
    written = 0
    for start in range(0, len(touched), CHUNK):
        async with seed.project_session(project) as session:
            outcome = await apply(
                session,
                project,
                item_keys=touched[start : start + CHUNK],
                context=context,
                photo_scope=True,
            )
        written += outcome.state_rows_written
    return written, await seed.settle(project)


def _start_children(slug: str, processes: int, ops: int, objects: int) -> list[dict[str, Any]]:
    children = [
        subprocess.Popen(  # nosec B603  this script, a list, no shell
            [
                sys.executable,
                __file__,
                '--project',
                slug,
                '--ops',
                str(ops),
                '--objects',
                str(objects),
                '--processes',
                str(processes),
                '--worker',
                str(n),
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        for n in range(processes)
    ]
    reports = []
    for child in children:
        out, _ = child.communicate(timeout=CHILD_TIMEOUT_S)
        if child.returncode != 0:
            raise seed.GateScriptError(f'a writer process failed (exit {child.returncode})')
        reports.append(json.loads(out.strip().splitlines()[-1]))
    return reports


def _verify(slug: str, reports: list[dict[str, Any]]) -> bool:
    from src.db.engine import run_with_engine

    acked = [op for r in reports for op in r['acked']]
    touched = sorted({k for r in reports for k in r['touched']})
    with seed.connect_super() as sa:
        conn = seed.raw_of(sa)
        project = seed.project_id_of(conn, slug)
        stored = [
            str(r[0])
            for r in conn.execute(
                'SELECT op_id FROM claims WHERE project_id = %s AND actor LIKE %s',
                (project, f'{ACTOR}-%'),
            )
        ]
    lost, duplicated = acked_missing(acked, stored)
    written, corrected = asyncio.run(
        run_with_engine(_fresh_fold(project, touched), 'op-ch2-load-check')
    )
    checks = [
        (f'no lost claim ({len(acked)} appended)', not lost and not duplicated, f'lost={lost[:10]} duplicated={duplicated[:10]}'),
        ('no state row differs from a fresh fold', written == 0, f'{written} rows rewritten over {len(touched)} items'),
        ('every _now view equals its GROUP BY', not any(corrected.values()), f'corrected per kind: {corrected}'),
    ]  # fmt: skip
    for name, ok, detail in checks:
        sys.stdout.write(f'{"PASS" if ok else "FAIL"} {name}: {detail}\n')
    return all(ok for _, ok, _ in checks)


def main(argv: list[str] | None = None) -> int:
    parser = seed.project_parser(__doc__.split('\n\n')[0])
    parser.add_argument('--processes', type=int, default=4, help='writer processes')
    parser.add_argument('--ops', type=int, default=200, help='claims each process writes')
    parser.add_argument(
        '--objects', type=int, default=500, help='the shared objects (first items of the project)'
    )
    parser.add_argument('--worker', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        slug = seed.require_project(args.project)
        if min(args.processes, args.ops, args.objects) < 1:
            raise seed.GateScriptError('--processes, --ops and --objects must be at least 1')
        seed.bind_gate_actor('write claims to the gate project from several processes')
        if args.worker is not None:
            return _child(slug, args.objects, args.ops, args.worker)
        return (
            0 if _verify(slug, _start_children(slug, args.processes, args.ops, args.objects)) else 1
        )
    except seed.GateScriptError as exc:
        sys.stderr.write(f'error: {exc}\n')
        return 2


if __name__ == '__main__':
    sys.exit(main())
