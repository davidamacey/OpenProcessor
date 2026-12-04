#!/usr/bin/env python3
"""List, or repair, the photos that share one watched-folder file (legacy duplicates of an edited photo).

Before an edit made in place kept the same photo, saving over a file in a watched folder made a second photo at
the same path. A file whose key two photos hold is refused by ingest (``path_held_twice``) until one is left. This
keeps the oldest photo of each file, which holds what you did before the edit, removes the newer ones (their rows
and their generated files, never your file), and sends the file once through the ingest route so the kept photo is
refreshed from its current bytes.

  * A group that holds a copy made by combining projects is listed and left alone.
  * A group whose newer photos hold your decisions (a favourite, a title, a face you confirmed) is refused unless
    ``--include-claimed``: the decisions of a removed photo are removed with it.
  * Without ``--apply`` nothing is changed: the groups and what ``--apply`` would do are printed.

``--apply`` is the job ``library_path_repair`` (one at a time, never beside a source run); the queue's workers and
the API must be running. It runs from a checkout (``python -m scripts.curation.repair_same_path_photos``, in the ``api-py`` container in a
deployment).

    python -m scripts.curation.repair_same_path_photos --project SLUG                     # list, change nothing
    python -m scripts.curation.repair_same_path_photos --project SLUG --apply
    python -m scripts.curation.repair_same_path_photos --project SLUG --apply --include-claimed

Exit codes: 0 done (or listed), 1 the job failed or sent a file that was refused.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from sqlalchemy.exc import SQLAlchemyError

from src.core.exceptions import RequestRejectedError
from src.db.engine import run_with_engine
from src.db.session import async_session_factory, project_tx
from src.domain import job_states as js
from src.services.erasure.purge_jobs import PurgeFailedError, wait_for
from src.services.jobs.service import start_job
from src.services.library import path_repair
from src.services.projects.script_binding import add_project_argument, bind_script_project


if TYPE_CHECKING:
    import uuid
    from collections.abc import AsyncIterator

    from sqlalchemy.ext.asyncio import AsyncSession

REQUESTER = 'repair_same_path_cli'
WAIT_S = 7200.0
WHAT_APPLY_DOES: dict[path_repair.Action, str] = {
    path_repair.Action.REPAIR: 'would keep photo {keep} and remove {drop}',
    path_repair.Action.COMBINE_LEFT_ALONE: 'combine copies, left alone',
    path_repair.Action.CLAIMS_REFUSED: (
        'refused: a newer photo holds your decisions; --include-claimed removes them with it'
    ),
}


def describe(plan: path_repair.GroupPlan) -> list[str]:
    """The lines of one group: its key, each photo with its time and decisions, and what ``--apply`` does."""
    lines = [plan.group.storage_key]
    lines += [
        f'    photo {m.image_id}  stored {m.created_at:%Y-%m-%d %H:%M}  decisions {m.human_claims}'
        for m in plan.group.members
    ]
    named = {m.photo_key: m.image_id for m in plan.group.members}
    drop = ', '.join(named[k] for k in plan.drop)
    what = WHAT_APPLY_DOES[plan.action].format(keep=named[plan.keep], drop=drop)
    lines.append(f'    -> {what}')
    return lines


@asynccontextmanager
async def _session(project: uuid.UUID) -> AsyncIterator[AsyncSession]:
    async with async_session_factory()() as session, project_tx(session, project):
        yield session


async def _list(project: uuid.UUID, args: argparse.Namespace) -> int:
    counts = dict.fromkeys(path_repair.Action, 0)
    async for page in path_repair.survey_pages(
        lambda: _session(project), project, include_claimed=args.include_claimed
    ):
        for plan in page:
            counts[plan.action] += 1
            print('\n'.join(describe(plan)))
    print(json.dumps({a.value: n for a, n in counts.items()}))
    print(
        'nothing was changed; --apply does what each group says. The decisions of a removed photo are removed with it.'
    )
    return 0


async def _apply(project: uuid.UUID, args: argparse.Namespace) -> int:
    try:
        async with async_session_factory()() as session:
            started = await start_job(
                session,
                path_repair.JOB_KIND,
                project,
                params={'include_claimed': args.include_claimed},
                requested_by=REQUESTER,
            )
        deadline = asyncio.get_running_loop().time() + args.wait
        view = await wait_for(project, started.job.id, deadline)
    except (PurgeFailedError, RequestRejectedError, SQLAlchemyError) as exc:
        print(f'repair failed: {exc}', file=sys.stderr)
        return 1
    print(json.dumps({'status': view.status, 'job': view.result}))
    return 0 if view.status == js.COMPLETED else 1


async def _run(args: argparse.Namespace, project: uuid.UUID) -> int:
    return await (_apply if args.apply else _list)(project, args)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_project_argument(parser)
    parser.add_argument(
        '--apply', action='store_true', help='repair; without it nothing is changed'
    )
    parser.add_argument(
        '--include-claimed',
        action='store_true',
        help='also repair a group whose newer photos hold your decisions (they are removed with them)',
    )
    parser.add_argument('--wait', type=float, default=WAIT_S, help='seconds to wait for the job')
    args = parser.parse_args(argv)
    record = bind_script_project(args.project)
    if record.id is None:
        raise SystemExit(f"project '{args.project}' has no id; refusing to run against it")
    return asyncio.run(
        run_with_engine(_run(args, record.id), 'op-repair-same-path-photos', one_shot=True)
    )


if __name__ == '__main__':
    sys.exit(main())
