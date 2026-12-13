#!/usr/bin/env python3
"""Report or remove every stored reading of plate text (plates and the like) of one project.

Counts, or removes, the readings of the boxes of the plate-text objects of the project (every item
of a library; in a workspace the items the active region profile marks, its ``parent_classes``, every
item when it names none): the
``box_texts`` rows, the folded text of ``box_state`` and the fragment copy, the text of ``box_text_set``
claims and of a drawn box's creation claim (the claims keep their ids) and the crop OCR lines; in a library also the plate readings of videos (the readings of still boxes and the
folded text of their boxes, which stay), the alerts of "is a vehicle following me" found by plate text and the known
vehicles. Copy text, the whole-photo lines, is not plate text and stays. The removal is the job ``plate_text_purge`` (chunked, resumable,
exclusive with a re-read or a vote, the region stage paused while it runs, audited with counts only);
the queue's workers must be running. It refuses unless the project's effective mode is ``off`` and, in a
workspace, an active region profile marks plate text. It runs through ``./openprocessor plate-text purge``;
there is no API route, because the API has no authentication.

    python -m scripts.purge_plate_text --project SLUG --dry-run   # counts, changes nothing
    python -m scripts.purge_plate_text --project SLUG             # counts, then refuses
    python -m scripts.purge_plate_text --project SLUG --yes       # remove

Exit codes: 0 done (or dry run), 1 the purge failed or something is left, 2 refused.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING


_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sqlalchemy.exc import SQLAlchemyError

from src.core.exceptions import RequestRejectedError
from src.db.engine import run_with_engine
from src.db.session import async_session_factory, project_tx
from src.domain import job_states as js
from src.services.curation.plate_text_mode import project_mode
from src.services.curation.plate_text_purge import (
    PlateTextNotMarkedError,
    count_project,
    purge_scope,
)
from src.services.erasure.purge_jobs import REQUESTER, PurgeFailedError, wait_for
from src.services.jobs.service import start_job
from src.services.projects.script_binding import add_project_argument, bind_script_project


if TYPE_CHECKING:
    import uuid

KIND = 'plate_text_purge'
WAIT_S = 3600.0


async def _counts(project: uuid.UUID) -> tuple[str, bool, dict[str, int]]:
    """``(effective mode, whether the project is marked as plate text, counts)``; a library always
    is; a workspace with no marking profile has counts over every item, which a purge would not
    touch."""
    async with async_session_factory()() as session, project_tx(session, project):
        mode = await project_mode(session, project)
        try:
            classes, marked = await purge_scope(session, project), True
        except PlateTextNotMarkedError:
            classes, marked = (), False
        return mode, marked, await count_project(session, project, classes)


async def _run(args: argparse.Namespace, project: uuid.UUID) -> int:
    mode, marked, before = await _counts(project)
    if args.dry_run or not args.yes:
        print(json.dumps({'mode': mode, 'marked': marked, 'counts': before}))
        if args.dry_run:
            return 0
        print('refusing: re-run with --yes to remove this', file=sys.stderr)
        return 2
    if mode != 'off':
        print(
            'refusing: the effective mode of plate text is not off; set the library to off '
            '(or OP_PLATE_TEXT_MAX_MODE=off and restart) first',
            file=sys.stderr,
        )
        return 2
    if not marked:
        print(
            'refusing: no active region profile marks plate text, so the workspace stores '
            'readings in off as well and the purge has no scope; mark the profile first',
            file=sys.stderr,
        )
        return 2
    try:
        async with async_session_factory()() as session:
            started = await start_job(session, KIND, project, requested_by=REQUESTER)
        deadline = asyncio.get_running_loop().time() + args.wait
        view = await wait_for(project, started.job.id, deadline)
        if view.status != js.COMPLETED:
            msg = f'job {view.id} ended {view.status}: {view.error_message or "no message"}'
            raise PurgeFailedError(msg)
        _mode, _marked, after = await _counts(project)
    except (PurgeFailedError, RequestRejectedError, SQLAlchemyError) as exc:
        print(f'purge failed: {exc}', file=sys.stderr)
        return 1
    print(json.dumps({'before': before, 'after': after, 'job': view.result}))
    return 0 if not any(after.values()) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_project_argument(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='print the counts; change nothing')
    mode.add_argument('--yes', action='store_true', help='remove every reading of the project')
    parser.add_argument('--wait', type=float, default=WAIT_S, help='seconds to wait for the job')
    args = parser.parse_args(argv)
    record = bind_script_project(args.project)
    if record.id is None:
        raise SystemExit(f"project '{args.project}' has no id; refusing to run against it")
    return asyncio.run(run_with_engine(_run(args, record.id), 'op-purge-plate-text', one_shot=True))


if __name__ == '__main__':
    sys.exit(main())
