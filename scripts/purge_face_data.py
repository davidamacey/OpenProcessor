#!/usr/bin/env python3
"""Report or remove every stored face record (#379).

Counts, or removes, every face, every person entity and every person name of every project. The
removal is one ``library_erasure`` job per project (subject ``faces_all``: chunked, resumable,
audited with counts only); the queue's workers must be running. It runs through
``./openprocessor faces purge``; there is no API route, because the API has no authentication.

    python -m scripts.purge_face_data --dry-run   # counts, changes nothing
    python -m scripts.purge_face_data             # counts, then refuses (nothing deleted)
    python -m scripts.purge_face_data --yes       # delete; requires OP_FACES_ENABLED=false

Exit codes: 0 done (or dry run), 1 the purge failed or left data behind, 2 refused.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sqlalchemy.exc import SQLAlchemyError

from src.config.faces import faces_enabled
from src.core.exceptions import RequestRejectedError
from src.db.engine import run_with_engine
from src.services.erasure.purge_jobs import PurgeFailedError, purge_faces
from src.services.face_privacy import stored_face_counts
from src.services.projects.script_binding import bind_script_actor


WAIT_S = 3600.0


async def _run(args: argparse.Namespace) -> int:
    before = await stored_face_counts()
    if args.dry_run or not args.yes:
        print(json.dumps(asdict(before)))
        if args.dry_run:
            return 0
        print('refusing: re-run with --yes to delete this', file=sys.stderr)
        return 2
    if faces_enabled():
        print(
            'refusing: set OP_FACES_ENABLED=false in .env and restart the api first, so '
            'nothing writes new face data while it is deleted',
            file=sys.stderr,
        )
        return 2
    try:
        done = await purge_faces(wait_s=args.wait)
    except (PurgeFailedError, RequestRejectedError, SQLAlchemyError) as exc:
        print(f'purge failed: {exc}', file=sys.stderr)
        return 1
    after = await stored_face_counts()
    print(json.dumps({'before': asdict(before), 'purged': done, 'after': asdict(after)}))
    return 0 if after.is_empty() else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='print the counts; change nothing')
    mode.add_argument('--yes', action='store_true', help='delete (requires OP_FACES_ENABLED=false)')
    parser.add_argument('--wait', type=float, default=WAIT_S, help='seconds to wait for the jobs')
    args = parser.parse_args(argv)
    bind_script_actor('purge face data')
    return asyncio.run(run_with_engine(_run(args), 'op-purge-faces', one_shot=True))


if __name__ == '__main__':
    sys.exit(main())
