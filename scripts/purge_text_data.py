#!/usr/bin/env python3
"""Report or remove every stored text line (recognised text) of every project.

The removal is one ``library_erasure`` job per project (subject ``text_all``: chunked, resumable; the
search copy of each photo that lost text is rebuilt in the same transaction; audited with counts
only); the queue's workers must be running. There is no API route, because the API has no
authentication.

    python -m scripts.purge_text_data --dry-run   # count, changes nothing
    python -m scripts.purge_text_data             # count, then refuses (nothing deleted)
    python -m scripts.purge_text_data --yes       # delete

Exit codes: 0 done (or dry run), 1 the purge failed or lines remained, 2 refused.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sqlalchemy.exc import SQLAlchemyError

from src.core.exceptions import RequestRejectedError
from src.db.engine import run_with_engine
from src.services.erasure.purge_jobs import PurgeFailedError, purge_text, stored_text_line_count
from src.services.projects.script_binding import bind_script_actor


WAIT_S = 3600.0


async def _run(args: argparse.Namespace) -> int:
    before = await stored_text_line_count()
    if args.dry_run or not args.yes:
        print(json.dumps({'lines': before}))
        if args.dry_run:
            return 0
        print('refusing: re-run with --yes to delete this', file=sys.stderr)
        return 2
    try:
        await purge_text(wait_s=args.wait)
    except (PurgeFailedError, RequestRejectedError, SQLAlchemyError) as exc:
        print(f'purge failed: {exc}', file=sys.stderr)
        return 1
    after = await stored_text_line_count()
    print(json.dumps({'before': before, 'after': after}))
    return 0 if after == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='print the count; change nothing')
    mode.add_argument('--yes', action='store_true', help='delete every line')
    parser.add_argument('--wait', type=float, default=WAIT_S, help='seconds to wait for the jobs')
    args = parser.parse_args(argv)
    bind_script_actor('purge text data')
    return asyncio.run(run_with_engine(_run(args), 'op-purge-text', one_shot=True))


if __name__ == '__main__':
    sys.exit(main())
