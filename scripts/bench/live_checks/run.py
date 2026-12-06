"""The batched live checks of one install, run once against the live stack.

    nice -n 10 .venv/bin/python -m scripts.bench.live_checks.run \\
        --api http://127.0.0.1:5403 \\
        --api-key-file artifacts_local/deploy/op-combined/secrets_local/api_key \\
        --image-tag <repo:tag of the installed api image> \\
        --project <live project slug> --project-id <its uuid> \\
        --captions <captions_val2017.json> --out artifacts_local/live_checks

Postgres is read through the libpq environment of the stack's database (``PGHOST``, ``PGPORT``, ``PGUSER``,
``PGDATABASE``, ``PGPASSFILE``; no password on a command line). The runner never starts, stops or restarts a
stack and never writes to the live projects: ``dup_start`` creates and deletes its own throwaway project, and
every plan runs in a rolled-back transaction.

Rows (``--rows``, default all; each prints one JSON line then a summary, and is written to ``<out>/live_checks.jsonl``):

* ``db_top``      top 25 statements by total and by mean time from ``pg_stat_statements`` and their plans as
                  the application role (EXPLAIN ANALYZE with ``--params-file``, else GENERIC_PLAN); fail on a seq
                  scan above ``--seq-min-rows`` rows or a nested loop above ``--loops-max`` loops.
* ``vchord_live`` vchordrq index per vector table, search p50/p95 over ``--queries`` COCO captions, recall@10
                  against exact, probes in effect.
* ``gpu_video``   decoder/encoder and fallback reasons of recent video jobs (``--jobs``); with
                  ``--reanalyse-videos`` and ``--project`` one re-analyse under ``nvidia-smi dmon`` sampling.
* ``dup_start``   job start twice on a throwaway project: 409 job_busy, same key returns the same job, served
                  state running.
* ``about``       ``/curation/about``, ``/about/license``, ``/about/notices``; release and build date against
                  ``--image-tag``.

The soak window of ``db_top``: run ``... --reset`` first (resets ``pg_stat_statements`` and exits), run the
workload, then run the rows with ``--since-reset`` (prints the window start from
``pg_stat_statements_info.stats_reset``). Exit status 1 when any row fails.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Final

import httpx
import psycopg

from scripts.bench.live_checks import (
    rows_about,
    rows_db,
    rows_dup,
    rows_vchord,
    rows_video,
    verdict as v,
)
from scripts.bench.live_checks.ctx import Api, Ctx, pg_connect, read_api_key
from scripts.curation._project_worker_utils import curation_api_prefix
from scripts.lib import api_auth


ROW_ERRORS: Final = (
    psycopg.Error,
    httpx.HTTPError,
    OSError,
    RuntimeError,
    ValueError,
    KeyError,
    subprocess.SubprocessError,
)
ROWS: Final = {
    'db_top': rows_db.run,
    'vchord_live': rows_vchord.run,
    'gpu_video': rows_video.run,
    'dup_start': rows_dup.run,
    'about': rows_about.run,
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--api', default='http://127.0.0.1:5403')
    p.add_argument(
        '--api-key-file',
        type=Path,
        default=None,
        help='file holding the API key (never printed); else --api-key or $OP_API_KEY',
    )
    api_auth.add_api_key_argument(p)
    p.add_argument('--rows', nargs='+', choices=sorted(ROWS), default=list(ROWS))
    p.add_argument('--out', type=Path, default=Path('artifacts_local/live_checks'))
    p.add_argument(
        '--image-tag', default=None, help='the installed api image tag, for the about row'
    )
    p.add_argument(
        '--project', default=None, help='a live project slug (search timing, re-analyse)'
    )
    p.add_argument(
        '--project-id', default=None, help='its uuid; plans bind this scope (default: deployment)'
    )
    p.add_argument(
        '--reset',
        action='store_true',
        help='reset pg_stat_statements and exit (start of a soak window)',
    )
    p.add_argument(
        '--since-reset', action='store_true', help='db_top reports the window since the last reset'
    )
    p.add_argument(
        '--params-file',
        type=Path,
        default=None,
        help='JSON {queryid: [params]} for EXPLAIN ANALYZE',
    )
    p.add_argument('--seq-min-rows', type=int, default=10_000)
    p.add_argument('--loops-max', type=int, default=1000)
    p.add_argument(
        '--captions', type=Path, default=None, help='COCO captions json, or one caption per line'
    )
    p.add_argument('--queries', type=int, default=50)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--search-p95-ms', type=float, default=300.0)
    p.add_argument('--recall-bar', type=float, default=0.95)
    p.add_argument('--recall-sample', type=int, default=10)
    p.add_argument(
        '--min-index-rows',
        type=int,
        default=20_000,
        help='rows from which a table must have an index',
    )
    p.add_argument('--jobs', type=int, default=200, help='recent video jobs read by gpu_video')
    p.add_argument(
        '--reanalyse-videos', nargs='+', default=None, help='image ids of videos of --project'
    )
    p.add_argument('--gpus', default='0,2', help='GPUs sampled by nvidia-smi (never 1)')
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.reset:
        with pg_connect() as conn:
            rows_db.reset(conn)
        print('pg_stat_statements reset; run the workload, then the rows with --since-reset')
        return 0
    key = read_api_key(args.api_key_file) if args.api_key_file else api_auth.api_key(args)
    api = Api(args.api, key, curation_api_prefix())
    ctx = Ctx(args, api)
    args.out.mkdir(parents=True, exist_ok=True)
    results: list[v.Row] = []
    try:
        for name in args.rows:
            try:
                row = ROWS[name](ctx)
            except ROW_ERRORS as exc:  # a row that cannot run is a failed row, not a stopped batch
                row = v.Row(name, 'fail', 'the row runs', f'{type(exc).__name__}: {str(exc)[:200]}')
            results.append(row)
            print(row.json_line())
            print(f'[{row.verdict.upper():4}] {row.name}: {row.summary}', file=sys.stderr)
    finally:
        api.close()
    (args.out / 'live_checks.jsonl').write_text(
        '\n'.join(r.json_line() for r in results) + '\n', encoding='utf-8'
    )
    return 1 if any(r.verdict == 'fail' for r in results) else 0


if __name__ == '__main__':
    sys.exit(main())
