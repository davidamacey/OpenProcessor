"""L2 client: one pass is one fresh project ingested through the stack's own tag, then deleted.

The tag's own ``scripts/bench/run_baseline.py`` (plan 05 section 5.3: "each stack's own ingest route and its own
tag's suite") creates a project, ingests the manifest through ``POST /curation/projects/{slug}/ingest/batch`` and
writes a report. This wrapper runs it from the stack's worktree with ``--reps 1 --warmup 0``, reads
``ingest.images_per_s``, and DELETES the project afterwards, so every pass (the warm-up too) ingests into an empty
project and never measures the same-photo refresh or dedup path of a library that already holds the list (review
finding 10). ``raw`` carries the report's ingest block and the project slug.

    python -m scripts.research.bench3.clients.ingest --worktree <bench-x> --python <venv python> \\
        --api-url http://127.0.0.1:4803 --manifest list.json --path-map HOST=/bench-data/set \\
        --prefix b3a [--api-key KEY | $OP_API_KEY] -- <extra run_baseline.py arguments>

A project that could not be deleted is an error (the stack's volumes grow pass by pass, and an unequal database is
unequal work). Time until a search returns an ingested item is not measured here: the search route differs by tag.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx

from scripts.lib import api_auth
from scripts.research.bench3.clients import common


UNIT = 'images/s'
MAX_PREFIX = 21  # run_baseline slugs are '<prefix>-<10 digits>' and at most 32 characters


def baseline_command(args: argparse.Namespace, out: Path, extra: list[str]) -> list[str]:
    cmd = [
        args.python,
        'scripts/bench/run_baseline.py',
        str(args.manifest),
        '--api-url',
        args.api_url,
        '--slug-prefix',
        args.prefix,
        '--policy',
        'all',
        '--stages',
        'ingest',
        '--warmup',
        '0',
        '--reps',
        '1',
        '--out',
        str(out),
    ]
    for mapping in args.path_map:
        cmd += ['--path-map', mapping]
    return [*cmd, *extra]


def read_report(path: Path) -> tuple[float, str, dict[str, Any]]:
    """``(images_per_s, project slug, ingest block)`` of a run_baseline report; failed photos are an error."""
    report = json.loads(path.read_text())
    if report.get('failed_photos'):
        raise common.ClientError(f'{len(report["failed_photos"])} photos failed to ingest')
    ingest = report['ingest']
    value = ingest.get('images_per_s')
    if not isinstance(value, int | float) or value <= 0:
        raise common.ClientError(f'no usable images_per_s in the report: {value!r}')
    return float(value), str(report['config']['project']), ingest


def delete_project(client: httpx.Client, api_prefix: str, slug: str) -> None:
    done = client.delete(f'{api_prefix.rstrip("/")}/projects/{slug}')
    if done.status_code not in (200, 202, 204, 404):
        raise common.ClientError(f'deleting project {slug} answered {done.status_code}')


def main(argv: list[str] | None = None, transport: httpx.BaseTransport | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--worktree', type=Path, required=True)
    ap.add_argument('--python', required=True)
    ap.add_argument('--api-url', required=True)
    ap.add_argument('--api-prefix', default='/curation')
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--prefix', required=True)
    ap.add_argument('--path-map', action='append', default=[], metavar='HOST=CONTAINER')
    api_auth.add_api_key_argument(ap)
    ap.add_argument('--timeout-s', type=float, default=1800.0)
    ap.add_argument('rest', nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    if len(args.prefix) > MAX_PREFIX:
        print(f'ingest client: --prefix is at most {MAX_PREFIX} characters', file=sys.stderr)
        return 2
    extra = args.rest[1:] if args.rest[:1] == ['--'] else args.rest
    headers = api_auth.headers_for(args.api_url, args)
    child_env = {**os.environ, api_auth.ENV_KEY: api_auth.api_key(args).reveal()}
    with (
        tempfile.TemporaryDirectory(prefix='bench3-ingest-') as tmp,
        httpx.Client(
            base_url=args.api_url, headers=headers, timeout=60.0, transport=transport
        ) as client,
    ):
        out = Path(tmp) / 'report'
        slug = None
        try:
            done = common.run(
                baseline_command(args, out, extra),
                args.timeout_s,
                cwd=str(args.worktree),
                env=child_env,
            )
            if done.code != 0:
                raise common.ClientError(f'run_baseline exited {done.code}: {done.stderr[-500:]}')
            value, slug, ingest = read_report(out.with_suffix('.json'))
            delete_project(client, args.api_prefix, slug)
            common.emit(value, UNIT, {'ingest': ingest, 'project': slug, 'project_deleted': True})
        except common.ClientError as exc:
            print(f'ingest client: {exc}', file=sys.stderr)
            if slug:
                print(f'ingest client: project {slug} may remain: purge the stack', file=sys.stderr)
            return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
