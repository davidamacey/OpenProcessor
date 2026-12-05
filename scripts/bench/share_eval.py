#!/usr/bin/env python3
"""Sharing evaluation of chapter 15: every live row of the chapter's gate through the front, as every principal.

The kit calls the routes by the names of ``chapters/15_lanes/INTERFACE.md`` section 11 as anonymous visitors, link
visitors of each option set, a viewer, a contributor, an editor, a group member, a partner, a person with no share,
the owner and a person of another library. It reads no database; ExifTool and Mailpit are reached through
``docker compose exec``. Public data only (``--data-root``: the folder that holds ``coco_bench_2000``, ``unsplash_geo_2k``, ``commons_faces``, ``openalpr_endtoend`` and ``video_testset_public``). Every bar is a constant written in
``_share_wire.py`` before any call, so nothing is tuned after the numbers are seen.

    # 0. the routes and fields the kit uses against the served contract (exit 8 and the names that differ)
    python -I scripts/bench/share_eval.py --check-routes

    # 1. the world: accounts, three public libraries, the planted privacy set, every share
    python -I scripts/bench/share_eval.py --prepare --base https://<front> --work <dir> \
        --owner-email <email> --owner-password-file <file> [--setup-link-file <file>] [--insecure] [--seed 0]

    # 2. rows (one JSON result per row in --work; exit 0 pass, 1 a bar missed, 3 too few, 8 a precondition)
    python -I scripts/bench/share_eval.py --row authz --row privacy --base ... --work <dir> \
        --compose-project <name> --compose-file docker/test/compose.yml --compose-file docker/test/compose.mailpit.yml

    # 3. the measurements of the chapter's section 6 (no bar)
    python -I scripts/bench/share_eval.py --timing --base ... --work <dir>

Rows: ``ROW_HELP`` below. The coordinator runs ``--prepare`` and every row at the gate on the live harness with the
Mailpit overlay (``docker compose -p <name> -f docker/test/compose.yml -f docker/test/compose.mailpit.yml up``).
Link keys, passwords and tokens are never printed: the world file in ``--work`` (mode 600) holds them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import (
    _share_contract as contract,
    _share_planted as planted,
    _share_prepare as prepare,
)
from scripts.bench._eval_api import EXIT_PRECONDITION, exit_code, refuse
from scripts.bench._share_http import Caller
from scripts.bench._share_rows import ROW_HELP, ROWS
from scripts.bench._share_run import Run
from scripts.bench._share_stack import Stack
from scripts.bench._share_timing import timing
from scripts.bench._share_wire import GROUPS_AT_ONCE, MAX_GROUPS_PER_PERSON


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='rows:\n' + '\n'.join(f'  {name:12} {text}' for name, text in ROW_HELP.items()),
    )
    ap.add_argument(
        '--prepare',
        action='store_true',
        help='make the accounts, libraries, planted set and shares',
    )
    ap.add_argument(
        '--check-routes', action='store_true', help="the kit's routes and fields against contracts/"
    )
    ap.add_argument(
        '--timing', action='store_true', help="the measurements of the chapter's section 6"
    )
    ap.add_argument(
        '--row',
        action='append',
        default=[],
        metavar='ROW',
        help='a row to run (repeatable) or "all"',
    )
    ap.add_argument(
        '--base', default='https://localhost', help='the front: the address a browser uses'
    )
    ap.add_argument(
        '--work', type=Path, help='the private scratch folder (world.json, manifest, results)'
    )
    ap.add_argument(
        '--insecure', action='store_true', help="accept the gate stack's self-signed certificate"
    )
    ap.add_argument('--data-root', type=Path, help='the public data sets (--prepare and --timing)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument(
        '--library-suffix',
        default='',
        help='appended to every library slug, so a run makes new libraries',
    )
    ap.add_argument('--owner-email')
    ap.add_argument('--owner-password-file', type=Path)
    ap.add_argument(
        '--setup-link-file',
        type=Path,
        help="the owner's setup link (first prepare on a fresh stack)",
    )
    ap.add_argument(
        '--compose-project',
        help='the harness project (ExifTool and Mailpit run in its api container)',
    )
    ap.add_argument('--compose-file', action='append', default=[])
    ap.add_argument('--job-key-file', type=Path, help="a job key (the matrix's key_job caller)")
    ap.add_argument(
        '--service-key-file', type=Path, help="a service key (the matrix's key_service caller)"
    )
    ap.add_argument(
        '--from-trusted-proxy',
        action='store_true',
        help='the kit runs from an address inside OP_TRUSTED_PROXIES',
    )
    ap.add_argument(
        '--stop-valkey',
        action='store_true',
        help='the ratelimit row stops and restarts Valkey (needs --compose-project)',
    )
    ap.add_argument('--email-state', choices=('normal', 'smtp_unset', 'url_not_https'), default='normal',
                    help="the stack's mail state: the two others expect no email at all")  # fmt: skip
    return ap


def _secret(path: Path | None) -> str | None:
    return path.read_text().strip() if path else None


def front_caller(args: argparse.Namespace) -> Caller:
    if not args.base.startswith('https://'):
        refuse(
            f'--base {args.base!r} is not an https address: the __Host- cookie is not sent over plain http'
        )
    return Caller('front', args.base, args.base.rstrip('/'), verify=not args.insecure)


def run_prepare(args: argparse.Namespace) -> int:
    if not (args.work and args.owner_email and args.owner_password_file):
        refuse('--prepare needs --work, --owner-email and --owner-password-file')
    world = prepare.run_prepare(
        front_caller(args), args.work, owner_email=args.owner_email, owner_password=_secret(args.owner_password_file) or '',
        setup_link=_secret(args.setup_link_file), seed=args.seed, data_root=args.data_root, library_suffix=args.library_suffix,
    )  # fmt: skip
    print(json.dumps({'prepared': True, 'accounts': sorted(world.accounts), 'projects': world.projects,
                      'links': sorted(world.links), 'manifest': planted.Manifest.from_json((args.work / 'manifest.json').read_text()).counts()}))  # fmt: skip
    return 0


def run_rows(args: argparse.Namespace) -> int:
    names = sorted(ROWS) if 'all' in args.row else args.row
    unknown = [n for n in names if n not in ROWS]
    if unknown or not args.work:
        refuse(
            f'unknown row {unknown}: choose from {sorted(ROWS)}'
            if unknown
            else '--row needs --work'
        )
    stack = Stack(args.compose_project, args.compose_file) if args.compose_project else None
    options = {'key_job': _secret(args.job_key_file), 'key_service': _secret(args.service_key_file),
               'from_trusted_proxy': args.from_trusted_proxy, 'stop_valkey': args.stop_valkey, 'email_state': args.email_state}  # fmt: skip
    run = Run.load(front_caller(args), args.work, stack, options)
    if {'authz', 'roles'} & set(names):
        held = run.groups_held()
        if held + GROUPS_AT_ONCE > MAX_GROUPS_PER_PERSON:
            refuse(
                f'the owner holds {held} groups and a person may hold {MAX_GROUPS_PER_PERSON}: the rows make up to '
                f'{GROUPS_AT_ONCE} more at once, so delete groups or use a fresh owner first'
            )
    rows: list[dict[str, Any]] = []
    for name in names:
        result = ROWS[name](run).as_json()
        run.dump(f'result_{name}', result)
        failed = [c['name'] for c in result['checks'] if not c['ok']]
        print(
            f'{name}: {result["verdict"]}'
            + (f' ({result["skipped"]})' if result['skipped'] else '')
            + (f' failed: {failed}' if failed else '')
        )
        rows.append(result)
    return exit_code(rows)


def run_timing(args: argparse.Namespace) -> int:
    if not args.work:
        refuse('--timing needs --work')
    run = Run.load(front_caller(args), args.work, None, {'data_root': args.data_root})
    print(json.dumps(timing(run)))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.check_routes:
        bad = contract.check()
        print(json.dumps({'differs': bad}))
        return EXIT_PRECONDITION if bad else 0
    if args.prepare:
        return run_prepare(args)
    if args.row:
        return run_rows(args)
    if args.timing:
        return run_timing(args)
    build_parser().error('give --prepare, --check-routes, --row or --timing')
    return 2


if __name__ == '__main__':
    sys.exit(main())
