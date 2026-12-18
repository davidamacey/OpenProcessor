#!/usr/bin/env python3
"""Chapter 13 gate rows that need a live stack: accounts, sign-in, isolation, keys, quotas, the locked folder (lane EK13).

    .venv/bin/python scripts/bench/accounts_eval.py --compose-project op-ch13-gate --work <dir> \\
        --app-url https://localhost:5184 --origin https://localhost:5184 --row anonymous --row isolation ...

One command per row of ``chapters/13_accounts.md`` section 5; each row writes ``<work>/<row>.json`` with
``bar``, ``measured`` and ``verdict`` (``pass``, ``fail`` or ``not_measured``), so nobody judges a row by eye.
The stack runs under ``--compose-project`` only (the live project name is refused). Secrets the kit issues
(passwords, keys) live in ``<work>/state/people.json`` (mode 0600) and never reach a row file, a log or the console.
Every bar is printed by ``--help`` and ``--bars``.

Order: ``bootstrap`` first (it makes the people every other row signs in as); ``limits`` last, because it
stops Valkey and starts it again before returning.

Exit codes: 0 every requested row passed, 1 a row failed, 8 a precondition is missing (a name the served contract
lacks, a flag a row needs, a row not measured).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import (
    _accounts_contract as contract,
    _accounts_dex as dex,
    _accounts_wire as wire,
)
from scripts.bench._accounts_bars import BARS, ROWS
from scripts.bench._accounts_ctx import TREE, Ctx, Options
from scripts.bench._accounts_rows import ROW_FUNCS
from scripts.bench._accounts_stack import Stack, StackError
from scripts.bench._eval_api import EXIT_BARS_MISSED, EXIT_PRECONDITION, refuse


if TYPE_CHECKING:
    from collections.abc import Sequence

CONTRACTS = Path('contracts/openapi')
ROW_ERRORS = (StackError, httpx.HTTPError, RuntimeError, KeyError, ValueError, OSError)


def bars_text() -> str:
    return '\n'.join(f'  {row}: {BARS[row]}' for row in ROWS)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog='The bars, written before anything is scored:\n' + bars_text(),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        '--compose-project', help='the compose project of the gate stack (never openprocessor)'
    )
    parser.add_argument(
        '--work', type=Path, help='the run folder: <row>.json files and state/people.json'
    )
    parser.add_argument('--row', action='append', choices=[*ROWS, 'all'], default=None)
    parser.add_argument(
        '--app-url',
        default='https://localhost:5184',
        help='the origin people use (Cropwright nginx)',
    )
    parser.add_argument(
        '--localhost-url',
        default='',
        help='sessions row: a plain-http loopback address of the app (default http://localhost:4603; on a '
        "gate stack the front's published port, http://localhost:<VERIFY_API_PORT>)",
    )
    parser.add_argument('--origin', help='the allowed Origin the kit sends (default --app-url)')
    parser.add_argument('--ca-file', type=Path, help="the gate's test certificate (PEM) to trust")
    parser.add_argument(
        '--insecure-test-cert', action='store_true', help='do not verify the gate test certificate'
    )
    parser.add_argument(
        '--install-dir',
        type=Path,
        default=_REPO_ROOT,
        help='holds docker-compose.yml and ./openprocessor: the checkout, or a folder the installer made',
    )
    parser.add_argument(
        '--py-service',
        default='api',
        help='the compose service of the Python API (two processes: --scale)',
    )
    parser.add_argument('--py-port', type=int, default=8000)
    parser.add_argument(
        '--setup-link',
        default='',
        help="the owner's setup link, if the installer's output is not at hand",
    )
    parser.add_argument(
        '--owner-email',
        default='',
        help='an owner who is already set up: the e-mail to sign in with',
    )
    parser.add_argument(
        '--owner-password-file',
        type=Path,
        help="an owner who is already set up: a file holding the owner's password",
    )
    parser.add_argument(
        '--a-library',
        action='append',
        default=[],
        metavar='SLUG=FOLDER',
        help="A's kit libraries (public sets)",
    )
    parser.add_argument(
        '--b-upload-folder', type=Path, help='the COCO 2017 validation images B uploads'
    )
    parser.add_argument(
        '--walk-cmd',
        default='',
        help='jobs row: the label-and-train walk, run with OP_API_KEY set to A',
    )
    parser.add_argument(
        '--quota-folder', type=Path, help='quota row: a folder under a source root the API reads'
    )
    parser.add_argument(
        '--argon-params',
        default='',
        help='passwords row: m=...,t=...,p=... as the library note records (default: the library profile)',
    )
    parser.add_argument(
        '--expiry-wait-s',
        type=float,
        default=960.0,
        help='locked row: the real wait for the 15-minute elevation to lapse',
    )
    parser.add_argument(
        '--dex-dir',
        type=Path,
        help='oidc row: the folder OP_TEST_DEX_DIR points at (holds config.yaml)',
    )
    parser.add_argument(
        '--print-dex-env',
        action='store_true',
        help='make the Dex users and print the export lines the overlay needs, then stop',
    )
    parser.add_argument(
        '--backup-cmd', default='', help='restore row: the backup tool of the backup chapter'
    )
    parser.add_argument(
        '--restore-cmd', default='', help='restore row: restores the point the backup made'
    )
    parser.add_argument(
        '--fresh-restore-cmd', default='', help='restore row: restores onto a fresh install'
    )
    parser.add_argument(
        '--pages',
        type=Path,
        help='headers row: one app path per line (default /, /login, /account)',
    )
    parser.add_argument(
        '--no-hsts',
        action='store_true',
        help='headers row: the certificate is the self-signed one, HSTS is off by design',
    )
    parser.add_argument(
        '--zap-exceptions',
        type=Path,
        help='zap row: JSON {plugin id: reason} written in the hand-over',
    )
    parser.add_argument(
        '--zap-target',
        default='',
        help="zap row: the app as the ZAP container reaches it (default --origin; on a gate stack the edge's "
        'port inside the network, https://<host>:8080)',
    )
    parser.add_argument(
        '--zap-network',
        default='',
        help="zap row: the stack's compose network (default <project>_verify_net)",
    )
    parser.add_argument(
        '--bind-read',
        action='append',
        default=[],
        metavar='NAME=FILE',
        help='bind_cost row: a captured read statement',
    )
    parser.add_argument(
        '--bulk-keep-json',
        type=Path,
        help='bind_cost row: {"new_rows_per_s", "old_rows_per_s"} of the 500-photo keep',
    )
    parser.add_argument(
        '--client-address',
        action='append',
        default=[],
        help='proxy_address row: a local source address (repeat)',
    )
    parser.add_argument(
        '--client-service',
        action='append',
        default=[],
        help='proxy_address row: a compose service whose container signs in to the edge by its public name '
        '(repeat; give services on two different Docker networks, e.g. api and probe-client of '
        'docker/test/compose.edge.yml). Preferred over --client-address',
    )
    parser.add_argument(
        '--client-url',
        default='',
        help='proxy_address row: the edge as those containers reach it (default https://<app host>:8080)',
    )
    parser.add_argument(
        '--log-service',
        action='append',
        default=[],
        help='audit row: a service whose log is searched (repeat)',
    )
    parser.add_argument('--bars', action='store_true', help='print every bar and stop')
    return parser


def preflight(specs: Sequence[dict[str, Any]]) -> list[str]:
    """Names of the kit's wire (route paths and body fields) that the served contract does not carry."""
    ops = {path for spec in specs for path in spec['paths']}
    bad = [
        f'route {p}'
        for p in (
            wire.LOGIN,
            wire.LOGOUT,
            wire.SESSION,
            wire.REAUTH,
            wire.ADMIN_USERS,
            wire.ADMIN_SOURCE_ROOTS,
            wire.USER_SOURCE_ROOTS,
        )
        if p not in ops
    ]
    merged: dict[str, Any] = {'components': {'schemas': {}}}
    for spec in specs:
        merged['components']['schemas'].update(spec.get('components', {}).get('schemas', {}))
    return bad + contract.missing_fields(merged, wire.REQUEST_FIELDS)


def parse_libraries(items: Sequence[str]) -> list[tuple[str, Path]]:
    out = []
    for item in items:
        slug, _, folder = item.partition('=')
        if not slug or not folder:
            refuse(f'--a-library {item!r} is not SLUG=FOLDER')
        out.append((slug, Path(folder)))
    return out


def make_ctx(args: argparse.Namespace, stack: Stack, specs: list[dict[str, Any]]) -> Ctx:
    verify: bool | str = not args.insecure_test_cert
    if args.ca_file:
        verify = str(args.ca_file)
    options = Options(
        install_dir=args.install_dir, app_url=args.app_url, origin=args.origin or args.app_url, verify=verify,
        py_service=args.py_service, py_port=args.py_port, setup_link=args.setup_link, owner_email=args.owner_email, owner_password_file=args.owner_password_file,
        a_libraries=parse_libraries(args.a_library), b_upload_folder=args.b_upload_folder,
        expiry_wait_s=args.expiry_wait_s,
        extra={'walk_cmd': args.walk_cmd, 'quota_folder': args.quota_folder, 'argon_params': args.argon_params, 'dex_dir': args.dex_dir, 'localhost_url': args.localhost_url,
            'backup_cmd': args.backup_cmd, 'restore_cmd': args.restore_cmd, 'fresh_restore_cmd': args.fresh_restore_cmd,
            'pages': args.pages.read_text().split() if args.pages else None, 'expect_hsts': not args.no_hsts,
            'zap_exceptions': args.zap_exceptions, 'zap_target': args.zap_target, 'zap_network': args.zap_network,
            'bind_reads': {n: Path(f) for n, _, f in (x.partition('=') for x in args.bind_read)} or None,
            'bulk_keep_json': args.bulk_keep_json, 'client_addresses': args.client_address or None, 'client_services': args.client_service, 'client_url': args.client_url,
            'log_services': tuple(args.log_service) or ('api', 'front', 'cropwright'),
        },
    )  # fmt: skip
    ctx = Ctx(stack, args.work, options, contract.all_operations(specs), specs)
    ctx.load()
    return ctx


def run_rows(ctx: Ctx, rows: Sequence[str]) -> list[dict[str, Any]]:
    """Each row in the canonical order, written to ``<work>/<row>.json``; a run error is a ``fail`` that says why."""
    results = []
    for row in rows:
        try:
            result = ROW_FUNCS[row](ctx)
        except ROW_ERRORS as exc:
            result = {
                'bar': BARS[row],
                'measured': {'error': f'{type(exc).__name__}: {exc}'[:500]},
                'verdict': 'fail',
            }
        result = {'row': row, **result}
        (ctx.work / f'{row}.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
        results.append(result)
    return results


def exit_code(results: Sequence[dict[str, Any]]) -> int:
    verdicts = {r['verdict'] for r in results}
    if 'fail' in verdicts:
        return EXIT_BARS_MISSED
    return EXIT_PRECONDITION if 'not_measured' in verdicts else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.bars:
        print(bars_text())
        return 0
    if args.print_dex_env:
        if not args.work:
            parser.error('--print-dex-env needs --work')
        print(dex.env_lines(dex.make_env(args.work)))
        return 0
    if not (args.compose_project and args.work and args.row):
        parser.error('scoring needs --compose-project, --work and --row')
    rows = [r for r in ROWS if r in (set(ROWS) if 'all' in args.row else set(args.row))]
    args.work.mkdir(parents=True, exist_ok=True)
    specs = contract.load_specs(TREE / CONTRACTS)
    missing = preflight(specs)
    if missing:
        refuse('the served contract lacks names the kit speaks: ' + ', '.join(missing))
    stack = Stack(args.compose_project, args.install_dir, args.work)
    results = run_rows(make_ctx(args, stack, specs), rows)
    for r in results:
        print(f'{r["row"]:<14} {r["verdict"]}')
    return exit_code(results)


if __name__ == '__main__':
    raise SystemExit(main())
