#!/usr/bin/env python3
"""Chapter 11 gate rows that need a live stack: backup, restore, crash, corruption, bracket, bucket, Apple (lane EK11).

    .venv/bin/python scripts/bench/backup_eval.py --compose-project op-ch11-gate --work <dir> \\
        --op-project <slug> --row roundtrip --target local --target s3 --walk-cmd '<label-and-train walk>' ...

``--walk-cmd`` runs once per target: ``{target}`` in it is the target's name and ``{n}`` a stamp of 7 characters
unique to this run and target, for the walk's project slug and work folder (a deleted project's slug is retired, a
work folder is not reused); the walk's own sub-project slugs add ``-combined``, so keep the slug short, for example
``--project acc-ch11-{target}-{n}``.

One command per row of ``chapters/11_backup.md`` section 5. Every bar is in ``bars.ROW_BARS``, written before
anything is scored (``--bars`` prints them). The stack runs under ``--compose-project`` only: the live project name
``openprocessor`` is refused, and so is a running project this kit did not start unless ``--claim`` says the gate
runbook started it for this run. The runbook also writes ``<work>/targets.json`` (how restic reaches each target
from inside ``backup-worker``, the three prepared bad targets and the full target's mount).

The report goes to ``--report-dir`` (default ``artifacts_local/reports/ch11_gate/<date>``): ``rows.jsonl`` and
``table.txt``. Exit codes: 0 every requested bar holds, 1 a bar missed, 3 too few to judge, 8 a precondition.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench._eval_api import EXIT_PRECONDITION, HttpApi, exit_code, refuse
from scripts.bench.backup_eval_rows import rows_apple, rows_crash, rows_repo, rows_restore
from scripts.bench.backup_eval_rows.bars import ROW_BARS, ROWS, failed_to_run, row_ran
from scripts.bench.backup_eval_rows.context import WALK_PROJECT_TEMPLATE, Ctx, GlobalApi, Options
from scripts.bench.backup_eval_rows.stack import Stack, StackError, read_targets
from scripts.lib import api_auth
from src.config.projects import PROJECT_SLUG_MAX_LEN


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

DEFAULT_API = 'http://localhost:4603'
DEFAULT_REPORT = Path('artifacts_local/reports/ch11_gate')
ROW_FUNCS: dict[str, Callable[[Ctx], list[dict[str, Any]]]] = {
    'roundtrip': rows_restore.row_roundtrip,
    'rollback': rows_restore.row_rollback,
    'undo': rows_restore.row_undo,
    'crash': rows_crash.row_crash,
    'xid': rows_crash.row_xid,
    'corruption': rows_repo.row_corruption,
    'targets': rows_repo.row_targets,
    'bracket': rows_repo.row_bracket,
    'bucket': rows_repo.row_bucket,
    'apple': rows_apple.row_apple,
}
NEEDS_STACK_UP = tuple(r for r in ROWS if r != 'roundtrip')
ROW_ERRORS = (StackError, httpx.HTTPError, RuntimeError, KeyError, ValueError)


def bars_text() -> str:
    lines = []
    for row in ROWS:
        lines.append(f'  row {row}:')
        for b in ROW_BARS[row]:
            kind = 'at most' if b.side == 'upper' else 'at least'
            lines.append(f'    {b.name}: {kind} {b.point:g} (judged on at least {b.min_photos})')
    return '\n'.join(lines)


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
        '--work', type=Path, help='the run folder: targets.json, marker, sample files'
    )
    parser.add_argument('--row', action='append', choices=[*ROWS, 'all'], default=None)
    parser.add_argument(
        '--target', action='append', default=[], help='a backup target name (repeatable)'
    )
    parser.add_argument(
        '--op-project', help='the OpenProcessor project slug the library rows act on'
    )
    parser.add_argument(
        '--api', default=DEFAULT_API, help='the front, where the probe and the routes go'
    )
    api_auth.add_api_key_argument(parser)
    parser.add_argument(
        '--install-dir',
        type=Path,
        default=_REPO_ROOT,
        help='holds docker-compose.yml and ./openprocessor',
    )
    parser.add_argument('--targets-file', type=Path, help='default <work>/targets.json')
    parser.add_argument(
        '--claim', action='store_true', help='the gate runbook started the project for this run'
    )
    parser.add_argument(
        '--walk-cmd',
        default='',
        help='the label-and-train walk command (roundtrip row), run once per target; {target} is the '
        "target's name and {n} a 7-character stamp unique to the run and the target (use it in the project "
        'slug and work folder: a deleted project slug is retired and a work folder is not reused; the slug '
        f'is at most {PROJECT_SLUG_MAX_LEN} characters, the walk adds -combined; for example '
        f'{WALK_PROJECT_TEMPLATE})',
    )
    parser.add_argument(
        '--workspace-project',
        help='rollback row: a workspace project to train in (a library project refuses training)',
    )
    parser.add_argument(
        '--train-gpu', default='0', help='CUDA_VISIBLE_DEVICES of the rollback row training run'
    )
    parser.add_argument(
        '--bucket-rm-cmd', default='', help='bucket row: delete one object, {key} is its key'
    )
    parser.add_argument(
        '--bucket-put-cmd',
        default='',
        help='bucket row: put the deleted object back, {key} is its key and {file} the original, a file under '
        '--work named by its SHA-256 (the key ends with it); the row verifies again after it',
    )
    parser.add_argument('--apple-data-root', type=Path, help='apple row: a folder of public JPEGs')
    parser.add_argument('--ingest-root', help='where the API reads --work from (default --work)')
    parser.add_argument('--report-dir', type=Path, help=f'default {DEFAULT_REPORT}/<date>')
    parser.add_argument('--bars', action='store_true', help='print every registered bar and stop')
    return parser


def chosen_rows(args: argparse.Namespace, parser: argparse.ArgumentParser) -> list[str]:
    wanted = set(ROWS) if 'all' in args.row else set(args.row)
    if 'undo' in wanted and 'rollback' not in wanted:
        parser.error('--row undo follows --row rollback in the same run: add --row rollback')
    return [r for r in ROWS if r in wanted]


def make_ctx(args: argparse.Namespace, stack: Stack) -> Ctx:
    targets_file = args.targets_file or args.work / 'targets.json'
    targets, rest = read_targets(targets_file)
    options = Options(
        walk_cmd=args.walk_cmd, train_gpu=args.train_gpu, bucket_rm_cmd=args.bucket_rm_cmd, bucket_put_cmd=args.bucket_put_cmd,
        apple_data_root=args.apple_data_root,
        extra={'ingest_root': args.ingest_root, 'full_mount': rest.get('full_mount')},
    )  # fmt: skip
    headers = api_auth.headers_for(args.api, args)
    return Ctx(
        stack=stack, api=GlobalApi(args.api, headers=headers),
        papi=HttpApi(args.api, args.op_project, headers=headers), base_url=args.api,
        wapi=HttpApi(args.api, args.workspace_project, headers=headers) if args.workspace_project else None,
        op_project=args.op_project, work=args.work, targets=targets, bad_targets=rest.get('bad_targets', {}),
        selected=list(args.target), options=options, headers=headers,
    )  # fmt: skip


def run_rows(
    ctx: Ctx,
    rows: Sequence[str],
    funcs: Mapping[str, Callable[[Ctx], list[dict[str, Any]]]] = ROW_FUNCS,
) -> list[dict[str, Any]]:
    """Each row in the canonical order; a row that raises a run error is one missed ``<row>_ran`` bar."""
    verdicts: list[dict[str, Any]] = []
    for row in rows:
        try:
            verdicts += [{**v, 'row': row} for v in funcs[row](ctx)]
            verdicts.append({**row_ran(row), 'row': row})
        except ROW_ERRORS as exc:
            verdicts += [
                {**v, 'row': row} for v in failed_to_run(row, f'{type(exc).__name__}: {exc}')
            ]
    return verdicts


def write_report(directory: Path, verdicts: list[dict[str, Any]]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'rows.jsonl').write_text(
        ''.join(json.dumps(v, sort_keys=True) + '\n' for v in verdicts)
    )
    (directory / 'table.txt').write_text('\n'.join(table_line(v) for v in verdicts) + '\n')


def table_line(v: dict[str, Any]) -> str:
    rate = 'n/a' if v.get('rate') is None else f'{v["rate"]:.4f}'
    where = f' [{v["target"]}]' if 'target' in v else ''
    return (
        f'{v["row"]:<11} {v["bar"]}{where}: {v["verdict"]} (k {v["k"]}, n {v["n"]}, rate {rate})'
        + (f' {v["reason"]}' if v.get('reason') else '')
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.bars:
        print(bars_text())
        return 0
    if not (args.compose_project and args.work and args.row and args.op_project):
        parser.error('scoring needs --compose-project, --work, --op-project and --row')
    rows = chosen_rows(args, parser)
    stack = Stack(args.compose_project, args.install_dir, args.work)
    stack.ensure_owned(args.claim)
    if set(rows) & set(NEEDS_STACK_UP) and not stack.containers():
        refuse(
            f'compose project {args.compose_project!r} has no containers: the gate runbook starts it first'
        )
    ctx = make_ctx(args, stack)
    verdicts = run_rows(ctx, rows)
    stamp = datetime.now(UTC).strftime('%Y-%m-%d')
    write_report(args.report_dir or DEFAULT_REPORT / stamp, verdicts)
    for v in verdicts:
        print(table_line(v))
    code = exit_code(verdicts)
    return (
        code
        if code
        else (EXIT_PRECONDITION if any(v['verdict'] == 'not_measured' for v in verdicts) else 0)
    )


if __name__ == '__main__':
    raise SystemExit(main())
