"""The video speed passes of one install: `run_hold`'s hold loop over our pipeline alone.

    python -m scripts.research.bench3.video_hold --url 127.0.0.1:PORT --clips <dir>/clips.json --slots 1,6,16 \\
        --passes 3 --gpu 2 --compose-project <install> --out artifacts_local/reports/<run>/video

One row per slot count, each pass `clients/video.py` against the frame engine's video service, with the per-pass load,
clock-event counters, SM clock and foreign-process checks of `run_hold` (a void pass runs again). The difference to the
three-stack bed is who may hold the card: the containers of the install's own compose project. Writes `rows.jsonl` and
`video_summary_<hold id>.json` under `--out`, which must be a git-ignored `artifacts_local` folder. Exit 1 when a slot
count has no valid result. The clip list is the client's (`clips.json`, paths as the engine sees them); the set is
named after its folder and is private unless that name is on the public list (`rules.PUBLIC_SETS`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from scripts.bench.immich_compare import cmpkit
from scripts.research.bench3 import paths, run_hold
from scripts.research.bench3.clients.video import UNIT


STACK = 'C'  # our pipeline, as the three-stack bed names it
PRECISION = 'fp16'
MAX_RERUNS = run_hold.DEFAULT_MAX_RERUNS
PASS_TIMEOUT_S = 900.0


class InstallHost(run_hold.RealHost):
    """`run_hold.RealHost` on an install: its compose project's containers are the only ones that may use the card."""

    def __init__(self, gpu_index: int, project: str) -> None:
        super().__init__(gpu_index)
        self.project = project

    def foreign_gpu_processes(self, bus_id: str) -> list[str]:
        ids = cmpkit.project_container_ids(self.project)
        out = cmpkit.run(
            ['nvidia-smi', '--query-compute-apps=pid,used_memory,gpu_bus_id', '--format=csv,noheader,nounits']
        )  # fmt: skip
        return [
            f'pid {pid} ({mib} MiB)'
            for pid, mib in run_hold.parse_compute_apps(out, bus_id)
            if not cmpkit.pid_container(str(pid), ids)
        ]


def build_plan(
    *, url: str, clips: Path, slots: list[int], python: str, gpu_index: int, bus_id: str
) -> run_hold.Plan:
    """One row per slot count; the clip list's hash is in every row."""
    digest = hashlib.sha256(clips.read_bytes()).hexdigest()
    rows = [
        run_hold.RowSpec(
            row_id=f'video-{n}',
            kind='video',
            level='L4',
            unit=UNIT,
            commands={
                STACK: [
                    python,
                    '-m',
                    'scripts.research.bench3.clients.video',
                    '--url',
                    url,
                    '--clips',
                    str(clips),
                    '--slots',
                    str(n),
                ]
            },
            set_name=clips.resolve().parent.name,
            set_sha256_list=digest,
            precision={STACK: PRECISION},
            in_flight=n,
            batch=1,
            warmup_s=0.0,  # one warm-up run
            timeout_s=PASS_TIMEOUT_S,
        )
        for n in slots
    ]
    return run_hold.Plan(
        date=datetime.now(UTC).date().isoformat(),
        gpu_index=gpu_index,
        gpu_bus_id=bus_id,
        rows=rows,
    )


def run_passes(
    host: run_hold.Host, plan: run_hold.Plan, out: Path, *, passes: int, hold_id: str
) -> int:
    """Run every row's passes, write the summary; 0 when each row has a valid result, else 1."""
    out = paths.require_private_dir(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    with (out / 'rows.jsonl').open('a') as sink:
        for row in plan.rows:
            rows[row.row_id] = run_hold.run_row(
                host, plan, row, sink, hold_id, 1, MAX_RERUNS, passes=passes
            )
    summary = {'hold_id': hold_id, 'date': plan.date, 'gpu_index': plan.gpu_index, 'rows': rows}
    (out / f'video_summary_{hold_id}.json').write_text(json.dumps(summary, indent=2) + '\n')
    void = {
        row_id: row['stacks'][STACK]['void']
        for row_id, row in rows.items()
        if row['stacks'][STACK]['void']
    }
    for row_id, reason in void.items():
        print(f'video_hold: {row_id}: {reason}', file=sys.stderr)
    return 1 if void else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--url', required=True, help='host:port of the video service')
    ap.add_argument('--clips', type=Path, required=True)
    ap.add_argument('--slots', default='1,6,16', help='comma list of slot counts')
    ap.add_argument('--passes', type=int, default=3)
    ap.add_argument('--gpu', type=int, required=True, help='nvidia-smi index of the engine card')
    ap.add_argument(
        '--compose-project', required=True, help='the install whose engine holds the card'
    )
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)
    slots = [int(n) for n in args.slots.split(',') if n]
    if not slots or min(slots) < 1 or args.passes < 1:
        ap.error('--slots and --passes must be at least 1')
    host = InstallHost(args.gpu, args.compose_project)
    try:
        plan = build_plan(
            url=args.url,
            clips=args.clips,
            slots=slots,
            python=sys.executable,
            gpu_index=args.gpu,
            bus_id=host.gpu_bus_id(args.gpu),
        )
        hold_id = datetime.now(UTC).strftime('%m%d%H%M%S')
        return run_passes(host, plan, args.out, passes=args.passes, hold_id=hold_id)
    except (OSError, run_hold.PassFailedError, paths.NotPrivatePathError) as exc:
        print(f'video_hold: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
