#!/usr/bin/env python3
"""Profile the photo path (bench row M9): the real ``op-frame-engine`` under ``nsys profile``, ``op-fe-loadgen`` as client.

Runs nothing it was not told to: ``--dry-run`` prints the three command lines and exits. A real run starts the engine
under Nsight Systems, waits (bounded) for its gRPC port, sends the first ``--photos`` of ``--list`` at ``--in-flight``,
lets ``nsys`` stop at ``--duration``, then writes the ``nsys stats`` tables next to the report. Host binaries only: the
frame-engine image carries no ``nsys``. Take the host lock around the whole call (``oplock.sh exclusive``) and use the
timing card; this script does not take it.

    python scripts/bench/nsys_photo.py --engine-binary <op-frame-engine> --loadgen-binary <op-fe-loadgen> \\
        --plan-file plan.json --list photos.list --model-dir <models> --out-dir <dir> --gpu-index <card> --dry-run

Options follow the Nsight Systems user guide, "nsys profile" switches (--trace, --cuda-graph-trace, --sample,
--cpuctxsw, --duration, --force-overwrite, --output) and the "nsys stats" reports cuda_gpu_kern_sum, cuda_api_sum and
cuda_gpu_mem_time_sum: https://docs.nvidia.com/nsight-systems/UserGuide/index.html. CPU sampling is off (``--sample=none``;
the host's perf_event_paranoid refuses it) so the row reads host-to-device copies from the CUDA API and memory-time tables.
"""

from __future__ import annotations

import argparse
import itertools
import os
import shlex
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


STATS_REPORTS = 'cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum'
PORT_WAIT_S = 120.0
SLACK_S = 90


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--engine-binary', type=Path, required=True)
    ap.add_argument('--loadgen-binary', type=Path, required=True)
    ap.add_argument('--plan-file', type=Path, required=True)
    ap.add_argument('--list', type=Path, required=True, help='photo list, one path per line')
    ap.add_argument('--model-dir', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--photos', type=int, default=200)
    ap.add_argument('--in-flight', type=int, default=4)
    ap.add_argument('--duration', type=int, default=240, help='seconds nsys collects')
    ap.add_argument('--window-s', type=int, default=30)
    ap.add_argument('--warmup-s', type=int, default=5)
    ap.add_argument('--port', type=int, default=14700)
    ap.add_argument('--metrics-port', type=int, default=14701)
    ap.add_argument('--gpu-index', type=int, required=True, help='the card, by PCI bus order')
    ap.add_argument('--name', default='photo_full_200')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args(argv)
    if args.photos < 1 or args.in_flight < 1 or args.duration < 1:
        ap.error('--photos, --in-flight and --duration must be positive')
    if args.window_s + args.warmup_s >= args.duration:
        ap.error('--warmup-s plus --window-s must fit inside --duration')
    return args


@dataclass(frozen=True)
class Plan:
    env: dict[str, str]
    list_file: Path
    profile: list[str]
    loadgen: list[str]
    stats: list[str]


def build(args: argparse.Namespace) -> Plan:
    """The engine environment and the three argv lists (profile, loadgen, stats); pure, so the tests can read it."""
    report = args.out_dir / args.name
    list_file = args.out_dir / f'{args.name}.list'
    return Plan(
        env={
            'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
            'CUDA_VISIBLE_DEVICES': str(args.gpu_index),
            'OP_FRAME_ENGINE_MODEL_DIR': str(args.model_dir),
            'OP_FRAME_ENGINE_PORT': str(args.port),
            'OP_FRAME_ENGINE_METRICS_PORT': str(args.metrics_port),
        },
        list_file=list_file,
        profile=[
            'nsys', 'profile', '--trace=cuda,nvtx', '--cuda-graph-trace=node', '--sample=none',
            '--cpuctxsw=none', f'--duration={args.duration}', '--force-overwrite=true',
            '-o', str(report), str(args.engine_binary), '--pipeline', 'gpu',
        ],
        loadgen=[
            str(args.loadgen_binary), 'engine', '--url', f'127.0.0.1:{args.port}',
            '--list', str(list_file), '--plan-file', str(args.plan_file),
            '--in-flight', str(args.in_flight), '--window-s', str(args.window_s),
            '--warmup-s', str(args.warmup_s), '--no-stats', '--no-gpu',
        ],
        stats=['nsys', 'stats', '-r', STATS_REPORTS, f'{report}.nsys-rep'],
    )  # fmt: skip


def wait_for_port(port: int, deadline_s: float) -> None:
    end = time.monotonic() + deadline_s
    while time.monotonic() < end:
        with socket.socket() as s:
            s.settimeout(1.0)
            if s.connect_ex(('127.0.0.1', port)) == 0:
                return
        time.sleep(1.0)
    raise TimeoutError(f'engine port {port} did not open in {deadline_s:.0f} s')


def run(args: argparse.Namespace) -> int:
    plan = build(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with args.list.open() as src:
        first = list(itertools.islice((ln for ln in src if ln.strip()), args.photos))
    if len(first) < args.photos:
        print(f'{args.list} holds {len(first)} photos, need {args.photos}', file=sys.stderr)
        return 2
    plan.list_file.write_text(''.join(first))
    env = {**os.environ, **plan.env}
    engine = subprocess.Popen(plan.profile, env=env)  # nosec B603
    try:
        wait_for_port(args.port, PORT_WAIT_S)
        subprocess.run(plan.loadgen, check=True, timeout=args.duration + SLACK_S)  # nosec B603
    finally:
        try:
            engine.wait(timeout=args.duration + SLACK_S)
        except subprocess.TimeoutExpired:
            engine.terminate()
    subprocess.run(plan.stats, check=True, timeout=300)  # nosec B603
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        plan = build(args)
        for key in ('profile', 'loadgen', 'stats'):
            print(f'{key}: {shlex.join(getattr(plan, key))}')
        print('env: ' + ' '.join(f'{k}={v}' for k, v in plan.env.items()))
        return 0
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
