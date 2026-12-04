"""R4: latency and VRAM of arms on T100, single stream at batch 1, after warm-up (run under the exclusive lock).

``--arms A,B,C@B`` times each arm in its own process (so the VRAM peak belongs to one arm). An entry
``NAME@BASE`` is arm NAME applied on BASE, as in ``run_arm.py``. Per photo: wall time of ``predict`` (image already
decoded), with the stage split of the detector, the text-line orientation model and the recogniser from the
stage wrappers of ``arms.py``. Peak VRAM is ``paddle.device.cuda.max_memory_allocated`` and ``..._reserved``,
and the process's own device memory from ``nvidia-smi`` (CUDA context included). Results go to
``results/timing.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import arms


WARMUP = 10


def process_mb() -> float:
    out = subprocess.run(  # nosec B603 B607  fixed argv, nvidia-smi from PATH
        ['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    for row in out.splitlines():
        pid, _, mem = row.partition(',')
        if pid.strip() == str(os.getpid()):
            return float(mem)
    return float('nan')


def time_one(spec: str, sets: Path, set_name: str) -> dict:
    import cv2
    import paddle

    name, _, base = spec.partition('@')
    params = arms.resolve(name, base or None)
    ocr = arms.build_pipeline(params)
    photos = sorted((sets / set_name / 'photos').iterdir())
    images = [cv2.imread(str(p)) for p in photos]
    for image in images[:WARMUP]:
        ocr.predict(image)
    for probe in ocr.probes.values():
        probe.reset()
    wall: list[float] = []
    stage = dict.fromkeys(ocr.probes, 0.0)
    for image in images:
        for probe in ocr.probes.values():
            probe.seconds = 0.0
        start = time.perf_counter()
        ocr.predict(image)
        paddle.device.cuda.synchronize()
        wall.append(time.perf_counter() - start)
        for key, probe in ocr.probes.items():
            stage[key] += probe.seconds
    wall.sort()
    n = len(wall)
    return {
        'spec': spec,
        'photos': n,
        'p50': statistics.median(wall),
        'p95': wall[int(0.95 * n) - 1],
        'mean': sum(wall) / n,
        'stage': {k: v / n for k, v in stage.items()},
        'vram_allocated_mb': paddle.device.cuda.max_memory_allocated() / 2**20,
        'vram_reserved_mb': paddle.device.cuda.max_memory_reserved() / 2**20,
        'vram_process_mb': process_mb(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arms', required=True)
    ap.add_argument('--sets', type=Path, required=True)
    ap.add_argument('--set', default='T100')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--single', action='store_true', help='internal: one arm in this process')
    args = ap.parse_args()
    if args.single:
        print('TIMING ' + json.dumps(time_one(args.arms, args.sets, args.set)))
        return
    timing_path = args.out / 'timing.json'
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    for spec in args.arms.split(','):
        proc = subprocess.run(  # nosec B603  fixed argv of this script, no shell
            [
                sys.executable,
                '-I',
                str(Path(__file__).resolve()),
                '--single',
                '--arms',
                spec,
                '--sets',
                str(args.sets),
                '--set',
                args.set,
                '--out',
                str(args.out),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        line = next((x for x in proc.stdout.splitlines() if x.startswith('TIMING ')), None)
        if line is None:
            raise SystemExit(f'{spec}: no timing\n{proc.stderr[-2000:]}')
        timing[spec] = json.loads(line[len('TIMING ') :])
        print(
            spec,
            {
                k: timing[spec][k]
                for k in ('p50', 'p95', 'mean', 'vram_allocated_mb', 'vram_process_mb')
            },
        )
        timing_path.write_text(json.dumps(timing, indent=1))


if __name__ == '__main__':
    main()
