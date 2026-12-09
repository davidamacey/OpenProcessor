"""Peak GPU memory of one process family while it runs: the video gate's VRAM row.

Samples ``nvidia-smi --query-compute-apps`` (per process, so another session's memory on the same card is not
counted) and keeps, per sample, the sum over the target's processes. The target is every process whose ``comm``
starts with ``--comm-prefix`` or, for a container, every process ``docker top`` lists for ``--docker NAME``.
Sampling starts when the target first appears and ends when it is gone, or at ``--timeout`` seconds.

    python -I gate_vram.py --gpu-uuid GPU-... --comm-prefix video_gate_devi --out vram.json --timeout 900
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from collections.abc import Sequence

SMI: Final = (
    'nvidia-smi',
    '--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
    '--format=csv,noheader,nounits',
)


def parse_apps(text: str, gpu_uuid: str) -> dict[int, int]:
    """``{pid: MiB}`` of the compute apps on one card from ``nvidia-smi`` CSV output."""
    out: dict[int, int] = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) == 3 and parts[0] == gpu_uuid and parts[1].isdigit() and parts[2].isdigit():
            out[int(parts[1])] = int(parts[2])
    return out


def pids_by_comm(prefix: str) -> set[int]:
    pids: set[int] = set()
    for d in Path('/proc').iterdir():
        if d.name.isdigit():
            try:
                if (d / 'comm').read_text().startswith(prefix):
                    pids.add(int(d.name))
            except OSError:
                continue
    return pids


def pids_of_container(name: str) -> set[int]:
    done = subprocess.run(  # nosec B603 B607  fixed argv, no shell; the container name is the operator's own
        ['docker', 'top', name, '-eo', 'pid'],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    return (
        {int(p) for p in done.stdout.split()[1:] if p.isdigit()} if done.returncode == 0 else set()
    )


def sample(gpu_uuid: str, pids: set[int]) -> int:
    done = subprocess.run(SMI, capture_output=True, text=True, check=False, timeout=30)  # nosec B603  fixed argv
    apps = parse_apps(done.stdout, gpu_uuid)
    return sum(mib for pid, mib in apps.items() if pid in pids)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--gpu-uuid', required=True)
    ap.add_argument('--comm-prefix')
    ap.add_argument('--docker')
    ap.add_argument('--interval', type=float, default=0.5)
    ap.add_argument('--timeout', type=float, default=900.0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    if bool(args.comm_prefix) == bool(args.docker):
        ap.error('give exactly one of --comm-prefix and --docker')
    started = time.monotonic()
    seen = False
    peak = 0
    samples = 0
    while time.monotonic() - started < args.timeout:
        pids = (
            pids_by_comm(args.comm_prefix) if args.comm_prefix else pids_of_container(args.docker)
        )
        if pids:
            seen = True
            peak = max(peak, sample(args.gpu_uuid, pids))
            samples += 1
        elif seen:
            break
        time.sleep(args.interval)
    Path(args.out).write_text(
        json.dumps({'peak_mib': peak, 'samples': samples, 'seen': seen}) + '\n'
    )
    sys.stdout.write(f'peak {peak} MiB over {samples} samples\n')
    return 0 if seen else 1


if __name__ == '__main__':
    raise SystemExit(main())
