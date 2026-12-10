"""The evidence block of a hold plan, collected from the running bed (plan 05 section 5.4 step 7).

``collect`` asks the machine, never a person: GPU name, driver and CUDA from ``nvidia-smi``, the image digests of every
bed image from ``docker image inspect`` (``RepoDigests``; a locally built image has none and is recorded by its image
id), the commit of each stack's worktree, the SHA-256 of each stack's models manifest, and the tuning variables the
running containers really have (worker counts, in-flight limits, queue lanes, preload, transport), because each tag's
defaults differ and the paper states them. Everything goes through one ``run`` callable so a test feeds recorded
output; ``python -m scripts.research.bench3.evidence collect`` prints the JSON that goes into the plan.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path


Run = Callable[[list[str]], str]
_TUNING = re.compile(
    r'(WORKERS|IN_FLIGHT|LANES|CONCURRENCY|PRELOAD|PRECISION|BATCH|REGION_MIB|BUDGET|TRANSPORT)'
)
_CUDA = re.compile(r'CUDA Version\s*:\s*([0-9.]+)')


def _run(argv: list[str]) -> str:
    done = subprocess.run(  # nosec B603 B607  fixed argv list, no shell
        argv, capture_output=True, text=True, timeout=120, check=True
    )
    return done.stdout


def gpu_facts(run: Run, gpu_index: int) -> dict[str, str]:
    name, driver = [
        c.strip()
        for c in run(
            [
                'nvidia-smi',
                '-i',
                str(gpu_index),
                '--query-gpu=name,driver_version',
                '--format=csv,noheader',
            ]
        )
        .strip()
        .split(',')
    ]
    cuda = _CUDA.search(run(['nvidia-smi', '-i', str(gpu_index), '-q']))
    if not cuda:
        raise RuntimeError('nvidia-smi -q printed no CUDA Version')
    sm = run(
        ['nvidia-smi', '-i', str(gpu_index), '--query-gpu=compute_cap', '--format=csv,noheader']
    ).strip()
    return {'gpu_name': name, 'driver': driver, 'cuda': cuda.group(1), 'gpu_sm': sm}


def image_digest(run: Run, image: str) -> str:
    text = run(
        ['docker', 'image', 'inspect', '--format', '{{json .RepoDigests}}|{{.Id}}', image]
    ).strip()
    digests, _, image_id = text.partition('|')
    listed = json.loads(digests or '[]')
    return str(listed[0]) if listed else f'local:{image_id}'


def tuning(run: Run, project: str) -> dict[str, str]:
    """The tuning variables of the running containers of a compose project, ``container: NAME=value``."""
    names = run(
        [
            'docker',
            'ps',
            '--filter',
            f'label=com.docker.compose.project={project}',
            '--format',
            '{{.Names}}',
        ]
    ).split()
    found: dict[str, str] = {}
    for name in sorted(names):
        env = json.loads(run(['docker', 'inspect', '--format', '{{json .Config.Env}}', name]))
        for item in sorted(env):
            key = item.partition('=')[0]
            if _TUNING.search(key) and 'PASSWORD' not in key and 'KEY' not in key:
                found[f'{name}:{key}'] = item.partition('=')[2]
    return found


def collect(
    run: Run,
    *,
    gpu_index: int,
    images: dict[str, list[str]],
    worktrees: dict[str, Path],
    manifests: dict[str, Path],
) -> dict[str, object]:
    """The plan's ``evidence``: machine facts, per-stack image digests, commits, manifest hashes and tuning."""
    out: dict[str, object] = dict(gpu_facts(run, gpu_index))
    out['image_digests'] = {
        s: {i: image_digest(run, i) for i in imgs} for s, imgs in images.items()
    }
    out['commits'] = {
        s: run(['git', '-C', str(wt), 'rev-parse', 'HEAD']).strip() for s, wt in worktrees.items()
    }
    out['models_manifest_sha256'] = {
        s: hashlib.sha256(p.read_bytes()).hexdigest() for s, p in manifests.items()
    }
    out['tuning'] = {s: tuning(run, f'opbench-{s.lower()}') for s in images}
    return out


def _paths(items: list[str]) -> dict[str, Path]:
    return {k: Path(v) for k, _, v in (i.partition('=') for i in items)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--gpu-index', type=int, default=0)
    ap.add_argument(
        '--image', action='append', default=[], metavar='STACK=IMAGE', help='repeatable'
    )
    ap.add_argument('--worktree', action='append', default=[], metavar='STACK=DIR')
    ap.add_argument('--manifest', action='append', default=[], metavar='STACK=FILE')
    args = ap.parse_args(argv)
    images: dict[str, list[str]] = {}
    for item in args.image:
        stack, _, image = item.partition('=')
        images.setdefault(stack, []).append(image)
    doc = collect(
        _run,
        gpu_index=args.gpu_index,
        images=images,
        worktrees=_paths(args.worktree),
        manifests=_paths(args.manifest),
    )
    sys.stdout.write(json.dumps(doc, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
