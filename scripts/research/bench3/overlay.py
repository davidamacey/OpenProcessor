"""The bed's compose overlay for one stack: what the stacks' own compose files cannot say (plan 05 section 5.2).

``up.sh overlay STACK`` writes the file this module renders and ``up.sh`` passes it as the last ``-f`` of every
compose call. It does three things, the same for every stack so the extra hop is equal:

* publishes the engine's gRPC on loopback (frame engine at ``base + 5``, a video engine at ``base + 6``): the
  clients run on the host and the stacks keep those ports on their internal network otherwise;
* mounts the datasets read-only at one container path (``/bench-data``) in every service that reads photos or videos;
* for stack A, replaces Triton's ``command`` so it loads only the models of the plan under test. Stack A's compose
  hard-codes 15 ``--load-model`` flags and has no ``OP_TRITON_PRELOAD``; B and C read their preload variable.

Compose merges ``ports`` and ``volumes`` lists by appending and replaces ``command`` as a whole (Compose
specification, "Merge and override": sequences are appended except ``command``, ``entrypoint`` and ``healthcheck.test``
which are replaced), so the A flag list below is the tag's own list minus the ``--load-model`` lines; a test compares
the two against the tag when it is present.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DATA_MOUNT = '/bench-data'
ENGINE_GRPC_OFFSET = 5
VIDEO_GRPC_OFFSET = 6

#: Services that read photo or video files, per stack: the dataset mount goes into each.
READERS: dict[str, tuple[str, ...]] = {
    'a': ('frame-engine', 'api', 'jobs-worker'),
    'b': ('frame-engine', 'api', 'api-py', 'jobs-worker', 'video-engine-0'),
    'c': ('frame-engine', 'api', 'api-py', 'jobs-worker'),
}

#: Triton's flags at the baseline tag (docker-compose.yml, service ``triton-server``) except ``--load-model``.
TRITON_A_FLAGS: tuple[str, ...] = (
    'tritonserver',
    '--model-store=/models',
    '--backend-config=default-max-batch-size=128',
    '--strict-model-config=false',
    '--grpc-keepalive-permit-without-calls=true',
    '--grpc-http2-min-recv-ping-interval-without-data=20000',
    '--model-control-mode=explicit',
    '--exit-on-error=false',
    '--strict-readiness=false',
    '--allow-client-shm=true',
    '--log-verbose=0',
    '--log-info=true',
)
_LOAD_AT = 7  # the load flags sit after --strict-readiness=false in the tag's list


def triton_a_command(models: list[str]) -> list[str]:
    """Stack A's Triton command: the tag's flags with one ``--load-model`` per model of the plan."""
    if not models or any(not m or '=' in m or ' ' in m for m in models):
        raise ValueError(f'bad model list: {models!r}')
    head = list(TRITON_A_FLAGS[: _LOAD_AT + 2])
    return [*head, *(f'--load-model={m}' for m in models), *TRITON_A_FLAGS[_LOAD_AT + 2 :]]


def _q(text: str) -> str:
    """A YAML scalar: JSON strings are valid YAML double-quoted scalars."""
    return json.dumps(text)


def render(stack: str, *, base_port: int, models: list[str], datasets_dir: Path) -> str:
    """The overlay text of ``stack`` ('a', 'b' or 'c')."""
    if stack not in READERS:
        raise ValueError(f'unknown stack {stack!r}')
    if not datasets_dir.is_absolute():
        raise ValueError(f'the datasets folder must be an absolute path, not {datasets_dir}')
    mount = f'{datasets_dir}:{DATA_MOUNT}:ro'
    lines = [
        '# Written by up.sh overlay: the three-stack bed (scripts/research/bench3/overlay.py). Do not edit.',
        'services:',
    ]
    for service in READERS[stack]:
        lines.append(f'  {service}:')
        if service == 'frame-engine':
            lines += [
                '    ports:',
                f'      - {_q(f"127.0.0.1:{base_port + ENGINE_GRPC_OFFSET}:8001")}',
            ]
        if service == 'video-engine-0':
            lines += [
                '    ports:',
                f'      - {_q(f"127.0.0.1:{base_port + VIDEO_GRPC_OFFSET}:50051")}',
            ]
        lines += ['    volumes:', f'      - {_q(mount)}']
    if stack == 'a':
        lines += ['  triton-server:', '    command:']
        lines += [f'      - {_q(word)}' for word in triton_a_command(models)]
    return '\n'.join(lines) + '\n'


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--stack', required=True, choices=sorted(READERS))
    ap.add_argument('--base-port', type=int, required=True)
    ap.add_argument(
        '--models', required=True, help='comma-separated model names of the plan under test'
    )
    ap.add_argument('--datasets-dir', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)
    text = render(
        args.stack,
        base_port=args.base_port,
        models=[m for m in args.models.split(',') if m],
        datasets_dir=args.datasets_dir,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
