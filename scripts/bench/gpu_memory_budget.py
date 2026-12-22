"""Print the frame engine's GPU memory as one JSON row and check it against a budget.

    gpu_memory_budget.py --container NAME --metrics-url http://127.0.0.1:4613/metrics \\
        [--gpu UUID_OR_INDEX] [--profile-json PROFILE.json | --budget-mib N] \\
        [--forbid-models pe_text_encoder,mobileclip2_s2_text_encoder]

Reads three things: the engine's ``/metrics`` text, the engine process's host PID (the process of
``docker top NAME`` that holds memory on the card, or ``--pid``), and ``nvidia-smi --query-compute-apps=pid,used_memory
--format=csv,noheader,nounits [--id=GPU]``. The row holds the engine's own MiB, the card's MiB over all
processes, the other processes by PID, every unlabelled ``op_frame_engine_*`` gauge (the frame pool's
reserved and peak bytes among them), the ledger bytes by kind, the device bytes by model and the loaded
models with their executor.

Exit codes: 0 within budget; 2 unusable input (engine process not on the card, no budget in the profile,
no metrics); 3 own MiB over ``--budget-mib`` or ``vram_budget_mib`` of ``--profile-json``; 4 a ``--forbid-models`` model is loaded.
Over budget wins when both hold (3).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import httpx


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

EXIT_UNUSABLE: Final = 2
EXIT_OVER_BUDGET: Final = 3
EXIT_FORBIDDEN: Final = 4
_PREFIX: Final = 'op_frame_engine_'
_SAMPLE: Final = re.compile(r'^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{(.*)\})?\s+(\S+)\s*$')
_LABEL: Final = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="((?:[^"\\]|\\.)*)"')
_TIMEOUT_S: Final = 10


def parse_metrics(text: str) -> list[tuple[str, dict[str, str], float]]:
    """Samples of a Prometheus text exposition: name, labels, value."""
    out = []
    for line in text.splitlines():
        m = _SAMPLE.match(line)
        if m is None or line.startswith('#'):
            continue
        labels = dict(_LABEL.findall(m.group(2) or ''))
        out.append((m.group(1), labels, float(m.group(3))))
    return out


def parse_smi(text: str) -> dict[int, int]:
    """PID to MiB from ``--query-compute-apps=pid,used_memory --format=csv,noheader,nounits``."""
    rows = {}
    for line in text.splitlines():
        if line.strip():
            pid, mib = (part.strip() for part in line.split(','))
            rows[int(pid)] = int(mib)
    return rows


def build_row(
    samples: list[tuple[str, dict[str, str], float]], smi: dict[int, int], pid: int
) -> dict[str, Any]:
    """The row. Raises ``KeyError`` when ``pid`` holds no memory on the card."""
    if pid not in smi:
        raise KeyError(pid)
    gauges = {n: v for n, labels, v in samples if n.startswith(_PREFIX) and not labels}
    ledger = {
        labels['kind']: v
        for n, labels, v in samples
        if n == f'{_PREFIX}ledger_bytes' and 'kind' in labels
    }
    by_model = {
        labels['model']: v
        for n, labels, v in samples
        if n == f'{_PREFIX}model_device_bytes' and 'model' in labels
    }
    loaded = {
        labels['model']: labels.get('executor', '')
        for n, labels, v in samples
        if n == f'{_PREFIX}model_executor' and 'model' in labels and v > 0
    }
    return {
        'pid': pid,
        'own_mib': smi[pid],
        'card_mib': sum(smi.values()),
        'other_processes_mib': {str(p): mib for p, mib in smi.items() if p != pid},
        'gauges': gauges,
        'ledger_bytes': ledger,
        'model_device_bytes': by_model,
        'loaded_models': loaded,
    }


def _read_metrics(url: str) -> str:
    reply = httpx.get(url, timeout=_TIMEOUT_S)
    reply.raise_for_status()
    return reply.text


def _read_smi(gpu: str | None) -> str:
    cmd = ['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits']
    if gpu:
        cmd.append(f'--id={gpu}')
    return subprocess.run(  # nosec B603 B607  argv list, nvidia-smi from PATH
        cmd, check=True, capture_output=True, text=True, timeout=_TIMEOUT_S
    ).stdout


def _container_pids(name: str) -> list[int]:
    """Host PIDs of the container's processes. ``docker inspect``'s ``State.Pid`` is the init process of a
    container with ``init: true`` (the frame engine's), not the engine."""
    out = subprocess.run(  # nosec B603 B607  argv list, docker from PATH
        ['docker', 'top', name, '-eo', 'pid'],
        check=True,
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_S,
    ).stdout
    return [int(line) for line in out.split()[1:]]


def engine_pid(container: str, smi: dict[int, int]) -> int:
    """The one process of the container that holds memory on the card."""
    on_card = [pid for pid in _container_pids(container) if pid in smi]
    if len(on_card) != 1:
        raise ValueError(
            f'{len(on_card)} processes of {container} hold memory on the card, not one'
        )
    return on_card[0]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    who = p.add_mutually_exclusive_group(required=True)
    who.add_argument(
        '--container', help='engine container name (its host PID is read with docker top)'
    )
    who.add_argument('--pid', type=int, help='host PID of the engine process')
    p.add_argument('--metrics-url', required=True, help="the engine's /metrics URL")
    p.add_argument('--gpu', help='nvidia-smi --id value (index or UUID) of the engine card')
    bar = p.add_mutually_exclusive_group()
    bar.add_argument(
        '--profile-json', help='profile file whose vram_budget_mib is the bar for own MiB'
    )
    bar.add_argument('--budget-mib', type=int, help='the bar for own MiB')
    p.add_argument('--forbid-models', default='', help='comma list; exit 4 when one is loaded')
    return p


def main(
    argv: Sequence[str] | None = None,
    *,
    read_metrics: Callable[[str], str] = _read_metrics,
    read_smi: Callable[[str | None], str] = _read_smi,
) -> int:
    args = _parser().parse_args(argv)
    try:
        smi = parse_smi(read_smi(args.gpu))
        pid = args.pid if args.pid is not None else engine_pid(args.container, smi)
        row = build_row(parse_metrics(read_metrics(args.metrics_url)), smi, pid)
    except KeyError as e:
        print(f'engine process {e.args[0]} is not on the card in nvidia-smi', file=sys.stderr)
        return EXIT_UNUSABLE
    except (OSError, ValueError, subprocess.SubprocessError, httpx.HTTPError) as e:
        print(f'cannot read the engine memory: {e}', file=sys.stderr)
        return EXIT_UNUSABLE
    budget = args.budget_mib
    if args.profile_json:
        budget = json.loads(Path(args.profile_json).read_text(encoding='utf-8')).get(
            'vram_budget_mib'
        )
        if not isinstance(budget, int):
            print(f'{args.profile_json} has no vram_budget_mib', file=sys.stderr)
            return EXIT_UNUSABLE
    over = False
    if budget is not None:
        over = int(row['own_mib']) > budget
        row['budget_mib'] = budget
        row['over_budget'] = over
    forbidden = sorted(m for m in args.forbid_models.split(',') if m and m in row['loaded_models'])
    if args.forbid_models:
        row['forbidden_loaded'] = forbidden
    print(json.dumps(row, indent=2, sort_keys=True))
    if over:
        return EXIT_OVER_BUDGET
    return EXIT_FORBIDDEN if forbidden else 0


if __name__ == '__main__':
    sys.exit(main())
