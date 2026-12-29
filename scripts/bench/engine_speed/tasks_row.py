"""The parts of the several-tasks row (``tasks_row.sh``) that are not the load client.

    tasks_row.py preload --plan-file P --model M ...          the engine's start list: the plan's models, then M
    tasks_row.py calls --url U --model M ... --out C [--once | --stop-file F]
                                                              tensor calls on each model, one in flight each
    tasks_row.py table --rows R --label L --calls C --metrics F --models A,B --task-model M ... --out DIR
                                                              card memory per model and the rates of the row

``calls`` reads each model's input shape from the engine (``ModelConfig``) and sends zeros: it loads
the card beside the photo load, and its answers are not judged. ``--once`` is one call a model, so
that a model the engine cannot serve is found before the photo load; without it the calls go on until
``--stop-file`` exists. Each call is one line of ``--out``.

``table`` writes ``tasks_row.json`` and ``tasks_row.md``. It exits 1 and names the row when the photo
row has failed photos or none, a model holds no card memory, a tensor call failed, or a task model
had no call inside the row's measured window.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import gpu_memory_budget as gmb
from src.config.engine_client import engine_headers


if TYPE_CHECKING:
    from collections.abc import Callable


CALL_TIMEOUT_S = 120.0
CONFIG_TIMEOUT_S = 10.0
_MIB = 1024 * 1024


def preload(plan: dict[str, Any], task_models: list[str]) -> list[str]:
    """The models a plan's detector and pose branches name, then the task models."""
    branches = [plan.get('detector'), *plan.get('more_detectors', []), plan.get('pose')]
    return list(dict.fromkeys([*(b['model'] for b in branches if b), *task_models]))


class Recorder:
    """Writes one line a call as it ends; the lock keeps the threads' lines whole."""

    def __init__(self, path: Path) -> None:
        self._file = path.open('w', encoding='utf-8')
        self._lock = threading.Lock()
        self.failures: list[str] = []
        self.seen: set[str] = set()

    def record(self, model: str, started: float, error: str | None) -> None:
        line: dict[str, Any] = {
            'model': model,
            'end_unix_ms': int(1000 * time.time()),
            'ms': round(1000 * (time.monotonic() - started), 3),
            'ok': error is None,
        }
        if error is not None:
            line['error'] = error
        with self._lock:
            self.seen.add(model)
            if error is not None:
                self.failures.append(f'{model}: {error}')
            self._file.write(json.dumps(line) + '\n')
            self._file.flush()

    def close(self) -> None:
        self._file.close()


def call_model(
    url: str, model: str, batch: int, record: Recorder, done: Callable[[], bool]
) -> None:
    """Calls ``model`` until ``done`` says so (asked after each call). One failure ends the model."""
    import numpy as np
    import tritonclient.grpc as grpcclient
    from tritonclient.utils import InferenceServerException, triton_to_np_dtype

    client = grpcclient.InferenceServerClient(url=url)
    started = time.monotonic()
    try:
        config = client.get_model_config(
            model, as_json=True, client_timeout=CONFIG_TIMEOUT_S, headers=engine_headers()
        )
        inputs = []
        for tensor in config['config']['input']:
            datatype = tensor['data_type'].removeprefix('TYPE_')
            dims = [batch, *(int(d) for d in tensor['dims'])]
            if min(dims) < 1:
                msg = f'input {tensor["name"]} has no fixed shape: {dims}'
                raise ValueError(msg)
            item = grpcclient.InferInput(tensor['name'], dims, datatype)
            item.set_data_from_numpy(np.zeros(dims, dtype=triton_to_np_dtype(datatype)))
            inputs.append(item)
        outputs = [grpcclient.InferRequestedOutput(t['name']) for t in config['config']['output']]
        while True:
            started = time.monotonic()
            client.infer(
                model,
                inputs,
                outputs=outputs,
                client_timeout=CALL_TIMEOUT_S,
                headers=engine_headers(),
            )
            record.record(model, started, None)
            if done():
                return
    except (InferenceServerException, OSError, ValueError, KeyError) as exc:
        record.record(model, started, f'{type(exc).__name__}: {exc}')
    finally:
        client.close()


def calls(args: argparse.Namespace) -> int:
    end = time.monotonic() + args.max_seconds

    def done() -> bool:
        return bool(args.once or args.stop_file.exists() or time.monotonic() > end)

    if not args.once and args.stop_file is None:
        msg = 'calls needs --once or --stop-file'
        raise ValueError(msg)
    record = Recorder(args.out)
    threads = [
        threading.Thread(target=call_model, args=(args.url, model, args.batch, record, done))
        for model in args.model
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    record.close()
    # a thread that ended with anything else than a recorded call left its model out
    failures = record.failures + [
        f'{model}: no call was made' for model in args.model if model not in record.seen
    ]
    for failure in failures:
        sys.stderr.write(f'tensor call failed: {failure}\n')
    return 1 if failures else 0


def read_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_table(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    """The table of the row, and why it is no result (empty when it is one)."""
    rows = [row for row in read_lines(args.rows) if row['label'] == args.label]
    if not rows:
        msg = f'{args.rows} has no row {args.label}'
        raise ValueError(msg)
    row, why = rows[-1], []
    if row['failed'] or not row['photos']:
        why.append(f'{row["failed"]} failed photos, {row["photos"]} answered')
    samples = gmb.parse_metrics(args.metrics.read_text())
    held = {
        labels['model']: value
        for name, labels, value in samples
        if name == 'op_frame_engine_model_device_bytes'
    }
    device = {model: round(held.get(model, 0) / _MIB) for model in args.models.split(',')}
    why += [f'{model} holds no card memory' for model, mib in device.items() if not mib]
    made = read_lines(args.calls)
    why += [f'{c["model"]}: {c["error"]}' for c in made if not c['ok']]
    start, end = row['window_start_unix_ms'], row['window_end_unix_ms']
    seconds = (end - start) / 1000
    rates = {}
    for model in args.task_model:
        inside = [
            c['ms']
            for c in made
            if c['model'] == model and c['ok'] and start <= c['end_unix_ms'] <= end
        ]
        if not inside:
            why.append(f'{model} had no call inside the window')
        rates[model] = {
            'calls': len(inside),
            'per_s': round(len(inside) / seconds, 2) if seconds > 0 else 0.0,
            'p50_ms': statistics.median(inside) if inside else None,
        }
    table = {
        'label': args.label,
        'photos_per_s': row['photos_per_s'],
        'failed': row['failed'],
        'process_mib': args.process_mib,
        'device_mib': device,
        'calls': rates,
    }
    return table, why


def markdown(table: dict[str, Any]) -> str:
    lines = [
        '# Several tasks on one engine',
        '',
        (
            f'`{table["label"]}`: {table["photos_per_s"]:.1f} photos/s, {table["failed"]} failed, '
            f'with the tensor models called beside it. Engine process: {table["process_mib"]} MiB.'
        ),
        '',
        '| Model | Card MiB (leased) |',
        '|---|---|',
        *(f'| {model} | {mib} |' for model, mib in table['device_mib'].items()),
        '',
        '| Tensor model | Calls in the window | Calls/s | p50 ms |',
        '|---|---|---|---|',
        *(
            f'| {model} | {r["calls"]} | {r["per_s"]} | {r["p50_ms"]} |'
            for model, r in table['calls'].items()
        ),
    ]
    return '\n'.join(lines) + '\n'


def table_command(args: argparse.Namespace) -> int:
    if args.process_mib is None:
        smi = gmb.parse_smi(gmb._read_smi(args.gpu))
        args.process_mib = smi[gmb.engine_pid(args.container, smi)]
    table, why = build_table(args)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'tasks_row.json').write_text(json.dumps(table, indent=2) + '\n', encoding='utf-8')
    text = markdown(table)
    (args.out / 'tasks_row.md').write_text(text, encoding='utf-8')
    sys.stdout.write(text)
    if why:
        sys.stderr.write(f'row failed: {args.label}: {"; ".join(why)}\n')
        return 1
    return 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest='command', required=True)
    start = commands.add_parser('preload', help="the engine's start list")
    start.add_argument('--plan-file', type=Path, required=True)
    start.add_argument('--model', action='append', required=True)
    make = commands.add_parser('calls', help='tensor calls on each model')
    make.add_argument('--url', required=True, help="the engine's gRPC host:port")
    make.add_argument('--model', action='append', required=True)
    make.add_argument('--out', type=Path, required=True)
    make.add_argument('--batch', type=int, default=1)
    make.add_argument('--once', action='store_true')
    make.add_argument('--stop-file', type=Path)
    make.add_argument('--max-seconds', type=float, default=900.0)
    table = commands.add_parser('table', help='memory per model and the rates of the row')
    table.add_argument('--rows', type=Path, required=True, help="the load client's row file")
    table.add_argument('--label', required=True)
    table.add_argument('--calls', type=Path, required=True)
    table.add_argument('--metrics', type=Path, required=True, help='a /metrics snapshot')
    table.add_argument('--models', required=True, help='comma list: every model of the engine')
    table.add_argument('--task-model', action='append', required=True)
    who = table.add_mutually_exclusive_group(required=True)
    who.add_argument('--container', help='engine container: its card memory is read now')
    who.add_argument('--process-mib', type=int, help="the engine process's MiB, read before")
    table.add_argument('--gpu', help="nvidia-smi --id value of the engine's card")
    table.add_argument('--out', type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == 'preload':
            plan = json.loads(args.plan_file.read_text())
            sys.stdout.write(','.join(preload(plan, args.model)) + '\n')
            return 0
        return calls(args) if args.command == 'calls' else table_command(args)
    except (OSError, ValueError, KeyError) as exc:
        sys.stderr.write(f'tasks_row: {type(exc).__name__}: {exc}\n')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
