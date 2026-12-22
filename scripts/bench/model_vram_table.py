"""Measure what each model holds on the card, on a running frame engine, and write the table.

    model_vram_table.py --container NAME --engine-url HOST:PORT --metrics-url URL --gpu N \\
        [--set MODEL,...] [--task-models MODEL,...] --out DIR

Through the engine's model control (``src/clients/engine_control.py``): every model is unloaded and the engine
process read (``unnamed``); each model is loaded alone, read and unloaded again; then the library ingest set
(``--set``) is loaded together, and each task model (``--task-models``) is added on top until the card is full
(one that fails for another reason is a row of its own).
A reading is the engine process's MiB (``nvidia-smi``), the ledger bytes by kind and the device bytes by model
(``/metrics``). The engine sets those gauges on its health tick (``OP_FRAME_ENGINE_HEALTH_SECONDS``), not at the
load, so a figure is taken only when two readings one tick apart agree. ``vram_table.json`` and
``vram_table.md`` are written into ``--out``.

The rule of the plan: the set fits when ``S + R <= F - 1536`` (``S`` the process with the set loaded, ``R`` the
reserve, ``F`` what the card has free before the engine starts).

Exit codes: 0 measured; 1 a model of ``--set`` was refused; 2 unusable input or an engine that cannot be asked.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol

import httpx


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.bench import gpu_memory_budget as gmb
from src.clients.engine_control import EngineControl, EngineControlError


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

EXIT_SET_REFUSED: Final = 1
EXIT_UNUSABLE: Final = 2
MARGIN_MIB: Final = 1536
#: A process that keeps more than this over its reading before the load did not give the memory back.
KEPT_MIB: Final = 64
_MIB: Final = 1024 * 1024
_UNLOAD_READS: Final = 40
_UNLOAD_READ_S: Final = 0.5
#: Longer than the engine's health tick (``OP_FRAME_ENGINE_HEALTH_SECONDS``, default 2 s): a reading this long
#: after a load or an unload holds gauges set after it.
TICK_S: Final = 2.5
_SETTLE_READS: Final = 24
#: The library ingest set (plan 32 section 4.7.2, M3) and what loads by task beside it.
LIBRARY_SET: Final = (
    'yolo26_small_trt,scrfd_10g_bnkps_uint8,arcface_w600k_r50_uint8,facemesh_v2,blendshape_v2,'
    'paddleocr_det_trt_uint8,paddleocr_rec_trt_uint8,pe_image_encoder,pe_text_encoder'
)
TASK_MODELS: Final = (
    'pe_crop_encoder,yolov11_small_trt_end2end,yolo26_small_pose,mobileclip2_s2_image_encoder,'
    'mobileclip2_s2_text_encoder,plate_detector,plate_reader'
)


class Control(Protocol):
    async def index(self) -> list[dict[str, str]]: ...
    async def load(self, name: str) -> None: ...
    async def unload(self, name: str) -> None: ...


class Meter:
    """One reading of the engine's memory, in MiB."""

    def __init__(
        self,
        pid: int,
        metrics_url: str,
        gpu: str | None,
        read_metrics: Callable[[str], str],
        read_smi: Callable[[str | None], str],
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._pid = pid
        self._url = metrics_url
        self._gpu = gpu
        self._read_metrics = read_metrics
        self._read_smi = read_smi
        self._sleep = sleep

    async def settled(self) -> dict[str, Any]:
        """The reading once two in a row, a health tick apart, agree; the first is a tick after the call."""
        last = None
        for _ in range(_SETTLE_READS):
            await self._sleep(TICK_S)
            now = self.read()
            if now == last:
                return now
            last = now
        raise ValueError(f'the engine memory still changes after {_SETTLE_READS * TICK_S:.0f} s')

    def read(self) -> dict[str, Any]:
        row = gmb.build_row(
            gmb.parse_metrics(self._read_metrics(self._url)),
            gmb.parse_smi(self._read_smi(self._gpu)),
            self._pid,
        )
        return {
            'mib': row['own_mib'],
            'weights_mib': round(row['ledger_bytes'].get('weights', 0) / _MIB),
            'working_mib': round(row['ledger_bytes'].get('workspace', 0) / _MIB),
            'device_mib': {m: round(v / _MIB) for m, v in row['model_device_bytes'].items()},
        }


async def _unload_all(control: Control) -> None:
    for row in await control.index():
        if row['state'] != 'UNAVAILABLE':
            await control.unload(row['name'])
    for _ in range(_UNLOAD_READS):
        busy = [r['name'] for r in await control.index() if r['state'] in ('READY', 'UNLOADING')]
        if not busy:
            return
        await asyncio.sleep(_UNLOAD_READ_S)
    raise EngineControlError(f'still loaded after the unload: {", ".join(busy)}', status='FAILED')


async def _try_load(control: Control, name: str) -> EngineControlError | None:
    """The engine's refusal or failed load, or ``None`` when the model serves; an unreachable engine raises."""
    try:
        await control.load(name)
    except EngineControlError as e:
        if not e.refused:
            await (
                control.index()
            )  # a load that failed inside an engine that still answers is a row of the table
        return e
    return None


async def _alone(
    control: Control, meter: Meter, name: str, before: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The model's row, and the reading after it, which is the next model's ``before``."""
    refusal = await _try_load(control, name)
    if refusal is not None:
        row = {'model': name, 'error': str(refusal), 'mib_before': before['mib']}
        return row, await meter.settled()
    loaded = await meter.settled()
    await control.unload(name)
    after = await meter.settled()
    kept = after['mib'] - before['mib']
    kept_ledger = sum(after[k] - before[k] for k in ('weights_mib', 'working_mib'))
    row = {
        'model': name,
        'weights_mib': loaded['weights_mib'] - before['weights_mib'],
        'working_mib': loaded['working_mib'] - before['working_mib'],
        'device_mib': loaded['device_mib'].get(name),
        'before_mib': before['mib'],
        'loaded_mib': loaded['mib'],
        'after_mib': after['mib'],
        'kept_mib': kept,
        'kept_ledger_mib': kept_ledger,
        'flagged': kept > KEPT_MIB or kept_ledger > 0,
    }
    return row, after


async def measure(
    control: Control,
    meter: Meter,
    library: list[str],
    tasks: list[str],
    *,
    card_mib: tuple[int, int],
    reserve_mib: int,
) -> dict[str, Any]:
    """The table. ``card_mib`` is the card's (total, used) read with the engine running."""
    await _unload_all(control)
    empty = await meter.settled()
    total, used = card_mib
    free = total - used + empty['mib']

    models = []
    reading = empty
    for name in dict.fromkeys([*library, *tasks]):
        row, reading = await _alone(control, meter, name, reading)
        models.append(row)

    refused = []
    for name in library:
        error = await _try_load(control, name)
        if error is not None:
            held = (await meter.settled())['mib']
            refused.append({'model': name, 'error': str(error), 'mib_before': held})
    together = await meter.settled()
    added: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    first_refusal = None
    held = together['mib']
    for name in tasks:
        error = await _try_load(control, name)
        if error is None:
            added.append({'model': name, **(await meter.settled())})
            held = added[-1]['mib']
            continue
        answer = {'model': name, 'error': str(error), 'mib_before': held}
        if error.card_full:
            first_refusal = answer
            break
        failed.append(answer)
    await _unload_all(control)

    return {
        'free_mib': free,
        'reserve_mib': reserve_mib,
        'unnamed_mib': empty['mib'],
        'models': models,
        'set': {
            'models': library,
            'before_mib': reading['mib'],
            **together,
            'refused': refused,
            'fits_rule': not refused and together['mib'] + reserve_mib <= free - MARGIN_MIB,
        },
        'task_models': added,
        'task_models_failed': failed,
        'first_refusal': first_refusal,
    }


def markdown(table: dict[str, Any]) -> str:
    group = table['set']
    lines = [
        '# Model GPU memory (MiB)',
        '',
        (
            f'Free before the engine starts (F): {table["free_mib"]}. '
            f'Reserve (R): {table["reserve_mib"]}. '
            f'Engine with nothing loaded (U): {table["unnamed_mib"]}.'
        ),
        '',
        '| Model | Weights | Working | Device bytes | Process alone | After unload | Kept |',
        '|---|---|---|---|---|---|---|',
    ]
    for m in table['models']:
        if 'error' in m:
            lines.append(f'| {m["model"]} | refused: {m["error"]} | | | | | |')
            continue
        kept = f'**{m["kept_mib"]}**' if m['flagged'] else str(m['kept_mib'])
        lines.append(
            f'| {m["model"]} | {m["weights_mib"]} | {m["working_mib"]} | {m["device_mib"]} '
            f'| {m["loaded_mib"]} | {m["after_mib"]} | {kept} |'
        )
    lines += [
        '',
        (
            f'Library ingest set together (S): {group["mib"]} (weights {group["weights_mib"]}, '
            f'working {group["working_mib"]}; the process held {group["before_mib"]} before it). S + R <= F - {MARGIN_MIB}: '
            f'{"yes" if group["fits_rule"] else "NO"}.'
        ),
    ]
    lines += [f'Refused in the set: {r["model"]}: {r["error"]}' for r in group['refused']]
    lines += ['', '| Task model added | Process |', '|---|---|']
    lines += [f'| {t["model"]} | {t["mib"]} |' for t in table['task_models']]
    lines += [f'| {f["model"]} | failed: {f["error"]} |' for f in table['task_models_failed']]
    refusal = table['first_refusal']
    if refusal:
        lines += [
            '',
            f'First refusal: {refusal["model"]} at {refusal["mib_before"]} MiB: {refusal["error"]}',
        ]
    return '\n'.join(lines) + '\n'


def _read_card(gpu: str | None) -> str:
    cmd = ['nvidia-smi', '--query-gpu=memory.total,memory.used', '--format=csv,noheader,nounits']
    if gpu:
        cmd.append(f'--id={gpu}')
    return subprocess.run(  # nosec B603 B607  argv list, nvidia-smi from PATH
        cmd, check=True, capture_output=True, text=True, timeout=10
    ).stdout


def _names(text: str) -> list[str]:
    return [n for n in text.split(',') if n]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    who = p.add_mutually_exclusive_group(required=True)
    who.add_argument('--container', help='engine container name or id')
    who.add_argument('--pid', type=int, help='host PID of the engine process')
    p.add_argument('--engine-url', help="the engine's gRPC host:port (default OP_FRAME_ENGINE_URL)")
    p.add_argument('--metrics-url', required=True, help="the engine's /metrics URL")
    p.add_argument('--gpu', help='nvidia-smi --id value of the engine card')
    p.add_argument('--set', default=LIBRARY_SET, type=_names, help='the library ingest set')
    p.add_argument(
        '--task-models', default=TASK_MODELS, type=_names, help='models added on top of the set'
    )
    p.add_argument('--reserve-mib', type=int, default=1024, help="the engine's VRAM reserve")
    p.add_argument('--out', required=True, type=Path, help='folder of vram_table.json and .md')
    return p


def main(
    argv: Sequence[str] | None = None,
    *,
    control: Control | None = None,
    read_metrics: Callable[[str], str] = gmb._read_metrics,
    read_smi: Callable[[str | None], str] = gmb._read_smi,
    read_card: Callable[[str | None], str] = _read_card,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> int:
    args = _parser().parse_args(argv)
    try:
        pid = args.pid
        if pid is None:
            pid = gmb.engine_pid(args.container, gmb.parse_smi(read_smi(args.gpu)))
        total, used = (int(x) for x in read_card(args.gpu).split(','))
        meter = Meter(pid, args.metrics_url, args.gpu, read_metrics, read_smi, sleep)
        table = asyncio.run(
            measure(
                control or EngineControl(args.engine_url),
                meter,
                args.set,
                args.task_models,
                card_mib=(total, used),
                reserve_mib=args.reserve_mib,
            )
        )
    except KeyError as e:
        print(f'engine process {e.args[0]} is not on the card in nvidia-smi', file=sys.stderr)
        return EXIT_UNUSABLE
    except (
        OSError,
        ValueError,
        subprocess.SubprocessError,
        httpx.HTTPError,
        EngineControlError,
    ) as e:
        print(f'cannot measure the engine: {e}', file=sys.stderr)
        return EXIT_UNUSABLE
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'vram_table.json').write_text(json.dumps(table, indent=2) + '\n', encoding='utf-8')
    text = markdown(table)
    (args.out / 'vram_table.md').write_text(text, encoding='utf-8')
    print(text)
    return EXIT_SET_REFUSED if table['set']['refused'] else 0


if __name__ == '__main__':
    sys.exit(main())
