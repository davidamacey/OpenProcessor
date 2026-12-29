"""The parts of the fairness row (``fairness_row.sh``) that are not the load client.

    fairness_row.py alone   --url U --list L --plan-file P --out F [--count N]
    fairness_row.py person  --url U --list L --out F (--count N | --stop-file S) [--in-flight K]
    fairness_row.py app     --url U --list L --out F --stop-file S [--in-flight K]
    fairness_row.py verdict --alone F --rows F --person LABEL=F ... [--app LABEL=F ...]
                            --reverse LABEL=F --count N --out DIR

``person`` and ``app`` are two apps on the shared service (``op.vision``, through ``clients/python``):
a person's in the ``interactive`` class (client ``bench-person``), another app's in ``bulk`` (``bench-app``).
The ingest beside them is the load client, ``ModelInfer`` in ``bulk`` (``bench-bulk``). Each of their photos
is one ``Analyze`` with the work of a full library ingest. The secrets are the files ``engine_up.sh`` wrote
under ``BENCH_CLIENT_DIR``. ``alone`` measures an idle engine: a person's photo, one bulk photo, and
``Detect`` beside ``ModelInfer`` for the same detector, turn about, so that what a call of the service costs
is seen. Each call is one line of ``--out``.

``verdict`` writes ``fairness_row.json`` and ``fairness_row.md`` and exits 1 naming each bar that is not
met (plan 38, section E3): a person's p95 beside the ingest is at most the idle p95 plus twice the p95
of one bulk photo alone, taken over the first ``--count`` photos of the person that ended inside the ingest's
measured window (fewer than that fails the row); and in the reverse row, a person sending without a pause, no
photo of either fails.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import sys
import time
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any


_REPO_ROOT = Path(__file__).resolve().parents[3]
for _folder in (_REPO_ROOT, _REPO_ROOT / 'clients' / 'python' / 'src'):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import grpc
from openprocessor_vision import AsyncVisionClient, pb


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from openprocessor_vision.client import QueueClass


#: A call's deadline; the reverse row holds each photo to it.
DEADLINE_S = 60.0
#: Calls of each kind made and thrown away before a measurement.
WARM = 5
PERSON: tuple[str, QueueClass] = ('bench-person', 'interactive')
APP: tuple[str, QueueClass] = ('bench-app', 'bulk')
BULK: tuple[str, QueueClass] = ('bench-bulk', 'bulk')


def percentile(values: list[float], share: float) -> float:
    """The nearest-rank percentile."""
    if not values:
        msg = 'no value to take a percentile of'
        raise ValueError(msg)
    ordered = sorted(values)
    return ordered[max(math.ceil(share * len(ordered)) - 1, 0)]


def photo_list(path: Path) -> list[bytes]:
    names = [line for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not names:
        msg = f'{path} names no photo'
        raise ValueError(msg)
    return [Path(name).read_bytes() for name in names[:200]]


def secret_file(client: str) -> Path:
    folder = os.environ.get('BENCH_CLIENT_DIR') or str(
        _REPO_ROOT / 'artifacts_local' / 'bench_clients'
    )
    return Path(folder) / client


def vision(url: str, who: tuple[str, QueueClass]) -> AsyncVisionClient:
    client, queue_class = who
    return AsyncVisionClient(url, client, secret_file(client), queue_class=queue_class)


def analyze_request(photo: bytes) -> pb.AnalyzeRequest:
    """One photo with the work of a full library ingest."""
    return pb.AnalyzeRequest(
        image=pb.ImageSource(content=photo),
        detect=pb.DetectSpec(),
        faces=pb.FacesSpec(identity_vectors=True, expressions=True),
        text=pb.TextSpec(),
        embed_image=pb.EmbedImageSpec(),
        embed_boxes=pb.EmbedBoxesSpec(),
    )


async def timed(call: Callable[[], Awaitable[Any]]) -> dict[str, Any]:
    """One call as a line: when it ended, how long it took, and why it failed."""
    started = time.monotonic()
    error = None
    try:
        await call()
    except (grpc.RpcError, RuntimeError) as exc:  # a line of the record, and it fails the row
        error = f'{type(exc).__name__}: {str(exc)[:200]}'
    line: dict[str, Any] = {
        'end_unix_ms': int(1000 * time.time()),
        'ms': round(1000 * (time.monotonic() - started), 3),
        'ok': error is None,
    }
    if error is not None:
        line['error'] = error
    return line


async def send(args: argparse.Namespace, who: tuple[str, QueueClass]) -> int:
    """``--in-flight`` senders, one photo each at a time, until ``--count`` calls or ``--stop-file``."""
    photos = photo_list(args.list)
    end = time.monotonic() + args.max_seconds
    sent = 0
    failed = 0

    def more() -> bool:
        if time.monotonic() > end or (args.stop_file and args.stop_file.exists()):
            return False
        return args.count is None or sent < args.count

    async with vision(args.url, who) as client:
        with args.out.open('w', encoding='utf-8') as out:

            async def sender() -> None:
                nonlocal sent, failed
                while more():
                    request = analyze_request(photos[sent % len(photos)])
                    sent += 1
                    line = await timed(partial(client.stub.Analyze, request, timeout=DEADLINE_S))
                    failed += not line['ok']
                    out.write(json.dumps(line) + '\n')
                    out.flush()

            async with asyncio.TaskGroup() as senders:
                for _ in range(args.in_flight):
                    senders.create_task(sender())
    if failed:
        sys.stderr.write(f'{who[0]}: {failed} of {sent} calls failed\n')
    return 1 if failed or not sent else 0


async def alone(args: argparse.Namespace) -> int:
    """The idle engine: a person's photo, one bulk photo, and the two ways to ask for detections."""
    from src.clients import frame_engine
    from src.config.engine_client import CLIENT_VAR, QUEUE_CLASS_VAR, SECRET_FILE_VAR
    from src.config.frame_engine import URL_VAR
    from src.domain.frame_engine_wire import parse_plan

    os.environ[URL_VAR] = args.url
    os.environ[CLIENT_VAR], os.environ[QUEUE_CLASS_VAR] = BULK
    os.environ[SECRET_FILE_VAR] = str(secret_file(BULK[0]))
    text = args.plan_file.read_text(encoding='utf-8')
    bulk_plan = parse_plan(text, has_boxes=False)
    detector = json.loads(text)['detector']
    detect_plan = parse_plan(
        json.dumps({'version': 1, 'branches': ['detect'], 'detector': detector}), has_boxes=False
    )
    photos = photo_list(args.list)
    pool = await frame_engine.open_pool(pool_size=1, max_concurrent=1)

    async def tensor(photo: bytes, plan: Any) -> None:
        try:
            answer = await frame_engine.process(pool, photo, plan, deadline_s=DEADLINE_S)
        except frame_engine.EngineCallError as exc:
            raise RuntimeError(str(exc)) from exc
        if not answer.ok:
            msg = f'{answer.status} {answer.branches}'
            raise RuntimeError(msg)

    found: dict[str, list[float]] = {
        key: [] for key in ('person_ms', 'bulk_photo_ms', 'detect_ms', 'tensor_ms')
    }
    errors: list[str] = []
    try:
        async with vision(args.url, PERSON) as person, vision(args.url, BULK) as bulk:
            for at in range(args.count + WARM):
                photo = photos[at % len(photos)]
                request = analyze_request(photo)
                detect = pb.DetectRequest(
                    image=pb.ImageSource(content=photo),
                    spec=pb.DetectSpec(model=detector['model']),
                )
                calls: dict[str, Callable[[], Awaitable[Any]]] = {
                    'person_ms': partial(person.stub.Analyze, request, timeout=DEADLINE_S),
                    'bulk_photo_ms': partial(tensor, photo, bulk_plan),
                    'detect_ms': partial(bulk.stub.Detect, detect, timeout=DEADLINE_S),
                    'tensor_ms': partial(tensor, photo, detect_plan),
                }
                # turn about, so that neither way of asking always goes first
                order = list(calls) if at % 2 == 0 else list(calls)[::-1]
                for key in order:
                    line = await timed(calls[key])
                    if not line['ok']:
                        errors.append(f'{key}: {line["error"]}')
                    elif at >= WARM:
                        found[key].append(line['ms'])
                if errors:
                    break
    finally:
        await pool.close()
    args.out.write_text(json.dumps(found) + '\n', encoding='utf-8')
    for error in errors:
        sys.stderr.write(f'idle call failed: {error}\n')
    return 1 if errors else 0


def read_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _named(pairs: list[str]) -> dict[str, Path]:
    found = {}
    for pair in pairs:
        label, sep, path = pair.partition('=')
        if not sep or not label or not path:
            msg = f'LABEL=FILE, not {pair!r}'
            raise ValueError(msg)
        found[label] = Path(path)
    return found


def build_verdict(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    """The figures of the row and every bar it does not meet."""
    idle = json.loads(args.alone.read_text())
    rows = {row['label']: row for row in read_lines(args.rows)}
    apps = _named(args.app or [])
    bar = percentile(idle['person_ms'], 0.95) + 2 * percentile(idle['bulk_photo_ms'], 0.95)
    why: list[str] = []
    table: dict[str, Any] = {
        'idle': {
            key: {'n': len(v), 'p50_ms': statistics.median(v), 'p95_ms': percentile(v, 0.95)}
            for key, v in idle.items()
        },
        'person_p95_bar_ms': bar,
        'rows': {},
    }
    reverse = _named([args.reverse])
    for label, path in {**_named(args.person), **reverse}.items():
        row = rows.get(label)
        if row is None:
            why.append(f'{label}: the load client wrote no row')
            continue
        if row['failed'] or not row['photos']:
            why.append(f'{label}: ingest {row["failed"]} failed photos, {row["photos"]} answered')
        start, end = row['window_start_unix_ms'], row['window_end_unix_ms']
        made = read_lines(path)
        failures = [c for c in made if not c['ok']]
        if failures:
            why.append(
                f'{label}: {len(failures)} calls of the person failed: {failures[0]["error"]}'
            )
        inside = [c['ms'] for c in made if c['ok'] and start <= c['end_unix_ms'] <= end]
        if label not in reverse:
            inside = inside[: args.count]
        figures: dict[str, Any] = {
            'ingest_photos_per_s': row['photos_per_s'],
            'ingest_failed': row['failed'],
            'person_in_window': len(inside),
        }
        if inside:
            figures['person_p50_ms'] = statistics.median(inside)
            figures['person_p95_ms'] = percentile(inside, 0.95)
        if label in apps:
            calls = read_lines(apps[label])
            broken = [c for c in calls if not c['ok']]
            if broken:
                why.append(f'{label}: {len(broken)} calls of the app failed: {broken[0]["error"]}')
            done = sum(1 for c in calls if c['ok'] and start <= c['end_unix_ms'] <= end)
            figures['app_photos_per_s'] = round(done * 1000 / (end - start), 2)
            if not done:
                why.append(f'{label}: the app had no call inside the window')
        table['rows'][label] = figures
        if label in reverse:
            if not inside:
                why.append(f'{label}: the person had no call inside the window')
            continue
        if len(inside) < args.count:
            why.append(
                f'{label}: {len(inside)} of {args.count} photos of the person inside the window '
                '(a longer --window-s)'
            )
        elif figures['person_p95_ms'] > bar:
            why.append(
                f'{label}: the person waits {figures["person_p95_ms"]:.0f} ms at p95, over {bar:.0f}'
            )
    return table, why


def markdown(table: dict[str, Any], why: list[str]) -> str:
    lines = [
        '# Fairness row',
        '',
        '| Idle engine, one at a time | n | p50 ms | p95 ms |',
        '|---|---|---|---|',
    ]
    lines += [
        f'| {key.removesuffix("_ms")} | {f["n"]} | {f["p50_ms"]:.1f} | {f["p95_ms"]:.1f} |'
        for key, f in table['idle'].items()
    ]
    lines += [
        '',
        f'Bar for a person beside the ingest: p95 at most {table["person_p95_bar_ms"]:.1f} ms.',
        '',
        '| Row | Ingest photos/s | Failed | App photos/s | Person n | p50 ms | p95 ms |',
        '|---|---|---|---|---|---|---|',
    ]
    for label, f in table['rows'].items():
        lines.append(
            f'| {label} | {f["ingest_photos_per_s"]} | {f["ingest_failed"]} | '
            f'{f.get("app_photos_per_s", "")} | {f["person_in_window"]} | '
            f'{f.get("person_p50_ms", "")} | {f.get("person_p95_ms", "")} |'
        )
    lines += ['', 'Met.' if not why else 'Not met:', *(f'- {reason}' for reason in why)]
    return '\n'.join(lines) + '\n'


def verdict(args: argparse.Namespace) -> int:
    table, why = build_verdict(args)
    args.out.mkdir(parents=True, exist_ok=True)
    table['not_met'] = why
    (args.out / 'fairness_row.json').write_text(
        json.dumps(table, indent=2) + '\n', encoding='utf-8'
    )
    text = markdown(table, why)
    (args.out / 'fairness_row.md').write_text(text, encoding='utf-8')
    sys.stdout.write(text)
    if why:
        sys.stderr.write(f'row failed: fairness: {"; ".join(why)}\n')
    return 1 if why else 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('alone', 'person', 'app'):
        sub = commands.add_parser(name)
        sub.add_argument('--url', required=True, help="the engine's gRPC host:port")
        sub.add_argument('--list', type=Path, required=True, help='one photo path a line')
        sub.add_argument('--out', type=Path, required=True)
        if name == 'alone':
            sub.add_argument('--plan-file', type=Path, required=True, help="the ingest's plan")
            sub.add_argument('--count', type=int, default=200)
        else:
            sub.add_argument('--in-flight', type=int, default=32 if name == 'app' else 1)
            sub.add_argument('--stop-file', type=Path, required=name == 'app')
            sub.add_argument('--count', type=int)
            sub.add_argument('--max-seconds', type=float, default=600.0)
    judge = commands.add_parser('verdict')
    judge.add_argument('--alone', type=Path, required=True)
    judge.add_argument('--rows', type=Path, required=True, help="the load client's row file")
    judge.add_argument('--person', action='append', required=True, help='LABEL=FILE of one run')
    judge.add_argument('--app', action='append', help='LABEL=FILE of the app of one run')
    judge.add_argument('--reverse', required=True, help='LABEL=FILE of the reverse row')
    judge.add_argument('--count', type=int, required=True)
    judge.add_argument('--out', type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == 'verdict':
            return verdict(args)
        if args.command == 'alone':
            return asyncio.run(alone(args))
        return asyncio.run(send(args, PERSON if args.command == 'person' else APP))
    except (OSError, ValueError, KeyError) as exc:
        sys.stderr.write(f'fairness_row: {type(exc).__name__}: {exc}\n')
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
