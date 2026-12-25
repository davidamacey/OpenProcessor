#!/usr/bin/env python3
"""Send every photo of a list to one frame engine with one plan and save each answer as a JSON line.

One arm of the FP32 against FP16 comparison of the two text networks through the product's path
(``ocr_precision_compare.py`` judges the arms). The photo's bytes go in the request, at most ``--in-flight`` at a time.

    .venv/bin/python scripts/bench/ocr_precision_run.py --root PHOTOS --url HOST:PORT --plan only_ocr.json \\
        --list cocotext400.txt --out RUN/answers/fp32_run1/cocotext400.jsonl [--reverse]

``--list`` holds one path a line, relative to ``--root``. The plan is one of ``engine_speed/make_plans.py``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.clients import frame_engine as fe
from src.clients.model_pool import AsyncModelPool
from src.domain import frame_engine_outputs as out, frame_engine_wire as wire


def row_of(name: str, answer: fe.EngineAnswer) -> dict[str, Any]:
    """One photo's line of an arm's answers: its status and, when it was answered, its text lines."""
    row: dict[str, Any] = {
        'file': name,
        'status': answer.status,
        'route': answer.decode_route,
        'branches': {k: list(v) for k, v in answer.branches.items()},
        'ok': answer.ok,
    }
    if not answer.ok:
        return row
    outputs = answer.outputs
    row['size'] = [int(v) for v in outputs[out.SIZE].reshape(-1)]
    #: the plan's line limit, not the FP16 counter (that one is read from the metrics page)
    row['overflow'] = int(outputs[out.OCR_OVERFLOW].reshape(-1)[0])
    texts = [
        t.decode() if isinstance(t, bytes) else str(t) for t in outputs[out.OCR_TEXTS].reshape(-1)
    ]
    row['lines'] = [
        {
            'quad': [[float(q[i]), float(q[i + 1])] for i in range(0, 8, 2)],
            'text': text,
            'rec': float(rec),
            'char_min': float(char_min),
            'score': float(score),
        }
        for q, text, rec, char_min, score in zip(
            outputs[out.OCR_QUADS].reshape(-1, 8),
            texts,
            outputs[out.OCR_SCORES].reshape(-1),
            outputs[out.OCR_CHAR_MIN].reshape(-1),
            outputs[out.OCR_DET_SCORES].reshape(-1),
            strict=True,
        )
    ]
    return row


async def run(args: argparse.Namespace) -> list[dict[str, Any]]:
    plan = wire.parse_plan(args.plan.read_text(), has_boxes=False)
    pool = AsyncModelPool(
        url=args.url,
        pool_size=args.in_flight,
        max_concurrent=args.in_flight,
        channel_options=fe.ENGINE_CHANNEL_OPTIONS,
    )
    await pool.initialize()
    slots = asyncio.Semaphore(args.in_flight)

    async def one(name: str) -> dict[str, Any]:
        async with slots:
            data = await asyncio.to_thread((args.root / name).read_bytes)
            try:
                answer = await fe.process(pool, data, plan)
            except fe.EngineCallError as exc:
                return {'file': name, 'status': f'call_error:{exc.code}', 'error': str(exc)[:300]}
        return row_of(name, answer)

    names = args.list.read_text().splitlines()
    try:
        async with asyncio.TaskGroup() as group:
            order = names[::-1] if args.reverse else names
            tasks = {name: group.create_task(one(name)) for name in order}
    finally:
        await pool.close()
    return [tasks[name].result() for name in names]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or '').split('\n', maxsplit=1)[0])
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--url', required=True)
    ap.add_argument('--plan', type=Path, required=True)
    ap.add_argument('--list', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--in-flight', type=int, default=4)
    ap.add_argument('--reverse', action='store_true', help='other photos share the engine')
    args = ap.parse_args(argv)
    rows = asyncio.run(run(args))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    failed = sum(not r.get('ok') for r in rows)
    lines = sum(len(r.get('lines', [])) for r in rows)
    print(f'{args.out.name}: photos {len(rows)}, not ok {failed}, lines {lines}')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
