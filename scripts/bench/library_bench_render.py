#!/usr/bin/env python3
"""Render benchmark of the photo library (phase P2c, lane L-C5): time of a 60 s 1080p render and cut-on-beat.

    python -I scripts/bench/library_bench_render.py --project <slug> --encoder hardware|cpu \
        [--api http://localhost:4603] [--memory <memory_id>] [--runs 3] [--preset landscape_1080p] \
        [--pool 10]

Registered before any score (bars are never moved):

* ``render_seconds``: every one of ``RUNS_MIN`` or more renders of a memory whose timeline lasts
  ``TARGET_SECONDS`` (within ``TARGET_TOLERANCE_SECONDS``) finishes within ``BUDGET_SECONDS[encoder]``
  (60 s with a hardware encoder, 180 s without), measured from ``POST {L}/memories/{id}/renders`` to the
  render's status ``done``. The route does not say which encoder ran, so ``--encoder`` is the operator's
  statement of the stack. A ``failed`` or ``stale`` render fails the row. This is a timing, not a rate, so
  no interval is computed.
* ``cuts_within_50ms_of_beat``: at least ``CUT_BEAT_POINT`` of the cuts of the served timelines (the start of
  every shot after the first) lie within ``BEAT_WINDOW_S`` of a beat of ``beats`` (``GET
  {L}/memories/{id}/timeline``), on at least ``MIN_CUTS`` cuts; the one-sided 95 % Clopper-Pearson lower
  bound (``_eval_stats``) is reported. The spec names no bound for this row. A 60 s memory is about 24
  shots, so one memory never holds ``MIN_CUTS`` cuts: the cuts are pooled over the memory that is rendered
  and the other memories whose timeline is of the target length (at most ``--pool``, ``POOL_MAX`` by
  default; ``--pool 1`` judges the rendered memory alone). A render is cut as its timeline is, so the served
  timeline stands for the render. The bar itself, ``MIN_CUTS`` and the point, is not lowered.

Without ``--memory`` the memory whose timeline is closest to ``TARGET_SECONDS`` is taken. Exit 1 on a miss,
2 when no memory has a timeline of the target length, 3 when a sample is below its minimum.
"""

from __future__ import annotations

import argparse
import bisect
import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench._eval_api import EXIT_BARS_MISSED, EXIT_TOO_FEW, Api, Bar, HttpApi, judge, paged
from scripts.lib import api_auth


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

TARGET_SECONDS = 60.0
TARGET_TOLERANCE_SECONDS = 10.0
BUDGET_SECONDS = {'hardware': 60.0, 'cpu': 180.0}
RUNS_MIN = 3
BEAT_WINDOW_S = 0.05
CUT_BEAT_POINT = 0.90
MIN_CUTS = 50
POOL_MAX = 10  # memories whose cuts are pooled for the beat bar
CUT_ON_BEAT = Bar('cuts_within_50ms_of_beat', CUT_BEAT_POINT, 0.0, 'lower', MIN_CUTS)
POLL_SECONDS = 1.0
EXIT_NO_MEMORY = 2
PLAN_LIMIT = 100  # memories looked at when no --memory is given


def duration_s(timeline: dict[str, Any]) -> float:
    """The length of a timeline: the end of its last shot plus the end card."""
    items = timeline['items']
    end = max((i['start_s'] + i['duration_s'] for i in items), default=0.0)
    card = timeline.get('end_card')
    return end + (card['duration_s'] if card else 0.0)


def memories_near_target(api: Api) -> list[str]:
    """The memories whose timeline is within the tolerance of the target length, closest first."""
    found: list[tuple[float, str]] = []
    for n, card in enumerate(paged(api, '/library/memories', 'memories')):
        if n >= PLAN_LIMIT:
            break
        doc = api.get(f'/library/memories/{card["memory_id"]}/timeline')
        gap = abs(duration_s(doc['timeline']) - TARGET_SECONDS)
        if gap <= TARGET_TOLERANCE_SECONDS:
            found.append((gap, card['memory_id']))
    return [memory for _gap, memory in sorted(found)]


def pick_memory(api: Api) -> str | None:
    """The memory whose timeline is closest to the target length, within the tolerance."""
    near = memories_near_target(api)
    return near[0] if near else None


def pool_memories(api: Api, memory_id: str, size: int) -> list[str]:
    """``memory_id`` and the other memories of the target length, at most ``size`` of them."""
    others = [m for m in memories_near_target(api) if m != memory_id]
    return [memory_id, *others][:size]


def cuts_on_beat(doc: dict[str, Any]) -> tuple[int, int]:
    """(cuts within the window of a beat, cuts) of a served timeline."""
    beats = sorted(doc['beats'])
    cuts = [i['start_s'] for i in doc['timeline']['items'][1:]]
    hit = 0
    for t in cuts:
        k = bisect.bisect_left(beats, t)
        near = [abs(t - b) for b in beats[max(k - 1, 0) : k + 1]]
        hit += bool(near) and min(near) <= BEAT_WINDOW_S
    return hit, len(cuts)


def pooled_cuts(api: Api, memory_ids: Sequence[str]) -> tuple[int, int]:
    """(cuts on a beat, cuts) summed over the served timelines of ``memory_ids``."""
    counts = [
        cuts_on_beat(api.get(f'/library/memories/{memory}/timeline')) for memory in memory_ids
    ]
    return sum(h for h, _n in counts), sum(n for _h, n in counts)


def time_render(
    api: Api,
    memory_id: str,
    preset: str,
    budget: float,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[float | None, str]:
    """Seconds from the request to ``done`` (``None`` when it is not done); the last status seen."""
    t0 = clock()
    started = api.post(f'/library/memories/{memory_id}/renders', {'preset': preset})
    status = 'queued'
    while clock() - t0 <= budget * 2:
        status = api.get(f'/library/renders/{started["render_id"]}')['status']
        if status == 'done':
            return clock() - t0, status
        if status in ('failed', 'stale'):
            return None, status
        sleep(POLL_SECONDS)
    return None, status


def render_row(seconds: list[float | None], statuses: list[str], budget: float) -> dict[str, Any]:
    done = [s for s in seconds if s is not None]
    if len(seconds) < RUNS_MIN:
        verdict = 'too_few'
    else:
        verdict = 'pass' if len(done) == len(seconds) and max(done) <= budget else 'fail'
    return {
        'bar': 'render_seconds',
        'verdict': verdict,
        'runs': len(seconds),
        'seconds': [None if s is None else round(s, 1) for s in seconds],
        'statuses': statuses,
        'budget': budget,
    }


def run(
    api: Api, memory_id: str, preset: str, encoder: str, runs: int, pooled: Sequence[str]
) -> tuple[list[dict[str, Any]], int]:
    """Time ``runs`` renders of ``memory_id``; judge the beat bar on the cuts of the ``pooled`` memories."""
    budget = BUDGET_SECONDS[encoder]
    results = [time_render(api, memory_id, preset, budget) for _ in range(runs)]
    rows = [render_row([r[0] for r in results], [r[1] for r in results], budget)]
    hit, n = pooled_cuts(api, pooled)
    rows.append(judge(CUT_ON_BEAT, hit, n, 0))
    verdicts = {r['verdict'] for r in rows}
    if 'fail' in verdicts:
        return rows, EXIT_BARS_MISSED
    return rows, EXIT_TOO_FEW if 'too_few' in verdicts else 0


def main(argv: list[str] | None = None, api: Api | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--project', required=True)
    ap.add_argument('--api', default='http://localhost:4603')
    api_auth.add_api_key_argument(ap)
    ap.add_argument('--encoder', choices=sorted(BUDGET_SECONDS), required=True)
    ap.add_argument('--memory')
    ap.add_argument('--runs', type=int, default=RUNS_MIN)
    ap.add_argument('--preset', default='landscape_1080p')
    ap.add_argument('--pool', type=int, default=POOL_MAX, help='memories whose cuts are pooled')
    args = ap.parse_args(argv)
    if args.runs < RUNS_MIN:
        ap.error(f'--runs is at least {RUNS_MIN} (the registered minimum sample)')
    client = api or HttpApi(
        args.api, args.project, timeout=120.0, headers=api_auth.headers_for(args.api, args)
    )
    memory = args.memory or pick_memory(client)
    if memory is None:
        print(
            f'no memory has a timeline of {TARGET_SECONDS:.0f} s (+/- {TARGET_TOLERANCE_SECONDS:.0f} s)'
        )
        return EXIT_NO_MEMORY
    pooled = pool_memories(client, memory, max(args.pool, 1))
    rows, code = run(client, memory, args.preset, args.encoder, args.runs, pooled)
    for row in rows:
        print(json.dumps(row))
    return code


if __name__ == '__main__':
    sys.exit(main())
