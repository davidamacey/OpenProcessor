#!/usr/bin/env python3
"""Shot similarity of built memories (P5 row M4, report only): the cosine between the photos of a memory.

For every memory of a library the tool reads its photos (``GET /library/memories``, then
``GET /library/memories/{id}``) and, for each of the first ``--max-shots`` of them, asks
``GET /library/search?example_image_id=<shot>`` inside the memory's period; the served ``score`` of another
shot is the cosine of the two image vectors in the library's encoder (``src/services/library/search.py``:
``Ranked.cosines``, rounded to 4 places). The search leaves out a photo below the search floor of the
encoder, so a pair the route does not serve is counted as ``unserved`` (its cosine is below the floor), never
guessed. The library serves one encoder; run the tool once per encoder library and compare the medians
(a gap over 0.1 is reported to the coordinator). No bar: exit 0, unless the API fails (exit 5).

    python -I scripts/bench/library_eval_shot_similarity.py --project <slug> [--api http://localhost:4603] \
        [--max-shots 20] [--out report.json]

Report: ``encoder`` (``GET /library/meanings/status`` ``model``, null while meanings are off), ``pairs`` and
``per_memory_median`` summaries (n, median, p90), ``unserved_pairs`` and the memory counts.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench._eval_api import HttpApi, Reader, paged
from scripts.lib import api_auth


EXIT_API = 5
DEFAULT_MAX_SHOTS = 20  # one search per shot: bounds the calls per memory
SEARCH_LIMIT = 500  # the route's maximum page, ``src.services.library.search.SEARCH_DEPTH``


@dataclass
class Pairs:
    """The served cosines of the shot pairs of one memory and the count of pairs the search left out."""

    served: list[float] = field(default_factory=list)
    unserved: int = 0


def memory_pairs(
    api: Reader, shots: list[str], taken_from: str, taken_to: str, max_shots: int
) -> Pairs:
    """Cosines of every pair among the first ``max_shots`` shots; each pair read from the earlier shot's search."""
    shots = shots[:max_shots]
    pairs = Pairs()
    for i, shot in enumerate(shots[:-1]):
        later = set(shots[i + 1 :])
        served = {
            t['image_id']: float(t['score'])
            for t in paged(
                api,
                '/library/search',
                'photos',
                limit=SEARCH_LIMIT,
                example_image_id=shot,
                taken_from=taken_from,
                taken_to=taken_to,
                collapse_stacks=False,
            )
            if t['image_id'] in later
        }
        pairs.served += list(served.values())
        pairs.unserved += len(later) - len(served)
    return pairs


def summarise(values: list[float]) -> dict[str, Any]:
    """Count, median and 90th percentile (linear interpolation) of ``values``."""
    if not values:
        return {'n': 0, 'median': None, 'p90': None}
    ordered = sorted(values)
    p90 = (
        statistics.quantiles(ordered, n=100, method='inclusive')[89]
        if len(ordered) > 1
        else ordered[0]
    )
    return {'n': len(ordered), 'median': statistics.median(ordered), 'p90': p90}


def run(api: Reader, max_shots: int) -> dict[str, Any]:
    status = api.get('/library/meanings/status')
    every: list[float] = []
    medians: list[float] = []
    unserved = 0
    cards = list(paged(api, '/library/memories', 'memories'))
    for card in cards:
        detail = api.get(f'/library/memories/{card["memory_id"]}')
        shots = [p['image_id'] for c in detail['chapters'] for p in c['photos']]
        pairs = memory_pairs(api, shots, card['period_start'], card['period_end'], max_shots)
        every += pairs.served
        unserved += pairs.unserved
        if pairs.served:
            medians.append(statistics.median(pairs.served))
    return {
        'encoder': status.get('model'),
        'memories': len(cards),
        'memories_with_pairs': len(medians),
        'pairs': summarise(every),
        'per_memory_median': summarise(medians),
        'unserved_pairs': unserved,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--api', default='http://localhost:4603')
    api_auth.add_api_key_argument(ap)
    ap.add_argument('--project', required=True)
    ap.add_argument('--max-shots', type=int, default=DEFAULT_MAX_SHOTS)
    ap.add_argument('--out', type=Path)
    return ap


def main(argv: list[str] | None = None, api: Reader | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run(
            api or HttpApi(args.api, args.project, headers=api_auth.headers_for(args.api, args)),
            args.max_shots,
        )
    except httpx.HTTPError as exc:
        print(f'the API failed: {type(exc).__name__}: {exc}', file=sys.stderr)
        return EXIT_API
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
    return 0


if __name__ == '__main__':
    sys.exit(main())
