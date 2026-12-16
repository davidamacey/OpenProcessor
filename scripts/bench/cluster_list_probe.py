"""Latency probe for ``GET /clusters`` on a throw-away project.

``probe`` times the list call of a project that already holds items (ingested
through the API); ``delete`` removes the project again. Only the project named
on the command line is ever touched.

    cluster_list_probe.py probe  --api URL --project SLUG --reps 3 --calls 30 --out run.json
    cluster_list_probe.py delete --api URL --project SLUG

``probe`` records the 1-minute load average before and after each repetition
(a repetition above load 16 is marked noisy, as in the plan's protocol) and
reports p50 and p95 per repetition and over all calls.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import httpx


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.lib import api_auth
from src.config.curation import CURATION_PREFIX


PREFIX = CURATION_PREFIX
NOISY_LOAD = 16.0

COCO = [
    'person',
    'bicycle',
    'car',
    'motorcycle',
    'airplane',
    'bus',
    'train',
    'truck',
    'boat',
    'traffic_light',
    'fire_hydrant',
    'stop_sign',
    'parking_meter',
    'bench',
    'bird',
    'cat',
    'dog',
    'horse',
    'sheep',
    'cow',
    'elephant',
    'bear',
    'zebra',
    'giraffe',
    'backpack',
    'umbrella',
    'handbag',
    'tie',
    'suitcase',
    'frisbee',
    'skis',
    'snowboard',
    'sports_ball',
    'kite',
    'baseball_bat',
    'baseball_glove',
    'skateboard',
    'surfboard',
    'tennis_racket',
    'bottle',
    'wine_glass',
    'cup',
    'fork',
    'knife',
    'spoon',
    'bowl',
    'banana',
    'apple',
    'sandwich',
    'orange',
    'broccoli',
    'carrot',
    'hot_dog',
    'pizza',
    'donut',
    'cake',
    'chair',
    'couch',
    'potted_plant',
    'bed',
    'dining_table',
    'toilet',
    'tv',
    'laptop',
    'mouse',
    'remote',
    'keyboard',
    'cell_phone',
    'microwave',
    'oven',
    'toaster',
    'sink',
    'refrigerator',
    'book',
    'clock',
    'vase',
    'scissors',
    'teddy_bear',
    'hair_drier',
    'toothbrush',
]


def _load1() -> float:
    return float(Path('/proc/loadavg').read_text().split()[0])


def _pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def probe(
    api: str,
    project: str,
    reps: int,
    calls: int,
    params: dict[str, str],
    endpoint: str,
    headers: dict[str, str],
) -> dict[str, Any]:
    url = f'{api}{PREFIX}/projects/{project}/{endpoint}'
    runs: list[dict[str, Any]] = []
    with httpx.Client(headers=headers, timeout=300) as client:
        client.get(url, params=params).raise_for_status()  # warm caches
        for _ in range(reps):
            load_start = _load1()
            times: list[float] = []
            body: dict[str, Any] = {}
            for _ in range(calls):
                t0 = time.perf_counter()
                resp = client.get(url, params=params)
                times.append((time.perf_counter() - t0) * 1000)
                resp.raise_for_status()
                body = resp.json()
            load_end = _load1()
            runs.append(
                {
                    'p50_ms': round(statistics.median(times), 1),
                    'p95_ms': round(_pct(times, 0.95), 1),
                    'max_ms': round(max(times), 1),
                    'load1_start': load_start,
                    'load1_end': load_end,
                    'noisy': max(load_start, load_end) > NOISY_LOAD,
                    'times_ms': [round(t, 1) for t in times],
                }
            )
    return {
        'url': url,
        'params': params,
        'cards': len(body.get('items', [])),
        'truncated': body.get('truncated'),
        'response_bytes': len(json.dumps(body)),
        'runs': runs,
        'p95_ms_median_of_runs': statistics.median(r['p95_ms'] for r in runs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)
    for name in ('probe', 'delete'):
        p = sub.add_parser(name)
        p.add_argument('--api', required=True)
        api_auth.add_api_key_argument(p)
        p.add_argument('--project', required=True)
        if name == 'probe':
            p.add_argument('--reps', type=int, default=3)
            p.add_argument('--calls', type=int, default=30)
            p.add_argument('--param', action='append', default=[], metavar='K=V')
            p.add_argument(
                '--endpoint',
                default='clusters',
                help='path under the project, e.g. clusters/10001/facets (no default query)',
            )
            p.add_argument('--out')
    args = parser.parse_args()
    if args.cmd == 'probe':
        params = (
            {'limit': '50', 'per_cluster': '4', 'max_clusters': '1000'}
            if args.endpoint == 'clusters'
            else {}
        )
        params.update(dict(kv.split('=', 1) for kv in args.param))
        result = probe(
            args.api,
            args.project,
            args.reps,
            args.calls,
            params,
            args.endpoint,
            api_auth.headers_for(args.api, args),
        )
        text = json.dumps(result, indent=2)
        if args.out:
            Path(args.out).write_text(text)
        print(json.dumps({k: v for k, v in result.items() if k != 'runs'}, indent=2))
        for run in result['runs']:
            print({k: v for k, v in run.items() if k != 'times_ms'})
    else:
        resp = httpx.delete(
            f'{args.api}{PREFIX}/projects/{args.project}',
            params={'confirm': args.project},
            timeout=300,
        )
        print(resp.status_code, resp.text[:300])


if __name__ == '__main__':
    main()
