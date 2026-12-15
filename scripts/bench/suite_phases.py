"""Endpoint and VLM measurement phases of the baseline suite."""

from __future__ import annotations

import itertools
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import httpx


if TYPE_CHECKING:
    import argparse
    from collections.abc import Sequence

from scripts.bench.baseline_report import metrics_delta, percentile
from scripts.bench.suite_lib import engine_stats_delta, summarize_runs
from scripts.bench.suite_probes import Gauges, engine_snapshot, label_batch_and_wait, scrape
from scripts.curation._project_worker_utils import curation_api_prefix, scoped_url
from scripts.datasets.bench_set import load_pin
from scripts.lib import api_auth_httpx


CROPS_PAGE = 500  # the most ``GET /crops`` serves in one page

VLM_CLASSES = (
    'person',
    'car',
    'truck',
    'bus',
    'motorcycle',
    'bicycle',
    'dog',
    'cat',
    'chair',
    'bottle',
)
ENDPOINTS = (
    ('detect', '/detect'),
    ('embed_image', '/embed/image'),
    ('faces_detect', '/faces/detect'),
    ('ocr_predict', '/ocr/predict'),
)

# ---------------------------------------------------------------- endpoints


def phase_endpoints(args: argparse.Namespace) -> dict[str, Any]:
    pin = load_pin(args.manifest)
    files = [args.images / r['file_name'] for r in pin['images']][: args.endpoint_images]
    blobs = [p.read_bytes() for p in files]
    out: dict[str, Any] = {'images': len(blobs)}
    with httpx.Client(auth=api_auth_httpx.api_only(args.api_url, args), timeout=120.0) as client:
        for name, path in ENDPOINTS:
            for threads in (1, args.concurrency):
                runs: list[dict[str, Any]] = []
                for _ in range(args.reps):
                    before = engine_snapshot(client, args.engine_metrics_url)
                    lat: list[float] = []

                    def one(blob: bytes, path: str = path, lat: list[float] = lat) -> None:
                        t = time.monotonic()
                        client.post(
                            f'{args.api_url}{path}', files={'image': ('i.jpg', blob, 'image/jpeg')}
                        ).raise_for_status()
                        lat.append(time.monotonic() - t)

                    started = time.monotonic()
                    with ThreadPoolExecutor(threads) as pool:
                        list(pool.map(one, blobs))
                    wall = time.monotonic() - started
                    delta = engine_stats_delta(
                        before, engine_snapshot(client, args.engine_metrics_url)
                    )
                    runs.append(
                        {
                            'flat': {
                                'images_per_s': len(blobs) / wall,
                                'p50_ms': statistics.median(lat) * 1000,
                                'p95_ms': percentile(lat, 95) * 1000,
                            },
                            'engine': delta,
                        }
                    )
                out.setdefault(name, {})[f'threads_{threads}'] = {
                    'summary': summarize_runs([r['flat'] for r in runs]),
                    'runs': runs,
                }
    return out


# ---------------------------------------------------------------- vlm


def phase_vlm(args: argparse.Namespace, prior: dict[str, Any]) -> dict[str, Any]:
    slug = args.vlm_project or prior['ingest']['upload']['runs'][-1]['slug']
    base = scoped_url(args.api_url, curation_api_prefix(), slug, '')
    with httpx.Client(
        auth=api_auth_httpx.api_only(args.api_url, args), timeout=httpx.Timeout(3600.0)
    ) as client:
        wanted = args.vlm_crops * args.vlm_reps + 8
        ids: list[str] = []
        cursor: str | None = None
        while len(ids) < wanted:
            params: dict[str, Any] = {'limit': min(CROPS_PAGE, wanted - len(ids))}
            if cursor is not None:
                params['cursor'] = cursor
            page = client.get(f'{base}/crops', params=params).raise_for_status().json()
            ids.extend(c['crop_id'] for c in page['crops'])
            cursor = page['next_cursor']
            if cursor is None:
                break
        n = args.vlm_crops
        warm, pool_ids = ids[n * args.vlm_reps :], ids[: n * args.vlm_reps]
        for name in VLM_CLASSES:
            client.post(f'{base}/classes', json={'name': name, 'group': 'bench'})
        label_batch_and_wait(client, base, warm, args.vlm_params).raise_for_status()
        runs = []
        for rep in range(args.vlm_reps):
            ids = pool_ids[rep * n : (rep + 1) * n]  # fresh crops each rep: no cache hits
            before = scrape(client, args.api_metrics_url)
            with Gauges(args.project, args.vlm_gpu or args.gpu) as gauges:
                started = time.monotonic()
                errors = 0

                def label(batch: Sequence[str]) -> None:
                    nonlocal errors
                    r = label_batch_and_wait(client, base, batch, args.vlm_params)
                    if r.status_code != 200 or r.json()['status'] not in (
                        'completed',
                        'completed_with_errors',
                    ):
                        errors += 1

                with ThreadPoolExecutor(args.vlm_threads) as pool:
                    list(pool.map(label, itertools.batched(ids, args.vlm_batch)))
                wall = time.monotonic() - started
            if errors:
                raise RuntimeError(f'{errors} label_batch requests failed')
            runs.append(
                {
                    'flat': {
                        'crops_per_s': len(ids) / wall,
                        'wall_s': wall,
                        'errors': float(errors),
                    },
                    **gauges.result(),
                    'metrics': metrics_delta(
                        before, scrape(client, args.api_metrics_url), ('op_vlm',)
                    ),
                }
            )
    return {
        'crops': len(ids),
        'batch': args.vlm_batch,
        'threads': args.vlm_threads,
        'summary': summarize_runs([r['flat'] for r in runs]),
        'runs': runs,
    }


# ---------------------------------------------------------------- main
