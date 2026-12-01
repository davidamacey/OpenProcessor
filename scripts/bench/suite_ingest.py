"""Ingest measurement of the baseline suite: the request wire counters, batch posting,
auto-label, and one ingest repetition."""

from __future__ import annotations

import json
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import httpx

from scripts.bench.baseline_report import failed_photos, metrics_delta, percentile
from scripts.bench.run_baseline import API_METRIC_PREFIXES, JOB_TERMINAL, map_path
from scripts.bench.suite_lib import summarize_runs, triton_stats_delta, triton_wire_bytes
from scripts.bench.suite_probes import (
    FRONT,
    PYTHON_API,
    Gauges,
    api_cpu_fields,
    chunks,
    container_cpu_s,
    scrape,
    stage_table,
    triton_configs,
    triton_snapshot,
    wait_idle,
)
from scripts.curation._project_worker_utils import curation_api_prefix, scoped_url
from scripts.datasets.bench_set import load_pin
from scripts.lib import api_auth_httpx


if TYPE_CHECKING:
    import argparse
    from pathlib import Path


class Wire:
    """Request and response body bytes seen by the HTTP client."""

    def __init__(self) -> None:
        self.sent = 0
        self.received = 0
        self._lock = threading.Lock()

    def on_request(self, request: httpx.Request) -> None:
        with self._lock:
            self.sent += int(request.headers.get('content-length', 0))

    def on_response(self, response: httpx.Response) -> None:
        response.read()
        with self._lock:
            self.received += len(response.content)


def post_batch(
    client: httpx.Client, base: str, mode: str, files: list[Path], source_map: list[str]
) -> tuple[dict[str, Any], float]:
    started = time.monotonic()
    if mode == 'upload':
        handles = [(p.name, p.read_bytes()) for p in files]
        resp = client.post(
            f'{base}/ingest/upload', files=[('images', (n, b, 'image/jpeg')) for n, b in handles]
        )
    else:
        items = [{'path': map_path(str(p), source_map), 'source': 'baseline'} for p in files]
        resp = client.post(f'{base}/ingest/batch', json={'items': items})
    if resp.is_error:
        raise RuntimeError(
            f'{mode} request answered {resp.status_code} for {len(files)} photos (first '
            f'{files[0].name}, request id {resp.headers.get("x-request-id", "-")}): '
            f'{resp.text[:300]}'
        )
    body = resp.json()
    summary = body['summary']
    summary['failed_photos'] = list(failed_photos(body.get('results', [])))
    return summary, time.monotonic() - started


def run_cluster_job(client: httpx.Client, base: str, timeout: float = 3600.0) -> dict[str, Any]:
    """One item-clustering run: ``POST .../clusters/runs``, poll ``GET .../jobs/{id}``. The run
    fills the summaries of the partition it activates and serves it before it finishes.

    A 409 means a run for the space is already active (the refresh worker); wait for it, then start ours.
    """
    started = time.monotonic()
    while True:
        resp = client.post(f'{base}/clusters/runs', json={'target': 'item'})
        if resp.status_code != 409:
            break
        if time.monotonic() - started > timeout:
            raise TimeoutError('a cluster run stayed active')
        time.sleep(5)
    job_id = resp.raise_for_status().json()['job_id']
    started = time.monotonic()
    while True:
        state = client.get(f'{base}/jobs/{job_id}').raise_for_status().json()
        if state['status'] in JOB_TERMINAL:
            break
        if time.monotonic() - started > timeout:
            raise TimeoutError('the cluster run did not finish')
        time.sleep(2)
    return {'status': state['status'], 'wall_s': time.monotonic() - started, 'stage_durations': {}}


def set_embedding_mode(client: httpx.Client, base: str, mode: str) -> None:
    """Set a fresh project's ingest embedding mode (the default, ``all``, needs no call)."""
    if mode == 'all':
        return
    revision = client.get(f'{base}/ingest/policy').raise_for_status().json()['revision']
    body = {'embedding': {'mode': mode}, 'expected_revision': revision}
    client.put(f'{base}/ingest/policy', json=body).raise_for_status()


def ingest_rep(
    args: argparse.Namespace,
    mode: str,
    rep: int,
    files: list[Path],
    warmup: bool = False,
    keep: bool = False,
) -> dict[str, Any]:
    idle = wait_idle(args.project)
    wire = Wire()
    slug = f'{args.prefix}-{mode}-{"warm" if warmup else f"r{rep}"}-{datetime.now(UTC):%H%M%S}'
    base = scoped_url(args.api_url, curation_api_prefix(), slug, '')
    hooks: dict[str, list[Any]] = {'request': [wire.on_request], 'response': [wire.on_response]}
    with httpx.Client(
        auth=api_auth_httpx.api_only(args.api_url, args),
        timeout=httpx.Timeout(3600.0),
        event_hooks=hooks,
    ) as client:
        client.post(
            f'{args.api_url}{curation_api_prefix()}/projects',
            json={'slug': slug, 'display_name': slug},
        ).raise_for_status()
        set_embedding_mode(client, base, getattr(args, 'embedding_mode', 'all'))
        batches = chunks(files, args.batch_size)
        before_t = triton_snapshot(client, args.triton_url)
        before_m = scrape(client, f'{args.api_url}/metrics')
        cpu0 = container_cpu_s(args.project)
        started = time.monotonic()
        with (
            getattr(args, 'gauges_cls', Gauges)(args.project, args.gpu) as gauges,
            ThreadPoolExecutor(args.concurrency) as pool,
        ):
            results = list(
                pool.map(
                    lambda b: post_batch(client, base, mode, list(b), args.source_map), batches
                )
            )
        wall = time.monotonic() - started
        cpu = {c: v - cpu0[c] for c, v in container_cpu_s(args.project).items()}
        after_t = triton_snapshot(client, args.triton_url)
        after_m = scrape(client, f'{args.api_url}/metrics')
        if warmup:
            client.delete(base, params={'confirm': slug}).raise_for_status()
            return {'slug': slug}
        delta = triton_stats_delta(before_t, after_t)
        stages = stage_table(metrics_delta(before_m, after_m, API_METRIC_PREFIXES))
        ok = sum(s['successful'] for s, _ in results)
        failed = sum(s['failed'] for s, _ in results)
        if ok == 0:
            raise RuntimeError(f'{mode}: every image failed; check the paths and --source-map')
        lat = [t for _, t in results]
        cluster = (
            {'status': 'skipped', 'wall_s': 0.0, 'stage_durations': {}}
            if getattr(args, 'skip_cluster', False)
            else run_cluster_job(client, base)
        )
        configs = triton_configs(client, args.triton_url, list(delta))
        if not keep:
            client.delete(base, params={'confirm': slug}).raise_for_status()
    flat = {
        'images_per_s': ok / wall,
        'wall_s': wall,
        'failed': float(failed),
        'duplicates': float(sum(s['duplicates'] for s, _ in results)),
        'items_per_image': sum(s['crops_indexed'] for s, _ in results) / max(ok, 1),
        'request_p50_s': statistics.median(lat),
        'request_p95_s': percentile(lat, 95),
        **api_cpu_fields(cpu, ok),
        'triton_cpu_s_per_image': cpu['triton'] / max(ok, 1),
        'client_sent_bytes_per_image': wire.sent / max(ok, 1),
        'client_received_bytes_per_image': wire.received / max(ok, 1),
        'cluster_train_wall_s': cluster['wall_s'],
        'idle_api_cores_before': idle['cores'][PYTHON_API],
        'idle_front_cores_before': idle['cores'][FRONT],
    }
    for stage, row in stages.items():
        flat[f'stage_{stage}_mean_ms'] = row.get('mean_ms', 0.0)
        flat[f'stage_{stage}_seconds'] = row.get('seconds', 0.0)
    return {
        'mode': mode,
        'rep': rep,
        'slug': slug,
        'flat': flat,
        'stages': stages,
        'triton': delta,
        'triton_wire_bytes': triton_wire_bytes(delta, configs),
        'failed_photos': [f for s, _ in results for f in s['failed_photos']],
        'cluster': cluster,
        **gauges.result(),
    }


def phase_ingest(args: argparse.Namespace) -> dict[str, Any]:
    pin = load_pin(args.manifest)
    files = [args.images / r['file_name'] for r in pin['images']][: args.limit or None]
    modes = args.modes.split(',')
    for mode in modes:
        ingest_rep(args, mode, 0, files[: args.warmup], warmup=True)
    runs: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}
    for rep in range(1, args.reps + 1):
        for mode in modes:
            runs[mode].append(
                ingest_rep(args, mode, rep, files, keep=(mode == 'upload' and rep == args.reps))
            )
            args.out.with_suffix('.partial.json').write_text(json.dumps(runs, sort_keys=True))
    return {
        'config': {
            'images': len(files),
            'batch_size': args.batch_size,
            'concurrency': args.concurrency,
            'reps': args.reps,
            'warmup_images': args.warmup,
            'policy': (
                'all (detector + whole-image and per-detection embeddings)'
                if getattr(args, 'embedding_mode', 'all') == 'all'
                else 'lazy (detector + whole-image embedding; no per-detection embeddings)'
            ),
        },
        **{
            m: {'summary': summarize_runs([r['flat'] for r in rs]), 'runs': rs}
            for m, rs in runs.items()
        },
    }


# ---------------------------------------------------------------- triton
