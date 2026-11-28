"""The large vector benchmark: pgvector HNSW against VectorChord, small and full, one command.

    vector_bench.py --mode small --out-dir DIR     # 100,000 vectors, minutes
    vector_bench.py --mode full  --out-dir DIR     # 10,000,000 vectors, unattended, bounded

Per arm (``pgvector``: HNSW on ``halfvec_cosine_ops`` with the product's ``m`` and
``ef_construction``; ``vchord``: the maintained pgsty/vchord ``vchordrq`` index with the Immich
cosine recipe, see ``scripts/bench/vectordb/adapters/vchord.py``) the run creates a fresh container
(``docker/bench/vectordb`` compose project ``vecdb``, data below ``--data-dir`` on NVMe), loads the
same seeded vectors, builds the index and the filter indexes, then for every filter (none, project,
project and class, review default, 0.1 % selectivity) and every search setting times a
single-client pass and checks the answers against exact search (``vdb_lib.exact_topk``) on a
sampled query set. It records build time, peak container memory, size on disk, p50/p95 latency and
recall@10, writes ``vector_bench_<mode>.json`` and ``.md`` into ``--out-dir`` and exits. A wall-clock
limit (``--timeout-s``) stops the run, tears the container down and still writes the report.

The vectors are synthetic (``gen_synthetic_embeddings.generate``: planted clusters, L2-normalised),
so recall is a statement about this geometry; the real-set recall claim stays with chapter 2.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import signal
import sys
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from types import FrameType

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench.final import vector_bench_stack as stack
from scripts.bench.final.vectors_10m import (
    SEED,
    PeakMemory,
    PgStore,
    PreflightError,
    available_ram_bytes,
    make_meta,
    pick_filters,
    preflight,
)
from scripts.bench.gen_synthetic_embeddings import generate
from scripts.bench.vectordb import hostinfo
from scripts.bench.vectordb.adapters.pgvector import PgvectorAdapter
from scripts.bench.vectordb.adapters.vchord import VchordAdapter
from scripts.bench.vectordb.vdb_lib import (
    FilterSpec,
    exact_topk,
    filter_mask,
    latency_summary,
    median_range,
    recall_at_k,
    short_rate,
)
from src.domain.embedding_spaces import VectorIndexSpec


TOP_K: Final = 10
DIM: Final = 1024
COMPONENTS: Final = 1500
QUERY_NOISE: Final = 0.3
"""Norm of the noise added to a sampled vector to make a query that is not a stored row."""
WARM_UP: Final = 20
TRUTH_CHUNK: Final = 500_000
EF_VALUES: Final = (40, 160, 640)
EPSILON: Final = 1.9  # vchordrq.epsilon default, written down so the report names it


@dataclass(frozen=True)
class Mode:
    n: int
    queries: int
    repetitions: int
    workers: int
    timeout_s: int


MODES: Final = {
    'small': Mode(n=100_000, queries=100, repetitions=1, workers=4, timeout_s=3600),
    'full': Mode(n=10_000_000, queries=300, repetitions=3, workers=8, timeout_s=10 * 3600),
}


@dataclass(frozen=True)
class Arm:
    name: str
    service: str
    folder: str
    endpoint: str
    index_name: str
    adapter: type[PgvectorAdapter]
    options: Mapping[str, Any]


ARMS: Final = {
    'pgvector': Arm(
        'pgvector',
        'pgvector',
        'pgvector',
        '127.0.0.1:4704',
        'hnsw_idx',
        PgvectorAdapter,
        {
            'm': VectorIndexSpec().m,
            'ef_construction': VectorIndexSpec().ef_construction,
        },
    ),
    'vchord': Arm(
        'vchord',
        'vchord',
        'vchord',
        '127.0.0.1:4707',
        'vchordrq_idx',
        VchordAdapter,
        {'lists_rule': 'immich', 'residual_quantization': False, 'sampling_factor': 1024},
    ),
}


class BenchError(RuntimeError):
    """The run cannot continue; the message says why."""


# ---- pure parts ------------------------------------------------------------------------------


def search_grid(arm: str, lists: Sequence[int] | None) -> list[dict[str, Any]]:
    """The search settings of one arm: ``ef_search``, or ``probes`` as fractions of the lists."""
    if arm == 'pgvector':
        return [{'ef_search': ef} for ef in EF_VALUES]
    total = lists[0] if lists else 1
    probes = sorted({max(1, total // 32), max(1, math.ceil(total / 8)), max(1, total // 2)})
    return [{'probes': p, 'epsilon': EPSILON} for p in probes]


def grid_label(params: Mapping[str, Any]) -> str:
    return ' '.join(f'{k}={v}' for k, v in params.items())


def make_queries(vectors: np.ndarray, count: int, seed: int = SEED) -> np.ndarray:
    """Sampled rows plus a little noise, re-normalised: queries that are not stored rows."""
    rng = np.random.default_rng(seed)
    picked = np.asarray(vectors[np.sort(rng.choice(len(vectors), size=count, replace=False))])
    noisy = picked + rng.standard_normal(picked.shape, dtype=np.float32) * (
        QUERY_NOISE / np.sqrt(picked.shape[1])
    )
    unit = noisy / np.linalg.norm(noisy, axis=1, keepdims=True)
    return np.asarray(unit, dtype=np.float32)


def exact_topk_chunked(
    vectors: np.ndarray, queries: np.ndarray, mask: np.ndarray, k: int, chunk: int = TRUTH_CHUNK
) -> np.ndarray:
    """``exact_topk`` over row chunks, merged, so no copy of the whole kept set is made."""
    n = len(vectors)
    if n <= chunk:
        return exact_topk(vectors, queries, mask, k)
    ids: list[np.ndarray] = []
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        part = exact_topk(vectors[start:stop], queries, mask[start:stop], k)
        ids.append(np.where(part >= 0, part + start, -1))
    cand = np.concatenate(ids, axis=1)
    safe = np.where(cand >= 0, cand, 0)
    scores = np.einsum('qd,qcd->qc', queries, vectors[safe])
    scores = np.where(cand >= 0, scores, -np.inf)
    best = np.argsort(-scores, axis=1)[:, :k]
    merged = np.take_along_axis(cand, best, axis=1)
    kept = np.take_along_axis(scores, best, axis=1) > -np.inf
    return np.asarray(np.where(kept, merged, -1), dtype=np.int64)


def measure_cell(
    search: Callable[[np.ndarray], list[int]],
    queries: np.ndarray,
    truth: np.ndarray,
    repetitions: int,
    clock: Callable[[], float] = time.perf_counter,
    warm_up: int = WARM_UP,
) -> dict[str, Any]:
    """Warm up, then ``repetitions`` timed passes; recall is read from the first pass."""
    for query in queries[:warm_up]:
        search(query)
    found: list[list[int]] = []
    summaries = []
    for rep in range(repetitions):
        millis = []
        answers = []
        for query in queries:
            began = clock()
            answers.append(search(query))
            millis.append((clock() - began) * 1000.0)
        summaries.append(latency_summary(millis))
        if rep == 0:
            found = answers
    p50 = median_range([s['p50_ms'] for s in summaries])
    p95 = median_range([s['p95_ms'] for s in summaries])
    return {
        'queries': len(queries),
        'repetitions': repetitions,
        'p50_ms': p50[0],
        'p95_ms': p95[0],
        'p95_min_ms': p95[1],
        'p95_max_ms': p95[2],
        f'recall_at_{TOP_K}': recall_at_k(truth, found, TOP_K),
        'short_rate': short_rate(found, truth, TOP_K),
    }


def markdown(result: Mapping[str, Any]) -> str:
    """The report of one run: a build table and a latency and recall table."""
    lines = [
        f'# Vector benchmark, {result["mode"]} mode',
        '',
        f'{result["vectors"]:,} synthetic vectors x {result["dim"]}, status `{result["status"]}`'
        + (f': {result["error"]}' if result.get('error') else ''),
        '',
        '| Arm | Load s | Index build s | Filter indexes s | Peak memory GB | Index GB | Total GB |',
        '|---|---|---|---|---|---|---|',
    ]
    for arm in result['arms']:
        peak = arm['peak_memory_bytes'].get('current', 0) / 1e9
        lines.append(
            f'| {arm["arm"]} | {arm["load_s"]:.0f} | {arm["index_build_s"]:.0f} '
            f'| {arm["filter_indexes_s"]:.0f} | {peak:.1f} | {arm["index_bytes"] / 1e9:.2f} '
            f'| {arm["size_bytes"] / 1e9:.2f} |'
        )
    lines += [
        '',
        '| Arm | Filter | Search setting | p50 ms | p95 ms | recall@10 |',
        '|---|---|---|---|---|---|',
    ]
    for arm in result['arms']:
        lines += [
            f'| {arm["arm"]} | {c["filter"]} | {c["setting"]} | {c["p50_ms"]:.2f} '
            f'| {c["p95_ms"]:.2f} | {c[f"recall_at_{TOP_K}"]:.3f} |'
            for c in arm['cells']
        ]
    return '\n'.join(lines) + '\n'


# ---- one arm ---------------------------------------------------------------------------------


class ArmStore(PgStore):
    """``PgStore``'s loader with the arm's own adapter for the index and the searches."""

    def __init__(self, arm: Arm, workers: int) -> None:
        super().__init__(arm.endpoint, workers)
        self.spec = arm
        self.arm = {'store': arm.name, 'half': True, **arm.options}
        self.adapter = arm.adapter(self.arm, arm.endpoint)

    def build_index(self) -> None:
        self.adapter.rows = self.adapter.count()
        with self.adapter.connect() as conn:
            conn.execute(self.adapter.index_sql())

    def lists(self) -> list[int] | None:
        return getattr(self.adapter, 'lists', None)

    def query(self, vector: np.ndarray, flt: FilterSpec, params: dict[str, Any]) -> list[int]:
        return self.adapter.search(vector, TOP_K, flt, params)

    def index_bytes(self) -> int:
        with self.adapter.connect() as conn:
            row = conn.execute(f"SELECT pg_relation_size('{self.spec.index_name}')").fetchone()
        return int(row[0])

    def extensions(self) -> dict[str, str]:
        with self.adapter.connect() as conn:
            rows = conn.execute(
                "SELECT extname, extversion FROM pg_extension WHERE extname IN ('vector','vchord')"
            ).fetchall()
        return {str(name): str(version) for name, version in rows}


def run_arm(
    arm: Arm,
    vectors: np.ndarray,
    class_names: np.ndarray,
    queries: np.ndarray,
    truths: Mapping[str, np.ndarray],
    filters: Sequence[FilterSpec],
    mode: Mode,
) -> dict[str, Any]:
    """Load, index and measure one arm against a running container."""
    store = ArmStore(arm, mode.workers)
    meta = make_meta(len(vectors), class_names)
    sampler = PeakMemory(lambda: hostinfo.cgroup_memory(arm.service))
    sampler.start()
    try:
        store.create(vectors.shape[1])
        t0 = time.perf_counter()
        store.load(vectors, meta)
        t1 = time.perf_counter()
        store.build_index()
        t2 = time.perf_counter()
        store.build_filters()
        t3 = time.perf_counter()
    finally:
        peak = sampler.stop()
    cells = []
    for flt in filters:
        for params in search_grid(arm.name, store.lists()):
            cell = measure_cell(
                partial(store.query, flt=flt, params=params),
                queries,
                truths[flt.name],
                mode.repetitions,
            )
            cells.append({'filter': flt.name, 'setting': grid_label(params), **cell})
    return {
        'arm': arm.name,
        'image': hostinfo.image_digest(arm.service),
        'extensions': store.extensions(),
        'settings': store.settings(),
        'index': {'name': arm.index_name, 'options': dict(arm.options), 'lists': store.lists()},
        'load_s': t1 - t0,
        'index_build_s': t2 - t1,
        'filter_indexes_s': t3 - t2,
        'peak_memory_bytes': peak,
        'index_bytes': store.index_bytes(),
        'size_bytes': store.size_bytes(),
        'size_bytes_per_vector': store.size_bytes() / len(vectors),
        'cells': cells,
    }


# ---- data and the whole run ------------------------------------------------------------------


def synthetic_set(path: Path, n: int, dim: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The seeded vectors, written once next to the databases and read back on a later run."""
    if not path.exists():
        centroids = (
            np.random.default_rng(seed).standard_normal((COMPONENTS, dim)).astype(np.float32)
        )
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
        vectors, classes = generate(centroids, n, sigma=0.6, seed=seed)
        np.savez(path, vectors=vectors, class_name=classes)
        return vectors, classes
    data = np.load(path)
    return np.ascontiguousarray(data['vectors']), data['class_name']


class _TimeoutError(Exception):
    """The wall-clock alarm fired."""


def _on_alarm(_signum: int, _frame: FrameType | None) -> None:
    raise _TimeoutError


def run_benchmark(args: argparse.Namespace, result: dict[str, Any]) -> None:
    """Run every arm and append its record to ``result['arms']`` as it finishes."""
    mode = MODES[args.mode]
    n = args.n or mode.n
    data_dir: Path = args.data_dir
    if stack.on_root_disk(data_dir):
        raise BenchError(f'{data_dir} is on the root disk; use a folder on NVMe')
    data_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(data_dir).free
    sizes = preflight(n, DIM, free, available_ram_bytes())
    vectors, names = synthetic_set(data_dir / f'synth_{n}_{DIM}_{SEED}.npz', n, DIM, SEED)
    meta = make_meta(n, names)
    filters = pick_filters(meta)
    queries = make_queries(vectors, mode.queries)
    truths = {
        f.name: exact_topk_chunked(vectors, queries, filter_mask(f, meta), TOP_K) for f in filters
    }
    result['preflight'] = sizes
    result['data'] = (
        'synthetic (gen_synthetic_embeddings.generate), latency and recall on this geometry'
    )
    for name in args.arms:
        arm = ARMS[name]
        stack.up(data_dir, arm.service, arm.folder, arm.endpoint)
        try:
            result['arms'].append(run_arm(arm, vectors, names, queries, truths, filters, mode))
        finally:
            stack.down(data_dir, arm.service, arm.folder)


def write_report(result: Mapping[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f'vector_bench_{result["mode"]}'
    js, md = stem.with_suffix('.json'), stem.with_suffix('.md')
    js.write_text(json.dumps(result, indent=2) + '\n')
    md.write_text(markdown(result))
    return js, md


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--mode', choices=sorted(MODES), required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument(
        '--data-dir',
        type=Path,
        required=True,
        help='a folder on NVMe for the databases and the generated vectors (not the root disk)',
    )
    parser.add_argument('--arms', type=lambda t: t.split(','), default=list(ARMS))
    parser.add_argument('--n', type=int, default=0, help='override the mode size')
    parser.add_argument('--timeout-s', type=int, default=0, help='override the mode wall limit')
    args = parser.parse_args(argv)
    unknown = [a for a in args.arms if a not in ARMS]
    if unknown:
        parser.error(f'unknown arms {unknown}; choose from {sorted(ARMS)}')
    return args


def _tear_down(args: argparse.Namespace) -> None:
    """After a timeout: remove the containers and data of every arm asked for."""
    for name in args.arms:
        try:
            stack.down(args.data_dir, ARMS[name].service, ARMS[name].folder)
        except stack.StackError as exc:
            sys.stderr.write(f'vector_bench: teardown of {name} failed: {exc}\n')


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    mode = MODES[args.mode]
    result: dict[str, Any] = {
        'kind': 'vector_bench',
        'mode': args.mode,
        'vectors': args.n or mode.n,
        'dim': DIM,
        'k': TOP_K,
        'seed': SEED,
        'status': 'ok',
        'arms': [],
    }
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(args.timeout_s or mode.timeout_s)
    finished = False
    try:
        run_benchmark(args, result)
        finished = True
    except _TimeoutError:
        result.update(status='timeout', error='wall-clock limit reached')
        _tear_down(args)
    except (PreflightError, BenchError, stack.StackError, OSError) as exc:
        result.update(status='failed', error=str(exc))
    finally:
        signal.alarm(0)
        if not finished and result['status'] == 'ok':
            # Any other error (a missing package, a bug) still leaves a report; it then propagates.
            kind, value, _ = sys.exc_info()
            name = kind.__name__ if kind else 'interrupted'
            result.update(status='failed', error=f'{name}: {value}')
            write_report(result, args.out_dir)
    js, md = write_report(result, args.out_dir)
    sys.stdout.write(f'{js}\n{md}\n')
    return 0 if result['status'] == 'ok' else 2


if __name__ == '__main__':
    sys.exit(main())
