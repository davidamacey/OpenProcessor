"""The 10,000,000-vector row of the final benchmark: index build time, memory and latency with a filter.

The vectors are made by ``scripts/bench/gen_synthetic_embeddings.py`` from a real base (its
``--base <real vecdb npz> --out --n 10000000 --seed``); they are a latency set, not a quality
set. **No recall claim is made here**: recall is claimed only on the largest real set (957,196
vectors, chapter 2's ``vector_store__results.md`` section 3b). The store is the product's: PostgreSQL
with pgvector, ``halfvec`` columns and an HNSW index with ``halfvec_cosine_ops`` and the product's
``m`` and ``ef_construction`` before revision 0054 (``HnswSpec`` below; the product's index is vchordrq now). The index is
built with a plain ``CREATE INDEX`` (the product builds ``CONCURRENTLY``, which is slower, so the time
here is the lower bound and is labelled so). The rows go through ``PgvectorAdapter`` of chapter 2's
vector benchmark (``scripts/bench/vectordb/adapters/pgvector.py``), one copy of that code.

    vectors_10m.py preflight --npz synth10m.npz --disk-path DIR [--n 10000000]
    vectors_10m.py run --npz synth10m.npz --endpoint 127.0.0.1:4704 --disk-path DIR \\
        --out-dir DIR [--n 10000000] [--workers 8] [--ef 40,160,640] [--queries 300]

``preflight`` states the sizes before anything is written and refuses when the memory or the disk
cannot hold them (the owner decides what to remove). ``run`` loads the rows in chunks through a
bounded pool of worker processes, builds the HNSW index and the B-tree filter indexes, then for
each filter (none, project, review default, project and class, 0.1 % selectivity) and each
``ef_search`` times ``--queries`` single-client searches, three repetitions, with the host load
beside each cell. Memory is the container's cgroup, sampled every 5 s during the load and the
build (``hostinfo.cgroup_memory``; compose service ``pgvector`` of ``docker/bench/vectordb``, project
``vecdb``). Writes ``<out-dir>/vectors10m/vectors_10m.json``. Runbook of the whole benchmark:
``report.py``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import threading
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench.vectordb import hostinfo
from scripts.bench.vectordb.adapters.pgvector import PgvectorAdapter
from scripts.bench.vectordb.vdb_lib import (
    FilterSpec,
    filter_matrix,
    latency_summary,
    make_filter_fields,
    median_range,
)


DEFAULT_N: Final = 10_000_000
DEFAULT_ENDPOINT: Final = '127.0.0.1:4704'
SERVICE: Final = 'pgvector'
CHUNK_ROWS: Final = 20_000
TOP_K: Final = 10
WARM_UP: Final = 30
REPETITIONS: Final = 3
FILTER_NAMES: Final = ('none', 'project', 'review_default', 'project_class', 'sel01')
FILTER_COLUMNS: Final = (
    'project',
    'class_name',
    'class_validated',
    'test_holdout',
    'review_dismissed',
    'cluster_id',
    'sel',
)
MEMORY_SAMPLE_S: Final = 5.0
BYTES_PER_VECTOR_FIXED: Final = 1_500
"""Row, key and index overhead per vector beyond the two halfvec copies (table and index): from
chapter 2's 957,196-vector pgvector row (5.41 GB), 5,650 bytes per 1,024-d vector."""
DISK_SAFETY: Final = 1.25
RAM_SAFETY: Final = 1.15
SEED: Final = 20261126


class PreflightError(RuntimeError):
    """The row cannot be run on this host; the message states the sizes and what is short."""


# ---- preflight -------------------------------------------------------------------------------


def npz_shape(path: Path, member: str = 'vectors') -> tuple[int, ...]:
    """The shape of an array of an npz without loading it (the header of its .npy member)."""
    with zipfile.ZipFile(path) as archive, archive.open(f'{member}.npy') as fh:
        version = np.lib.format.read_magic(fh)
        reader = (
            np.lib.format.read_array_header_1_0
            if version == (1, 0)
            else np.lib.format.read_array_header_2_0
        )
        shape, _, _ = reader(fh)
    return tuple(shape)


def estimate_disk_bytes(n: int, dim: int) -> int:
    """Table plus index plus filter indexes of ``n`` halfvec rows, with a margin for the build."""
    return int(n * (4 * dim + BYTES_PER_VECTOR_FIXED) * DISK_SAFETY)


def preflight(n: int, dim: int, free_disk: int, available_ram: int) -> dict[str, int]:
    """The sizes of the row, refused with a message that names them when they do not fit."""
    need_disk = estimate_disk_bytes(n, dim)
    need_ram = int(n * dim * 4 * RAM_SAFETY)
    sizes = {'need_disk_bytes': need_disk, 'need_ram_bytes': need_ram}
    if free_disk < need_disk:
        raise PreflightError(
            f'{need_disk / 1e9:.0f} GB of disk needed, {free_disk / 1e9:.0f} GB free: stop; '
            'the owner decides what to remove'
        )
    if available_ram < need_ram:
        raise PreflightError(
            f'{need_ram / 1e9:.0f} GB of memory needed to hold the vectors, '
            f'{available_ram / 1e9:.0f} GB available'
        )
    return sizes


def available_ram_bytes(meminfo: Path = Path('/proc/meminfo')) -> int:
    for line in meminfo.read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    raise PreflightError('MemAvailable is not in /proc/meminfo')


# ---- the store -------------------------------------------------------------------------------


@dataclass(frozen=True)
class HnswSpec:
    """The pgvector HNSW index the product built before revision 0054 (gate B's m 16, ef_construction
    128 on ``halfvec_cosine_ops``): the baseline the vchordrq index is measured against."""

    method: str = 'hnsw'
    operator_class: str = 'halfvec_cosine_ops'
    m: int = 16
    ef_construction: int = 128


class Store(Protocol):
    """What the row needs of the database; ``PgStore`` is the real one."""

    def create(self, dim: int) -> None: ...
    def load(self, vectors: np.ndarray, meta: Mapping[str, np.ndarray]) -> None: ...
    def build_hnsw(self, spec: HnswSpec) -> None: ...
    def build_filters(self) -> None: ...
    def search(self, vector: np.ndarray, flt: FilterSpec, ef: int) -> int:
        """Rows the search returned."""
        ...

    def size_bytes(self) -> int: ...
    def settings(self) -> dict[str, str]: ...


_SHARED: dict[str, Any] = {}


def _load_chunk(args: tuple[str, int, int]) -> int:
    """A worker process: encode and COPY rows ``start:stop`` of the shared arrays (fork-inherited)."""
    endpoint, start, stop = args
    adapter = PgvectorAdapter(_SHARED['arm'], endpoint)
    vectors, meta = _SHARED['vectors'], _SHARED['meta']
    adapter.send(
        adapter.encode(
            vectors[start:stop], {k: v[start:stop] for k, v in meta.items()}, np.arange(start, stop)
        )
    )
    return stop - start


class PgStore:
    """PostgreSQL with pgvector through chapter 2's ``PgvectorAdapter``."""

    def __init__(self, endpoint: str, workers: int, chunk: int = CHUNK_ROWS) -> None:
        self.endpoint, self.workers, self.chunk = endpoint, workers, chunk
        self.arm: dict[str, Any] = {'store': 'pgvector', 'half': True}
        self.adapter = PgvectorAdapter(self.arm, endpoint)

    def create(self, dim: int) -> None:
        self.adapter.create(dim)

    def load(self, vectors: np.ndarray, meta: Mapping[str, np.ndarray]) -> None:
        """Rows go to the database from at most ``workers`` processes, two chunks in flight each."""
        _SHARED.update(arm=self.arm, vectors=vectors, meta=dict(meta))
        n = len(vectors)
        starts = range(0, n, self.chunk)
        context = multiprocessing.get_context('fork')
        with ProcessPoolExecutor(max_workers=self.workers, mp_context=context) as pool:
            window: list[Any] = []
            for start in starts:
                window.append(
                    pool.submit(_load_chunk, (self.endpoint, start, min(n, start + self.chunk)))
                )
                if len(window) >= self.workers * 2:
                    window.pop(0).result()
            for future in window:
                future.result()
        _SHARED.clear()

    def build_hnsw(self, spec: HnswSpec) -> None:
        with self.adapter.connect() as conn:
            conn.execute(
                f'CREATE INDEX hnsw_idx ON items USING {spec.method} '
                f'(embedding {spec.operator_class}) '
                f'WITH (m = {int(spec.m)}, ef_construction = {int(spec.ef_construction)})'
            )

    def build_filters(self) -> None:
        with self.adapter.connect() as conn:
            for column in FILTER_COLUMNS:
                conn.execute(f'CREATE INDEX idx_{column} ON items ({column})')
            conn.execute('ANALYZE items')

    def search(self, vector: np.ndarray, flt: FilterSpec, ef: int) -> int:
        return len(self.adapter.search(vector, TOP_K, flt, {'ef_search': ef}))

    def size_bytes(self) -> int:
        return self.adapter.bytes_on_disk()

    def settings(self) -> dict[str, str]:
        out: dict[str, str] = {}
        with self.adapter.connect() as conn:
            for name in (
                'shared_buffers',
                'maintenance_work_mem',
                'work_mem',
                'max_parallel_maintenance_workers',
                'effective_cache_size',
            ):
                out[name] = str(conn.execute(f'SHOW {name}').fetchone()[0])
            out['server_version'] = str(conn.execute('SHOW server_version').fetchone()[0])
            row = conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
            out['pgvector'] = str(row[0]) if row else 'not installed'
        return out


# ---- memory ----------------------------------------------------------------------------------


class PeakMemory(threading.Thread):
    """Samples a memory reader and keeps the highest value of each field."""

    def __init__(
        self, read: Callable[[], Mapping[str, int]], every: float = MEMORY_SAMPLE_S
    ) -> None:
        super().__init__(daemon=True)
        self.read, self.every = read, every
        self.peak: dict[str, int] = {}
        self._halt = threading.Event()

    def run(self) -> None:
        while True:
            for key, value in self.read().items():
                self.peak[key] = max(self.peak.get(key, 0), int(value))
            if self._halt.wait(self.every):
                return

    def stop(self) -> dict[str, int]:
        self._halt.set()
        self.join(timeout=self.every + 60)
        return dict(self.peak)


# ---- the row ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Plan:
    """What one run measures."""

    ef_values: tuple[int, ...]
    queries: int
    repetitions: int = REPETITIONS
    warm_up: int = WARM_UP


def make_meta(n: int, class_names: np.ndarray, seed: int = SEED) -> dict[str, np.ndarray]:
    """The filter columns of the rows: project, flags and selectivity (seeded), cluster, class."""
    ids = np.arange(n)
    meta = make_filter_fields(ids // 4, ids, seed)
    meta['cluster_id'] = np.random.default_rng(seed).integers(0, 512, n).astype(np.int64)
    meta['class_name'] = class_names
    return meta


def pick_filters(meta: Mapping[str, np.ndarray]) -> list[FilterSpec]:
    """The filters of the row, with the class and cluster of the most common values of project 0."""
    inside = meta['project'] == 0
    names, counts = np.unique(meta['class_name'][inside], return_counts=True)
    clusters, cluster_counts = np.unique(meta['cluster_id'][inside], return_counts=True)
    matrix = filter_matrix(
        0, str(names[np.argmax(counts)]), int(clusters[np.argmax(cluster_counts)])
    )
    return [f for f in matrix if f.name in FILTER_NAMES]


def time_searches(
    store: Store,
    queries: np.ndarray,
    flt: FilterSpec,
    ef: int,
    clock: Callable[[], float],
) -> tuple[list[float], int]:
    """Milliseconds of one single-client pass and how many searches returned fewer than ``TOP_K``."""
    millis: list[float] = []
    short = 0
    for query in queries:
        began = clock()
        found = store.search(query, flt, ef)
        millis.append((clock() - began) * 1000.0)
        short += found < TOP_K
    return millis, short


def latency_cell(
    store: Store,
    queries: np.ndarray,
    flt: FilterSpec,
    ef: int,
    plan: Plan,
    clock: Callable[[], float],
    load_avg: Callable[[], float],
) -> dict[str, Any]:
    """One filter at one ``ef_search``: warm-up, then ``repetitions`` passes with a load average each."""
    for query in queries[: plan.warm_up]:
        store.search(query, flt, ef)
    reps = []
    for _ in range(plan.repetitions):
        millis, short = time_searches(store, queries, flt, ef, clock)
        reps.append({**latency_summary(millis), 'short_results': short, 'load_avg': load_avg()})
    p95 = median_range([r['p95_ms'] for r in reps])
    return {
        'filter': flt.name,
        'ef_search': ef,
        'queries': len(queries),
        'repetitions': reps,
        'p95_median_ms': p95[0],
        'p95_min_ms': p95[1],
        'p95_max_ms': p95[2],
    }


def run_row(
    store: Store,
    vectors: np.ndarray,
    class_names: np.ndarray,
    spec: HnswSpec,
    plan: Plan,
    memory: Callable[[], Mapping[str, int]],
    clock: Callable[[], float] = time.perf_counter,
    load_avg: Callable[[], float] = lambda: os.getloadavg()[0],
    memory_every: float = MEMORY_SAMPLE_S,
) -> dict[str, Any]:
    """Create, load, index and time the row. Build times are wall clock; memory is a sampled peak."""
    n, dim = vectors.shape
    meta = make_meta(n, class_names)
    sampler = PeakMemory(memory, memory_every)
    sampler.start()
    try:
        store.create(dim)
        began = clock()
        store.load(vectors, meta)
        loaded = clock()
        store.build_hnsw(spec)
        indexed = clock()
        store.build_filters()
        filtered = clock()
    finally:
        peak = sampler.stop()
    size = store.size_bytes()
    rng = np.random.default_rng(SEED)
    queries = vectors[rng.choice(n, size=plan.queries, replace=False)]
    cells = [
        latency_cell(store, queries, flt, ef, plan, clock, load_avg)
        for flt in pick_filters(meta)
        for ef in plan.ef_values
    ]
    return {
        'kind': 'vectors_10m',
        'vectors': n,
        'dim': dim,
        'index': {
            'method': spec.method,
            'operator_class': spec.operator_class,
            'm': spec.m,
            'ef_construction': spec.ef_construction,
            'build': 'plain CREATE INDEX (the product builds CONCURRENTLY: slower)',
        },
        'load_s': loaded - began,
        'hnsw_build_s': indexed - loaded,
        'filter_indexes_s': filtered - indexed,
        'peak_memory_bytes': peak,
        'size_bytes': size,
        'size_bytes_per_vector': size / n,
        'settings': store.settings(),
        'latency': cells,
        'recall': 'not measured: recall is claimed only on the largest real set',
        'data': 'synthetic vectors from gen_synthetic_embeddings.py (latency only)',
    }


# ---- command line ----------------------------------------------------------------------------


def _ints(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in text.split(',') if x)


def _disk_free(path: Path) -> int:
    import shutil

    return shutil.disk_usage(path).free


def run_preflight(args: argparse.Namespace) -> dict[str, int]:
    shape = npz_shape(args.npz)
    if len(shape) != 2 or shape[0] < args.n:
        raise PreflightError(f'{args.npz} holds vectors of shape {shape}, {args.n} rows asked')
    return preflight(args.n, shape[1], _disk_free(args.disk_path), available_ram_bytes())


def run_command(args: argparse.Namespace) -> dict[str, Any]:
    sizes = run_preflight(args)
    data = np.load(args.npz)
    vectors = np.ascontiguousarray(data['vectors'][: args.n])
    names = data['class_name'][: args.n]
    plan = Plan(ef_values=args.ef, queries=args.queries)
    store = PgStore(args.endpoint, args.workers)
    record = run_row(
        store, vectors, names, HnswSpec(), plan, lambda: hostinfo.cgroup_memory(SERVICE)
    )
    record['preflight'] = sizes
    folder = Path(args.out_dir) / 'vectors10m'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'vectors_10m.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('preflight', 'run'):
        sp = sub.add_parser(name)
        sp.add_argument(
            '--npz', type=Path, required=True, help='the gen_synthetic_embeddings output'
        )
        sp.add_argument('--n', type=int, default=DEFAULT_N)
        sp.add_argument(
            '--disk-path',
            type=Path,
            required=True,
            help='a folder on the disk that holds the database',
        )
    run = sub.choices['run']
    run.add_argument(
        '--endpoint', default=DEFAULT_ENDPOINT, help='host:port of the pgvector container'
    )
    run.add_argument('--out-dir', required=True)
    run.add_argument('--workers', type=int, default=8)
    run.add_argument('--ef', type=_ints, default=(40, 160, 640))
    run.add_argument('--queries', type=int, default=300)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = run_preflight(args) if args.command == 'preflight' else run_command(args)
    except (PreflightError, OSError) as exc:
        sys.stderr.write(f'vectors_10m: {exc}\n')
        return 2
    sys.stdout.write(json.dumps(result, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
