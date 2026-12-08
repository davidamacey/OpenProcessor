"""Timing rows for the cluster growth study: the cost of an update at 10,000 to 1,000,000 vectors.

Each row is one measurement of one way's update of 100,000 new objects into a stored set of ``n``
vectors, run in its own process so the peak memory is that row's own:

* ``a_kmeans`` and ``a_emeans_cpu`` / ``a_emeans_gpu``: way A's update, a fit of every vector
  (``n`` plus the new ones) with today's k-means or e-means (cosine mode);
* ``b_update``: way B's update, placing the new objects into the clusters of a k-means fit of the
  stored vectors (the fit is not timed);
* ``c_update``: way C's update, the same placement and then a k-means fit of the objects that
  landed in clusters nobody has looked at (here: those that opened a cluster).

The vectors are the synthetic scale vectors of ``openprocessor-research-cache/cluster_ladder``
(1,000,000 x 1,024, a timing needs no labels); the stored set is the first ``n`` rows, the new
objects the next 100,000. A timing needs a quiet host: the caller takes the exclusive host lock
and starts at most one size at a time. Three repetitions; the load average is beside each row.

    python -m scripts.research.cluster_diag.fit_timing prepare --cache <dir> --source <synth1m.npz>
    python -m scripts.research.cluster_diag.fit_timing run --cache <dir> --out <file.jsonl> \\
        --sizes 10000 100000 900000 --rows a_kmeans b_update
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import resource
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from scripts.research.cluster_diag import growth_replay as gr, streaming as st


if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    Floats = NDArray[np.floating[Any]]

NEW_OBJECTS = 100_000
SIZES = (10_000, 100_000, 900_000)
ROWS = ('a_kmeans', 'a_emeans_cpu', 'a_emeans_gpu', 'b_update', 'c_update')
REPETITIONS = 3
ROW_TIMEOUT_S = 1800
CUT_FACTOR = 1.5  # a timing row needs one value; the fitted one is in the note


def prepare(cache: Path, source: Path) -> None:
    """Copy the vectors out of the archive as a plain ``.npy`` so rows can memory-map their slice."""
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / 'synth1m.npy'
    if not target.exists():
        np.save(target, np.load(source)['vectors'])


def load_slice(cache: Path, start: int, stop: int) -> Floats:
    x = np.array(np.load(cache / 'synth1m.npy', mmap_mode='r')[start:stop], dtype=np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return x


def _gpu_emeans(x: Floats) -> float:
    import torch
    from faiss.contrib.e_means import Emeans

    tensor = torch.from_numpy(x).cuda()
    torch.cuda.synchronize()
    started = time.perf_counter()
    Emeans(x.shape[1], gr.k_for(len(x)), spherical=True).train(tensor)
    torch.cuda.synchronize()
    return time.perf_counter() - started


def _timed(call: Any) -> float:
    started = time.perf_counter()
    call()
    return time.perf_counter() - started


def measure(row: str, n: int, cache: Path) -> dict[str, Any]:
    """One row at one size, in this process."""
    state, new = load_slice(cache, 0, n), load_slice(cache, n, n + NEW_OBJECTS)
    if row == 'a_kmeans':
        both = np.concatenate([state, new])
        seconds = _timed(lambda: gr.fit_kmeans(both, 0))
    elif row == 'a_emeans_cpu':
        both = np.concatenate([state, new])
        seconds = _timed(lambda: gr.fit_emeans(both, 0))
    elif row == 'a_emeans_gpu':
        seconds = _gpu_emeans(np.concatenate([state, new]))
    else:
        protos, ids = st.prototypes_from_labels(state, gr.fit_kmeans(state, 0))
        looked = set(range(protos.size))
        started = time.perf_counter()
        placed = st.place(protos, new, CUT_FACTOR)
        if row == 'c_update':
            everything = np.concatenate([state, new])
            st.tidy(
                protos,
                np.concatenate([ids, placed]),
                everything,
                looked,
                lambda r: gr.fit_kmeans(r, 0),
            )
        seconds = time.perf_counter() - started
    return {'row': row, 'stored': n, 'new': NEW_OBJECTS, 'seconds': seconds}


def _child(conn: Any, row: str, n: int, cache: Path) -> None:
    """Runs in its own process so the peak memory is this row's own; sends one record back."""
    try:
        result = measure(row, n, cache)
        result['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    except (
        ImportError,
        MemoryError,
        OSError,
        RuntimeError,
        ValueError,
    ) as exc:  # a failed row is a result
        result = {'row': row, 'stored': n, 'error': f'{type(exc).__name__}: {exc}'}
    conn.send(result)


def run_row(row: str, n: int, cache: Path) -> dict[str, Any]:
    """One repetition of one row in a fresh process, killed after ``ROW_TIMEOUT_S``."""
    context = mp.get_context('spawn')
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_child, args=(send, row, n, cache))
    process.start()
    if receive.poll(ROW_TIMEOUT_S):
        record: dict[str, Any] = receive.recv()
    else:
        process.kill()
        record = {'row': row, 'stored': n, 'error': f'over {ROW_TIMEOUT_S} s'}
    process.join()
    if process.exitcode not in (0, None) and 'error' not in record:
        record = {'row': row, 'stored': n, 'error': f'exit code {process.exitcode}'}
    return record


def cmd_run(args: argparse.Namespace) -> int:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for n in args.sizes:
        for row in args.rows:
            for rep in range(REPETITIONS):
                load = os.getloadavg()[0]
                record = run_row(row, n, args.cache) | {'rep': rep, 'load_before': load}
                record['load_after'] = os.getloadavg()[0]
                with args.out.open('a') as handle:
                    handle.write(json.dumps(record) + '\n')
                print(json.dumps(record), flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True, help='synth1m.npz of the research cache')
    p = sub.add_parser('run')
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--sizes', nargs='+', type=int, default=list(SIZES))
    p.add_argument('--rows', nargs='+', default=list(ROWS), choices=ROWS)
    args = parser.parse_args(argv)
    if args.cmd == 'prepare':
        prepare(args.cache, args.source)
        return 0
    return cmd_run(args)


if __name__ == '__main__':
    sys.exit(main())
