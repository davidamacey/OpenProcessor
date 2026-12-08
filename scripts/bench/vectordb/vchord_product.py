#!/usr/bin/env python3
"""The product's vector index on real vectors: pgvector HNSW (before revision 0054) against vchordrq (now).

    vchord_product.py --dsn postgresql://op_super:PW@127.0.0.1:PORT/postgres \\
        --vectors pe=/path/pe_vectors.f32.npy --vectors mobileclip=/path/mc_vectors.f32.npy \\
        --out-dir artifacts_local/bench/vchord_1m

``--dsn`` names a throwaway server of the product's image (docker/postgres; vchord preloaded), never a live
library: the run creates and drops its own table ``bench_vchord``. Each ``--vectors`` is one encoder's
L2-normalised vectors as an N x D ``.npy`` (float32 or float16): ``export_embeddings.py`` writes the public
COCO PE set (``vectors.f32.npy``); a library's MobileCLIP space can be dumped from its table with
``\\copy (SELECT embedding FROM vec.<table>) TO ...`` and converted. The last ``--queries`` rows are held
out as queries and never loaded.

Per encoder and per arm the run loads the rows (``halfvec(D)``, as the product stores them, plus a group
column for the filters), builds the index (HNSW ``m`` 16, ``ef_construction`` 128; vchordrq with the
product's own spec and options: ``VectorIndexSpec().sized`` and ``statements.index_options``), and records
the build wall time and the index size. Then, single client, warm, for no filter and for each
``--filter-fraction`` (a group column kept by that share of rows: a scan qual, so vchordrq's prefilter
applies), it times every query with the product's scan settings (vchordrq: ``paths.scan_settings`` at each
``--probes-percent``; HNSW: ``ef_search`` 160 and ``relaxed_order`` iterative scans as the product ran
them) and scores recall@10 against the exact float32 answer.

``--text-queries PATH.npy`` adds a second query kind: text embeddings (an M x D array, D the dimension of the
image vectors, so for the PE encoder only) searched against the image vectors, with their own exact float32
top-10 as truth, for every filter and probes share like the held-out image queries. Text queries sit farther
from the image vectors than an image's neighbours do (0.978 against 0.996 recall at the same probes in
docs/research/vector_index_vectorchord.md section 3), so the tuned share is reported per query kind. An
encoder whose dimension differs from the file's is run on its image queries only.

The bars (docs/research/vector_index_vectorchord.md section 10.5, and the lane brief's 0.95):

1. recall@10 >= 0.95 at every filter, and no more than 0.005 under HNSW's;
2. p95 latency no worse than HNSW's at the same filter (a ratio <= 1.0);
3. build at least 3 times faster than HNSW;
4. the vchordrq index at most half the HNSW index's size.

The tuned default is the smallest ``--probes-percent`` that meets bars 1 and 2 for every encoder and filter;
the report names it as the value for ``OP_VECTOR_PROBES_PERCENT``. Writes ``vchord_product.json`` and
``vchord_product.md`` into ``--out-dir``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench.vectordb.vdb_lib import exact_topk, latency_summary, recall_at_k
from src.domain.embedding_spaces import VectorIndexSpec
from src.services.vector_index import paths
from src.services.vector_index.statements import index_options


if TYPE_CHECKING:
    from collections.abc import Sequence

    import psycopg

TABLE: Final = 'bench_vchord'
K: Final = 10
HNSW_M: Final = 16
HNSW_EF_CONSTRUCTION: Final = 128
HNSW_EF_SEARCH: Final = 160
HNSW_MAX_SCAN_TUPLES: Final = 1_000_000
WARM_UP: Final = 20
GROUPS_SEED: Final = 20261205
RECALL_BAR: Final = 0.95
RECALL_SLACK: Final = 0.005
BUILD_SPEEDUP_BAR: Final = 3.0
SIZE_RATIO_BAR: Final = 0.5
LATENCY_RATIO_BAR: Final = 1.0


@dataclass(frozen=True)
class Row:
    """One measured cell: encoder, arm, filter share (0 = none), setting, and what was measured."""

    encoder: str
    arm: str
    fraction: float
    setting: str
    recall: float
    p50_ms: float
    p95_ms: float
    kind: str = 'image'


# ---- pure parts -----------------------------------------------------------------------------------


def groups_for(n: int, fraction: float, seed: int = GROUPS_SEED) -> np.ndarray:
    """A 0/1 group per row: about ``fraction`` of the rows are 1 (the filtered group)."""
    rng = np.random.default_rng(seed)
    return (rng.random(n) < fraction).astype(np.int32)


def split_queries(vectors: np.ndarray, queries: int) -> tuple[np.ndarray, np.ndarray]:
    if queries <= 0 or queries >= len(vectors):
        msg = f'need 0 < queries < {len(vectors)}'
        raise ValueError(msg)
    data = np.asarray(vectors, dtype=np.float32)
    return data[:-queries], data[-queries:]


def check_text_queries(text: np.ndarray) -> np.ndarray:
    """The text queries as a float32 M x D array; anything else is refused."""
    queries = np.asarray(text, dtype=np.float32)
    if queries.ndim != 2 or len(queries) == 0:
        msg = f'text queries must be a non-empty M x D array, got shape {queries.shape}'
        raise ValueError(msg)
    return queries


def tuned_probes_percent(
    rows: Sequence[Row], hnsw: Sequence[Row], kind: str | None = None
) -> float | None:
    """The smallest probes share whose every vchordrq cell meets the recall and latency bars; with ``kind`` only
    the cells of that query kind count."""
    if kind is not None:
        rows = [r for r in rows if r.kind == kind]
        hnsw = [r for r in hnsw if r.kind == kind]
    base = {(r.encoder, r.kind, r.fraction): r for r in hnsw}
    by_percent: dict[float, list[Row]] = {}
    for row in rows:
        by_percent.setdefault(float(row.setting), []).append(row)
    for percent in sorted(by_percent):
        if all(_meets(r, base.get((r.encoder, r.kind, r.fraction))) for r in by_percent[percent]):
            return percent
    return None


def _meets(row: Row, hnsw: Row | None) -> bool:
    if row.recall < RECALL_BAR:
        return False
    if hnsw is None:
        return True
    return (
        row.recall >= hnsw.recall - RECALL_SLACK and row.p95_ms <= hnsw.p95_ms * LATENCY_RATIO_BAR
    )


def build_verdicts(builds: dict[str, dict[str, Any]]) -> dict[str, bool]:
    """Bars 3 and 4 from the build seconds and index bytes of each arm."""
    hnsw, rq = builds['hnsw'], builds['vchordrq']
    return {
        'build_3x_faster': hnsw['build_s'] >= BUILD_SPEEDUP_BAR * rq['build_s'],
        'index_half_the_size': rq['index_bytes'] <= SIZE_RATIO_BAR * hnsw['index_bytes'],
    }


def vector_text(v: np.ndarray) -> str:
    return '[' + ','.join(f'{float(x):.6f}' for x in v) + ']'


# ---- the database part ----------------------------------------------------------------------------


def _load(conn: psycopg.Connection[Any], data: np.ndarray, groups: dict[float, np.ndarray]) -> None:
    columns = ', '.join(f'g{i} int NOT NULL' for i in range(len(groups)))
    conn.execute(f'DROP TABLE IF EXISTS {TABLE}')
    conn.execute(
        f'CREATE TABLE {TABLE} (k bigint PRIMARY KEY, {columns}, '
        f'embedding halfvec({data.shape[1]}) NOT NULL)'
    )
    names = ', '.join(f'g{i}' for i in range(len(groups)))
    cols = list(groups.values())
    with conn.cursor().copy(f'COPY {TABLE} (k, {names}, embedding) FROM STDIN') as copy:
        for i, v in enumerate(data):
            copy.write_row((i, *(int(g[i]) for g in cols), vector_text(v)))
    for i in range(len(groups)):
        conn.execute(f'CREATE INDEX ON {TABLE} (g{i})')
    conn.execute(f'VACUUM ANALYZE {TABLE}')


def _build(conn: psycopg.Connection[Any], arm: str, rows: int, dim: int) -> dict[str, Any]:
    conn.execute('DROP INDEX IF EXISTS bench_vec_idx')
    if arm == 'hnsw':
        sql = (
            f'CREATE INDEX bench_vec_idx ON {TABLE} USING hnsw (embedding halfvec_cosine_ops) '
            f'WITH (m = {HNSW_M}, ef_construction = {HNSW_EF_CONSTRUCTION})'
        )
        spec: dict[str, Any] = {'m': HNSW_M, 'ef_construction': HNSW_EF_CONSTRUCTION}
    else:
        product = VectorIndexSpec().sized(rows=rows, dim=dim)
        sql = (
            f'CREATE INDEX bench_vec_idx ON {TABLE} USING vchordrq (embedding halfvec_cosine_ops) '
            f'WITH (options = $${index_options(product)}\n$$)'
        )
        spec = product.model_dump()
    started = time.perf_counter()
    conn.execute(sql)
    took = time.perf_counter() - started
    size = conn.execute("SELECT pg_relation_size('bench_vec_idx')").fetchone()
    return {'build_s': took, 'index_bytes': float(size[0] if size else 0), 'spec': spec}


def _settings_sql(arm: str, percent: float, fraction: float, lists: int, rows: int) -> list[str]:
    if arm == 'hnsw':
        mode = 'relaxed_order' if fraction else 'off'
        return [
            f'SET hnsw.ef_search = {HNSW_EF_SEARCH}',
            f"SET hnsw.iterative_scan = '{mode}'",
            f'SET hnsw.max_scan_tuples = {HNSW_MAX_SCAN_TUPLES}',
        ]
    path = paths.SearchPath.PREFILTER if fraction else paths.SearchPath.PLAIN
    kept = max(1, round(rows * fraction)) if fraction else rows
    settings = paths.scan_settings(path, K, kept=kept, lists=lists, percent=percent)
    return [
        f"SET vchordrq.probes = '{settings.probes}'",
        f'SET vchordrq.epsilon = {settings.epsilon}',
        f'SET vchordrq.prefilter = {"on" if settings.prefilter else "off"}',
    ]


def _time_queries(
    conn: psycopg.Connection[Any], queries: np.ndarray, where: str
) -> tuple[list[list[int]], list[float]]:
    found: list[list[int]] = []
    ms: list[float] = []
    sql = (
        f'SELECT k FROM {TABLE} WHERE {where} '  # nosec B608  fixed names
        'ORDER BY embedding <=> CAST(%s AS halfvec) LIMIT %s'
    )
    for q in queries[:WARM_UP]:
        conn.execute(sql, (vector_text(q), K)).fetchall()
    for q in queries:
        literal = vector_text(q)
        started = time.perf_counter()
        rows = conn.execute(sql, (literal, K)).fetchall()
        ms.append((time.perf_counter() - started) * 1000)
        found.append([int(r[0]) for r in rows])
    return found, ms


def run_encoder(
    conn: psycopg.Connection[Any],
    name: str,
    vectors: np.ndarray,
    *,
    queries: int,
    fractions: Sequence[float],
    percents: Sequence[float],
    text: np.ndarray | None = None,
) -> dict[str, Any]:
    data, held = split_queries(vectors, queries)
    rows, dim = data.shape
    sets = [('image', held)]
    if text is not None and text.shape[1] == dim:
        sets.append(('text', text))
    groups = {f: groups_for(rows, f) for f in fractions}
    _load(conn, data, groups)
    filters = [(0.0, 'true', np.ones(rows, dtype=bool))] + [
        (f, f'g{i} = 1', groups[f] == 1) for i, f in enumerate(fractions)
    ]
    truth = {(k, f): exact_topk(data, q, mask, K) for k, q in sets for f, _, mask in filters}
    builds: dict[str, dict[str, Any]] = {}
    cells: list[Row] = []
    for arm in ('hnsw', 'vchordrq'):
        builds[arm] = _build(conn, arm, rows, dim)
        lists = int(builds[arm]['spec'].get('lists', 1))
        for kind, asked in sets:
            for fraction, where, _ in filters:
                for percent in percents if arm == 'vchordrq' else (0.0,):
                    for statement in _settings_sql(arm, percent, fraction, lists, rows):
                        conn.execute(statement)
                    found, ms = _time_queries(conn, asked, where)
                    summary = latency_summary(ms)
                    cells.append(
                        Row(
                            name,
                            arm,
                            fraction,
                            str(percent),
                            recall_at_k(truth[kind, fraction], found, K),
                            summary['p50_ms'],
                            summary['p95_ms'],
                            kind,
                        )
                    )
    conn.execute(f'DROP TABLE {TABLE}')
    return {'rows': rows, 'dim': dim, 'builds': builds, 'cells': cells}


def report(results: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], str]:
    cells = [c for r in results.values() for c in r['cells']]
    hnsw = [c for c in cells if c.arm == 'hnsw']
    rq = [c for c in cells if c.arm == 'vchordrq']
    tuned = tuned_probes_percent(rq, hnsw)
    kinds = sorted({c.kind for c in cells})
    tuned_by_kind = {k: tuned_probes_percent(rq, hnsw, k) for k in kinds}
    verdicts = {name: build_verdicts(r['builds']) for name, r in results.items()}
    body = {
        'tuned_probes_percent': tuned,
        'tuned_probes_percent_by_kind': tuned_by_kind,
        'build_verdicts': verdicts,
        'encoders': {
            name: {
                'rows': r['rows'],
                'dim': r['dim'],
                'builds': r['builds'],
                'cells': [c.__dict__ for c in r['cells']],
            }
            for name, r in results.items()
        },
    }
    lines = [
        '# vchordrq against HNSW on real vectors',
        '',
        f'Tuned OP_VECTOR_PROBES_PERCENT: {tuned if tuned is not None else "none meets the bars"}',
        '',
        *(
            f'Tuned for {k} queries: {v if v is not None else "none meets the bars"}'
            for k, v in tuned_by_kind.items()
        ),
        '',
        '| Encoder | Queries | Arm | Filter share | Probes % | Recall@10 | p50 ms | p95 ms |',
        '|---|---|---|---|---|---|---|---|',
    ]
    lines += [
        f'| {c.encoder} | {c.kind} | {c.arm} | {c.fraction:g} | {c.setting} | {c.recall:.3f} | '
        f'{c.p50_ms:.1f} | {c.p95_ms:.1f} |'
        for c in cells
    ]
    lines += ['', '| Encoder | Arm | Build s | Index GB |', '|---|---|---|---|']
    for name, r in results.items():
        for arm, b in r['builds'].items():
            lines.append(f'| {name} | {arm} | {b["build_s"]:.0f} | {b["index_bytes"] / 1e9:.3f} |')
    lines += ['', f'Build bars: {json.dumps(verdicts)}']
    return body, '\n'.join(lines) + '\n'


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--dsn', required=True, help='a throwaway server of the product image')
    parser.add_argument(
        '--vectors', action='append', required=True, help='NAME=PATH of an N x D .npy (repeat)'
    )
    parser.add_argument('--queries', type=int, default=300)
    parser.add_argument('--filter-fraction', type=float, action='append', default=None)
    parser.add_argument('--probes-percent', type=float, action='append', default=None)
    parser.add_argument(
        '--text-queries',
        type=Path,
        default=None,
        help='an M x D .npy of text embeddings: a second query kind against the image vectors',
    )
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    fractions = args.filter_fraction or [0.0026, 0.03]
    percents = args.probes_percent or [3.0, 6.25, 12.5, 25.0]
    import psycopg

    text = check_text_queries(np.load(args.text_queries)) if args.text_queries else None
    results: dict[str, dict[str, Any]] = {}
    with psycopg.connect(args.dsn, autocommit=True) as conn:
        conn.execute('CREATE EXTENSION IF NOT EXISTS vchord CASCADE')
        conn.execute("SET maintenance_work_mem = '8GB'")
        for item in args.vectors:
            name, _, path = item.partition('=')
            vectors = np.load(path, mmap_mode='r')
            results[name] = run_encoder(
                conn,
                name,
                vectors,
                queries=args.queries,
                fractions=fractions,
                percents=percents,
                text=text,
            )
    body, markdown = report(results)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'vchord_product.json').write_text(json.dumps(body, indent=2, default=str))
    (args.out_dir / 'vchord_product.md').write_text(markdown)
    sys.stdout.write(markdown)
    return 0


if __name__ == '__main__':
    sys.exit(main())
