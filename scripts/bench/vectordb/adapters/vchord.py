"""VectorChord adapter: the pgvector tables and queries with a ``vchordrq`` index.

Everything but the extension, the index and the query-time settings is the pgvector adapter's
(``halfvec`` columns, COPY load, B-tree filter indexes, the search SQL). Docs read for the pinned
release (image tag in ``docker/bench/vectordb/compose.yml``):

* https://docs.vectorchord.ai/vectorchord/usage/indexing.html: ``vchordrq`` options, the cosine
  advice (``residual_quantization`` and ``build.internal.spherical_centroids``), ``lists``.
* https://docs.vectorchord.ai/vectorchord/usage/partitioning-tuning.html: ``lists`` by row count.
* https://docs.vectorchord.ai/vectorchord/usage/prefilter.html: ``vchordrq.prefilter``, for strict
  and cheap filters only.
* The query-time settings are ``vchordrq.probes`` and ``vchordrq.epsilon`` (default 1.9).
"""

from __future__ import annotations

import math
from typing import Any

from scripts.bench.vectordb.adapters.pgvector import TABLE, PgvectorAdapter


DEFAULT_BUILD_THREADS = 16  # the cgroup budget of every candidate (compose x-limits)


def lists_for(rows: int) -> list[int]:
    """Partitions by row count, from the documented table (the middle of each band).

    Below 100,000 rows the space is not partitioned; N/500 up to 2,000,000; 4-8 sqrt(N) up to
    50,000,000; 8-16 sqrt(N) beyond.
    """
    if rows < 100_000:
        return []
    if rows < 2_000_000:
        return [round(rows / 500)]
    if rows < 50_000_000:
        return [round(6 * math.sqrt(rows))]
    return [round(12 * math.sqrt(rows))]


class VchordAdapter(PgvectorAdapter):
    engine = 'vchord'
    container = 'vchord'
    data_path = '/var/lib/postgresql'
    extension_sql = 'CREATE EXTENSION IF NOT EXISTS vchord CASCADE'

    def __init__(self, arm: dict[str, Any], endpoint: str) -> None:
        super().__init__(arm, endpoint)
        self.lists: list[int] | None = None  # known once the index is built here

    def session_sql(self) -> list[str]:
        return ['SET vchordrq.prefilter = on'] if self.arm.get('prefilter') else []

    def index_sql(self) -> str:
        self.lists = list(self.arm.get('lists') or lists_for(self.rows))
        ops = 'halfvec_cosine_ops' if self.vtype == 'halfvec' else 'vector_cosine_ops'
        quantization = 'true' if self.arm.get('residual_quantization', True) else 'false'
        threads = int(self.arm.get('build_threads', DEFAULT_BUILD_THREADS))
        return (
            f'CREATE INDEX vchordrq_idx ON {TABLE} USING vchordrq (embedding {ops}) '
            f'WITH (options = $$\n'
            f'residual_quantization = {quantization}\n'
            f'[build.internal]\n'
            f'lists = [{", ".join(str(n) for n in self.lists)}]\n'
            f'spherical_centroids = true\n'
            f'build_threads = {threads}\n'
            f'$$)'
        )

    def apply_search_params(self, c: Any, params: dict[str, Any]) -> None:
        """``probes`` (an empty value when the index is not partitioned) and ``epsilon``."""
        key = (int(params['probes']), params.get('epsilon'))
        if getattr(self.local, 'applied', None) == key:
            return
        probes = "''" if self.lists == [] else f"'{key[0]}'"
        c.execute(f'SET vchordrq.probes = {probes}')
        if key[1] is not None:
            c.execute(f'SET vchordrq.epsilon = {float(key[1])}')
        self.local.applied = key
