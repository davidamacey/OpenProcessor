"""VectorChord adapter: the pgvector tables and queries with a ``vchordrq`` index.

Everything but the extension, the index and the query-time settings is the pgvector adapter's
(``halfvec`` columns, COPY load, B-tree filter indexes, the search SQL). Docs read for the pinned
release (image tag in ``docker/bench/vectordb/compose.yml``):

* The maintained fork's docs (https://vchord.pgsty.com/docs/vchord/usage/indexing/,
  .../partitioning-tuning/, .../prefilter/): ``vchordrq`` options, the cosine advice
  (``residual_quantization`` and ``build.internal.spherical_centroids``), ``lists`` by row count,
  ``vchordrq.prefilter`` (for strict and cheap filters only). Query-time settings are
  ``vchordrq.probes`` and ``vchordrq.epsilon`` (default 1.9).
* Immich's settings (``server/src/utils/database.ts`` ``vectorIndexQuery``,
  ``server/src/repositories/database.repository.ts`` ``targetListCount`` and ``targetProbeCount``):
  ``residual_quantization = false``, ``spherical_centroids = true``, ``sampling_factor = 1024``,
  lists from the row count, probes ``ceil(lists / 8)``.

An arm picks the recipe: ``lists_rule`` is ``immich`` or ``docs``; ``residual_quantization``,
``sampling_factor``, ``build_threads`` and ``lists`` override single options.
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


def immich_lists_for(rows: int) -> list[int]:
    """Immich's ``targetListCount``: one list below 128,000 rows, then powers of two."""
    if rows < 128_000:
        return [1]
    if rows < 2_048_000:
        return [1 << int(rows / 1000).bit_length()]
    return [1 << (math.isqrt(rows).bit_length() + 1)]


LISTS_RULES = {'docs': lists_for, 'immich': immich_lists_for}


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
        self.lists = list(
            self.arm.get('lists') or LISTS_RULES[self.arm.get('lists_rule', 'docs')](self.rows)
        )
        ops = 'halfvec_cosine_ops' if self.vtype == 'halfvec' else 'vector_cosine_ops'
        quantization = 'true' if self.arm.get('residual_quantization', True) else 'false'
        threads = int(self.arm.get('build_threads', DEFAULT_BUILD_THREADS))
        factor = self.arm.get('sampling_factor')
        sampling = f'sampling_factor = {int(factor)}\n' if factor else ''
        return (
            f'CREATE INDEX vchordrq_idx ON {TABLE} USING vchordrq (embedding {ops}) '
            f'WITH (options = $$\n'
            f'residual_quantization = {quantization}\n'
            f'[build.internal]\n'
            f'lists = [{", ".join(str(n) for n in self.lists)}]\n'
            f'spherical_centroids = true\n'
            f'build_threads = {threads}\n'
            f'{sampling}'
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
