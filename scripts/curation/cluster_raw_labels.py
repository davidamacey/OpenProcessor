#!/usr/bin/env python3
"""Cluster raw VLM class labels into ranked candidate sub-classes.

Populates the ``raw_label_clusters`` table ``GET {api_prefix}/review/raw_label_clusters`` reads
(until this runs, that endpoint returns ``status: "empty"``):

1. One grouped read of the project's class opinions pulls every distinct raw VLM label and its item
   count (optionally only the answers the registry could not resolve, ``--unmatched-only``).
2. The labels are embedded and grouped by average-linkage agglomerative
   clustering on cosine distance (see
   :mod:`src.services.curation.raw_label_clusters`); each group is named
   after its most frequent member and ranked by item volume.
3. One row per raw label (``label_cluster_id``, ``cluster_name``, ``distance``) is upserted in one
   transaction, in label order.

Re-running is safe: cluster ids are a stable hash of the cluster name and the write replaces a
row only when its values differ, so a second run over the same labels changes nothing. A label
past ``--max-terms`` keeps the row an earlier run gave it. Two runs at once write the same rows in
the same order and cannot deadlock; the second only repeats the embedding work.

Embedding backends (``--embedder``):

* ``pe`` — the stack's own PE-Core text encoder, in-process on CPU (needs
  ``torch`` + ``perception_models``; available inside the API container).
* ``sentence-transformers`` — any sentence-transformers model
  (``--st-model``, default ``all-MiniLM-L6-v2``); optional dependency.
* ``hash`` — dependency-free hashed word + character-trigram vectors.
  Collapses spelling/punctuation variants but is not semantic.
* ``auto`` (default) — first of the above that loads, with a warning when
  it falls back to ``hash``.

Usage::

    # Inside the API container (the database and the bound project from the environment)
    python3 scripts/curation/cluster_raw_labels.py --dry-run --report /tmp/raw_clusters.json
    python3 scripts/curation/cluster_raw_labels.py --min-count 3 --distance-threshold 0.30

    # Only the labels that did not resolve to a registry class
    python3 scripts/curation/cluster_raw_labels.py --unmatched-only
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config.frame_engine import frame_engine_url
from src.config.project_context import current_project_id
from src.db.engine import run_with_engine
from src.db.repos import raw_labels
from src.db.repos.analysers import get_or_create_analyser
from src.db.repos.results import ResultWrite, upsert_results
from src.db.session import async_session_factory, project_tx
from src.services.curation.raw_label_clusters import (
    ClusterAssignment,
    cluster_terms,
    hash_embed,
    rank_clusters,
)
from src.services.models import residency
from src.services.projects.script_binding import add_project_argument, bind_script_project


if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np


logger = logging.getLogger('cluster_raw_labels')


# =============================================================================
# Embedders
# =============================================================================


def _pe_embedder() -> Callable[[list[str]], np.ndarray]:
    from src.clients.pe_encoder import PEEncoder

    encoder = PEEncoder(make_room=residency.make_room_sync(frame_engine_url()))
    encoder.warm_text_encoder()
    return encoder.encode_text


def _st_embedder(model_name: str) -> Callable[[list[str]], np.ndarray]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def _embed(terms: list[str]) -> np.ndarray:
        result: np.ndarray = model.encode(terms, batch_size=128, normalize_embeddings=True)
        return result

    return _embed


def resolve_embedder(name: str, st_model: str) -> tuple[Callable[[list[str]], np.ndarray], str]:
    """Return ``(embed_fn, backend_label)`` for ``--embedder``."""
    if name == 'hash':
        return hash_embed, 'hash'
    if name == 'pe':
        return _pe_embedder(), 'pe'
    if name == 'sentence-transformers':
        return _st_embedder(st_model), f'sentence-transformers:{st_model}'
    for label, factory in (
        ('pe', _pe_embedder),
        (f'sentence-transformers:{st_model}', lambda: _st_embedder(st_model)),
    ):
        try:
            return factory(), label
        except Exception as exc:
            # Broad on purpose: a missing optional dependency surfaces as
            # ImportError, but a missing/unfetchable checkpoint can raise
            # anything. Either way the next backend is tried and the choice
            # is logged, never silent.
            logger.info('embedder %s unavailable: %s', label, exc)
    logger.warning(
        'no semantic text encoder available; falling back to hashed token/trigram vectors. '
        'Clusters will merge spelling variants only. Install one and re-run for semantic groups.'
    )
    return hash_embed, 'hash'


# =============================================================================
# The record
# =============================================================================

ANALYSER_KIND = 'raw_label_clustering'
WRITE_CHUNK = 5000
"""Rows per statement: six values each stay far below the driver's 65,535 bound values."""


async def fetch_label_counts(*, max_terms: int, unmatched_only: bool) -> list[tuple[str, int]]:
    """The most used raw labels of the bound project (blank ones left out), one short session."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        found = await raw_labels.label_counts(
            session, project, max_terms=max_terms, unmatched_only=unmatched_only
        )
    return [(label, n) for label, n in found if label.strip()]


async def write_clusters(
    assignments: dict[str, ClusterAssignment], *, embedder: str, params: dict[str, Any]
) -> dict[str, int]:
    """One row per raw label, in label order, in one transaction (no item is touched, so there is no
    item lock and nothing to fold). Returns the rows ``labels`` and ``changed`` (new or different)."""
    project = current_project_id()
    rows_by_label = sorted(assignments.items())
    changed = 0
    async with async_session_factory()() as session, project_tx(session, project):
        analyser = await get_or_create_analyser(
            session, kind=ANALYSER_KIND, name=embedder, version='1', params=params
        )
        for start in range(0, len(rows_by_label), WRITE_CHUNK):
            chunk = rows_by_label[start : start + WRITE_CHUNK]
            rows = [
                {
                    'raw_label': label,
                    'analyser_id': analyser,
                    'label_cluster_id': a.label_cluster_id,
                    'cluster_name': a.cluster_name,
                    'distance': a.distance,
                }
                for label, a in chunk
            ]
            changed += await upsert_results(
                session, project, [ResultWrite('raw_label_clusters', rows)]
            )
    return {'labels': len(rows_by_label), 'changed': changed}


# =============================================================================
# Driver
# =============================================================================


async def run(
    *,
    embed: Callable[[list[str]], np.ndarray],
    embedder: str = 'hash',
    max_terms: int = 5000,
    min_count: int = 3,
    distance_threshold: float = 0.30,
    unmatched_only: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Fetch, cluster, and (unless ``dry_run``) write. Returns a summary."""
    term_counts = await fetch_label_counts(max_terms=max_terms, unmatched_only=unmatched_only)
    if not term_counts:
        return {'n_terms': 0, 'n_clusters': 0, 'clusters': [], 'write': {}}
    terms = [t for t, _ in term_counts]
    counts = [c for _, c in term_counts]
    assignments = cluster_terms(
        terms, counts, embed, distance_threshold=distance_threshold, min_count=min_count
    )
    ranked = rank_clusters(assignments, dict(term_counts))
    write: dict[str, int] = {}
    if not dry_run:
        write = await write_clusters(
            assignments,
            embedder=embedder,
            params={
                'distance_threshold': distance_threshold,
                'min_count': min_count,
                'max_terms': max_terms,
                'unmatched_only': unmatched_only,
            },
        )
    return {'n_terms': len(terms), 'n_clusters': len(ranked), 'clusters': ranked, 'write': write}


def _print_ranked(ranked: list[dict[str, Any]], top: int) -> None:
    print(f'\n{"label_cluster_id":>16}  {"n_items":>8}  {"n_terms":>7}  name  [samples]')
    for c in ranked[:top]:
        samples = ', '.join(f'{s["label"]}({s["count"]})' for s in c['sample_terms'])
        print(
            f'{c["label_cluster_id"]:>16}  {c["n_items"]:>8}  {c["n_terms"]:>7}  '
            f'{c["cluster_name"]}  [{samples}]'
        )


async def _async_main(args: argparse.Namespace) -> int:
    embed, backend = resolve_embedder(args.embedder, args.st_model)
    logger.info('project=%s embedder=%s dry_run=%s', args.project, backend, args.dry_run)

    started = time.monotonic()
    summary = await run(
        embed=embed,
        embedder=backend,
        max_terms=args.max_terms,
        min_count=args.min_count,
        distance_threshold=args.distance_threshold,
        unmatched_only=args.unmatched_only,
        dry_run=args.dry_run,
    )
    summary['embedder'] = backend
    summary['elapsed_s'] = round(time.monotonic() - started, 1)
    if summary['n_terms'] == 0:
        logger.warning('no raw labels in the project; nothing to cluster')
        return 0
    _print_ranked(summary['clusters'], args.top)
    logger.info(
        '%d terms -> %d clusters; write: %s (%.1fs)',
        summary['n_terms'],
        summary['n_clusters'],
        summary['write'],
        summary['elapsed_s'],
    )
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(summary, indent=2), encoding='utf-8')
        logger.info('wrote report %s', args.report)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        '--embedder',
        choices=['auto', 'pe', 'sentence-transformers', 'hash'],
        default='auto',
    )
    p.add_argument('--st-model', default='all-MiniLM-L6-v2')
    p.add_argument('--max-terms', type=int, default=5000, help='Distinct labels to cluster')
    p.add_argument(
        '--min-count', type=int, default=3, help='Labels on fewer items stay singleton clusters'
    )
    p.add_argument(
        '--distance-threshold',
        type=float,
        default=0.30,
        help='Cosine-distance cut for average-linkage clustering',
    )
    p.add_argument(
        '--unmatched-only',
        action='store_true',
        help='Only cluster labels of answers the registry could not resolve',
    )
    p.add_argument('--top', type=int, default=50, help='Clusters to print')
    p.add_argument('--report', type=Path, default=None, help='Write the ranked clusters as JSON')
    p.add_argument('--dry-run', action='store_true', help='Cluster and report; write nothing')
    add_project_argument(p)
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    args = build_parser().parse_args(argv)
    bind_script_project(args.project)
    return asyncio.run(run_with_engine(_async_main(args), 'op-cluster-raw-labels'))


if __name__ == '__main__':
    sys.exit(main())
