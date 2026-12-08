"""Run R3: recall of vector only, text only and fused search, and the unknown-word check.

Fusion is reciprocal rank with constant 60 (Cormack, Clarke, Buettcher, SIGIR 2009). Run
``score.py --help``; the database stage needs the ``op-research`` PostgreSQL started by the
coordinator (see ``load_postgres.py``).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.research.hybrid_search import load_postgres as db
from scripts.research.judge_stats import wilson_interval
from scripts.research.standard_benchmarks.metrics import paired_bootstrap


RRF_K = 60
DEPTH = 100
KS = (1, 5, 10)
RESAMPLES = 10_000


def rrf_fuse(lists: Sequence[Sequence[int]], k: int = RRF_K) -> list[int]:
    """Reciprocal rank fusion: score(d) = sum over lists of 1 / (k + rank), rank from 1.

    Ties break by the smaller id so the output is deterministic.
    """
    scores: dict[int, float] = {}
    for ranked in lists:
        for rank, doc in enumerate(ranked, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return [d for d, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]


def fused_answer(text_ids: Sequence[int], vector_ids: Sequence[int], k: int = RRF_K) -> list[int]:
    """Fuse both lists; a query with no text hit answers the vector list unchanged."""
    if not text_ids:
        return list(vector_ids)
    return rrf_fuse([text_ids, vector_ids], k)


def hits_at(ranked_per_query: Sequence[Sequence[int]], truth: Sequence[int], k: int) -> np.ndarray:
    """1.0 where the right answer is in the first k of that query's list."""
    return np.array(
        [1.0 if t in list(r)[:k] else 0.0 for r, t in zip(ranked_per_query, truth, strict=True)]
    )


def summarise(name: str, ranked: list[list[int]], truth: list[int]) -> dict[str, Any]:
    out: dict[str, Any] = {'arm': name, 'n': len(truth)}
    for k in KS:
        h = int(hits_at(ranked, truth, k).sum())
        lo, hi = wilson_interval(h, len(truth))
        out[f'recall@{k}'] = {'value': h / len(truth), 'hits': h, 'ci95': [lo, hi]}
    out['no_hit'] = sum(1 for r in ranked if not r)
    return out


def evaluate(
    truth: list[int], vector: list[list[int]], text: list[list[int]], text_or: list[list[int]]
) -> dict[str, Any]:
    fused = [fused_answer(t, v) for t, v in zip(text, vector, strict=True)]
    fused_or = [fused_answer(t, v) for t, v in zip(text_or, vector, strict=True)]
    arms = {
        'vector': vector,
        'text_and': text,
        'fused_and': fused,
        'text_or': text_or,
        'fused_or': fused_or,
    }
    report: dict[str, Any] = {name: summarise(name, r, truth) for name, r in arms.items()}
    for fused_name in ('fused_and', 'fused_or'):
        diff = paired_bootstrap(
            hits_at(arms[fused_name], truth, 10),
            hits_at(vector, truth, 10),
            resamples=RESAMPLES,
            seed=db.SEED,
        )
        report[f'{fused_name}_minus_vector@10'] = diff
    report['bar_fused_recall10_not_below_vector'] = report['fused_and_minus_vector@10']['hi'] >= 0
    return report


def unknown_word_check(vector: list[list[int]], text: list[list[int]]) -> dict[str, Any]:
    """Each unknown-word query must answer, and with exactly the vector list."""
    answers = [fused_answer(t, v) for t, v in zip(text, vector, strict=True)]
    answered = sum(1 for a in answers if a)
    identical = sum(1 for a, v in zip(answers, vector, strict=True) if a == list(v))
    return {
        'n': len(vector),
        'answered': answered,
        'identical_to_vector': identical,
        'with_text_hit': sum(1 for t in text if t),
        'passes': answered == len(vector) and identical == len(vector),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True, help='folder holding the loaded run files')
    p.add_argument('--compose-dir', type=Path, required=True)
    p.add_argument('--timeout', type=int, default=600, help='seconds for each database call')
    a = p.parse_args(argv)
    meta = json.loads((a.out / 'queries.json').read_text())
    caption_q, unknown_q = meta['caption'], meta['unknown']
    started = datetime.now(UTC).isoformat(timespec='seconds')
    ranked = db.ranked_lists(a.compose_dir, a.timeout)
    ids_c = [q['qid'] for q in caption_q]
    ids_u = [q['qid'] for q in unknown_q]
    truth = [int(q['coco_id']) for q in caption_q]
    report = {
        'started_utc': started,
        'finished_utc': datetime.now(UTC).isoformat(timespec='seconds'),
        'seed': db.SEED,
        'rrf_k': RRF_K,
        'depth': DEPTH,
        'ef_search': db.EF_SEARCH,
        'captions': evaluate(
            truth,
            [ranked['vector'][i] for i in ids_c],
            [ranked['text_and'][i] for i in ids_c],
            [ranked['text_or'][i] for i in ids_c],
        ),
        'unknown_words': unknown_word_check(
            [ranked['vector'][i] for i in ids_u], [ranked['text_and'][i] for i in ids_u]
        ),
    }
    (a.out / 'results.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
