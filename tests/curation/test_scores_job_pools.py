"""Regression tests for the per-scorer pool fix in ``item_scores/job.py``.

Before this fix, every scorer (including ``mistakenness``) was handed the
clustering *residual* pool
(``clustering.residual_fetch.fetch_residual_embeddings``), which
explicitly excludes confidently machine-labeled items. That's backwards for mistakenness: it
exists to audit machine labels, not to score unlabeled residual items, and it never touches
embeddings at all (it reads the probe's row and the item's class). Live symptom before the fix: a
1,351-item residual pool yielded ``mistakenness n_scored=1`` while 7,936 items were actually
probe-scored.

Two things are exercised here:

1. the ``probe_scored`` pool read: one statement of ``probe_predictions`` joined to ``item_state``
   (its rules are proved on PostgreSQL by ``tests/db/test_score_pages.py``); the SQL text is
   checked here for the exclusions it must carry.
2. ``run_scoring_job``'s pool wiring — spy scorers standing in for the
   real ``uniqueness``/``mistakenness`` classes, proving each scorer is
   handed the pool matching its declared ``.pool``, and that a pool no
   requested scorer needs is never fetched.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from curation.jobs_a.ctx import FakeCtx
from src.db.repos import score_reads
from src.services.curation.item_scores import job as scores_job
from src.services.curation.item_scores.base import ScoreResult


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def test_the_probe_scored_pool_excludes_the_holdout_the_excluded_and_the_validated() -> None:
    sql = str(score_reads._PROBE_SCORED)
    assert 'pp.class_name IS NOT NULL' in sql
    assert 'NOT s.holdout' in sql
    assert 'NOT s.excluded' in sql
    assert 'NOT s.class_validated' in sql
    assert 'LIMIT' not in sql  # the whole pool: a partial one would under-audit


# =============================================================================
# 2. run_scoring_job pool wiring
# =============================================================================


class _SpyScorer:
    """Stand-in CropScorer recording exactly what it was handed."""

    def __init__(self, name: str, pool: str) -> None:
        self.name = name
        self.pool = pool
        self.writes: tuple[str, ...] = (f'{name}_score',)
        self.version = 'test'
        self.calls: list[dict[str, Any]] = []

    async def score(
        self,
        ids: list[str],
        embeddings: np.ndarray,
        *,
        open_session: Any = None,
        progress: Any = None,
    ) -> ScoreResult:
        self.calls.append({'ids': list(ids), 'embeddings': embeddings})
        return ScoreResult(scorer=self.name, version=self.version, scored_at='t')


async def _run_with_spies(
    monkeypatch: pytest.MonkeyPatch,
    scorer_names: list[str],
    spies: dict[str, _SpyScorer],
    *,
    residual_pool: tuple[list[str], np.ndarray] | None = None,
    probe_pool_ids: list[str] | None = None,
    fail_residual_fetch: bool = False,
) -> dict[str, Any]:

    monkeypatch.setattr(
        'src.services.curation.item_scores.get_scorer',
        lambda name, **kwargs: spies[name],
    )

    async def _fake_residual(session, project, **kwargs):
        assert kwargs == {'exclude_holdout': True}
        if fail_residual_fetch:
            raise AssertionError('fetch_residual_embeddings must not be called')
        assert residual_pool is not None
        return residual_pool

    monkeypatch.setattr(
        'src.services.curation.clustering.residual_fetch.fetch_residual_embeddings',
        _fake_residual,
    )

    async def _fake_probe_ids(_session, _project):
        assert probe_pool_ids is not None
        return probe_pool_ids

    monkeypatch.setattr('src.db.repos.score_reads.probe_scored_crop_ids', _fake_probe_ids)

    async def _no_write(_open_session, _project, _result):
        return 0

    monkeypatch.setattr(scores_job, 'write_scores', _no_write)

    ctx = FakeCtx(uuid.uuid4(), uuid.uuid4(), {'scorers': scorer_names})

    @asynccontextmanager
    async def _no_session() -> AsyncIterator[object]:
        yield object()

    ctx.session = _no_session
    return await scores_job.run_scoring_job(ctx, scorer_names)


@pytest.mark.asyncio
async def test_uniqueness_still_receives_residual_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    spy = _SpyScorer('uniqueness', 'residual')
    residual_ids = ['r1', 'r2', 'r3']
    residual_embeddings = np.ones((3, 4), dtype=np.float32)

    state = await _run_with_spies(
        monkeypatch,
        ['uniqueness'],
        {'uniqueness': spy},
        residual_pool=(residual_ids, residual_embeddings),
    )

    assert len(spy.calls) == 1
    assert spy.calls[0]['ids'] == residual_ids
    assert np.array_equal(spy.calls[0]['embeddings'], residual_embeddings)

    assert state['results']['uniqueness']['pool'] == 'residual'
    assert state['results']['uniqueness']['pool_size'] == 3


@pytest.mark.asyncio
async def test_mistakenness_receives_probe_scored_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    spy = _SpyScorer('mistakenness', 'probe_scored')
    probe_ids = ['machine_labeled_item', 'plain_item']

    state = await _run_with_spies(
        monkeypatch,
        ['mistakenness'],
        {'mistakenness': spy},
        probe_pool_ids=probe_ids,
        fail_residual_fetch=True,
    )

    assert len(spy.calls) == 1
    assert spy.calls[0]['ids'] == probe_ids
    assert spy.calls[0]['embeddings'].shape == (2, 0)

    assert state['results']['mistakenness']['pool'] == 'probe_scored'
    assert state['results']['mistakenness']['pool_size'] == 2


@pytest.mark.asyncio
async def test_only_needed_pools_are_fetched(monkeypatch: pytest.MonkeyPatch) -> None:
    """scorers=['mistakenness'] must never call
    fetch_residual_embeddings — asserted by making that fake raise
    if it's invoked."""
    spy = _SpyScorer('mistakenness', 'probe_scored')

    await _run_with_spies(
        monkeypatch,
        ['mistakenness'],
        {'mistakenness': spy},
        probe_pool_ids=['a', 'b', 'c'],
        fail_residual_fetch=True,
    )

    assert len(spy.calls) == 1
    assert spy.calls[0]['ids'] == ['a', 'b', 'c']


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
