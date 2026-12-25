"""Tests for the mistakenness (confident-learning margin) scorer: the scalar-field approximation
(``compute_mistakenness_from_margin``) that ``MistakennessScorer`` uses, given only
``probe_pred_confidence``/``probe_pred_margin`` are persisted per crop (see the ``mistakenness.py``
module docstring for why)."""

from __future__ import annotations

import numpy as np
import pytest

from src.services.curation.item_scores.mistakenness import compute_mistakenness_from_margin


# =============================================================================
# Production scalar-field approximation
# =============================================================================


def test_margin_approximation_zero_on_agreement() -> None:
    agrees = np.array([True, True, False, False])
    conf = np.array([0.9, 0.7, 0.6, 0.55])
    margin = np.array([0.3, 0.2, 0.25, 0.1])
    out = compute_mistakenness_from_margin(agrees, conf, margin)
    np.testing.assert_allclose(out[:2], [0.0, 0.0])
    np.testing.assert_allclose(out[2:], margin[2:])


def test_margin_approximation_defensive_against_bad_confidence() -> None:
    agrees = np.array([False, False])
    conf = np.array([np.nan, -1.0])
    margin = np.array([0.5, 0.4])
    out = compute_mistakenness_from_margin(agrees, conf, margin)
    np.testing.assert_allclose(out, [0.0, 0.0])


if __name__ == '__main__':
    pytest.main([__file__, '-v'])


class _Session:
    """``open_session`` that only counts how many sessions were opened."""

    def __init__(self) -> None:
        self.opened = 0

    def __call__(self):
        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def one():
            self.opened += 1
            yield object()

        return one()


@pytest.mark.asyncio
async def test_scorer_scores_from_the_probe_row_and_skips_an_item_the_probe_has_no_row_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An item the probe gave no class (outside the probe's classes), confidence or margin gets no
    score, not a high one; one whose class the probe names is scored from the margin."""
    import uuid

    from src.db.repos import score_reads
    from src.services.curation.item_scores.mistakenness import MistakennessScorer

    signals = {
        'in': score_reads.ProbeSignal('sedan', 0.8, 0.6, 'suv'),
        'agree': score_reads.ProbeSignal('suv', 0.9, 0.5, 'SUV'),
        'unlabeled': score_reads.ProbeSignal('sedan', 0.8, 0.4, None),
        # the class was renamed after the probe ran: the ids still say it agrees
        'renamed': score_reads.ProbeSignal('car', 0.9, 0.5, 'automobile', 1, 1),
    }

    async def fake_signals(_session: object, _project: object, ids: list[str]) -> dict:
        return {i: signals[i] for i in ids if i in signals}

    monkeypatch.setattr('src.db.repos.score_reads.probe_signals', fake_signals)
    monkeypatch.setattr('src.config.project_context.current_project_id', uuid.uuid4)
    session = _Session()

    result = await MistakennessScorer().score(
        ['in', 'agree', 'unlabeled', 'renamed', 'no_probe_row'],
        np.zeros((5, 0), dtype=np.float32),
        open_session=session,
    )

    assert set(result.scores) == {'in', 'agree', 'unlabeled', 'renamed'}
    assert result.scores['renamed'] == 0.0
    assert result.scores['in'] == pytest.approx(0.6)
    assert result.scores['agree'] == 0.0  # the same class, whatever its spelling
    assert result.scores['unlabeled'] == pytest.approx(0.4)
    assert result.extra['n_skipped_unscored_by_probe'] == 1
    assert session.opened == 1


@pytest.mark.asyncio
async def test_scorer_reads_the_probe_rows_a_chunk_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import uuid

    from src.services.curation.item_scores import mistakenness

    reads: list[int] = []

    async def fake_signals(_session: object, _project: object, ids: list[str]) -> dict:
        reads.append(len(ids))
        return {}

    monkeypatch.setattr('src.db.repos.score_reads.probe_signals', fake_signals)
    monkeypatch.setattr('src.config.project_context.current_project_id', uuid.uuid4)

    await mistakenness.MistakennessScorer().score(
        [f'c{i}' for i in range(2_500)],
        np.zeros((2_500, 0), dtype=np.float32),
        open_session=_Session(),
    )

    assert reads == [1_000, 1_000, 500]
