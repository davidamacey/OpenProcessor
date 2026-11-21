"""Mistakenness scorer — confident-learning margin.

Northcutt/Jiang/Chuang, "Confident Learning" (JAIR 2021 / cleanlab):
``mistakenness = p(ŷ) - p(y_stored)`` for a crop where the probe's top-1
prediction ``ŷ`` disagrees with the stored label ``y_stored``. This is the
published formulation behind the existing (hand-rolled) "sort
model_disagreements by entropy ascending" heuristic — that tab is untouched here; this scorer
feeds the *new* additive ``/curation/scores/*`` surface instead.

Two layers, because of a real persistence constraint:

* :func:`compute_mistakenness_from_posterior` — the canonical formula, given
  a full ``(n, nc)`` class-posterior matrix. This is what
  ``tests/curation/test_mistakenness.py`` exercises (synthetic label-flip,
  AUROC acceptance bar) — it needs the true posterior to be a fair test of
  the *math*, independent of what we happen to persist per-crop today.
* :func:`compute_mistakenness_from_margin` — the **production** path. We
  persist only scalar probe summaries per crop
  (``probe_pred_confidence`` = p(ŷ), ``probe_pred_margin`` = p(ŷ) - p(second))
  — not the full ``nc``-length posterior (would bloat the index). When the
  probe agrees with the stored label,
  mistakenness is defined as 0 (probe/human perfectly consistent — no
  evidence of a bad label). When it disagrees, we don't know p(y_stored)
  exactly, but if the stored label is the probe's rank-2 class (the common
  near-miss-confusion case), p(y_stored) ≈ p(ŷ) - margin, which makes
  ``mistakenness ≈ probe_pred_margin``. If the stored label is ranked lower
  than 2, the true p(y_stored) is even smaller, so this *underestimates*
  mistakenness — a conservative, documented approximation, not a silent
  one. Resolved as part of the class-posterior blocker fix in
  ``probe_predictions.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from src.services.curation.item_scores.base import ScoreResult
from src.utils.class_names import normalize_class_name
from src.utils.timeutil import now_iso


if TYPE_CHECKING:
    from src.db.session import OpenSession


MISTAKENNESS_VERSION = 'v1'
SIGNAL_CHUNK = 1_000
"""Items whose probe rows are read per statement."""


def compute_mistakenness_from_posterior(
    probs: np.ndarray,
    stored_label_idx: np.ndarray,
) -> np.ndarray:
    """Canonical confident-learning margin: ``p(argmax) - p(stored)``.

    Args:
        probs: ``(n, nc)`` float, each row a class-posterior (need not be
            pre-normalized; this function does not assume it sums to 1 —
            callers should pass an already-normalized posterior for the
            score to be meaningful as a probability difference).
        stored_label_idx: ``(n,)`` int, column index of the stored label
            per row.

    Returns:
        ``(n,)`` float32. 0 when the stored label already IS the top-1
        prediction (probe and stored label agree — p(argmax) == p(stored));
        positive when they disagree, larger when the probe is more
        confident in a different class than the one recorded.
    """
    n = probs.shape[0]
    top1 = probs.max(axis=1)
    stored_p = probs[np.arange(n), stored_label_idx]
    typed: np.ndarray = (top1 - stored_p).astype(np.float32)
    return typed


def compute_mistakenness_from_margin(
    agrees: np.ndarray,
    probe_pred_confidence: np.ndarray,
    probe_pred_margin: np.ndarray,
) -> np.ndarray:
    """Production approximation from persisted scalar probe fields only.

    ``agrees[i]`` True -> 0.0. False -> ``probe_pred_margin[i]`` (see module
    docstring for the rank-2 approximation this relies on).
    """
    out = np.where(agrees, 0.0, probe_pred_margin)
    # Confidence isn't used in the approximation itself (margin already
    # encodes p(top1) - p(top2)) but a NaN/negative confidence signals a
    # bad upstream write — zero those out defensively rather than
    # propagating garbage into a review-queue sort.
    out = np.where(np.isfinite(probe_pred_confidence) & (probe_pred_confidence >= 0), out, 0.0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class MistakennessScorer:
    """``crop_scores`` registry entry. Ignores the shared embedding matrix —
    reads the probe's class, confidence and margin and the item's class per crop instead (the
    class-posterior blocker fix in ``probe_predictions.py`` is what makes ``margin`` real)."""

    name: ClassVar[str] = 'mistakenness'
    writes: ClassVar[tuple[str, ...]] = (
        'mistakenness_score',
        'mistakenness_method',
        'mistakenness_version',
        'mistakenness_scored_at',
    )
    version: ClassVar[str] = MISTAKENNESS_VERSION
    pool: ClassVar[str] = 'probe_scored'

    async def score(
        self,
        ids: list[str],
        embeddings: np.ndarray,  # noqa: ARG002 - protocol uniformity; not embedding-based
        *,
        open_session: OpenSession | None = None,
        progress: Any = None,  # noqa: ARG002 - protocol uniformity
    ) -> ScoreResult:
        if open_session is None:
            raise ValueError('mistakenness scorer requires a session')
        now = now_iso()
        if not ids:
            return ScoreResult(scorer=self.name, version=self.version, scored_at=now)

        from src.config.project_context import current_project_id
        from src.db.repos.score_reads import probe_signals

        project = current_project_id()
        scored_ids: list[str] = []
        agrees: list[bool] = []
        confs: list[float] = []
        margins: list[float] = []
        for start in range(0, len(ids), SIGNAL_CHUNK):
            chunk = ids[start : start + SIGNAL_CHUNK]
            async with open_session() as session:
                signals = await probe_signals(session, project, chunk)
            for crop_id in chunk:
                signal = signals.get(crop_id)
                if signal is None:
                    continue  # not yet probe-scored: skip, not zero (absence != agreement)
                scored_ids.append(crop_id)
                agrees.append(
                    signal.class_name is not None
                    and normalize_class_name(signal.probe_class)
                    == normalize_class_name(signal.class_name)
                )
                confs.append(signal.confidence)
                margins.append(signal.margin)

        if not scored_ids:
            return ScoreResult(scorer=self.name, version=self.version, scored_at=now)
        scores = compute_mistakenness_from_margin(
            np.asarray(agrees, dtype=bool),
            np.asarray(confs, dtype=np.float32),
            np.asarray(margins, dtype=np.float32),
        )
        by_crop = {crop_id: float(scores[i]) for i, crop_id in enumerate(scored_ids)}
        return ScoreResult(
            scorer=self.name,
            version=self.version,
            scored_at=now,
            scores=by_crop,
            n_scored=len(by_crop),
            extra={'n_skipped_unscored_by_probe': len(ids) - len(scored_ids)},
        )


__all__ = [
    'MISTAKENNESS_VERSION',
    'MistakennessScorer',
    'compute_mistakenness_from_margin',
    'compute_mistakenness_from_posterior',
]
