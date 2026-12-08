"""How good a photo looks, zero-shot, from its stored frame vector: no model of its own.

The CLIP-IQA recipe (Wang, Chan and Loy, "Exploring CLIP for Assessing the Look and Feel of Images", AAAI
2023, https://arxiv.org/abs/2207.12396): the cosine of the vector with an antonym pair of prompts ("Good
photo." / "Bad photo.") through a softmax at the model's logit scale, averaged over a few pairs. It is the
photo-quality term the stored sharpness cannot be: that measure is far above the blur limit for 90 percent of
a real library, so ``q`` ranked the judges' best picks no better than face size did (AUC 0.63; the look score
with face size 0.70). Pure: the prompt vectors come from the text tower of the library's frame space
(``services/library/memories/look.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Sequence

PAIRS: Final = (
    ('Good photo.', 'Bad photo.'),
    ('Sharp photo.', 'Blurry photo.'),
    ('A well composed photo.', 'A badly composed photo.'),
    ('A beautiful photo.', 'An ugly photo.'),
)
"""The antonym prompt pairs, good first."""
LOGIT_SCALE: Final = 100.0
NEUTRAL: Final = 0.5


def prompts() -> list[str]:
    """Every prompt of :data:`PAIRS`, each pair's good one before its bad one."""
    return [text for pair in PAIRS for text in pair]


@dataclass(frozen=True)
class LookModel:
    """The unit vectors of the good and the bad prompts, one row for each pair."""

    good: np.ndarray
    bad: np.ndarray


def look_model(vectors: Sequence[np.ndarray]) -> LookModel:
    """The model from the vectors of :func:`prompts`, in that order."""
    good = np.stack(list(vectors[0::2])).astype(np.float32)
    bad = np.stack(list(vectors[1::2])).astype(np.float32)
    return LookModel(good, bad)


def look_scores(frames: np.ndarray, model: LookModel) -> np.ndarray:
    """The look score of each unit frame vector (a row of ``frames``), 0 to 1: the mean over the pairs of
    ``sigmoid(scale * (cos(good) - cos(bad)))``."""
    logits = LOGIT_SCALE * (frames @ model.good.T - frames @ model.bad.T)
    sigmoid = 0.5 * (1.0 + np.tanh(logits / 2.0))  # without the overflow of exp
    return np.asarray(sigmoid.mean(axis=1))
