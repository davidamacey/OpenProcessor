"""The score of a face against an excluded person: its cosine to the centroid of the person's faces."""

from __future__ import annotations

import numpy as np
import pytest

from src.domain.exclusion_person_score import centre_scores, person_centre


def _unit(*values: float) -> np.ndarray:
    v = np.array(values, np.float32)
    return v / np.linalg.norm(v)


def test_the_centre_is_the_unit_mean_of_the_persons_faces() -> None:
    centre = person_centre(np.stack([_unit(1, 0, 0), _unit(0, 1, 0)]))
    assert float(np.linalg.norm(centre)) == pytest.approx(1.0)
    assert centre.tolist() == pytest.approx(_unit(1, 1, 0).tolist())


def test_a_person_with_no_face_or_faces_that_cancel_has_no_centre() -> None:
    with pytest.raises(ValueError, match='no face vector'):
        person_centre(np.empty((0, 3), np.float32))
    with pytest.raises(ValueError, match='cancel'):
        person_centre(np.stack([_unit(1, 0, 0), _unit(-1, 0, 0)]))


def test_a_face_that_matches_only_one_outlier_seed_scores_low_against_the_centre() -> None:
    seeds = np.stack([_unit(1, 0, 0)] * 29 + [_unit(0, 1, 0)])  # 29 alike, one outlier
    face = _unit(0, 0.31, np.sqrt(1 - 0.31**2))  # 0.31 to the outlier, 0 to everyone else
    assert float((seeds @ face).max()) == pytest.approx(0.31)
    assert float(centre_scores(person_centre(seeds), face[None, :])[0]) < 0.1


def test_a_true_face_with_no_close_seed_scores_high_against_the_centre() -> None:
    rng = np.random.default_rng(1)
    base = np.zeros(256, np.float32)
    base[0] = 1.0
    side = rng.normal(size=(40, 256)).astype(np.float32)
    side[:, 0] = 0.0
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    seeds = 0.15 * base + np.sqrt(1 - 0.15**2) * side  # each seed is only 0.15 to the true face
    assert float((seeds @ base).max()) < 0.30  # the best single match is under the threshold
    assert float(centre_scores(person_centre(seeds), base[None, :])[0]) > 0.6
