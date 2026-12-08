"""A person whose faces sit near the unrecognisable centre gets a sentence; the entry is per face model."""

from __future__ import annotations

import numpy as np
import pytest

from src.domain import exclusion_identity as ident


def _rule() -> ident.IdentityRule:
    centre = np.zeros(8, np.float32)
    centre[0] = 1.0
    return ident.IdentityRule(centre, limit=0.10)


def _faces(cosine: float, n: int = 9) -> np.ndarray:
    """``n`` unit faces, each at ``cosine`` to the centre (the first axis), the rest spread on other axes."""
    out = np.zeros((n, 8), np.float32)
    out[:, 0] = cosine
    for i in range(n):
        out[i, 1 + i % 7] = np.sqrt(1 - cosine**2)
    return out


def test_a_person_of_faces_near_the_unrecognisable_centre_gets_the_sentence() -> None:
    assert ident.low_identity_note(_faces(0.3), _rule()) == ident.LOW_IDENTITY_NOTE


def test_a_person_of_clean_faces_gets_none() -> None:
    assert ident.low_identity_note(_faces(0.02), _rule()) is None


def test_the_signal_is_the_median_so_a_few_blurred_faces_do_not_warn() -> None:
    faces = _faces(0.02, 9)
    faces[:3] = _faces(0.5, 3)  # 3 of 9 faces look unrecognisable
    assert ident.identity_signal(faces, _rule().centre) == pytest.approx(0.02, abs=1e-6)
    assert ident.low_identity_note(faces, _rule()) is None


def test_a_person_with_no_face_vector_gets_none() -> None:
    assert ident.low_identity_note(np.empty((0, 0), np.float32), _rule()) is None


def test_the_shipped_face_model_has_a_unit_centre_and_a_limit() -> None:
    rule = ident.identity_rule_for('arcface_w600k_r50')
    assert rule is not None
    assert rule.centre.shape == (512,)
    assert float(np.linalg.norm(rule.centre)) == pytest.approx(1.0, abs=1e-3)
    assert 0.0 < rule.limit < 0.5


def test_a_face_model_with_no_entry_warns_of_nothing() -> None:
    assert ident.identity_rule_for('a_model_nobody_fitted') is None
