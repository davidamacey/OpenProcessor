"""The thresholds of the person-rule recall: one fitted pair per face model, none invented."""

from __future__ import annotations

import pytest

from src.domain import exclusion_thresholds as th


def _pair() -> th.Thresholds:
    return th.Thresholds(t_exclude=0.40, context_margin=0.06, t_strict=0.50)


def test_a_face_model_with_no_fitted_pair_is_refused_by_name() -> None:
    with pytest.raises(th.NoThresholdsError) as refused:
        th.thresholds_for('a_model_nobody_fitted')
    assert 'a_model_nobody_fitted' in str(refused.value)
    assert refused.value.face_model == 'a_model_nobody_fitted'


def test_a_fitted_model_answers_its_pair(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(th.FITTED, 'fitted_model', _pair())
    assert th.thresholds_for('fitted_model') == _pair()


@pytest.mark.parametrize(
    ('score', 'evidence'),
    [
        (0.95, 'face'),
        (0.40, 'face'),
        (0.3999, 'context'),
        (0.34, 'context'),
        (0.3399, None),
        (-1.0, None),
    ],
)
def test_the_score_picks_the_evidence_a_face_can_give(score: float, evidence: str | None) -> None:
    assert th.evidence_for(score, _pair(), recognisable=True) == evidence


def test_the_floor_is_the_threshold_less_the_margin() -> None:
    assert _pair().floor == pytest.approx(0.34)


def test_a_context_margin_below_zero_is_refused() -> None:
    with pytest.raises(ValueError, match='margin'):
        th.Thresholds(t_exclude=0.4, context_margin=-0.01, t_strict=0.5)


def test_the_audit_holds_both_numbers_by_name() -> None:
    assert th.audit_numbers(_pair()) == {
        't_exclude': 0.40,
        'context_margin': 0.06,
        't_strict': 0.50,
    }


def test_the_shipped_face_model_has_the_fitted_pair() -> None:
    assert th.thresholds_for('arcface_w600k_r50') == th.Thresholds(0.26, 0.04, 0.39)


def test_a_person_with_few_faces_seeds_with_all_of_them() -> None:
    faces = list(range(th.SEED_LIMIT))
    assert th.choose_seeds(faces, [999]) == faces


def test_a_person_with_many_faces_seeds_with_prototypes_then_the_best_detected() -> None:
    faces = list(range(th.SEED_LIMIT + 50))
    prototypes = [500 + i for i in range(20)]
    seeds = th.choose_seeds(faces, prototypes)
    assert len(seeds) == th.SEED_LIMIT
    assert seeds[: th.PROTOTYPE_SEEDS] == prototypes[: th.PROTOTYPE_SEEDS]
    assert seeds[th.PROTOTYPE_SEEDS :] == faces[: th.SEED_LIMIT - th.PROTOTYPE_SEEDS]


def test_a_prototype_among_the_best_detected_is_one_seed_not_two() -> None:
    faces = list(range(th.SEED_LIMIT + 1))
    seeds = th.choose_seeds(faces, [3, 4])
    assert len(seeds) == len(set(seeds)) == th.SEED_LIMIT


def test_candidates_keep_a_face_above_the_threshold_and_a_context_face_only_near_the_person() -> (
    None
):
    scores = {1: 0.50, 2: 0.38, 3: 0.38, 4: 0.20, 5: 0.90, 6: 0.45}
    photo_of = {1: 10, 2: 20, 3: 30, 4: 40, 6: 60}
    got = th.candidate_rows(
        scores, photo_of, refused={6}, near={20}, recognisable={1, 2, 3, 4, 6}, thresholds=_pair()
    )
    assert [(c.face_key, c.photo_key, c.evidence) for c in got] == [
        (1, 10, 'face'),
        (2, 20, 'context'),
    ]


def test_a_face_the_person_was_refused_is_never_a_candidate() -> None:
    got = th.candidate_rows(
        {7: 0.99}, {7: 70}, refused={7}, near=set(), recognisable={7}, thresholds=_pair()
    )
    assert got == []


def _fitted() -> th.Thresholds:
    return th.Thresholds(t_exclude=0.30, context_margin=0.04, t_strict=0.40)


@pytest.mark.parametrize(
    ('score', 'recognisable', 'evidence'),
    [
        (0.32, True, 'face'),
        (0.32, False, 'context'),  # a blurred crop at 0.32 is not a face of the person
        (0.399, False, 'context'),
        (0.41, False, 'face'),
        (0.25, False, None),
    ],
)
def test_a_face_that_fails_the_gate_needs_the_strict_cosine(
    score: float, recognisable: bool, evidence: str | None
) -> None:
    assert th.evidence_for(score, _fitted(), recognisable=recognisable) == evidence


def test_the_strict_cosine_is_never_below_the_threshold() -> None:
    with pytest.raises(ValueError, match='strict'):
        th.Thresholds(t_exclude=0.30, context_margin=0.04, t_strict=0.29)


def test_blurred_crops_at_the_plain_threshold_are_no_candidates_but_a_clear_face_and_a_close_match_are() -> (
    None
):
    scores = {1: 0.33, 2: 0.33, 3: 0.45}  # 1 is clear, 2 and 3 are blurred crops
    photo_of = {1: 10, 2: 20, 3: 30}
    got = th.candidate_rows(
        scores, photo_of, refused=set(), near=set(), recognisable={1}, thresholds=_fitted()
    )
    assert [(c.face_key, c.evidence) for c in got] == [(1, 'face'), (3, 'face')]
