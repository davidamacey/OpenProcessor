"""The best pick of a stack: the tiers in their fixed order, the reasons, the score and the shares."""

from __future__ import annotations

import datetime as dt

import pytest

from src.domain.stack_pick import DEFAULT_WEIGHTS, TIER_LABELS, TIERS, Member, active_tiers, rank


def _keys(members: list[Member], weights: dict[str, float] | None = None) -> list[int]:
    return [r.photo_key for r in rank(members, weights)]


def test_the_tiers_are_in_the_fixed_order_and_have_a_label() -> None:
    assert TIERS == (
        'utility',
        'eyes_open',
        'smiles',
        'face_sharpness',
        'exposure',
        'face_size',
        'sharpness',
        'pixels',
        'taken',
    )
    assert set(TIER_LABELS) == set(TIERS)
    assert set(DEFAULT_WEIGHTS) == set(TIERS)


def test_a_utility_photo_never_beats_a_member_that_is_not_one() -> None:
    shot = Member(1, utility=True, face_sharpness=900.0, sharpness=900.0, pixels=99_000_000)
    plain = Member(2, face_sharpness=1.0, sharpness=1.0, pixels=1)
    assert _keys([shot, plain]) == [2, 1]
    assert _keys([plain, shot]) == [2, 1]


def test_a_photo_with_sharper_faces_beats_one_with_softer_faces() -> None:
    soft = Member(1, face_sharpness=10.0, sharpness=500.0)
    sharp = Member(2, face_sharpness=40.0, sharpness=100.0)
    ranked = rank([soft, sharp])
    assert [r.photo_key for r in ranked] == [2, 1]
    assert ranked[0].reasons == ['Sharper faces']


def test_a_member_with_a_face_ranks_above_one_with_none() -> None:
    assert _keys([Member(1, sharpness=900.0), Member(2, face_sharpness=1.0)]) == [2, 1]


def test_fewer_clipped_pixels_win_when_the_faces_do_not_decide() -> None:
    assert _keys([Member(1, exposure=0.4), Member(2, exposure=0.01)]) == [2, 1]


def test_the_later_tiers_decide_in_order() -> None:
    early = dt.datetime(2026, 1, 1, 10, 0, 0, tzinfo=dt.UTC)
    late = dt.datetime(2026, 1, 1, 10, 0, 5, tzinfo=dt.UTC)
    assert _keys([Member(1, face_side_px=80.0), Member(2, face_side_px=120.0)]) == [2, 1]
    assert _keys([Member(1, sharpness=50.0), Member(2, sharpness=70.0)]) == [2, 1]
    assert _keys([Member(1, pixels=1000), Member(2, pixels=2000)]) == [2, 1]
    assert _keys([Member(1, taken=late), Member(2, taken=early)]) == [2, 1]
    assert _keys([Member(7), Member(3)]) == [3, 7]


def test_the_first_difference_decides_not_the_sum() -> None:
    better_faces = Member(1, face_sharpness=11.0, sharpness=1.0, pixels=1)
    better_rest = Member(2, face_sharpness=10.0, sharpness=900.0, pixels=900)
    assert _keys([better_rest, better_faces]) == [1, 2]


def test_a_tier_with_weight_zero_is_skipped_and_any_other_weight_keeps_it() -> None:
    soft = Member(1, face_sharpness=10.0, sharpness=500.0)
    sharp = Member(2, face_sharpness=40.0, sharpness=100.0)
    assert _keys([soft, sharp], {'face_sharpness': 0}) == [1, 2]
    assert _keys([soft, sharp], {'face_sharpness': 0.001}) == [2, 1]
    assert _keys([soft, sharp], {'face_sharpness': 50.0}) == [2, 1]
    assert active_tiers({'utility': 0.0, 'taken': 0.0, 'smiles': 1.0}) == TIERS[1:-1]


def test_the_weights_never_reorder_the_tiers() -> None:
    a = Member(1, face_sharpness=40.0, sharpness=1.0)
    b = Member(2, face_sharpness=10.0, sharpness=900.0)
    assert _keys([a, b], {'sharpness': 1000.0, 'face_sharpness': 0.5}) == [1, 2]


def test_the_score_is_rank_derived_and_the_shares_sum_to_it() -> None:
    members = [
        Member(1, face_sharpness=10.0, exposure=0.1, sharpness=10.0),
        Member(2, face_sharpness=40.0, exposure=0.5, sharpness=20.0),
        Member(3, face_sharpness=40.0, exposure=0.1, sharpness=5.0),
        Member(4, utility=True, face_sharpness=99.0),
    ]
    ranked = rank(members)
    assert [r.photo_key for r in ranked] == [3, 2, 1, 4]
    assert [r.score for r in ranked] == pytest.approx([1.0, 2 / 3, 1 / 3, 0.0])
    for r in ranked:
        assert sum(r.contributions.values()) == pytest.approx(r.score)
    top = ranked[0]
    assert top.contributions == pytest.approx(
        {'utility': 1 / 3, 'face_sharpness': 1 / 3, 'exposure': 1 / 3}
    )
    assert top.reasons == [
        'Not a screenshot or a document',
        'Sharper faces',
        'Fewer clipped pixels',
    ]
    assert ranked[-1].reasons == []


def test_a_stack_of_one_scores_one_and_has_nothing_to_beat() -> None:
    only = rank([Member(5)])
    assert [(r.rank, r.score, r.contributions, r.reasons) for r in only] == [(1, 1.0, {}, [])]


def test_the_top_is_the_member_of_rank_one() -> None:
    members = [Member(1, sharpness=1.0), Member(2, sharpness=9.0), Member(3, sharpness=4.0)]
    ranked = rank(members)
    assert (ranked[0].photo_key, ranked[0].rank) == (2, 1)


def test_a_shuffled_input_gives_the_same_ranking() -> None:
    members = [Member(k, sharpness=float(k % 3), pixels=k) for k in range(1, 8)]
    assert _keys(members) == _keys(list(reversed(members)))


# --- eyes open and smiles (plan 17 section 3.5) ----------------------------------------------------


def test_the_defaults_have_eyes_open_on_and_smiles_off() -> None:
    assert DEFAULT_WEIGHTS['eyes_open'] == 1.0
    assert DEFAULT_WEIGHTS['smiles'] == 0.0
    assert active_tiers(None) == tuple(t for t in TIERS if t != 'smiles')
    assert active_tiers({}) == active_tiers(None)
    assert 'smiles' in active_tiers({'smiles': 1.0})


def test_the_eyes_and_smiles_tiers_come_after_utility_and_before_face_sharpness() -> None:
    order = list(TIERS)
    assert order.index('utility') < order.index('eyes_open') < order.index('smiles')
    assert order.index('smiles') < order.index('face_sharpness')


def test_fewer_closed_faces_beat_sharper_faces() -> None:
    closed = Member(1, closed_faces=1, smiling_faces=0, face_sharpness=90.0)
    open_ = Member(2, closed_faces=0, smiling_faces=0, face_sharpness=10.0)
    ranked = rank([closed, open_])
    assert [r.photo_key for r in ranked] == [2, 1]
    assert 'Eyes open in more faces' in ranked[0].reasons


def test_a_photo_with_no_face_does_not_lose_to_one_with_closed_eyes() -> None:
    """The stage ran and found no face: zero closed faces, which beats one closed face."""
    no_face = Member(1, closed_faces=0, smiling_faces=0)
    blink = Member(2, closed_faces=1, smiling_faces=0, face_sharpness=99.0)
    assert _keys([blink, no_face]) == [1, 2]
    assert _keys([no_face, blink]) == [1, 2]


def test_a_photo_the_stage_did_not_judge_ranks_below_one_it_did() -> None:
    assert _keys([Member(1), Member(2, closed_faces=3, smiling_faces=0)]) == [2, 1]


def test_more_smiling_faces_win_only_when_the_weight_is_on() -> None:
    plain = Member(1, closed_faces=0, smiling_faces=0, face_sharpness=50.0)
    grin = Member(2, closed_faces=0, smiling_faces=2, face_sharpness=10.0)
    assert _keys([plain, grin]) == [1, 2]  # the default weight is 0: sharper faces decide
    on = _keys([plain, grin], {'smiles': 1.0})
    assert on == [2, 1]
    assert rank([plain, grin], {'smiles': 1.0})[0].reasons == ['More smiling faces']


def test_eyes_open_off_lets_the_next_tier_decide() -> None:
    closed = Member(1, closed_faces=1, smiling_faces=0, face_sharpness=90.0)
    open_ = Member(2, closed_faces=0, smiling_faces=0, face_sharpness=10.0)
    assert _keys([closed, open_], {'eyes_open': 0}) == [1, 2]


def test_a_tie_on_eyes_and_smiles_falls_through_to_face_sharpness() -> None:
    a = Member(1, closed_faces=0, smiling_faces=1, face_sharpness=10.0)
    b = Member(2, closed_faces=0, smiling_faces=1, face_sharpness=40.0)
    assert _keys([a, b], {'smiles': 1.0}) == [2, 1]


def test_utility_still_decides_before_eyes() -> None:
    shot = Member(1, utility=True, closed_faces=0, smiling_faces=0)
    plain = Member(2, closed_faces=2, smiling_faces=0)
    assert _keys([shot, plain]) == [2, 1]
