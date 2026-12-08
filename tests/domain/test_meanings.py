"""The meaning rule on made-up vectors (INTERFACE section 12): the highest phrase decides, a contrast
phrase rejects, the threshold edge is inclusive, each guard, the group rule, and the body model."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from src.domain.meanings import (
    Guards,
    Limits,
    PhotoFacts,
    PhotoScores,
    group_matches,
    guards_hold,
    kept_out,
    matches,
    resolve_limits,
    score_photos,
)
from src.schemas.curation.meaning_set import MeaningEntry, MeaningSetBody


def _axis(i: int, n: int = 4) -> np.ndarray:
    v = np.zeros(n, np.float32)
    v[i] = 1.0
    return v


def _mix(a: np.ndarray, b: np.ndarray, cosine: float) -> np.ndarray:
    """A unit vector at ``cosine`` to unit ``a``, leaning towards the orthogonal unit ``b``."""
    return (cosine * a + np.sqrt(1 - cosine**2) * b).astype(np.float32)


def test_the_highest_phrase_decides_the_score() -> None:
    phrases = np.stack([_axis(0), _axis(1)])
    photo = _mix(_axis(1), _axis(2), 0.6)
    scores = score_photos(np.stack([photo]), phrases)
    assert scores.score[0] == pytest.approx(0.6, abs=1e-6)
    assert scores.contrast is None


def test_a_vector_is_compared_by_cosine_not_by_length() -> None:
    scores = score_photos(np.stack([_axis(0) * 7.0]), np.stack([_axis(0) * 0.2]))
    assert scores.score[0] == pytest.approx(1.0, abs=1e-6)


def test_a_contrast_phrase_that_scores_higher_rejects_the_photo() -> None:
    phrases = np.stack([_axis(0)])
    contrast = np.stack([_axis(1)])
    near_phrase = _mix(_axis(0), _axis(2), 0.5)
    near_contrast = _mix(_axis(1), _axis(0), 0.9)  # 0.436 to the phrase, 0.9 to the contrast
    scores = score_photos(np.stack([near_phrase, near_contrast]), phrases, contrast)
    assert matches(scores, 0.3).tolist() == [True, False]


def test_a_tie_with_the_contrast_score_does_not_match() -> None:
    vector = _mix(_axis(0), _axis(1), np.sqrt(0.5))
    scores = score_photos(np.stack([vector]), np.stack([_axis(0)]), np.stack([_axis(1)]))
    assert matches(scores, 0.1).tolist() == [False]


def test_the_threshold_edge_is_inclusive() -> None:
    scores = score_photos(np.stack([_axis(0)]), np.stack([_axis(0)]))
    assert matches(scores, float(scores.score[0])).tolist() == [True]
    assert matches(scores, float(np.nextafter(scores.score[0], np.float32(2.0)))).tolist() == [
        False
    ]


def test_a_photo_that_fails_a_guard_does_not_match() -> None:
    scores = score_photos(np.stack([_axis(0), _axis(0)]), np.stack([_axis(0)]))
    ok = np.array([True, False])
    assert matches(scores, 0.5, ok).tolist() == [True, False]


def _facts(**given: object) -> PhotoFacts:
    base: dict[str, object] = {
        'class_names': frozenset(),
        'camera_make_empty': False,
        'text_area': 0.0,
        'has_faces': False,
    }
    return PhotoFacts(**{**base, **given})  # type: ignore[arg-type]


def test_require_classes_needs_at_least_one_and_forbid_classes_none() -> None:
    guards = Guards(require_classes=frozenset({'dog', 'cat'}), forbid_classes=frozenset({'person'}))
    facts = [
        _facts(class_names=frozenset({'dog'})),
        _facts(class_names=frozenset({'dog', 'cat'})),
        _facts(class_names=frozenset({'dog', 'person'})),
        _facts(class_names=frozenset()),
    ]
    assert guards_hold(guards, facts).tolist() == [True, True, False, False]


def test_require_class_min_share_wants_the_class_in_a_box_that_fills_enough_of_the_frame() -> None:
    guards = Guards(require_classes=frozenset({'dog', 'cat'}), require_class_min_share=0.05)
    facts = [
        _facts(class_names=frozenset({'cat'}), class_shares={'cat': 0.05}),  # inclusive
        _facts(class_names=frozenset({'cat'}), class_shares={'cat': 0.049}),  # a tiny cat
        _facts(class_names=frozenset({'cat', 'dog'}), class_shares={'cat': 0.01, 'dog': 0.3}),
        _facts(class_names=frozenset({'person'}), class_shares={'person': 0.9}),
        _facts(),
    ]
    assert guards_hold(guards, facts).tolist() == [True, False, True, False, False]


def test_require_classes_without_a_share_ignores_how_small_the_box_is() -> None:
    guards = Guards(require_classes=frozenset({'cat'}))
    tiny = _facts(class_names=frozenset({'cat'}), class_shares={'cat': 0.001})
    assert guards_hold(guards, [tiny]).tolist() == [True]


def test_no_require_classes_means_no_class_is_needed() -> None:
    guards = Guards(forbid_classes=frozenset({'person'}))
    assert guards_hold(guards, [_facts(), _facts(class_names=frozenset({'person'}))]).tolist() == [
        True,
        False,
    ]


def test_no_camera_make_wants_an_empty_camera_make() -> None:
    guards = Guards(data_guards=frozenset({'no_camera_make'}))
    facts = [_facts(camera_make_empty=True), _facts(camera_make_empty=False)]
    assert guards_hold(guards, facts).tolist() == [True, False]


def test_text_area_min_wants_text_covering_at_least_that_share_inclusive() -> None:
    guards = Guards(data_guards=frozenset({'text_area_min'}), text_area_min=0.2)
    facts = [_facts(text_area=0.2), _facts(text_area=0.19), _facts(text_area=0.5)]
    assert guards_hold(guards, facts).tolist() == [True, False, True]


def test_no_faces_wants_no_face_row() -> None:
    guards = Guards(data_guards=frozenset({'no_faces'}))
    assert guards_hold(guards, [_facts(has_faces=False), _facts(has_faces=True)]).tolist() == [
        True,
        False,
    ]


def test_guards_all_hold_together() -> None:
    guards = Guards(
        forbid_classes=frozenset({'person'}), data_guards=frozenset({'no_camera_make', 'no_faces'})
    )
    both = _facts(camera_make_empty=True)
    one = _facts(camera_make_empty=True, has_faces=True)
    assert guards_hold(guards, [both, one]).tolist() == [True, False]


def test_the_group_matches_on_the_mean_vector_and_the_share_that_match_alone() -> None:
    phrases = np.stack([_axis(0)])
    # two photos lean to the phrase, two do not: the mean still leans to it
    photos = np.stack(
        [
            _mix(_axis(0), _axis(1), 0.9),
            _mix(_axis(0), _axis(2), 0.9),
            _mix(_axis(0), _axis(1), 0.2),
            _mix(_axis(0), _axis(2), 0.2),
        ]
    )
    alone = matches(score_photos(photos, phrases), 0.5)
    assert alone.tolist() == [True, True, False, False]
    found = group_matches(photos, phrases, alone, group_threshold=0.4, min_share=0.5)
    assert found.matched
    assert found.share == pytest.approx(0.5)
    assert found.score == pytest.approx(0.55 / np.linalg.norm(photos.mean(axis=0)), abs=0.02)


def test_the_group_needs_min_share_even_when_the_mean_scores_high() -> None:
    phrases = np.stack([_axis(0)])
    photos = np.stack([_mix(_axis(0), _axis(1), 0.9)] + [_mix(_axis(0), _axis(2), 0.2)] * 3)
    alone = matches(score_photos(photos, phrases), 0.5)
    found = group_matches(photos, phrases, alone, group_threshold=0.1, min_share=0.5)
    assert found.share == pytest.approx(0.25)
    assert not found.matched


def test_the_group_needs_the_mean_to_reach_its_threshold() -> None:
    phrases = np.stack([_axis(0)])
    photos = np.stack([_mix(_axis(0), _axis(1), 0.9)] * 2)
    alone = np.array([True, True])
    assert not group_matches(photos, phrases, alone, group_threshold=0.95, min_share=0.5).matched
    assert group_matches(photos, phrases, alone, group_threshold=0.85, min_share=0.5).matched


def test_an_event_without_photos_matches_nothing() -> None:
    found = group_matches(
        np.zeros((0, 4), np.float32),
        np.stack([_axis(0)]),
        np.zeros(0, bool),
        group_threshold=0.0,
        min_share=0.0,
    )
    assert (found.matched, found.share, found.score) == (False, 0.0, 0.0)


def test_a_meaning_with_its_own_entry_uses_it_and_is_measured() -> None:
    assert resolve_limits((0.31, None), floor=0.18) == Limits(0.31, None, 'measured')


def test_a_threshold_under_the_encoders_phrase_floor_is_raised_to_it() -> None:
    assert resolve_limits((0.145, None), floor=0.18) == Limits(0.18, None, 'measured')
    assert resolve_limits((0.17, 0.15), floor=0.18) == Limits(0.18, 0.18, 'measured')
    assert resolve_limits((0.17, None), floor=None) == Limits(0.17, None, 'measured')


def test_a_measured_keep_out_limit_rides_with_the_meaning_and_the_phrase_floor_has_none() -> None:
    assert resolve_limits((0.19, None), floor=0.18, keep_out=0.14) == Limits(
        0.19, None, 'measured', 0.14
    )
    assert resolve_limits(None, floor=0.18, keep_out=0.14) == Limits(0.18, 0.18, 'phrase_floor')


def test_a_photo_at_or_above_the_keep_out_limit_that_does_not_match_is_kept_out() -> None:
    photos = np.stack([_axis(0), _mix(_axis(0), _axis(1), 0.4), _mix(_axis(0), _axis(1), 0.2)])
    scores = score_photos(photos, np.stack([_axis(0)]))
    listed = matches(scores, 0.5)
    assert list(listed) == [True, False, False]
    assert list(kept_out(scores, 0.4 - 1e-6, listed)) == [False, True, False]


def _band_world() -> tuple[PhotoScores, np.ndarray]:
    """Four photos all above the keep-out limit 0.3 and none matching."""
    photos = np.stack([_mix(_axis(0), _axis(1), 0.4)] * 4)
    scores = score_photos(photos, np.stack([_axis(0)]))
    return scores, matches(scores, 0.5)


def _read(area: float, *, read: bool = True) -> PhotoFacts:
    return _facts(text_area=area, text_read=read)


def test_the_text_gate_keeps_a_photo_with_enough_text_in_the_band_and_frees_one_below_it() -> None:
    scores, listed = _band_world()
    facts = [_read(0.02), _read(0.01), _read(0.0099), _read(0.0)]
    got = kept_out(scores, 0.3, listed, text_min=0.01, facts=facts)
    assert list(got) == [True, True, False, False]


def test_a_photo_whose_text_was_never_read_stays_in_the_band_whatever_its_area() -> None:
    scores, listed = _band_world()
    facts = [_read(0.0, read=False), _read(0.5, read=False), _read(0.0), _read(0.0, read=False)]
    assert list(kept_out(scores, 0.3, listed, text_min=0.01, facts=facts)) == [
        True,
        True,
        False,
        True,
    ]
    # no facts at all (nothing was read): the plain band
    assert list(kept_out(scores, 0.3, listed, text_min=0.01)) == [True] * 4


def test_without_a_text_gate_the_band_ignores_the_text_area() -> None:
    scores, listed = _band_world()
    facts = [_read(0.0)] * 4
    assert list(kept_out(scores, 0.3, listed, facts=facts)) == [True] * 4


def test_the_text_gate_never_frees_a_listed_match_or_a_photo_below_the_limit() -> None:
    photos = np.stack([_axis(0), _mix(_axis(0), _axis(1), 0.1)])
    scores = score_photos(photos, np.stack([_axis(0)]))
    listed = matches(scores, 0.5)
    assert list(kept_out(scores, 0.3, listed, text_min=0.01, facts=[_read(0.5), _read(0.5)])) == [
        False,
        False,
    ]


def test_the_limits_of_a_meaning_carry_its_text_gate() -> None:
    assert resolve_limits(
        (0.19, None), floor=0.18, keep_out=0.14, keep_out_text_min=0.01
    ) == Limits(0.19, None, 'measured', 0.14, 0.01)
    assert resolve_limits(None, floor=0.18, keep_out=0.14, keep_out_text_min=0.01) == Limits(
        0.18, 0.18, 'phrase_floor'
    )


def test_a_meaning_with_no_entry_uses_the_phrase_floor_and_is_not_measured() -> None:
    assert resolve_limits(None, floor=0.18) == Limits(0.18, 0.18, 'phrase_floor')


def test_a_meaning_with_no_entry_and_no_floor_is_not_scored() -> None:
    assert resolve_limits(None, floor=None) is None


# --- the body model of the document ---------------------------------------------------------------


def _entry(**changes: object) -> dict[str, object]:
    return {
        'name': 'beach',
        'kind': 'theme',
        'labels': {'en': 'Beach'},
        'phrases': ['a beach', 'sand and sea'],
        **changes,
    }


def _body(*entries: dict[str, object]) -> dict[str, object]:
    return {
        'meanings': list(entries) or [_entry()],
        'group_labels': {'theme': {'en': 'Themes'}},
    }


def test_a_plain_document_is_valid_and_round_trips() -> None:
    body = MeaningSetBody.model_validate(_body())
    assert body.meanings[0].mode == 'photo'
    assert body.meanings[0].contrast_phrases == []
    assert MeaningSetBody.model_validate(body.model_dump(mode='json')) == body


def test_the_body_refuses_301_meanings_and_accepts_300() -> None:
    many = [_entry(name=f'm{i:03d}') for i in range(300)]
    MeaningSetBody.model_validate(_body(*many))
    with pytest.raises(ValidationError, match='300'):
        MeaningSetBody.model_validate(_body(*many, _entry(name='m300')))


def test_a_phrase_of_81_characters_is_refused_and_80_is_not() -> None:
    MeaningEntry.model_validate(_entry(phrases=['a' * 80, 'b']))
    with pytest.raises(ValidationError):
        MeaningEntry.model_validate(_entry(phrases=['a' * 81, 'b']))
    with pytest.raises(ValidationError):
        MeaningEntry.model_validate(_entry(contrast_phrases=['c' * 81]))


def test_two_to_five_phrases_and_at_most_three_contrast_phrases() -> None:
    with pytest.raises(ValidationError):
        MeaningEntry.model_validate(_entry(phrases=['one']))
    MeaningEntry.model_validate(_entry(phrases=['a', 'b', 'c', 'd', 'e']))
    with pytest.raises(ValidationError):
        MeaningEntry.model_validate(_entry(phrases=['a', 'b', 'c', 'd', 'e', 'f']))
    with pytest.raises(ValidationError):
        MeaningEntry.model_validate(_entry(contrast_phrases=['a', 'b', 'c', 'd']))


@pytest.mark.parametrize('name', ['Beach', 'b', '1beach', 'a' * 41, 'sea-side', 'sea side', ''])
def test_a_bad_name_is_refused(name: str) -> None:
    with pytest.raises(ValidationError):
        MeaningEntry.model_validate(_entry(name=name))


def test_english_is_the_one_required_label_language() -> None:
    with pytest.raises(ValidationError, match='en'):
        MeaningEntry.model_validate(_entry(labels={'de': 'Strand'}))
    MeaningEntry.model_validate(_entry(labels={'en': 'Beach', 'de': 'Strand'}))


def test_a_name_is_listed_once() -> None:
    with pytest.raises(ValidationError, match='beach'):
        MeaningSetBody.model_validate(_body(_entry(), _entry()))


def test_an_unknown_field_is_refused() -> None:
    with pytest.raises(ValidationError):
        MeaningEntry.model_validate(_entry(colour='blue'))
    with pytest.raises(ValidationError):
        MeaningSetBody.model_validate({**_body(), 'extra': 1})


def test_a_group_meaning_needs_min_share_and_a_group_number_per_model() -> None:
    thresholds = {'pe_core_l14_336@1': {'photo': 0.3, 'group': 0.25}}
    MeaningEntry.model_validate(
        _entry(mode='group', min_share=0.4, kind='event_kind', thresholds=thresholds)
    )
    with pytest.raises(ValidationError, match='min_share'):
        MeaningEntry.model_validate(_entry(mode='group', kind='event_kind', thresholds=thresholds))
    with pytest.raises(ValidationError, match='group'):
        MeaningEntry.model_validate(
            _entry(
                mode='group',
                min_share=0.4,
                kind='event_kind',
                thresholds={'pe_core_l14_336@1': {'photo': 0.3}},
            )
        )


def test_a_photo_meaning_takes_no_group_number_and_no_min_share() -> None:
    with pytest.raises(ValidationError, match='group'):
        MeaningEntry.model_validate(
            _entry(thresholds={'pe_core_l14_336@1': {'photo': 0.3, 'group': 0.25}})
        )
    with pytest.raises(ValidationError, match='min_share'):
        MeaningEntry.model_validate(_entry(min_share=0.5))


def test_a_threshold_key_is_a_model_key_and_a_version() -> None:
    MeaningEntry.model_validate(_entry(thresholds={'mobileclip2_s2@1': {'photo': 0.3}}))
    with pytest.raises(ValidationError):
        MeaningEntry.model_validate(_entry(thresholds={'mobileclip2_s2': {'photo': 0.3}}))


def test_the_text_area_guard_and_its_number_go_together() -> None:
    MeaningEntry.model_validate(
        _entry(kind='utility', data_guards=['text_area_min'], text_area_min=0.1)
    )
    with pytest.raises(ValidationError, match='text_area_min'):
        MeaningEntry.model_validate(_entry(data_guards=['text_area_min']))
    with pytest.raises(ValidationError, match='text_area_min'):
        MeaningEntry.model_validate(_entry(text_area_min=0.1))
    with pytest.raises(ValidationError):
        MeaningEntry.model_validate(_entry(data_guards=['no_such_guard']))


def test_the_group_labels_need_english_for_every_kind_they_name() -> None:
    with pytest.raises(ValidationError, match='en'):
        MeaningSetBody.model_validate({**_body(), 'group_labels': {'theme': {'de': 'Themen'}}})


def test_the_wire_serves_the_two_threshold_sources_the_rule_resolves() -> None:
    from typing import get_args

    from src.domain.meanings import ThresholdSource
    from src.schemas.curation.library_create import MeaningItem

    served = MeaningItem.model_fields['threshold'].annotation
    assert get_args(served) == get_args(ThresholdSource)


def _utility(**threshold: float) -> dict[str, object]:
    return _entry(name='receipt', kind='utility', thresholds={'pe_core_l14_336@1': threshold})


def test_a_utility_meaning_may_carry_a_keep_out_limit_at_or_below_its_photo_threshold() -> None:
    entry = MeaningEntry.model_validate(_utility(photo=0.1665, keep_out=0.1374))
    assert entry.thresholds['pe_core_l14_336@1'].keep_out == pytest.approx(0.1374)
    MeaningEntry.model_validate(_utility(photo=0.1665, keep_out=0.1665))
    with pytest.raises(ValidationError, match='at most the photo threshold'):
        MeaningEntry.model_validate(_utility(photo=0.1665, keep_out=0.17))


def test_a_keep_out_limit_belongs_to_utility_meanings_only() -> None:
    with pytest.raises(ValidationError, match='not a utility meaning'):
        MeaningEntry.model_validate(
            _entry(thresholds={'pe_core_l14_336@1': {'photo': 0.2, 'keep_out': 0.15}})
        )


def test_a_text_gate_needs_a_keep_out_limit_and_stays_within_the_frame() -> None:
    entry = MeaningEntry.model_validate(
        _utility(photo=0.1665, keep_out=0.13, keep_out_text_min=0.01)
    )
    assert entry.thresholds['pe_core_l14_336@1'].keep_out_text_min == pytest.approx(0.01)
    with pytest.raises(ValidationError, match='keep_out_text_min needs a keep_out'):
        MeaningEntry.model_validate(_utility(photo=0.1665, keep_out_text_min=0.01))
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValidationError):
            MeaningEntry.model_validate(
                _utility(photo=0.1665, keep_out=0.13, keep_out_text_min=bad)
            )


def test_a_text_gate_round_trips_through_the_wire_body() -> None:
    body = MeaningSetBody.model_validate(
        _body(_utility(photo=0.1665, keep_out=0.13, keep_out_text_min=0.01))
    )
    dumped = body.model_dump(mode='json')
    assert dumped['meanings'][0]['thresholds']['pe_core_l14_336@1']['keep_out_text_min'] == 0.01
    assert MeaningSetBody.model_validate(dumped) == body
