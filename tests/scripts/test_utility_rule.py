"""The utility threshold rule: seeded split by photo, the repo's precision rule, Wilson bounds, phrase scores."""

from __future__ import annotations

import pytest

from scripts.bench import _eval_stats, utility_rule as ur


def _photo(image_id: str, *classes: str, set_: str = 'utility') -> ur.Photo:
    return ur.Photo(image_id, f'{image_id}.jpg', set_ if classes else 'coco', frozenset(classes))


def _library() -> list[ur.Photo]:
    return [_photo(f'u{i}', 'screenshot') for i in range(40)] + [_photo(f'n{i}') for i in range(60)]


def test_split_is_seeded_disjoint_and_covers_every_photo() -> None:
    photos = _library()
    tuning, held = ur.split_photos(photos, seed=7)
    assert tuning.isdisjoint(held)
    assert tuning | held == {p.image_id for p in photos}
    assert ur.split_photos(photos, seed=7) == (tuning, held)
    assert ur.split_photos(photos, seed=8)[0] != tuning


def test_split_halves_each_stratum() -> None:
    photos = _library()
    tuning, held = ur.split_photos(photos, seed=1)
    for prefix, total in (('u', 40), ('n', 60)):
        assert sum(i.startswith(prefix) for i in tuning) == total // 2
        assert sum(i.startswith(prefix) for i in held) == total // 2


def test_best_scores_takes_the_highest_phrase_and_a_missing_photo_stays_missing() -> None:
    phrase_scores = {'a': {'x': 0.2, 'y': 0.3}, 'b': {'x': 0.25}}
    scored = ur.best_scores(phrase_scores, ['a', 'b'], {})
    assert scored == {'x': 0.25, 'y': 0.3}


def test_best_scores_drops_scores_below_the_depth_cut_of_any_phrase() -> None:
    # phrase b was cut at 0.22: a photo whose best known score is lower may have an unknown higher one
    phrase_scores = {'a': {'x': 0.2, 'y': 0.3}, 'b': {'x': 0.25, 'z': 0.22}}
    scored = ur.best_scores(phrase_scores, ['a', 'b'], {'b': 0.22})
    assert scored == {'x': 0.25, 'y': 0.3, 'z': 0.22}
    scored = ur.best_scores(phrase_scores, ['a', 'b'], {'b': 0.26})
    assert scored == {'y': 0.3}


def test_threshold_is_the_lowest_score_with_precision_at_least_the_bar() -> None:
    positives = {'p1', 'p2', 'p3', 'p4', 'p5', 'p6', 'p7', 'p8', 'p9'}
    scores = {f'p{i}': 0.3 - i * 0.01 for i in range(1, 10)}  # 0.29 .. 0.21
    scores['n1'] = 0.20
    scores['n2'] = 0.10
    ids = positives | {'n1', 'n2'}
    # at 0.20: 9 of 10 hits true (0.90) passes; at 0.10: 9 of 11 fails
    assert ur.fit_threshold(scores, ids, positives) == pytest.approx(0.20)


def test_threshold_is_none_when_no_score_reaches_the_precision() -> None:
    scores = {'n1': 0.4, 'p1': 0.3}
    assert ur.fit_threshold(scores, {'n1', 'p1'}, {'p1'}) is None


def test_measure_counts_recall_and_precision_with_wilson_bounds() -> None:
    positives = {f'p{i}' for i in range(10)}
    scores = {f'p{i}': 0.3 for i in range(8)} | {'n0': 0.3}
    ids = positives | {f'n{i}' for i in range(10)}
    block = ur.measure(scores, ids, positives, 0.25)
    assert (block['n_positive'], block['n_negative'], block['hits']) == (10, 10, 9)
    assert block['recall']['k'] == 8
    assert block['recall']['n'] == 10
    assert block['precision']['k'] == 8
    assert block['precision']['n'] == 9
    low, high = _eval_stats.wilson(8, 10)
    assert block['recall']['low95'] == pytest.approx(low)
    assert block['recall']['high95'] == pytest.approx(high)


def test_measure_ignores_photos_outside_the_half() -> None:
    scores = {'p1': 0.3, 'p2': 0.3, 'n1': 0.3}
    block = ur.measure(scores, {'p1', 'n1'}, {'p1', 'p2'}, 0.25)
    assert (block['n_positive'], block['hits']) == (1, 2)


def test_measure_with_no_threshold_reports_nothing_measured() -> None:
    block = ur.measure({}, {'p1'}, {'p1'}, None)
    assert block['threshold'] is None
    assert block['recall'] is None
    assert block['precision'] is None


def test_fit_report_fits_each_half_and_cross_applies_the_tuning_threshold_to_the_held_out_half() -> (
    None
):
    positives = {'t1', 't2', 'h1', 'h2'}
    scores = {'t1': 0.30, 't2': 0.28, 'tn': 0.26, 'h1': 0.30, 'h2': 0.22, 'hn': 0.21}
    tuning = {'t1', 't2', 'tn'}
    held = {'h1', 'h2', 'hn'}
    report = ur.fit_report(scores, positives, tuning, held, valid_from=None)
    assert report['tuning']['threshold'] == pytest.approx(0.28)
    assert report['heldout']['threshold'] == pytest.approx(0.22)
    cross = report['heldout_at_tuning_threshold']
    assert cross['threshold'] == pytest.approx(0.28)
    assert cross['recall']['k'] == 1
    assert report['heldout']['recall']['k'] == 2


def test_fit_report_flags_a_threshold_that_sits_on_the_depth_bound() -> None:
    scores = {'p1': 0.3, 'p2': 0.2}
    report = ur.fit_report(scores, {'p1', 'p2'}, {'p1'}, {'p2'}, valid_from=0.2)
    assert report['heldout']['at_depth_bound'] is True
    assert report['tuning']['at_depth_bound'] is False


def test_per_class_recall_at_the_union_threshold() -> None:
    by_class = {'screenshot': {'s1', 's2'}, 'receipt': {'r1'}}
    scores = {'s1': 0.3, 's2': 0.1, 'r1': 0.3}
    block = ur.measure(scores, {'s1', 's2', 'r1'}, {'s1', 's2', 'r1'}, 0.25, per_class=by_class)
    assert block['per_class_recall']['screenshot']['k'] == 1
    assert block['per_class_recall']['screenshot']['n'] == 2
    assert block['per_class_recall']['receipt']['rate'] == 1.0


def test_phrase_contributions_count_unique_true_and_false_hits_at_the_threshold() -> None:
    phrase_scores = {
        'a': {'p1': 0.3, 'p2': 0.3, 'n1': 0.3},
        'b': {'p2': 0.3, 'p3': 0.3},
        'c': {'p1': 0.1},
    }
    rows = ur.phrase_contributions(
        phrase_scores, ['a', 'b', 'c'], {'p1', 'p2', 'p3'}, {'p1', 'p2', 'p3', 'n1'}, 0.25
    )
    by_phrase = {r['phrase']: r for r in rows}
    assert by_phrase['a']['true_hits'] == 2
    assert by_phrase['a']['unique_true_hits'] == 1  # p1 only a brings
    assert by_phrase['a']['false_hits'] == 1
    assert by_phrase['b']['unique_true_hits'] == 1  # p3
    assert by_phrase['c']['true_hits'] == 0


def test_keep_out_limit_is_the_highest_score_that_still_holds_the_recall_target() -> None:
    positives = {f'p{i}' for i in range(10)}
    scores = {f'p{i}': 0.30 - i * 0.01 for i in range(10)}  # 0.30 .. 0.21
    scores |= {'n1': 0.295, 'n2': 0.205, 'n3': 0.10}
    ids = positives | {'n1', 'n2', 'n3'}
    # 9 of 10 positives sit at or above 0.22, all 10 at or above 0.21
    assert ur.fit_recall_threshold(scores, ids, positives, 0.90) == pytest.approx(0.22)
    assert ur.fit_recall_threshold(scores, ids, positives, 0.95) == pytest.approx(0.21)
    assert ur.fit_recall_threshold(scores, ids, positives, 1.0) == pytest.approx(0.21)


def test_keep_out_limit_ignores_photos_outside_the_half() -> None:
    scores = {'p1': 0.30, 'p2': 0.10, 'n1': 0.20}
    assert ur.fit_recall_threshold(scores, {'p1', 'n1'}, {'p1', 'p2'}, 1.0) == pytest.approx(0.30)


def test_keep_out_limit_without_a_floor_accepts_scores_below_the_cosine_floor() -> None:
    scores = {'p1': -3.0, 'p2': -5.0, 'n1': -9.0}
    ids = set(scores)
    assert (
        ur.fit_recall_threshold(scores, ids, {'p1', 'p2'}, 1.0) is None
    )  # cosine default unchanged
    assert ur.fit_recall_threshold(scores, ids, {'p1', 'p2'}, 1.0, floor=None) == pytest.approx(
        -5.0
    )


def test_keep_out_limit_is_none_when_the_target_needs_a_photo_below_the_search_floor() -> None:
    # p3 is not served (below the search floor): its score is unknown, so no served cosine holds 3 of 3
    scores = {'p1': 0.30, 'p2': 0.20, 'n1': 0.25}
    ids = {'p1', 'p2', 'p3', 'n1'}
    assert ur.fit_recall_threshold(scores, ids, {'p1', 'p2', 'p3'}, 1.0) is None
    assert ur.fit_recall_threshold(scores, ids, {'p1', 'p2', 'p3'}, 0.6) == pytest.approx(0.20)


def test_measure_reports_the_share_of_negatives_at_or_above_the_limit() -> None:
    positives = {'p1'}
    scores = {'p1': 0.3, 'n0': 0.3, 'n1': 0.2}
    ids = positives | {f'n{i}' for i in range(4)}
    block = ur.measure(scores, ids, positives, 0.2)
    assert (block['negatives_at_or_above']['k'], block['negatives_at_or_above']['n']) == (2, 4)
    low, _high = _eval_stats.wilson(2, 4)
    assert block['negatives_at_or_above']['low95'] == pytest.approx(low)


def test_keep_out_report_fits_on_the_tuning_half_and_measures_the_held_out_half() -> None:
    positives = {'t1', 't2', 'h1', 'h2'}
    scores = {'t1': 0.30, 't2': 0.20, 'tn': 0.25, 'h1': 0.30, 'h2': 0.15, 'hn': 0.22}
    report = ur.keep_out_report(scores, positives, {'t1', 't2', 'tn'}, {'h1', 'h2', 'hn'}, 1.0)
    assert report['target_recall'] == 1.0
    assert report['tuning']['threshold'] == pytest.approx(0.20)
    held = report['heldout_at_tuning_threshold']
    assert held['threshold'] == pytest.approx(0.20)
    assert (held['recall']['k'], held['recall']['n']) == (1, 2)
    assert held['negatives_at_or_above']['k'] == 1
    assert report['heldout']['threshold'] == pytest.approx(0.15)
