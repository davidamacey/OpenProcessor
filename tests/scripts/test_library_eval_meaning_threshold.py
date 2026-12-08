"""The scenic-meaning threshold tool: caption truth, the score as the product applies it, the held-out report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.bench import (
    library_eval_meaning_threshold as lm,
    meaning_truth as mt,
    utility_rule as ur,
)
from src.domain.meanings import PhotoScores, matches


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SET = ROOT / 'examples' / 'meanings' / 'default.json'
KEY = 'pe_core_l14_336@1'


class SearchApi:
    """A fake ``/library/search``: ``scores[phrase]`` maps image id to cosine."""

    def __init__(self, scores: dict[str, dict[str, float]]) -> None:
        self.scores = scores

    def get(self, path: str, **params: Any) -> Any:
        assert path == '/library/search'
        hits = sorted(self.scores[params['q']].items(), key=lambda kv: -kv[1])
        return {
            'photos': [{'image_id': i, 'score': s} for i, s in hits[: params['limit']]],
            'next_cursor': None,
        }


def _truth(
    captions: dict[int, list[str]],
    categories: dict[int, set[str]],
    shares: dict[int, dict[str, float]] | None = None,
) -> dict[str, set[int]]:
    return mt.caption_truth(captions, categories, sorted(captions), shares or {})


# ------------------------------------------------------------------ caption truth


def test_caption_truth_matches_whole_words_and_proof_categories() -> None:
    truth = _truth(
        {
            1: ['A skier on a snowy slope'],
            2: ['A man on a board'],
            7: ['A man skiing in mid air over a ramp'],
            3: ['A pool table in a bar'],
            4: ['A child in a swimming pool'],
            5: ['A beachfront hotel'],
            6: ['People on the beach'],
        },
        {2: {'snowboard'}, 7: {'skis'}},
    )
    assert truth['snow'] == {1}  # snow itself; a ski or snowboard object or word shows no snow
    assert truth['water'] == {4, 6}  # "pool table" and "beachfront" are not water


def test_pets_need_a_cat_or_dog_that_fills_part_of_the_frame() -> None:
    instances = {
        'categories': [
            {'id': 1, 'name': 'cat'},
            {'id': 2, 'name': 'dog'},
            {'id': 3, 'name': 'cup'},
        ],
        'images': [{'id': i, 'width': 100, 'height': 100} for i in (1, 2, 3, 4)],
        'annotations': [
            {'image_id': 1, 'category_id': 1, 'area': 900.0},
            {'image_id': 2, 'category_id': 1, 'area': 100.0},  # a tiny cat: 1 % of the frame
            {'image_id': 2, 'category_id': 2, 'area': 250.0},  # and a dog at 2.5 %
            {'image_id': 3, 'category_id': 1, 'area': 190.0},  # 1.9 %: under the share
            {'image_id': 4, 'category_id': 3, 'area': 9000.0},
        ],
    }
    shares = mt.category_shares(instances)
    assert shares[2] == {'cat': 0.01, 'dog': 0.025}
    truth = _truth(
        {1: ['a cat'], 2: ['a cat'], 3: ['A cat hides under blankets'], 4: ['A pet cat']},
        {},
        shares,
    )
    assert truth['pets'] == {1, 2}  # a caption naming a cat is no proof; only the box share is


def test_water_definition_is_the_main_element_sentence() -> None:
    assert (
        mt.DEFINITIONS['water'].sentence
        == 'a sea, lake, river, pool or waterfall is a main element of the scene'
    )


# ------------------------------------------------------------------ truth file


def _library() -> dict[str, Any]:
    return {
        'photos': [
            {'file': 'val2017/000000000010.jpg', 'set': 'coco', 'image_id': 'a'},
            {'file': 'val2017/000000000011.jpg', 'set': 'coco', 'image_id': 'b'},
            {'file': 'images/u.jpg', 'set': 'utility', 'image_id': 'u'},
        ]
    }


def test_truth_from_library_labels_coco_and_keeps_the_utility_set_negative() -> None:
    photos = lm.truth_from_library(_library(), {'snow': {10, 99}, 'water': {11}})
    by_id = {p.image_id: p for p in photos}
    assert by_id['a'].classes == {'snow'}
    assert by_id['b'].classes == {'water'}
    assert by_id['u'].classes == frozenset()
    assert by_id['u'].set == 'utility'


def test_truth_from_library_refuses_a_photo_with_no_image_id() -> None:
    library = {'photos': [{'file': 'val2017/000000000010.jpg', 'set': 'coco'}]}
    with pytest.raises(lm.EvalInputError, match='no image_id'):
        lm.truth_from_library(library, {})


def test_truth_file_round_trip_and_refusals(tmp_path: Path) -> None:
    photos = lm.truth_from_library(_library(), {'snow': {10}})
    path = tmp_path / 'truth.json'
    lm.write_truth(path, photos)
    assert lm.load_truth(path) == photos
    doc = json.loads(path.read_text())
    assert doc['definitions']['snow'].startswith('snow')
    path.write_text(json.dumps({**doc, 'schema': 'other/1'}))
    with pytest.raises(lm.EvalInputError, match='not a meaning-truth/1'):
        lm.load_truth(path)
    path.write_text(json.dumps({**doc, 'photos': doc['photos'] + doc['photos'][:1]}))
    with pytest.raises(lm.EvalInputError, match='listed twice'):
        lm.load_truth(path)


# ------------------------------------------------------------------ profiles


def test_load_meanings_reads_the_threshold_of_the_model_and_the_guards() -> None:
    specs = lm.load_meanings(DEFAULT_SET, KEY)
    assert specs['snow'].threshold is not None
    assert specs['food'].threshold is None  # no entry of its own: the phrase floor applies
    assert specs['pets'].guards == ["require_classes=['cat', 'dog', 'bird', 'horse']"]
    assert lm.load_meanings(DEFAULT_SET, 'other_model@1')['snow'].threshold is None


def test_load_meanings_refuses_a_document_without_meanings(tmp_path: Path) -> None:
    bad = tmp_path / 'bad.json'
    bad.write_text('{}')
    with pytest.raises(lm.EvalInputError, match='no "meanings"'):
        lm.load_meanings(bad, KEY)


# ------------------------------------------------------------------ the score as the product applies it


def _spec(phrases: list[str], contrast: list[str] | None = None, threshold: float | None = None):
    return lm.MeaningSpec('snow', phrases, contrast or [], threshold, [])


def test_applied_score_is_the_best_phrase_and_a_contrast_at_least_as_high_drops_the_photo() -> None:
    phrase_scores = {
        'p1': {'a': 0.30, 'b': 0.20, 'c': 0.25},
        'p2': {'b': 0.28},
        'c1': {'a': 0.31, 'b': 0.28, 'c': 0.10},
    }
    scores, floor = lm.applied_scores(phrase_scores, {}, _spec(['p1', 'p2'], ['c1']))
    # a: contrast above its score; b: equal to it (the product needs strictly above); c: kept
    assert scores == {'c': 0.25}
    assert floor is None


def test_applied_score_agrees_with_the_product_rule() -> None:
    import numpy as np

    phrase_scores = {'p': {'a': 0.3, 'b': 0.2}, 'c': {'a': 0.1, 'b': 0.25}}
    scores, _ = lm.applied_scores(phrase_scores, {}, _spec(['p'], ['c']))
    product = matches(
        PhotoScores(np.array([0.3, 0.2], np.float32), np.array([0.1, 0.25], np.float32)), 0.15
    )
    assert {i: i in scores for i in 'ab'} == {'a': True, 'b': False}
    assert list(product) == [True, False]


def test_contrast_phrase_cut_at_the_depth_bound_drops_scores_below_its_cut() -> None:
    phrase_scores = {'p': {'a': 0.3, 'b': 0.12}, 'c': {'x': 0.2}}
    scores, floor = lm.applied_scores(phrase_scores, {'c': 0.15}, _spec(['p'], ['c']))
    assert scores == {'a': 0.3}  # b may sit under a contrast score the cut hides
    assert floor == 0.15


def _leaky_world() -> tuple[list[ur.Photo], dict[str, dict[str, float]]]:
    """True photos spread over 0.130-0.208 on p1 (false photos 0.10 there); p2 scores 40 false photos at 0.16."""
    photos = [ur.Photo(f't{i}', f't{i}.jpg', 'coco', frozenset({'snow'})) for i in range(40)]
    photos += [ur.Photo(f'f{i}', f'f{i}.jpg', 'coco', frozenset()) for i in range(60)]
    p1 = {f't{i}': 0.13 + i * 0.002 for i in range(40)} | {f'f{i}': 0.10 for i in range(60)}
    p2 = {f'f{i}': 0.16 + i * 1e-4 for i in range(40)}
    return photos, {'p1': p1, 'p2': p2}


def test_threshold_of_the_best_of_all_phrases_is_higher_than_of_the_first_phrase_alone() -> None:
    photos, scores = _leaky_world()
    report = lm.run_score(
        SearchApi(scores),
        photos,
        {'one': {'snow': _spec(['p1'])}, 'both': {'snow': _spec(['p1', 'p2'])}},
        ['snow'],
        {},
    )
    one = report['variants']['one']['snow']['tuning']['threshold']
    both = report['variants']['both']['snow']['tuning']['threshold']
    assert one is not None
    assert both is not None
    assert one < 0.15  # alone, the clean phrase holds precision 0.90 down to its lowest true photos
    assert (
        both > 0.16
    )  # as applied, the leaking phrase pushes it above the bulk of its 40 false photos


def test_report_measures_the_shipped_threshold_and_the_at_values() -> None:
    photos, scores = _leaky_world()
    report = lm.run_score(
        SearchApi(scores),
        photos,
        {'now': {'snow': _spec(['p1', 'p2'], threshold=0.1505)}},
        ['snow'],
        {'snow': [0.1905]},
    )
    m = report['variants']['now']['snow']
    assert (
        m['at']['shipped']['all']['hits'] == 69
    )  # 29 true photos from 0.152 up, the 40 false at 0.16
    assert m['at']['shipped']['all']['precision']['k'] == 29
    assert m['at']['at_0.1905']['all']['precision']['k'] == m['at']['at_0.1905']['all']['hits'] == 9
    assert m['split']['tuning']['positives'] == 20
    assert report['positives'] == {'snow': 40}
    assert {r['phrase'] for r in m['phrase_contributions']} == {'p1', 'p2'}


def test_a_meaning_with_no_shipped_threshold_has_no_shipped_block() -> None:
    photos, scores = _leaky_world()
    report = lm.run_score(SearchApi(scores), photos, {'now': {'snow': _spec(['p1'])}}, ['snow'], {})
    assert report['variants']['now']['snow']['at']['shipped'] is None


def test_served_photos_missing_from_the_truth_are_ignored_and_counted() -> None:
    photos, scores = _leaky_world()
    scores['p1']['stranger'] = 0.9
    report = lm.run_score(SearchApi(scores), photos, {'now': {'snow': _spec(['p1'])}}, ['snow'], {})
    assert report['ignored_hits'] == 1


def test_main_writes_the_report_and_prints_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    photos, scores = _leaky_world()
    truth = tmp_path / 'truth.json'
    lm.write_truth(truth, photos)
    profile = tmp_path / 'p.json'
    profile.write_text(
        json.dumps({'meanings': [{'name': 'snow', 'kind': 'theme', 'phrases': ['p1', 'p2']}]})
    )
    out = tmp_path / 'report.json'
    code = lm.main(
        [
            'score', '--project', 'x', '--truth', str(truth), '--profile', f'now={profile}',
            '--at', 'snow=0.1905', '--out', str(out),
        ],
        api=SearchApi(scores),
    )  # fmt: skip
    assert code == 3  # no shipped threshold: nothing to judge, the gate does not pass vacuously
    assert json.loads(out.read_text())['schema'] == lm.REPORT_SCHEMA
    assert capsys.readouterr().out.startswith('now/snow: threshold ')


def test_main_refuses_a_repeated_profile_name(tmp_path: Path) -> None:
    photos, scores = _leaky_world()
    truth = tmp_path / 'truth.json'
    lm.write_truth(truth, photos)
    profile = tmp_path / 'p.json'
    profile.write_text(json.dumps({'meanings': [{'name': 'snow', 'phrases': ['p1', 'p2']}]}))
    spec = f'a={profile}'
    code = lm.main(
        ['score', '--project', 'x', '--truth', str(truth), '--profile', spec, '--profile', spec],
        api=SearchApi(scores),
    )
    assert code == 2


def _bar_run(tmp_path: Path, phrases: list[str], threshold: float | None, *extra: str) -> int:
    photos, scores = _leaky_world()
    truth = tmp_path / 'truth.json'
    lm.write_truth(truth, photos)
    meaning: dict[str, Any] = {'name': 'snow', 'kind': 'theme', 'phrases': phrases}
    if threshold is not None:
        meaning['thresholds'] = {KEY: {'photo': threshold}}
    profile = tmp_path / 'p.json'
    profile.write_text(json.dumps({'meanings': [meaning]}))
    return lm.main(
        ['score', '--project', 'x', '--truth', str(truth), '--profile', f'now={profile}', *extra],
        api=SearchApi(scores),
    )


def test_bar_passes_when_the_shipped_threshold_holds_precision(tmp_path: Path) -> None:
    assert _bar_run(tmp_path, ['p1'], 0.14) == 0


def test_bar_fails_when_a_leaking_phrase_drops_precision_at_the_shipped_threshold(
    tmp_path: Path,
) -> None:
    assert _bar_run(tmp_path, ['p1', 'p2'], 0.1505) == 1


def test_bar_is_overridable(tmp_path: Path) -> None:
    assert _bar_run(tmp_path, ['p1', 'p2'], 0.1505, '--bar', '0.1') == 0


def test_bar_rows_skip_profiles_not_named_and_meanings_without_threshold() -> None:
    photos, scores = _leaky_world()
    report = lm.run_score(
        SearchApi(scores),
        photos,
        {
            'now': {'snow': _spec(['p1'], threshold=0.14)},
            'cand': {'snow': _spec(['p1', 'p2'], threshold=0.1505)},
            'none': {'snow': _spec(['p1'])},
        },
        ['snow'],
        {},
    )
    assert [r['verdict'] for r in lm.bar_rows(report, 0.9)] == ['pass', 'fail']
    assert [r['bar'] for r in lm.bar_rows(report, 0.9, {'now'})] == ['now/snow_heldout_precision']


# ------------------------------------------------------------------ a guarded meaning, measured on the photos served


class GuardedApi(SearchApi):
    """``SearchApi`` plus the meaning list and one meaning's served photos (the product's own answer)."""

    def __init__(self, scores: dict[str, dict[str, float]], served: list[str]) -> None:
        super().__init__(scores)
        self.served = served

    def get(self, path: str, **params: Any) -> Any:
        if path == '/library/meanings':
            return {'items': [{'name': 'snow', 'meaning_id': 'm-snow'}], 'next_cursor': None}
        if path == '/library/meanings/m-snow/photos':
            return {'photos': [{'image_id': i} for i in self.served], 'next_cursor': None}
        return super().get(path, **params)


def test_a_guarded_meaning_is_measured_on_the_photos_the_product_serves() -> None:
    photos, scores = _leaky_world()
    served = [f't{i}' for i in range(20, 40)] + ['f0']  # the guard removed every other false photo
    spec = lm.MeaningSpec('snow', ['p1', 'p2'], [], 0.1505, ["require_classes=['cat']"])
    report = lm.run_score(
        GuardedApi(scores, served), photos, {'now': {'snow': spec}}, ['snow'], {'snow': [0.17]}
    )
    m = report['variants']['now']['snow']
    assert m['guarded'] is True
    assert m['served_n'] == 21
    assert m['served']['all']['precision']['k'] == 20
    assert m['served']['all']['precision']['n'] == 21
    assert m['served_precision'] == m['served']['heldout']['precision']
    assert m['cosine_only'] is True  # the sweep numbers do not apply the guard
    assert 'guard' in m['cosine_note']
    assert m['at']['shipped']['all']['precision']['n'] == 69  # unchanged cosine-only numbers


def test_an_unguarded_meaning_has_no_served_measure_and_asks_for_no_meaning_route() -> None:
    photos, scores = _leaky_world()
    report = lm.run_score(
        SearchApi(scores),
        photos,
        {'now': {'snow': _spec(['p1', 'p2'], threshold=0.1505)}},
        ['snow'],
        {},
    )
    m = report['variants']['now']['snow']
    assert m['guarded'] is False
    assert not {'served', 'served_n', 'served_precision', 'cosine_only'} & m.keys()


def test_a_guarded_meaning_the_library_does_not_list_is_refused() -> None:
    photos, scores = _leaky_world()
    spec = lm.MeaningSpec('snow', ['p1'], [], 0.15, ["require_classes=['cat']"])

    class Empty(SearchApi):
        def get(self, path: str, **params: Any) -> Any:
            if path == '/library/meanings':
                return {'items': [], 'next_cursor': None}
            return super().get(path, **params)

    with pytest.raises(lm.EvalInputError, match='not listed'):
        lm.run_score(Empty(scores), photos, {'now': {'snow': spec}}, ['snow'], {})
