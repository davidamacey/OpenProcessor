"""The utility-meanings measurement tool: truth files, profiles, score collection and the held-out report."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from scripts.bench import library_eval_utility as lu, utility_rule as ur
from src.services.library import search as library_search


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SET = ROOT / 'examples' / 'meanings' / 'default.json'


class SearchApi:
    """A fake ``/library/search``: ``scores[phrase]`` maps image id to cosine; every call is recorded."""

    def __init__(self, scores: dict[str, dict[str, float]]) -> None:
        self.scores = scores
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, path: str, **params: Any) -> Any:
        self.calls.append((path, params))
        assert path == '/library/search'
        hits = sorted(self.scores[params['q']].items(), key=lambda kv: -kv[1])
        return {
            'photos': [{'image_id': i, 'score': s} for i, s in hits[: params['limit']]],
            'next_cursor': None,
        }


def test_depth_bound_is_the_one_of_the_library_search() -> None:
    assert lu.SEARCH_DEPTH == library_search.SEARCH_DEPTH


def test_collect_asks_the_search_route_for_every_phrase_without_stack_collapse() -> None:
    api = SearchApi({'a': {'x': 0.3, 'z': 0.0}, 'b': {'y': 0.2}})
    scores, cuts = lu.collect(api, ['a', 'b'])
    assert scores == {
        'a': {'x': 0.3},
        'b': {'y': 0.2},
    }  # a zero score is the words list, not a cosine
    assert cuts == {}
    assert [c[1]['q'] for c in api.calls] == ['a', 'b']
    assert all(c[1]['collapse_stacks'] is False for c in api.calls)


def test_collect_marks_a_phrase_whose_list_stopped_at_the_depth_bound() -> None:
    full = {f'p{i}': 0.5 - i * 0.0001 for i in range(lu.SEARCH_DEPTH)}
    api = SearchApi({'a': full, 'b': {'x': 0.3}})
    scores, cuts = lu.collect(api, ['a', 'b'])
    assert len(scores['a']) == lu.SEARCH_DEPTH
    assert cuts == {'a': pytest.approx(min(full.values()))}


def test_profile_of_a_meaning_set_keeps_only_the_utility_meanings() -> None:
    profile = lu.load_profile(DEFAULT_SET)
    assert set(profile) == {'screenshot', 'receipt', 'document', 'whiteboard', 'slide'}
    assert profile['screenshot']['phrases'][0] == 'a screenshot of a phone screen'
    assert profile['screenshot']['flagged'] == {}


def test_profile_of_a_candidate_file_and_its_variants(tmp_path: Path) -> None:
    path = tmp_path / 'c.json'
    path.write_text(
        json.dumps(
            {
                'meanings': {
                    'screenshot': {'phrases': ['s1', 's2']},
                    'whiteboard': {'phrases': ['w1'], 'flagged': {'rooms': ['r1']}},
                }
            }
        )
    )
    variants = lu.variants_of('cand', lu.load_profile(path))
    assert [v.name for v in variants] == ['cand', 'cand+rooms']
    assert variants[0].phrases == {'screenshot': ['s1', 's2'], 'whiteboard': ['w1']}
    assert variants[1].phrases['whiteboard'] == ['w1', 'r1']
    assert variants[1].phrases['screenshot'] == ['s1', 's2']


def test_profile_refuses_a_malformed_phrase_list(tmp_path: Path) -> None:
    path = tmp_path / 'c.json'
    path.write_text(json.dumps({'meanings': {'screenshot': {'phrases': 'not a list'}}}))
    with pytest.raises(lu.EvalInputError, match='screenshot'):
        lu.load_profile(path)


def _labels(root: Path, rows: list[tuple[str, str]]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'labels.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(
            handle, fieldnames=['path', 'source', 'class', 'confidence', 'licence']
        )
        writer.writeheader()
        for path, name in rows:
            writer.writerow(
                {'path': path, 'source': 'x', 'class': name, 'confidence': 1, 'licence': 'l'}
            )


def test_utility_classes_lists_every_class_of_a_photo(tmp_path: Path) -> None:
    _labels(tmp_path, [('a.jpg', 'Document'), ('a.jpg', 'Receipt'), ('b.jpg', 'Screenshot')])
    assert lu.utility_classes(tmp_path) == {
        'a.jpg': frozenset({'document', 'receipt'}),
        'b.jpg': frozenset({'screenshot'}),
    }


def test_truth_from_a_library_file_labels_utility_and_leaves_the_rest_negative() -> None:
    library = {
        'photos': [
            {'file': 'a.jpg', 'set': 'utility', 'image_id': 'u1'},
            {'file': 'val2017/1.jpg', 'set': 'coco', 'image_id': 'c1'},
        ]
    }
    photos = lu.truth_from_library(library, {'a.jpg': frozenset({'receipt'})})
    assert photos == [
        ur.Photo('u1', 'a.jpg', 'utility', frozenset({'receipt'})),
        ur.Photo('c1', 'val2017/1.jpg', 'coco', frozenset()),
    ]


def test_truth_from_a_library_file_refuses_an_unlabelled_utility_photo_or_a_missing_id() -> None:
    with pytest.raises(lu.EvalInputError, match=r'labels\.csv'):
        lu.truth_from_library(
            {'photos': [{'file': 'a.jpg', 'set': 'utility', 'image_id': 'u'}]}, {}
        )
    with pytest.raises(lu.EvalInputError, match='image_id'):
        lu.truth_from_library({'photos': [{'file': 'v/1.jpg', 'set': 'coco'}]}, {})


def test_truth_from_a_memories_manifest_rebuilds_the_utility_path_of_each_copy() -> None:
    utility = ['u0.jpg', 'u1.jpg', 'u2.jpg', 'u3.jpg', 'u4.jpg']
    manifest = {
        'series': 2,
        'photos': [
            {'file': '000000.jpg', 'series': 0, 'kind': 'face', 'image_id': 'f0'},
            {'file': '000001.jpg', 'series': 0, 'kind': 'utility', 'image_id': 'a'},
            {'file': '000002.jpg', 'series': 0, 'kind': 'utility', 'image_id': 'b'},
            {'file': '000003.jpg', 'series': 0, 'kind': 'utility', 'image_id': 'c'},
            {'file': '000004.jpg', 'series': 1, 'kind': 'face', 'image_id': 'f1'},
            {'file': '000005.jpg', 'series': 1, 'kind': 'utility', 'image_id': 'd'},
            {'file': '000006.jpg', 'series': 1, 'kind': 'utility', 'image_id': 'e'},
        ],
    }
    classes = {u: frozenset({'document'}) for u in utility}
    photos = lu.truth_from_memories(manifest, utility, classes)
    by_id = {p.image_id: p for p in photos}
    # series 0 holds utility[0::2], series 1 utility[1::2]
    assert [by_id[i].file for i in 'abc'] == ['u0.jpg', 'u2.jpg', 'u4.jpg']
    assert [by_id[i].file for i in 'de'] == ['u1.jpg', 'u3.jpg']
    assert by_id['f0'] == ur.Photo('f0', '000000.jpg', 'portrait', frozenset())


def test_truth_from_a_memories_manifest_refuses_a_series_that_does_not_match_the_label_list() -> (
    None
):
    manifest = {
        'series': 2,
        'photos': [{'file': '1.jpg', 'series': 0, 'kind': 'utility', 'image_id': 'a'}],
    }
    with pytest.raises(lu.EvalInputError, match='series 0'):
        lu.truth_from_memories(manifest, ['u0.jpg', 'u1.jpg', 'u2.jpg'], {})


def test_truth_from_an_understand_manifest_reads_the_utility_path_of_each_photo() -> None:
    manifest = {
        'photos': [
            {'file': 'u00000.jpg', 'kind': 'utility', 'source_path': 'a/1.jpg', 'image_id': 'u1'},
            {'file': '000001.jpg', 'kind': 'face', 'source_path': None, 'image_id': 'f1'},
            {'file': 'p00000.jpg', 'kind': 'placed', 'image_id': 'p1'},
        ]
    }
    photos = lu.truth_from_understand(manifest, {'a/1.jpg': frozenset({'receipt'})})
    assert photos == [
        ur.Photo('u1', 'a/1.jpg', 'utility', frozenset({'receipt'})),
        ur.Photo('f1', '000001.jpg', 'face', frozenset()),
        ur.Photo('p1', 'p00000.jpg', 'placed', frozenset()),
    ]


def test_truth_from_an_understand_manifest_refuses_an_unlabelled_photo_or_a_missing_id() -> None:
    with pytest.raises(lu.EvalInputError, match=r'labels\.csv'):
        lu.truth_from_understand(
            {'photos': [{'file': 'u.jpg', 'kind': 'utility', 'source_path': 'x', 'image_id': 'a'}]},
            {},
        )
    with pytest.raises(lu.EvalInputError, match='image_id'):
        lu.truth_from_understand({'photos': [{'file': 'f.jpg', 'kind': 'face'}]}, {})


def test_truth_file_round_trips(tmp_path: Path) -> None:
    photos = [
        ur.Photo('u1', 'a.jpg', 'utility', frozenset({'document', 'receipt'})),
        ur.Photo('c1', 'v/1.jpg', 'coco', frozenset()),
    ]
    lu.write_truth(tmp_path / 't.json', photos)
    assert lu.load_truth(tmp_path / 't.json') == photos


def test_truth_file_refuses_an_unknown_class_and_a_duplicate_id(tmp_path: Path) -> None:
    path = tmp_path / 't.json'
    path.write_text(
        json.dumps(
            {
                'schema': lu.TRUTH_SCHEMA,
                'photos': [{'image_id': 'a', 'file': 'a', 'set': 'utility', 'classes': ['cat']}],
            }
        )
    )
    with pytest.raises(lu.EvalInputError, match='cat'):
        lu.load_truth(path)
    row = {'image_id': 'a', 'file': 'a', 'set': 'coco', 'classes': []}
    path.write_text(json.dumps({'schema': lu.TRUTH_SCHEMA, 'photos': [row, row]}))
    with pytest.raises(lu.EvalInputError, match='twice'):
        lu.load_truth(path)


def _world() -> tuple[list[ur.Photo], dict[str, dict[str, float]]]:
    """61 screenshots and 140 other photos; phrase ``good`` scores the screenshots high, ``weak`` a few."""
    photos = [
        ur.Photo(f'u{i}', f'u{i}.jpg', 'utility', frozenset({'screenshot'})) for i in range(61)
    ]
    photos += [ur.Photo(f'n{i}', f'n{i}.jpg', 'coco', frozenset()) for i in range(140)]
    good = {f'u{i}': 0.30 - i * 0.001 for i in range(61)}
    good |= {f'n{i}': 0.17 for i in range(5)}
    weak = {f'u{i}': 0.19 for i in range(10)}
    weak['stranger'] = 0.4  # a photo of the library that is not in the truth file
    return photos, {'good': good, 'weak': weak}


def _profiles() -> dict[str, dict[str, Any]]:
    return {
        'now': {'screenshot': {'phrases': ['weak'], 'flagged': {}}},
        'cand': {
            'screenshot': {'phrases': ['good', 'weak'], 'flagged': {}},
            'slide': {'phrases': ['weak'], 'flagged': {}},
        },
    }


def test_score_reports_the_held_out_half_for_each_variant() -> None:
    photos, scores = _world()
    report = lu.run_score(SearchApi(scores), photos, _profiles(), seed=3)
    assert report['schema'] == lu.REPORT_SCHEMA
    assert report['seed'] == 3
    split = report['split']
    assert split['tuning']['n'] + split['heldout']['n'] == 201
    assert split['tuning']['positives'] + split['heldout']['positives'] == 61
    assert report['ignored_hits'] == 1
    assert [v['name'] for v in report['variants']] == ['now', 'cand']
    cand = report['variants'][1]
    union = cand['union']['heldout']
    assert union['threshold'] is not None
    assert union['recall']['n'] == split['heldout']['positives']
    assert 0.0 <= union['recall']['low95'] <= union['recall']['rate'] <= union['recall']['high95']
    assert union['per_class_recall']['screenshot']['n'] == union['n_positive']
    assert cand['meanings']['slide'] == {'status': 'no_truth', 'phrases': ['weak']}
    assert cand['meanings']['screenshot']['heldout']['threshold'] is not None
    assert cand['union']['phrases'][0]['phrase'] == 'good'
    assert report['phrases']['good'] == {'hits': 66, 'cut_at': None}


def test_the_reported_thresholds_are_the_rule_applied_to_each_half() -> None:
    photos, scores = _world()
    report = lu.run_score(
        SearchApi(scores),
        photos,
        {'g': {'screenshot': {'phrases': ['good'], 'flagged': {}}}},
        seed=3,
    )
    tuning, held = ur.split_photos(photos, 3)
    positives = {p.image_id for p in photos if p.classes}
    good = ur.best_scores(scores, ['good'], {})
    union = report['variants'][0]['union']
    assert union['heldout']['threshold'] == ur.fit_threshold(good, held, positives)
    assert union['tuning']['threshold'] == ur.fit_threshold(good, tuning, positives)
    cross = union['heldout_at_tuning_threshold']
    assert cross['threshold'] == union['tuning']['threshold']
    assert cross['n_positive'] == union['heldout']['n_positive'] == len(held & positives)
    assert union['tuning']['n_positive'] == len(tuning & positives)


def test_a_cut_search_list_limits_the_thresholds_that_can_be_judged() -> None:
    photos = [
        ur.Photo(f'u{i}', f'u{i}.jpg', 'utility', frozenset({'screenshot'})) for i in range(60)
    ]
    photos += [ur.Photo(f'n{i}', f'n{i}.jpg', 'coco', frozenset()) for i in range(700)]
    good = {f'u{i}': 0.30 - i * 0.001 for i in range(60)}
    good |= {
        f'n{i}': 0.24 - i * 0.0001 for i in range(700)
    }  # 760 served photos, the list keeps 500
    profile = {'c': {'screenshot': {'phrases': ['good'], 'flagged': {}}}}
    report = lu.run_score(SearchApi({'good': good}), photos, profile, seed=3)
    cut = report['phrases']['good']['cut_at']
    assert report['phrases']['good']['hits'] == lu.SEARCH_DEPTH
    assert cut == pytest.approx(min(sorted(good.values(), reverse=True)[: lu.SEARCH_DEPTH]))
    held = report['variants'][0]['union']['heldout']
    assert held['threshold'] is not None
    assert held['threshold'] >= cut


def test_the_union_carries_the_keep_out_limit_fitted_on_tuning_at_the_recall_target() -> None:
    photos, scores = _world()
    report = lu.run_score(
        SearchApi(scores),
        photos,
        {'g': {'screenshot': {'phrases': ['good'], 'flagged': {}}}},
        seed=3,
        recall=0.95,
    )
    assert report['keep_out_recall'] == 0.95
    tuning, held = ur.split_photos(photos, 3)
    positives = {p.image_id for p in photos if p.classes}
    good = ur.best_scores(scores, ['good'], {})
    keep_out = report['variants'][0]['union']['keep_out']
    limit = ur.fit_recall_threshold(good, tuning, positives, 0.95)
    assert keep_out['tuning']['threshold'] == limit
    cross = keep_out['heldout_at_tuning_threshold']
    assert cross['threshold'] == limit
    assert cross['negatives_at_or_above']['n'] == len(held - positives)
    assert any(line.startswith('  keep-out ') for line in lu.summary_lines(report))


def test_at_measures_a_meaning_at_the_asked_thresholds_on_each_half() -> None:
    photos, scores = _world()
    report = lu.run_score(SearchApi(scores), photos, _profiles(), seed=3, at={'screenshot': [0.18]})
    block = report['variants'][0]['meanings']['screenshot']['at']['at_0.18']
    assert set(block) == {'tuning', 'heldout', 'all'}
    assert block['all']['threshold'] == 0.18
    assert block['all']['hits'] == 10  # 'weak' scores ten screenshots 0.19
    assert block['all']['precision']['k'] == 10
    assert 'at' not in report['variants'][1]['meanings']['slide']


def test_at_values_parse_and_refuse_a_non_utility_meaning() -> None:
    assert lu.at_values(['screenshot=0.2', 'screenshot=0.3', 'slide=0.1']) == {
        'screenshot': [0.2, 0.3],
        'slide': [0.1],
    }
    with pytest.raises(lu.EvalInputError, match='NAME=VALUE'):
        lu.at_values(['screenshot'])
    photos, scores = _world()
    with pytest.raises(lu.EvalInputError, match='snow'):
        lu.run_score(SearchApi(scores), photos, _profiles(), at={'snow': [0.1]})


def _areas(photos: list[ur.Photo]) -> dict[str, float]:
    """Every photo was read: the screenshots carry text, the others none."""
    return {p.image_id: 0.05 if p.classes else 0.0 for p in photos}


def test_the_text_gate_frees_ordinary_photos_from_the_per_meaning_bands_and_keeps_the_recall() -> (
    None
):
    photos, scores = _world()
    # ten screenshots with a weak cosine under twenty ordinary photos: the plain band must reach them
    scores['good'] |= {f'u{i}': 0.15 for i in range(51, 61)}
    scores['good'] |= {f'n{i}': 0.17 for i in range(5, 25)}
    profile = {'g': {'screenshot': {'phrases': ['good'], 'flagged': {}}}}
    report = lu.run_score(
        SearchApi(scores),
        photos,
        profile,
        seed=3,
        recall=0.98,
        text=lu.TextGate(_areas(photos), 0.01),
    )
    bands = report['variants'][0]['union']['keep_out_bands']
    assert bands['text_min'] == 0.01
    plain, gated = bands['no_gate']['heldout'], bands['gated']['heldout']
    assert gated['recall']['k'] >= plain['recall']['k']
    assert gated['negatives_kept_out']['k'] < plain['negatives_kept_out']['k']
    assert any('bands gated' in line for line in lu.summary_lines(report))


def test_with_no_text_on_record_the_gated_bands_equal_the_plain_ones() -> None:
    photos, scores = _world()
    profile = {'g': {'screenshot': {'phrases': ['good'], 'flagged': {}}}}
    report = lu.run_score(
        SearchApi(scores), photos, profile, seed=3, recall=0.98, text=lu.TextGate({}, 0.01)
    )
    bands = report['variants'][0]['union']['keep_out_bands']
    assert bands['gated'] == bands['no_gate']


def test_a_report_without_text_areas_has_no_bands() -> None:
    photos, scores = _world()
    report = lu.run_score(
        SearchApi(scores), photos, {'g': {'screenshot': {'phrases': ['good'], 'flagged': {}}}}
    )
    assert 'keep_out_bands' not in report['variants'][0]['union']


def test_the_text_areas_file_is_a_map_of_numbers(tmp_path: Path) -> None:
    good = tmp_path / 'a.json'
    good.write_text(json.dumps({'u1': 0.2, 'n1': 0}))
    assert lu.load_text_areas(good) == {'u1': 0.2, 'n1': 0.0}
    bad = tmp_path / 'b.json'
    bad.write_text(json.dumps(['u1']))
    with pytest.raises(lu.EvalInputError):
        lu.load_text_areas(bad)
