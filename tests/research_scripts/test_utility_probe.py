"""Run RQ10 plumbing (scripts/research/utility_probe): the split, the cut rules, the refusals, the data rows.

Synthetic arrays prove the plumbing only; no quality claim rests on them.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from scripts.research.utility_probe import fit


if TYPE_CHECKING:
    from pathlib import Path


def _row(i: str, *, role='ordinary', positive_for=(), restriction='fit', set_='oi') -> fit.Row:
    return fit.Row(
        id=i,
        path=f'/x/{i}.jpg',
        set=set_,
        role=role,
        positive_for=frozenset(positive_for),
        restriction=restriction,
    )


def _rows() -> list[fit.Row]:
    rows = [_row(f'p{i}', role='positive', positive_for=['screenshot']) for i in range(20)]
    rows += [_row(f'n{i}') for i in range(20)]
    rows += [
        _row(
            f'r{i}',
            role='positive',
            positive_for=['screenshot'],
            restriction='numbers_only',
            set_='rico',
        )
        for i in range(4)
    ]
    rows += [_row(f's{i}', restriction='stack_library', set_='truth') for i in range(4)]
    return rows


# ------------------------------------------------------------------ the split and the refusals


def test_split_halves_each_stratum_and_is_seeded():
    tune, held = fit.split_rows(_rows(), seed=1)
    assert set(tune).isdisjoint(held)
    assert sum(i.startswith('p') for i in tune) == 10
    assert sum(i.startswith('n') for i in tune) == 10
    assert fit.split_rows(_rows(), seed=1) == (tune, held)
    assert fit.split_rows(_rows(), seed=2)[0] != tune


def test_restricted_rows_only_go_to_the_held_out_half():
    tune, held = fit.split_rows(_rows(), seed=1)
    assert not [i for i in tune if i.startswith(('r', 's'))]
    assert {i for i in held if i.startswith(('r', 's'))} == {f'r{k}' for k in range(4)} | {
        f's{k}' for k in range(4)
    }


def test_numbers_only_photo_in_the_training_half_is_refused():
    rows = {r.id: r for r in _rows()}
    with pytest.raises(fit.TrainingLeakError, match='numbers_only'):
        fit.check_training_half(rows, ['p0', 'r1'])


def test_stack_library_photo_in_the_training_half_is_refused():
    rows = {r.id: r for r in _rows()}
    with pytest.raises(fit.TrainingLeakError, match='stack_library'):
        fit.check_training_half(rows, ['n0', 's2'])


def test_a_clean_training_half_passes():  # smoke: a clean training half passes
    rows = {r.id: r for r in _rows()}
    fit.check_training_half(rows, ['p0', 'n0'])


def test_fewer_than_300_trainable_positives_stops_the_run():
    rows = _rows()
    tune, _ = fit.split_rows(rows, seed=1)
    with pytest.raises(fit.TooFewPositivesError, match='300'):
        fit.require_positives({r.id: r for r in rows}, tune, 'screenshot', minimum=300)


def test_unknown_restriction_is_refused_when_rows_are_read(tmp_path: Path):
    path = tmp_path / 'rows.json'
    doc = {'schema': fit.ROWS_SCHEMA, 'rows': [{**_rows()[0].to_json(), 'restriction': 'maybe'}]}
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='restriction'):
        fit.read_rows(path)


def test_rows_round_trip(tmp_path: Path):
    path = tmp_path / 'rows.json'
    fit.write_rows(path, _rows())
    assert fit.read_rows(path) == _rows()


# ------------------------------------------------------------------ the cuts


def test_cut_for_recall_095_on_a_hand_made_score_list():
    # 20 positives scored 0.80..0.99 (step 0.01) and 5 negatives; 0.95 recall = 19 of 20 hits,
    # so the cut is the second lowest positive, 0.81.
    pos = np.round(np.arange(0.80, 1.00, 0.01), 2)
    neg = np.array([0.1, 0.2, 0.3, 0.85, 0.5])
    scores = np.concatenate([pos, neg])
    truth = np.concatenate([np.ones(20, bool), np.zeros(5, bool)])
    cut = fit.cut_for_recall(scores, truth, 0.95)
    assert cut == pytest.approx(0.81)
    assert (scores[truth] >= cut).mean() == pytest.approx(0.95)


def test_cut_for_recall_on_logit_scores_below_the_cosine_floor_is_that_cut():
    # probe decision values are logits, not cosines: a 95% recall cut under -2.0 is a real cut, not "unserved"
    pos = np.linspace(-6.0, 4.0, 20)
    neg = np.linspace(-9.0, -3.0, 10)
    scores = np.concatenate([pos, neg])
    truth = np.concatenate([np.ones(20, bool), np.zeros(10, bool)])
    cut = fit.cut_for_recall(scores, truth, 0.95)
    assert cut is not None
    assert cut == pytest.approx(np.sort(pos)[1])
    assert cut < -2.0
    assert (scores[truth] >= cut).mean() == pytest.approx(0.95)


def test_cut_for_recall_without_positives_is_none():
    assert fit.cut_for_recall(np.array([0.1, 0.2]), np.array([False, False]), 0.95) is None


def test_cut_for_cost_keeps_the_ordinary_share_at_or_under_the_limit():
    neg = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    pos = np.array([0.95, 0.85, 0.65, 0.35])
    scores = np.concatenate([neg, pos])
    truth = np.concatenate([np.zeros(10, bool), np.ones(4, bool)])
    cut = fit.cut_for_cost(scores, truth, 0.2)  # at most 2 of 10 negatives
    assert (scores[~truth] >= cut).sum() == 2
    assert (scores[truth] >= cut).sum() == 2
    zero = fit.cut_for_cost(scores, truth, 0.0)
    assert (scores[~truth] >= zero).sum() == 0
    assert (scores[truth] >= zero).sum() == 1


def test_cut_for_cost_with_tied_negatives_never_exceeds_the_limit():
    scores = np.array([0.5, 0.5, 0.5, 0.2, 0.9])
    truth = np.array([False, False, False, False, True])
    cut = fit.cut_for_cost(scores, truth, 0.25)  # one of four negatives allowed; the tie is three
    assert (scores[~truth] >= cut).sum() <= 1


# ------------------------------------------------------------------ the probe and the arms


def _blobs(n: int, seed: int, shift: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2 == 0
    x = rng.normal(size=(n, 16)) * 0.5
    x[y, 0] += shift
    return x / np.linalg.norm(x, axis=1, keepdims=True), y


def test_probe_separates_blobs_and_reports_its_size():
    x, y = _blobs(200, 0, shift=2.0)
    probe = fit.fit_probe(x, y, seed=3)
    assert probe.c in fit.C_GRID
    assert probe.coef.shape == (16,)
    assert probe.oof.shape == (200,)
    held_x, held_y = _blobs(100, 9, shift=2.0)
    s = probe.score(held_x)
    assert s[held_y].mean() > s[~held_y].mean()
    # out-of-fold scores come from models that never saw the row
    assert np.corrcoef(probe.oof, y)[0, 1] > 0.5


def test_phrase_scores_are_the_best_cosine_of_the_phrases():
    img = np.array([[1.0, 0.0], [0.0, 1.0]])
    phr = np.array([[1.0, 0.0], [0.6, 0.8]])
    assert fit.phrase_scores(img, phr).tolist() == pytest.approx([1.0, 0.8])
    assert fit.phrase_scores(img, phr[:1]).tolist() == pytest.approx([1.0, 0.0])


def test_arm_block_has_wilson_intervals_and_per_subkind_recall():
    scores = np.array([0.9, 0.8, 0.2, 0.7, 0.1, 0.3])
    truth = np.array([True, True, True, False, False, False])
    subkind = np.array(['game', 'social', 'game', '', '', ''])
    block = fit.arm_block(scores, truth, 0.5, subkind)
    assert block['recall']['k'] == 2
    assert block['recall']['n'] == 3
    assert block['false_keep_out']['k'] == 1
    assert block['false_keep_out']['n'] == 3
    assert (
        block['false_keep_out']['high95']
        > block['false_keep_out']['rate']
        > block['false_keep_out']['low95']
    )
    assert block['recall_by_kind']['game']['k'] == 1
    assert block['recall_by_kind']['game']['n'] == 2


def test_bar_checks_each_clause_on_point_estimates():
    block = {
        'recall': {'rate': 0.96},
        'false_keep_out': {'rate': 0.004},
    }
    phrase = {'recall': {'rate': 0.90}}
    assert fit.bar(block, phrase) == {
        'recall_at_least_0.95': True,
        'false_keep_out_at_most_1pct': True,
        'recall_above_phrases': True,
        'passes': True,
    }
    low = fit.bar({**block, 'recall': {'rate': 0.94}}, phrase)
    assert low['recall_at_least_0.95'] is False
    assert low['passes'] is False


def test_paired_recall_difference_has_an_interval_that_excludes_zero_for_a_clear_gain():
    a = np.ones(60, bool)
    b = np.zeros(60, bool)
    b[:10] = True
    d = fit.paired_difference(a, b, seed=1)
    assert d['delta'] == pytest.approx(50 / 60)
    assert d['low95'] > 0


def test_arm_block_reports_the_keep_out_of_the_hard_negatives_alone():
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.1])
    truth = np.array([True, True, False, False, False, False])
    hard = np.array([False, False, True, False, False, False])
    block = fit.arm_block(scores, truth, 0.65, hard=hard)
    assert block['false_keep_out']['k'] == 1  # one of four ordinary photos
    assert block['hard_negative_keep_out']['k'] == 1
    assert block['hard_negative_keep_out']['n'] == 1
    assert 'hard_negative_keep_out' not in fit.arm_block(scores, truth, 0.65)


def test_run_kind_reports_the_hard_negative_keep_out_on_the_held_out_half():
    rows = [_row(f'p{i}', role='positive', positive_for=['screenshot']) for i in range(60)]
    rows += [_row(f'h{i}', role='hard_negative') for i in range(20)]
    rows += [_row(f'n{i}') for i in range(40)]
    x, _ = _blobs(120, 5, shift=2.0)
    vectors = {r.id: x[i] for i, r in enumerate(rows)}
    phrases = {'shipped': x[:2], 'added': x[2:4]}
    report = fit.run_kind(
        rows, 'screenshot', vectors, phrases, shipped_cut=None, seed=2, min_positives=10
    ).report
    held = report['arms']['probe']['held']
    assert held['hard_negative_keep_out']['n'] == 10
    assert held['false_keep_out']['n'] == 30  # 10 hard and 20 ordinary


def test_run_kind_scores_every_arm_on_the_held_out_half_only():
    rows = [_row(f'p{i}', role='positive', positive_for=['screenshot']) for i in range(60)]
    rows += [_row(f'n{i}') for i in range(60)]
    x, y = _blobs(120, 5, shift=2.0)
    order = {
        r.id: i for i, r in enumerate(sorted(rows, key=lambda r: (r.role != 'positive', r.id)))
    }
    ids = sorted(order, key=lambda i: order[i])
    vectors = dict(zip(ids, x[np.argsort(~y, kind='stable')], strict=True))
    phrases = {'shipped': x[:2], 'added': x[2:4]}
    report = fit.run_kind(
        rows, 'screenshot', vectors, phrases, shipped_cut=None, seed=2, min_positives=10
    ).report
    assert report['n_held'] + report['n_tune'] == 120
    assert set(report['arms']) == {'today', 'phrases', 'phrases_plus', 'probe'}
    assert report['arms']['probe']['held']['recall']['n'] == report['held_positives']
    assert report['probe']['dim'] == 16


# ------------------------------------------------------------------ the data rows


def _manifest(tmp: Path) -> dict[str, Path]:
    oi = {
        'labels': {},
        'photos': [
            {'image_id': 'a1', 'labels': ['Screenshot']},
            {'image_id': 'a2', 'labels': ['Screenshot', 'Television']},
            {'image_id': 'a3', 'labels': ['Television']},
            {'image_id': 'a4', 'labels': ['Poster']},
            {'image_id': 'a5', 'labels': ['Whiteboard']},
        ],
    }
    rico = {'photos': [{'file': 'r1.jpg'}, {'file': 'r2.jpg'}]}
    truth = {
        'schema': 'utility-truth/1',
        'photos': [
            {
                'image_id': 'w1',
                'file': 'images/test/a2.jpg',
                'set': 'utility',
                'classes': ['screenshot'],
            },
            {
                'image_id': 'w2',
                'file': 'images/test/t9.jpg',
                'set': 'utility',
                'classes': ['screenshot'],
            },
            {
                'image_id': 'w3',
                'file': 'images/test/t8.jpg',
                'set': 'utility',
                'classes': ['document'],
            },
            {'image_id': 'w4', 'file': 'images/test/t7.jpg', 'set': 'utility', 'classes': []},
            {'image_id': 'w5', 'file': 'val2017/000000000001.jpg', 'set': 'coco', 'classes': []},
        ],
    }
    paths = {}
    for name, doc in {'oi': oi, 'rico': rico, 'truth': truth}.items():
        paths[name] = tmp / f'{name}.json'
        paths[name].write_text(json.dumps(doc))
    paths['verdicts'] = tmp / 'verdicts.json'
    paths['verdicts'].write_text(json.dumps({'a3': 'ordinary', 'a4': 'borderline'}))
    coco = tmp / 'coco'
    coco.mkdir()
    for k in range(10):
        (coco / f'{k:012d}.jpg').write_bytes(b'x')
    paths['coco'] = coco
    return paths


def test_screenshot_rows_follow_the_registered_data_rules(tmp_path: Path):
    p = _manifest(tmp_path)
    rows = fit.assemble_screenshot(
        oi_pin=p['oi'],
        oi_dir=tmp_path / 'oi_images',
        rico_pin=p['rico'],
        rico_dir=tmp_path / 'rico_images',
        judged_truth=p['truth'],
        truth_oi_dir=tmp_path / 'truth_oi',
        truth_coco_dir=tmp_path / 'truth_coco',
        verdicts=p['verdicts'],
        coco_dir=p['coco'],
        coco_n=4,
        seed=7,
    )
    by_id = {r.id: r for r in rows}
    # Open Images screenshot positive; a2 is also a judged-truth photo, so it is held-out only
    assert by_id['oi:a1'].positive_for == {'screenshot'}
    assert by_id['oi:a1'].restriction == 'fit'
    assert by_id['oi:a2'].restriction == 'stack_library'
    assert by_id['oi:a2'].positive_for == {'screenshot'}
    # a judged-ordinary hard negative is a negative; an unjudged or borderline one is left out
    assert by_id['oi:a3'].role == 'hard_negative'
    assert not by_id['oi:a3'].positive_for
    assert 'oi:a4' not in by_id
    # a whiteboard photo is not a negative of this question
    assert 'oi:a5' not in by_id
    # RICO is numbers only
    assert {r.restriction for r in rows if r.set == 'rico'} == {'numbers_only'}
    # judged truth: the screenshot is a positive, the document is dropped, the ordinary photos are negatives
    assert by_id['oi:t9'].positive_for == {'screenshot'}
    assert 'oi:t8' not in by_id
    assert by_id['oi:t7'].role == 'judged_ordinary'
    assert by_id['oi:t7'].restriction == 'stack_library'
    assert by_id['coco:truth:000000000001.jpg'].restriction == 'stack_library'
    # the COCO sample is seeded, the right size and keeps off the stack-window names
    coco = [r for r in rows if r.set == 'coco']
    assert len(coco) == 4
    assert {r.restriction for r in coco} == {'fit'}
    assert all(not r.id.endswith('000000000001.jpg') for r in coco)
    # one row per id
    assert len(by_id) == len(rows)


def test_counts_for_the_dry_run(tmp_path: Path):
    p = _manifest(tmp_path)
    rows = fit.assemble_screenshot(
        oi_pin=p['oi'],
        oi_dir=tmp_path,
        rico_pin=p['rico'],
        rico_dir=tmp_path,
        judged_truth=p['truth'],
        truth_oi_dir=tmp_path,
        truth_coco_dir=tmp_path,
        verdicts=p['verdicts'],
        coco_dir=p['coco'],
        coco_n=4,
        seed=7,
    )
    counts = fit.count_rows(rows, 'screenshot', seed=1)
    assert counts['rows'] == len(rows)
    assert counts['positives'] == 5
    assert counts['tune']['restricted'] == 0
    assert counts['held']['restricted'] >= 5


# ------------------------------------------------------------------ the replay arithmetic


def test_replay_counts_what_an_arm_keeps_out_that_today_keeps_in():
    from scripts.research.utility_probe import replay

    today = np.array([True, False, False, False, False])
    hit = {
        'today': today.copy(),
        'probe': np.array([True, True, True, False, False]),
    }
    ids = ['a', 'b', 'c', 'd', 'e']
    counts = replay.replay_counts(hit, today, ids, {'b': 'ordinary', 'c': 'utility'})
    assert counts['kept_in_today'] == 4
    assert counts['today']['newly_kept_out'] == 0
    probe = counts['probe']
    assert probe['newly_kept_out'] == 2
    assert probe['newly_kept_in'] == 0
    assert probe['ordinary_among_new'] == 1
    assert probe['judged'] == 2
    assert probe['false_keep_out_of_kept_in']['n'] == 4


def test_replay_arm_with_no_cut_keeps_nothing_out():
    from scripts.research.utility_probe import replay

    vec = np.eye(3)[:2]
    phrases = {'shipped': np.eye(3)[:1], 'added': np.eye(3)[1:2]}
    weights = {'coef': np.array([1.0, 0.0, 0.0]), 'intercept': 0.0}
    cuts = {'today': None, 'phrases': 0.5, 'phrases_plus': 0.5, 'probe': 0.5}
    out = replay.arm_decisions(vec, phrases, weights, cuts)
    assert out['today'].tolist() == [False, False]
    assert out['phrases'].tolist() == [True, False]
    assert out['phrases_plus'].tolist() == [True, True]
    assert out['probe'].tolist() == [True, False]


# ------------------------------------------------------------------ the command line


def test_the_fit_command_floor_defaults_to_300_and_is_settable():
    parse = fit.build_parser().parse_args
    base = ['fit', '--rows', 'r.json', '--vectors-dir', 'v', '--out-dir', 'o']
    assert parse(base).min_positives == fit.MIN_POSITIVES == 300
    assert parse([*base, '--min-positives', '50']).min_positives == 50


def test_the_fit_command_hands_its_floor_to_run_kind(tmp_path: Path, monkeypatch):
    floors: list[int] = []

    def stub(rows, kind, vectors, phrases, **kwargs):
        floors.append(kwargs['min_positives'])
        return fit.KindResult({}, fit.Probe(np.zeros(2), 0.0, 1.0, np.zeros(2)))

    monkeypatch.setattr(fit, 'run_kind', stub)
    fit.write_rows(tmp_path / 'rows.json', _rows())
    for model in fit.MODELS:
        np.savez(
            fit.vector_path(tmp_path, model.key),
            ids=np.array(['p0']),
            vectors=np.zeros((1, 2), np.float32),
        )
        np.savez(
            fit.phrase_path(tmp_path, model.key, 'screenshot'),
            shipped=np.zeros((1, 2), np.float32),
            added=np.zeros((0, 2), np.float32),
        )
    args = ['fit', '--rows', str(tmp_path / 'rows.json'), '--vectors-dir', str(tmp_path)]
    args += ['--out-dir', str(tmp_path / 'out')]
    assert fit.main(args) == 0
    assert fit.main([*args, '--min-positives', '50']) == 0
    assert floors == [300, 300, 50, 50]  # one call per encoder


def test_the_default_path_helper_is_public_and_reads_the_pins():
    assert fit.default_path('oi_pin').name == 'utility_kinds_openimages.json'
    assert fit.default_path('rico_pin').name == 'utility_kinds_rico.json'


def test_the_union_of_meanings_is_every_shipped_phrase_once_in_order():
    union = fit.union_phrases(['document', 'screenshot', 'whiteboard', 'receipt'])
    expect = [
        p
        for m in ('document', 'screenshot', 'whiteboard', 'receipt')
        for p in fit.shipped_meaning(m)['phrases']
    ]
    assert union == list(dict.fromkeys(expect))
    assert len(union) > len(fit.shipped_meaning('screenshot')['phrases'])


def test_phrases_with_meanings_writes_the_union_as_shipped_per_encoder(tmp_path: Path, monkeypatch):
    encoded: list[list[str]] = []

    def stub(model_key, phrases, device):
        encoded.append(list(phrases))
        return np.ones((len(phrases), 2), np.float32)

    monkeypatch.setattr(fit, 'encode_phrases', stub)
    args = fit.build_parser().parse_args(
        ['phrases', '--meanings', 'document,receipt', '--out-dir', str(tmp_path)]
    )
    assert args.func(args) == 0
    union = fit.union_phrases(['document', 'receipt'])
    assert encoded == [union] * len(fit.MODELS)
    for model in fit.MODELS:
        with np.load(fit.phrase_path(tmp_path, model.key, fit.UNION_LABEL)) as f:
            assert list(f.files) == ['shipped']
            assert f['shipped'].shape == (len(union), 2)


def test_excluded_not_screenshot_photos_leave_the_pin_positives_only(tmp_path: Path):
    p = _manifest(tmp_path)
    excluded = tmp_path / 'excluded.json'
    excluded.write_text(json.dumps(['a1', 'a2']))
    rows = fit.assemble_screenshot(
        oi_pin=p['oi'], oi_dir=tmp_path, rico_pin=p['rico'], rico_dir=tmp_path,
        judged_truth=p['truth'], truth_oi_dir=tmp_path, truth_coco_dir=tmp_path,
        verdicts=p['verdicts'], excluded=excluded, coco_dir=p['coco'], coco_n=4, seed=7,
    )  # fmt: skip
    by_id = {r.id: r for r in rows}
    assert 'oi:a1' not in by_id
    # a2 is also human-judged truth: the truth keeps it
    assert by_id['oi:a2'].positive_for == {'screenshot'}
    assert by_id['oi:a2'].set == 'truth'
