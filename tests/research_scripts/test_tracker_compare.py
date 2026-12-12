"""Scorer of scripts/research/video/tracker_compare.py: TrackEval scores, ignore regions, bootstrap, adoption."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from scripts.research.video import mot_sets as ms, tracker_compare as tc


def _box(frame: int, track: int, left: float = 10.0, cls: str = 'car') -> ms.Row:
    return ms.Row(frame, track, left, 10.0, 20.0, 20.0, cls)


def _toy(ignore: tuple[ms.Region, ...] = ()) -> list[ms.Sequence]:
    a = ms.Sequence(
        'A',
        4,
        100,
        100,
        tuple(_box(f, t, 10.0 + 40 * t) for f in range(1, 5) for t in (0, 1)),
        ignore,
    )
    b = ms.Sequence('B', 4, 100, 100, tuple(_box(f, 1) for f in range(1, 5)), ())
    return [a, b]


def _perfect(seqs: list[ms.Sequence]) -> dict[str, list[ms.Row]]:
    return {s.name: list(s.truth) for s in seqs}


def test_perfect_tracking_scores_one_and_a_split_track_has_known_hota_and_idf1() -> None:
    seqs = _toy()
    hyp = _perfect(seqs)
    hyp['B'] = [
        _box(f, 1 if f <= 2 else 2) for f in range(1, 5)
    ]  # one ground truth track cut in two ids
    got = tc.score_group(seqs, hyp, frozenset({'car'}))
    assert got['A']['HOTA'] == pytest.approx(1.0)
    assert got['A']['IDF1'] == pytest.approx(1.0)
    # B: DetA = 1, AssA = 2 / 4 per true positive, so HOTA = sqrt(0.5); IDF1 = 2 * 2 / (4 + 4); one switch.
    assert got['B']['HOTA'] == pytest.approx(math.sqrt(0.5))
    assert got['B']['IDF1'] == pytest.approx(0.5)
    assert got['B']['IDSW'] == 1


def test_an_ignore_region_removes_a_hypothesis_box_from_the_false_positives() -> None:
    region = ms.Region(ms.ALL_FRAMES, 150.0, 0.0, 40.0, 40.0)
    scores = {}
    for name, regions in (('open', ()), ('ignored', (region,))):
        seqs = _toy(regions)
        hyp = _perfect(seqs)
        hyp['A'] = [
            *hyp['A'],
            *(_box(f, 9, 160.0) for f in range(1, 5)),
        ]  # extra boxes inside the region
        scores[name] = tc.score_group(seqs, hyp, frozenset({'car'}))['A']['IDF1']
    assert scores['open'] < 0.9
    assert scores['ignored'] == pytest.approx(1.0)


def test_class_groups_filter_both_sides_and_a_classless_row_is_refused() -> None:
    seqs = _toy()
    hyp = _perfect(seqs)
    hyp['A'] = [*hyp['A'], *(_box(f, 9, 60.0, 'person') for f in range(1, 5))]
    assert tc.score_group(seqs, hyp, frozenset({'car'}))['A']['IDF1'] == pytest.approx(1.0)
    hyp['A'] = [_box(1, 1, cls='')]
    with pytest.raises(ValueError, match='class name'):
        tc.score_group(seqs, hyp, frozenset({'car'}))


def test_a_hypothesis_frame_beyond_the_sequence_is_refused() -> None:
    seqs = _toy()
    hyp = _perfect(seqs)
    hyp['B'] = [_box(99, 1)]
    with pytest.raises(ValueError, match='beyond the sequence'):
        tc.score_group(seqs, hyp, frozenset({'car'}))


def test_bootstrap_interval_on_identical_arms_contains_zero_and_is_seeded() -> None:
    values = [0.2, 0.9, 0.5, 0.7, 0.4]
    mean, lo, hi = tc.paired_bootstrap(values, values)
    assert (mean, lo, hi) == (0.0, 0.0, 0.0)
    shifted = [v + d for v, d in zip(values, [0.1, -0.1, 0.2, -0.2, 0.0], strict=True)]
    first = tc.paired_bootstrap(shifted, values)
    assert first == tc.paired_bootstrap(shifted, values)
    assert first[1] <= first[0] <= first[2]


def test_bootstrap_flags_a_consistent_gain_and_flips_lower_is_better_measures() -> None:
    base = [0.5, 0.6, 0.55, 0.52]
    better = [v + 0.1 for v in base]
    _, lo, hi = tc.paired_bootstrap(better, base)
    assert tc.side('IDF1', lo, hi) == 'better'
    assert tc.side('IDSW', lo, hi) == 'worse'
    assert tc.side('IDF1', -0.1, 0.1) == 'tie'


def test_adoption_needs_no_worse_row_and_one_better_identity_row() -> None:
    rows = {'IDF1': {'side': 'better'}, 'HOTA': {'side': 'tie'}}
    assert tc.adoption(rows, ['IDF1', 'HOTA'])
    assert not tc.adoption({**rows, 'HOTA': {'side': 'worse'}}, ['IDF1', 'HOTA'])
    assert not tc.adoption({'IDF1': {'side': 'tie'}, 'HOTA': {'side': 'better'}}, ['IDF1', 'HOTA'])


def test_registration_is_valid_and_has_with_and_without_reid_arms_and_an_external_arm() -> None:
    reg = tc.load_registration(Path(tc.__file__).with_name('tracker_arms.json'))
    by_id = {a.id: a for a in reg.arms}
    assert reg.baseline == 'A0'
    assert (reg.resamples, reg.seed) == (10_000, 14)
    assert by_id['A3'].reid
    assert not by_id['A3n'].reid
    assert by_id['D1'].where == 'external'


def test_registration_with_a_bad_baseline_or_repeated_id_is_refused(tmp_path: Path) -> None:
    base = {'bootstrap': {'resamples': 1, 'seed': 1}, 'class_groups': {}, 'sets': {}}
    arm = {'id': 'A0', 'where': 'host'}
    bad = tmp_path / 'r.json'
    bad.write_text(json.dumps({**base, 'baseline': 'Z', 'arms': [arm]}))
    with pytest.raises(ValueError, match='baseline'):
        tc.load_registration(bad)
    bad.write_text(json.dumps({**base, 'baseline': 'A0', 'arms': [arm, arm]}))
    with pytest.raises(ValueError, match='repeat'):
        tc.load_registration(bad)


def test_end_to_end_run_compares_an_arm_with_the_baseline(tmp_path: Path) -> None:
    seqs = _toy()
    for s in seqs:
        ms.write_sequence(s, tmp_path / 'truth')
    dirs = {}
    for arm, split in (('A0', True), ('A6', False)):
        d = tmp_path / arm
        d.mkdir()
        for s in seqs:
            rows = list(s.truth)
            if s.name == 'B' and split:
                rows = [_box(r.frame, 1 if r.frame <= 2 else 2) for r in rows]
            (d / f'{s.name}.txt').write_text(
                ''.join(
                    f'{r.frame},{r.track},{r.left},{r.top},{r.width},{r.height},1,{r.cls}\n'
                    for r in rows
                ),
            )
        dirs[arm] = d
    reg = tc.load_registration(Path(tc.__file__).with_name('tracker_arms.json'))
    reg.sets['S-vehicle']['groups'] = ['vehicle']
    out = tc.run(reg, 'S-vehicle', tmp_path / 'truth', dirs)
    diff = out['groups']['vehicle']['against_baseline']['A6']['IDF1']
    assert diff['diff'] > 0
    assert diff['sequences'] == 2


def test_cost_table_renders_arms_and_targets(tmp_path: Path) -> None:
    f = tmp_path / 'c.json'
    f.write_text(
        json.dumps(
            [
                {'arm': 'A6', 'live_targets': 10, 'host_us_per_frame': 5.0},
                {'arm': 'A6', 'live_targets': 50, 'host_us_per_frame': 20.25},
            ]
        )
    )
    text = tc.cost_table(f)
    assert '| A6 | 5.0 | 20.2 |' in text


def test_a_private_arm_output_inside_the_tracked_tree_is_refused(tmp_path: Path) -> None:
    root = tc._repo_root()
    with pytest.raises(ValueError, match='private'):
        tc.refuse_tracked_output(root / 'docs' / 'x.json')
    tc.refuse_tracked_output(tmp_path / 'x.json')


def _registration_doc(arms: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'bootstrap': {'resamples': 1, 'seed': 1},
        'class_groups': {},
        'sets': {},
        'baseline': 'A0',
        'arms': arms,
    }


def test_a_reid_arm_without_its_twin_is_refused(tmp_path: Path) -> None:
    f = tmp_path / 'r.json'
    base = {'id': 'A0', 'where': 'host'}
    f.write_text(
        json.dumps(
            _registration_doc([base, {'id': 'A3', 'where': 'host', 'reid': {'person': 'E1'}}])
        )
    )
    with pytest.raises(ValueError, match='twin'):
        tc.load_registration(f)
    twinned = {'id': 'A3', 'where': 'host', 'reid': {'person': 'E1'}, 'twin': 'A9'}
    f.write_text(json.dumps(_registration_doc([base, twinned])))
    with pytest.raises(ValueError, match='twin'):
        tc.load_registration(f)  # the twin is not a registered arm
    f.write_text(json.dumps(_registration_doc([base, {**twinned, 'twin': 'A0'}])))
    assert tc.load_registration(f).arms[1].twin == 'A0'


def test_the_committed_registration_pairs_every_reid_arm_and_holds_no_private_result() -> None:
    reg = tc.load_registration(Path(tc.__file__).with_name('tracker_arms.json'))
    by_id = {a.id: a for a in reg.arms}
    assert {'person', 'vehicle', 'long_vehicle', 'face'} <= set(reg.groups)
    assert by_id['A3'].twin == 'A3n'
    assert by_id['D1'].private
    for arm in json.loads(Path(tc.__file__).with_name('tracker_arms.json').read_text())['arms']:
        if arm.get('private'):
            assert set(arm) <= {'id', 'where', 'profile', 'private', 'against'}


def test_speed_against_accuracy_table_joins_identity_rows_with_encoder_time(tmp_path: Path) -> None:
    f = tmp_path / 'ms.json'
    f.write_text(
        json.dumps(
            [{'encoder': 'E1', 'batch': 32, 'ms': 40.0}, {'encoder': 'E5', 'batch': 32, 'ms': 12.5}]
        )
    )
    text = tc.speed_accuracy_table(
        {'E1': {'IDF1': 0.8, 'AssA': 0.7}, 'E5': {'IDF1': 0.79, 'AssA': 0.69}}, f, batch=32
    )
    assert '| E1 | 0.800 | 0.700 | 40.0 |' in text
    assert '| E5 | 0.790 | 0.690 | 12.5 |' in text
    with pytest.raises(ValueError, match='E1'):
        tc.speed_accuracy_table({'E1': {'IDF1': 0.8, 'AssA': 0.7}}, f, batch=8)
