"""Run RQ7 plumbing (scripts/research/event_meanings): per-event counting, the uploader split, the floor
baseline, the sweep against the product's ``group_matches``, the truth pools and the judge merge.

Synthetic vectors prove the plumbing only; no quality claim rests on them.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from scripts.research.event_meanings import judge_sheets, score_groups as sg, vectors as ev
from src.domain.meanings import group_matches, matches, score_photos
from src.domain.search_floor import FLOORS, phrase_floor


if TYPE_CHECKING:
    from pathlib import Path

PE = 'pe_core_l14_336@1'
MOBILE = 'mobileclip2_s2@2'
DIM = 8


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return (v / np.linalg.norm(v, axis=-1, keepdims=True)).astype(np.float32)


def _axis(i: int) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[i] = 1.0
    return v


def _photos(n: int, towards: int, mix: float, seed: int = 0) -> np.ndarray:
    """``n`` unit vectors that point to axis ``towards`` with weight ``mix`` and noise otherwise."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(n, DIM)).astype(np.float32)
    noise[:, towards] = 0
    return _unit(mix * _axis(towards) + (1 - mix) * _unit(noise))


def _event(gid: str, kind: str, uploader: str, vectors: np.ndarray) -> sg.Event:
    return sg.Event(gid, kind, uploader, vectors)


def _group(kind: str, uploader: str, day: str, n: int = 6) -> ev.Group:
    gid = ev.group_id(kind, uploader, day)
    return ev.Group(gid, kind, uploader, day, tuple(f'{gid}_{i}.jpg' for i in range(n)))


PHRASES = _axis(0)[None, :]


# ------------------------------------------------------------------ the unit is the event


def test_event_of_ten_photos_counts_once_in_precision() -> None:
    big = _event('big', 'party', 'u1', _photos(10, 0, 0.95))
    wrong = _event('wrong', 'dinner', 'u2', _photos(6, 0, 0.95, seed=1))
    quiet = _event('quiet', 'dinner', 'u3', _photos(6, 3, 0.95, seed=2))
    pool = {'big': True, 'wrong': False, 'quiet': False}
    counts = sg.count_events(
        [big, wrong, quiet], pool, PHRASES, None, photo=0.5, group=0.5, min_share=0.5
    )
    assert (counts.tp, counts.fp, counts.fn, counts.tn) == (1, 1, 0, 1)
    block = sg.block(counts)
    assert block['precision']['k'] == 1
    assert block['precision']['n'] == 2  # two events matched, however many photos they hold
    assert block['recall']['n'] == 1


def test_a_missed_positive_event_is_a_false_negative() -> None:
    hit = _event('a', 'party', 'u1', _photos(6, 0, 0.95))
    miss = _event('b', 'party', 'u2', _photos(6, 4, 0.95, seed=3))
    counts = sg.count_events(
        [hit, miss], {'a': True, 'b': True}, PHRASES, None, photo=0.5, group=0.5, min_share=0.5
    )
    assert (counts.tp, counts.fn) == (1, 1)
    assert sg.block(counts)['recall']['rate'] == 0.5


# ------------------------------------------------------------------ the split


def test_two_groups_of_one_uploader_fall_in_the_same_half() -> None:
    groups = []
    for u in range(40):
        groups.append(_group('party', f'up{u}', '2020-01-01'))
        groups.append(_group('party', f'up{u}', '2021-02-02'))
        groups.append(_group('dinner', f'up{u}', '2022-03-03'))
    for seed in (1, 2, 3):
        tune, held = sg.split_by_uploader(groups, seed)
        assert not set(tune) & set(held)
        assert set(tune) | set(held) == {g.id for g in groups}
        for u in range(40):
            ids = {g.id for g in groups if g.uploader == f'up{u}'}
            assert ids <= set(tune) or ids <= set(held)
        assert tune
        assert held


def test_the_split_is_seeded_and_reproducible() -> None:
    groups = [_group('party', f'up{u}', '2020-01-01') for u in range(30)]
    assert sg.split_by_uploader(groups, 7) == sg.split_by_uploader(groups, 7)
    assert sg.split_by_uploader(groups, 7) != sg.split_by_uploader(groups, 8)


# ------------------------------------------------------------------ the floor baseline


def test_a_meaning_with_no_entry_is_scored_at_the_phrase_floor() -> None:
    for model in (PE, MOBILE):
        limits = sg.today_limits({}, model)
        assert limits is not None
        assert (limits.photo, limits.group) == (FLOORS[model].phrase, FLOORS[model].phrase)
        assert limits.source == 'phrase_floor'
        assert sg.floor_limits(model) == limits


def test_a_meaning_with_an_entry_for_one_model_only_floors_the_other() -> None:
    thresholds = {PE: {'photo': 0.2, 'group': 0.21}}
    own = sg.today_limits(thresholds, PE)
    assert own is not None
    assert (own.photo, own.group, own.source) == (0.2, 0.21, 'measured')
    other = sg.today_limits(thresholds, MOBILE)
    assert other is not None
    assert other.photo == phrase_floor(MOBILE)


# ------------------------------------------------------------------ the sweep is the product's rule


def test_the_match_equals_group_matches_on_a_hand_made_event() -> None:
    vectors = np.stack([_axis(0), _axis(0), _unit(_axis(0) + _axis(1)), _axis(2)])
    contrast = _axis(1)[None, :]
    # photo scores 1, 1, 0.707, 0; the contrast beats the third? (0.707 vs 0.707 is a tie: not strictly above)
    alone = matches(score_photos(vectors, PHRASES, contrast), 0.5)
    direct = group_matches(vectors, PHRASES, alone, group_threshold=0.4, min_share=0.5)
    via = sg.event_match(vectors, PHRASES, contrast, photo=0.5, group=0.4, min_share=0.5)
    assert via == direct
    assert via.share == 0.5  # the tie with the contrast does not count; two of four match alone
    assert via.matched is True


def test_the_ceiling_decides_exactly_where_group_matches_flips() -> None:
    rng = np.random.default_rng(11)
    for trial in range(60):
        n = int(rng.integers(5, 13))
        vectors = _unit(rng.normal(size=(n, DIM)) + 0.8 * _axis(0))
        contrast = _unit(rng.normal(size=(2, DIM))) if trial % 2 else None
        min_share = float(rng.choice([0.25, 0.5, 0.6, 1.0]))
        ceiling = sg.match_ceiling(vectors, PHRASES, contrast, min_share)
        if not np.isfinite(ceiling):
            for t in (-0.5, 0.0, 0.3):
                assert not sg.event_match(
                    vectors, PHRASES, contrast, photo=t, group=t, min_share=min_share
                ).matched
            continue
        at = sg.event_match(
            vectors, PHRASES, contrast, photo=ceiling, group=ceiling, min_share=min_share
        )
        above = float(np.nextafter(np.float32(ceiling), np.float32(np.inf)))
        over = sg.event_match(
            vectors, PHRASES, contrast, photo=above, group=above, min_share=min_share
        )
        assert at.matched
        assert not over.matched
        below = float(np.nextafter(np.float32(ceiling), np.float32(-np.inf)))
        assert sg.event_match(
            vectors, PHRASES, contrast, photo=below, group=below, min_share=min_share
        ).matched


def test_fit_takes_the_lowest_cut_that_holds_the_precision() -> None:
    ceilings = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
    truth = [True, True, True, False, True, False]
    # at 0.7: 3/3; at 0.6: 3/4 = 0.75; at 0.5: 4/5 = 0.8; at 0.4: 4/6
    assert sg.fit_group_threshold(ceilings, truth) == 0.7
    assert sg.fit_group_threshold([0.9, 0.8], [False, False]) is None
    assert sg.fit_group_threshold([float('-inf')], [True]) is None


# ------------------------------------------------------------------ the truth pools and the decision


def _truth() -> dict[str, ev.Group | sg.Verdict]:
    return {}


def test_pool_leaves_out_unsettled_and_other_kind_rejections() -> None:
    groups = [
        _group('party', 'a', '2020-01-01'),
        _group('party', 'b', '2020-01-02'),
        _group('dinner', 'c', '2020-01-03'),
        _group('dinner', 'd', '2020-01-04'),
        _group('picnic', 'e', '2020-01-05'),
    ]
    truth = {
        groups[0].id: sg.Verdict('confirmed', None),
        groups[1].id: sg.Verdict('rejected', 'dinner'),
        groups[2].id: sg.Verdict('confirmed', None),
        groups[3].id: sg.Verdict('unsettled', None),
        groups[4].id: sg.Verdict('rejected', None),
    }
    pool = sg.pool_for('party', groups, truth)
    assert pool == {groups[0].id: True, groups[1].id: False, groups[2].id: False}


def test_decision_needs_precision_and_enough_held_out_positives() -> None:
    good = sg.block(sg.Counts(tp=19, fp=1, fn=5, tn=10))
    assert sg.decide(good, held_positives=24, kind_groups=60) == 'adopted'
    assert sg.decide(good, held_positives=19, kind_groups=60) == 'floor_kept'
    weak = sg.block(sg.Counts(tp=8, fp=2, fn=5, tn=10))
    assert sg.decide(weak, held_positives=30, kind_groups=60) == 'floor_kept'
    assert sg.decide(good, held_positives=30, kind_groups=35) == 'parked'
    assert sg.decide(None, held_positives=30, kind_groups=60) == 'floor_kept'


def test_switch_off_candidates_are_floors_under_half_precision() -> None:
    low = sg.block(sg.Counts(tp=1, fp=3, fn=0, tn=0))
    high = sg.block(sg.Counts(tp=3, fp=1, fn=0, tn=0))
    none = sg.block(sg.Counts(tp=0, fp=0, fn=2, tn=2))
    assert sg.floor_is_poor(low)
    assert not sg.floor_is_poor(high)
    assert not sg.floor_is_poor(none)


def test_measure_meaning_end_to_end_on_separable_events() -> None:
    events, pool = [], {}
    for i in range(100):
        pos = i % 2 == 0
        vec = _photos(8, 0 if pos else 5, 0.9, seed=i)
        events.append(_event(f'e{i}', 'party', f'u{i}', vec))
        pool[f'e{i}'] = pos
    tune = [e for e in events if int(e.id[1:]) < 50]
    held = [e for e in events if int(e.id[1:]) >= 50]
    result = sg.measure_meaning(
        'party', PHRASES, None, 0.5, tune, held, pool, thresholds={}, model=PE, kind_groups=60
    )
    assert result['status'] == 'adopted'
    assert result['fitted']['held']['precision']['rate'] == 1.0
    assert result['floor']['held']['recall']['rate'] == 1.0
    assert result['held_positives'] == 25


# ------------------------------------------------------------------ the groups file


def test_group_ids_are_stable_and_distinct() -> None:
    a = ev.group_id('party', 'x', '2020-01-01')
    assert a == ev.group_id('party', 'x', '2020-01-01')
    assert a != ev.group_id('party', 'x', '2020-01-02')
    assert a != ev.group_id('dinner', 'x', '2020-01-01')


def test_groups_from_pin_and_roundtrip(tmp_path: Path) -> None:
    pin = {
        'kinds': {
            'party': {
                'groups': [
                    {
                        'day': '2020-01-01',
                        'uploader': 'x',
                        'files': [{'file': 'a.jpg'}, {'file': 'b.jpg'}],
                    }
                ]
            }
        }
    }
    groups = ev.groups_from_pin(pin)
    assert [g.files for g in groups] == [('a.jpg', 'b.jpg')]
    path = tmp_path / 'groups.json'
    ev.write_groups(path, groups)
    assert ev.read_groups(path) == groups
    (tmp_path / 'a.jpg').write_bytes(b'x')
    assert ev.missing_files(groups, tmp_path) == ['b.jpg']
    assert ev.photo_names(groups) == ['a.jpg', 'b.jpg']


def test_vector_check_flags_a_photo_that_differs() -> None:
    a = _unit(np.eye(DIM, dtype=np.float32)[:3] + 0.01)
    stored = {'p0': a[0], 'p1': a[1], 'p2': a[2], 'only_stored': a[0]}
    research = {'p0': a[0], 'p1': a[1], 'p2': _unit(_axis(7))}
    report = ev.compare_vectors(research, stored)
    assert report['shared'] == 3
    assert report['failures'] == ['p2']
    assert report['ok'] is False
    assert ev.compare_vectors({'p0': a[0]}, {'p0': a[0]})['ok'] is True
    assert (
        ev.compare_vectors({'x': a[0]}, {'y': a[0]})['ok'] is False
    )  # nothing shared proves nothing


# ------------------------------------------------------------------ judge sheets and their merge


def _verdicts(rows: dict[str, tuple[str, str]]) -> list[dict[str, str]]:
    return [{'sheet': s, 'is_kind': v[0], 'named_kind': v[1]} for s, v in rows.items()]


def test_merge_agrees_rejects_and_leaves_disagreements_to_the_coordinator() -> None:
    key = {'s1': 'g1', 's2': 'g2', 's3': 'g3', 's4': 'g4'}
    kinds = {'g1': 'party', 'g2': 'party', 'g3': 'dinner', 'g4': 'dinner'}
    a = _verdicts(
        {
            's1': ('yes', 'party'),
            's2': ('no', 'dinner'),
            's3': ('yes', 'dinner'),
            's4': ('unsure', 'other'),
        }
    )
    b = _verdicts(
        {
            's1': ('yes', 'party'),
            's2': ('no', 'dinner'),
            's3': ('no', 'party'),
            's4': ('yes', 'dinner'),
        }
    )
    truth = judge_sheets.merge(key, kinds, a, b, settled={})
    assert truth['g1'] == {'kind': 'party', 'status': 'confirmed', 'named_kind': None}
    assert truth['g2'] == {'kind': 'party', 'status': 'rejected', 'named_kind': 'dinner'}
    assert truth['g3']['status'] == 'unsettled'
    assert truth['g4']['status'] == 'unsettled'
    settled = judge_sheets.merge(key, kinds, a, b, settled={'s3': 'yes', 's4': 'no'})
    assert settled['g3']['status'] == 'confirmed'
    assert settled['g4']['status'] == 'rejected'


def test_merge_refuses_a_sheet_a_judge_did_not_answer() -> None:
    with pytest.raises(judge_sheets.MissingVerdictError):
        judge_sheets.merge(
            {'s1': 'g1'}, {'g1': 'party'}, _verdicts({'s1': ('yes', 'party')}), [], settled={}
        )


def test_sheet_ids_do_not_leak_the_group_or_the_kind() -> None:
    g = _group('party', 'x', '2020-01-01')
    sid = judge_sheets.sheet_id(g.id)
    assert sid == judge_sheets.sheet_id(g.id)
    assert g.id not in sid
    assert 'party' not in sid


def test_prompt_names_the_kind_and_asks_for_the_schema() -> None:
    text = judge_sheets.prompt('s1', 'christmas', 6)
    assert 'christmas' in text
    assert '"is_kind"' in text
    assert 's1' in text
    assert 'party' in text  # the list of kinds to name


# ------------------------------------------------------------------ the report and the table


def test_part_p_decision_reads_the_tool_report() -> None:
    held = {
        'n_positive': 25,
        'precision': {'k': 24, 'n': 25, 'rate': 0.96, 'low95': 0.8, 'high95': 0.99},
    }
    entry: dict[str, Any] = {
        'tuning': {'threshold': 0.2},
        'heldout_at_tuning_threshold': {**held, 'threshold': 0.2},
    }
    row = sg.part_p_row(entry)
    assert row['status'] == 'adopted'
    assert row['threshold'] == 0.2
    entry['heldout_at_tuning_threshold']['n_positive'] = 19
    assert sg.part_p_row(entry)['status'] == 'floor_kept'
    entry['tuning']['threshold'] = None
    assert sg.part_p_row(entry)['status'] == 'floor_kept'


def test_pec_is_pending_without_data() -> None:
    report = sg.pec_report(None, {}, {})
    assert report['status'] == 'pending'
    assert 'licence' in report['reason']


def test_dry_run_counts_the_pin(tmp_path: Path) -> None:
    pin = {
        'kinds': {
            'party': {
                'groups': [
                    {
                        'day': '2020-01-01',
                        'uploader': 'x',
                        'files': [{'file': 'a.jpg'}, {'file': 'b.jpg'}],
                    },
                    {'day': '2020-01-02', 'uploader': 'y', 'files': [{'file': 'c.jpg'}]},
                ]
            }
        }
    }
    (tmp_path / 'a.jpg').write_bytes(b'x')
    groups = ev.groups_from_pin(pin)
    counts = sg.dry_run_counts(groups, tmp_path, seed=1)
    assert counts['groups'] == 2
    assert counts['photos'] == 3
    assert counts['missing_files'] == 2
    assert counts['by_kind']['party']['groups'] == 2
    assert counts['by_kind']['party']['parked'] is True
    json.dumps(counts)


def _tool_entry(threshold: float | None, positives: int, k: int, n: int) -> dict[str, Any]:
    held = {
        'n_positive': positives,
        'precision': {'k': k, 'n': n, 'rate': k / n, 'low95': 0.0, 'high95': 1.0},
        'recall': {'k': k, 'n': positives, 'rate': k / positives, 'low95': 0.0, 'high95': 1.0},
        'negatives_at_or_above': {'k': 1, 'n': 100, 'rate': 0.01, 'low95': 0.0, 'high95': 0.05},
    }
    return {'tuning': {'threshold': threshold}, 'heldout_at_tuning_threshold': held}


def test_part_p_rows_read_both_tool_reports() -> None:
    meaning_report = {
        'schema': 'meaning-eval/1',
        'variants': {'now': {'sunset': _tool_entry(0.21, 30, 28, 30)}},
    }
    assert sg.part_p_rows(meaning_report)['sunset']['status'] == 'adopted'
    utility_report = {
        'schema': 'utility-eval/1',
        'variants': [
            {
                'name': 'now',
                'meanings': {'receipt': _tool_entry(0.25, 12, 11, 12)},
                'union': {
                    'keep_out': {
                        **_tool_entry(0.17, 50, 49, 50),
                        'target_recall': 0.98,
                    }
                },
            }
        ],
    }
    rows = sg.part_p_rows(utility_report)
    assert (
        rows['receipt']['status'] == 'floor_kept'
    )  # 12 held-out positives, under the registered 20
    assert rows['_keep_out']['status'] == 'fitted'
    assert rows['_keep_out']['threshold'] == 0.17


def test_table_cells_say_adopted_floor_kept_or_parked() -> None:
    floor = {'held': sg.block(sg.Counts(tp=1, fp=3, fn=0, tn=0))}
    base = {'floor': floor, 'floor_poor': True, 'fitted': None, 'fitted_threshold': None}
    assert sg.cell({**base, 'status': 'floor_kept'}).endswith('[under 0.50]')
    assert sg.cell({**base, 'status': 'parked'}).startswith('parked')
    good = {'held': sg.block(sg.Counts(tp=9, fp=1, fn=0, tn=0))}
    adopted = {**base, 'status': 'adopted', 'fitted_threshold': 0.2345, 'fitted': good}
    assert sg.cell(adopted).startswith('0.2345')
