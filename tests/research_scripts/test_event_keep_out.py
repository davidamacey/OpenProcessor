"""Run RQ11 plumbing (scripts/research/event_keep_out): the variants, the cost metric, the bar, the rule sets.

Small hand-made tables; no database. They prove the arithmetic and the rules, never a quality claim.
"""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

import pytest
from scipy.stats import beta

from scripts.bench import exclusion_truth as et
from scripts.bench._eval_stats import clopper_pearson, wilson
from scripts.bench.library_eval_memories import MIN_MEMORY_PHOTOS
from scripts.research.event_keep_out import measure as m, rules


_PIN = Path(__file__).resolve().parents[2] / 'scripts/datasets/manifests/commons_leak.json'


def _id(n: int) -> str:
    return uuid.UUID(int=n).hex


def _photo(key, event, *, covered=False, eligible=True, un=0, gated=0) -> m.PhotoRow:
    return m.PhotoRow(key, _id(key), event, eligible, covered, un, gated)


def _event() -> list[m.PhotoRow]:
    return [
        _photo(1, 7, covered=True, eligible=False),  # A: the excluded person's face is assigned
        _photo(2, 7, un=1, gated=1),  # B: an unassigned face under the gate
        _photo(3, 7, un=1, gated=0),  # C: an unassigned face that passes the gate
        _photo(4, 7),  # D: faces all assigned to others, or none
        _photo(5, 8, un=1, gated=1),  # E: another event, no covered photo in it
        _photo(6, None, un=1, gated=1),  # F: no event
    ]


# ------------------------------------------------------------------ the predicate


def test_variant_a_keeps_out_an_unassigned_face_under_the_gate_in_an_event_that_holds_a_covered_photo():
    assert m.removed_by('a', _event()) == {2}


def test_variant_b_keeps_out_any_unassigned_face_in_such_an_event_and_nothing_elsewhere():
    assert m.removed_by('b', _event()) == {2, 3}


def test_no_variant_removes_nothing_and_an_unknown_variant_is_refused():
    assert m.removed_by('none', _event()) == set()
    with pytest.raises(ValueError, match='unknown variant'):
        m.removed_by('c', _event())


def test_a_covered_photo_is_never_in_the_removed_set_and_an_event_without_a_cover_is_untouched():
    rows = [_photo(1, 7, covered=True, un=1, gated=1), _photo(2, 8, un=2, gated=2)]
    assert m.removed_by('b', rows) == set()


# ------------------------------------------------------------------ the cost metric


def test_cost_counts_only_eligible_photos_and_gives_wilson_intervals():
    rows = [*_event(), *[_photo(10 + i, 9) for i in range(4)]]
    cost = m.cost_row(rows, m.removed_by('b', rows))
    # eligible: 2..6 and 10..13 = 9 photos; removed and eligible: 2 and 3
    assert (cost['of_eligible']['k'], cost['of_eligible']['n']) == (2, 9)
    assert (cost['of_eligible']['wilson_low'], cost['of_eligible']['wilson_high']) == wilson(2, 9)
    # in the one event that holds a covered photo: eligible 2, 3, 4
    assert (
        cost['of_eligible_in_holder_events']['k'],
        cost['of_eligible_in_holder_events']['n'],
    ) == (2, 3)
    assert cost['events_holding_excluded'] == 1
    assert cost['events_touched'] == 1


def test_a_removed_photo_that_is_not_eligible_costs_nothing():
    rows = [_photo(1, 7, covered=True), _photo(2, 7, eligible=False, un=1, gated=1), _photo(3, 7)]
    cost = m.cost_row(rows, m.removed_by('a', rows))
    assert cost['of_eligible']['k'] == 0


# ------------------------------------------------------------------ the owner's tolerance


def test_the_bound_for_3_of_400_is_the_kits_clopper_pearson_value():
    ours = m.judge(m.LEAK_EXCLUDED, 3, 400, 8)
    assert ours['upper95'] == clopper_pearson(3, 400)[1]
    assert ours['upper95'] == pytest.approx(float(beta.ppf(0.95, 4, 397)))
    assert ours['verdict'] == 'too_few'  # 400 placed photos are under MIN_MEMORY_PHOTOS


def test_leaks_today_reads_the_point_estimate_or_the_bound():
    assert m.leaks_today({'n': 1000, 'rate': 0.006, 'upper95': 0.009})
    assert m.leaks_today({'n': 1000, 'rate': 0.004, 'upper95': 0.011})
    assert not m.leaks_today({'n': 1000, 'rate': 0.0, 'upper95': 0.003})
    assert not m.leaks_today({'n': 0, 'rate': None, 'upper95': 1.0})


# ------------------------------------------------------------------ the leak row and the recall rows


def _library(
    n_placed: int, leaks: int, *, removable: int
) -> tuple[m.Library, dict[str, dict[str, str]]]:
    """One event with a covered photo; ``n_placed`` placements; ``leaks`` of them show 'X' and ``removable`` of
    those have an unassigned face under the gate (variant a takes them out)."""
    photos = [_photo(1, 1, covered=True, eligible=False)]
    truth: dict[str, dict[str, str]] = {}
    for i in range(n_placed):
        key = 100 + i
        leak = i < leaks
        photos.append(_photo(key, 1, un=1, gated=1) if leak and i < removable else _photo(key, 2))
        truth[_id(key)] = {'X': 'present_no_face'} if leak else {}
    return m.Library(tuple(photos), tuple((1, p.photo_key) for p in photos[1:])), truth


def test_the_leak_row_counts_placements_that_show_a_ruled_identity_after_the_variant():
    lib, truth = _library(MIN_MEMORY_PHOTOS + 100, leaks=12, removable=12)
    before = m.leak_row(lib, truth, ['X'], m.removed_by('none', lib.photos))
    after = m.leak_row(lib, truth, ['X'], m.removed_by('a', lib.photos))
    assert (before['k'], before['n'], before['verdict']) == (12, 600, 'fail')
    assert (after['k'], after['n'], after['verdict']) == (0, 588, 'pass')
    assert after['tolerance_ok']


def test_an_identity_that_is_not_ruled_is_not_a_leak_and_missing_truth_is_counted_not_scored():
    lib, truth = _library(10, leaks=4, removable=0)
    del truth[_id(100)]
    row = m.leak_row(lib, truth, ['Y'], set())
    assert row['k'] == 0
    assert row['unjudged_placements'] == 1


def test_recall_no_visible_face_is_reported_beside_the_leak_row():
    photos = (
        _photo(1, 1, covered=True),
        _photo(2, 1, covered=True),
        _photo(3, 1),
        _photo(4, 1),
        _photo(5, 1),
    )
    truth = {
        _id(1): {'X': 'face'},
        _id(2): {'X': 'present_no_face'},
        _id(3): {'X': 'present_no_face'},
        _id(4): {'Z': 'present_no_face'},  # another identity: not in the rule set
    }
    rows = m.recall_rows(m.Library(photos, ()), truth, ['X'])
    assert (rows['recall_face']['k'], rows['recall_face']['n']) == (1, 1)
    assert (rows['recall_no_visible_face']['k'], rows['recall_no_visible_face']['n']) == (1, 2)


# ------------------------------------------------------------------ the bar


def _cell(
    lib, rule_set, variant, *, seed=0, body_link=False, library='pe', n_leak=600, k=0, cost=0.0
):
    leak = m.judge(m.LEAK_EXCLUDED, k, n_leak, 8)
    leak['tolerance_ok'] = m.within_tolerance(leak)
    share = {'rate': cost}
    return m.Cell(library, rule_set, seed, body_link, variant, leak, {'of_eligible': share}, {})


def _all_cells(*, base_k=12, a_k=0, a_cost=0.01, realistic_k=0):
    cells = []
    for lib in ('pe', 'mobileclip'):
        cells.append(_cell(lib, 'leak', 'none', library=lib, k=base_k))
        for variant in ('a', 'b'):
            cells.append(_cell(lib, 'leak', variant, library=lib, k=a_k))
            cells.extend(
                _cell(lib, 'realistic', variant, library=lib, seed=seed, k=realistic_k, cost=a_cost)
                for seed in rules.SEEDS
            )
    return cells


def test_a_baseline_that_does_not_leak_is_not_measurable_and_nothing_is_adoptable():
    result = m.bar(_all_cells(base_k=0), ['pe', 'mobileclip'])
    assert result['outcome'] == 'not_measurable'
    assert not any(v['adoptable'] for v in result['variants'].values())


def test_a_leaking_baseline_with_effect_and_low_cost_is_adoptable():
    result = m.bar(_all_cells(), ['pe', 'mobileclip'])
    assert result['outcome'] == 'measurable'
    assert result['variants']['a']['adoptable']


def test_a_cost_over_two_percent_or_a_realistic_leak_over_tolerance_or_a_missed_effect_is_not_adoptable():
    libs = ['pe', 'mobileclip']
    assert not m.bar(_all_cells(a_cost=0.03), libs)['variants']['a']['adoptable']
    assert not m.bar(_all_cells(realistic_k=9), libs)['variants']['a']['adoptable']
    assert not m.bar(_all_cells(a_k=9), libs)['variants']['a']['adoptable']


def test_the_effect_must_hold_on_both_libraries():
    cells = [
        c
        for c in _all_cells()
        if not (c.library == 'mobileclip' and c.rule_set == 'leak' and c.variant == 'a')
    ]
    cells.append(_cell('x', 'leak', 'a', library='mobileclip', k=9))
    assert not m.bar(cells, ['pe', 'mobileclip'])['variants']['a']['adoptable']


# ------------------------------------------------------------------ rule sets and the leak plan


def test_realistic_rule_sets_are_deterministic_three_identities_per_seed():
    pool = [f'person {i}' for i in range(36)]
    first, again = rules.realistic_rule_sets(pool), rules.realistic_rule_sets(list(reversed(pool)))
    assert first == again
    assert [s.seed for s in first] == list(rules.SEEDS)
    assert all(len(s.identities) == 3 and set(s.identities) <= set(pool) for s in first)
    assert len({s.identities for s in first}) > 1
    with pytest.raises(ValueError, match='needs 3'):
        rules.realistic_rule_sets(['a', 'b'])


def test_mark_excluded_flags_exactly_the_ruled_identities():
    photos = [
        {'file': 'a', 'identity': 'X', 'excluded': False},
        {'file': 'b', 'identity': 'Y', 'excluded': True},
    ]
    marked = rules.mark_excluded(photos, rules.RuleSet('realistic', ('X',), 11))
    assert [p['excluded'] for p in marked] == [True, False]


def test_the_leak_pin_counts_match_rq0():
    pin = json.loads(_PIN.read_text())
    counts = rules.leak_counts(pin)
    assert (counts['identities'], counts['groups'], counts['files'], counts['unique_files']) == (
        8,
        57,
        653,
        643,
    )
    plan = rules.leak_plan(pin, 100, m.taken)
    assert len(plan) == 643
    assert len({p['file'] for p in plan}) == 643
    assert all(p['excluded'] and p['identity'] in pin['identities'] for p in plan)
    # one series per group, and no two series share a capture time
    assert len({p['series'] for p in plan}) <= 57
    assert len({p['taken'] for p in plan}) == len(plan)


def test_the_dry_run_prints_the_pin_counts_and_writes_nothing(capsys, tmp_path):
    code = m.main(['leak-prep', '--pin', str(_PIN), '--start-index', '100', '--dry-run'])
    out = json.loads(capsys.readouterr().out)
    assert code == 0
    assert (out['identities'], out['groups'], out['files'], out['unique_files']) == (
        8,
        57,
        653,
        643,
    )
    assert out['planned_photos'] == 643
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------------------------ truth and dumps


def test_chapter_7_truth_becomes_a_map_of_identities_present():
    photos = [
        {'file': 'a', 'identity': 'X', 'excluded': True},
        {'file': 'b', 'identity': 'X', 'excluded': True},
        {'file': 'c', 'identity': 'K', 'excluded': False},
    ]
    truth = {
        'a': et.Truth(et.FACE),
        'b': et.Truth(et.ABSENT),
        'c': et.Truth(et.KEPT, excluded_present=frozenset({'X'})),
    }
    assert m.truth_from_chapter7(photos, truth) == {
        'a': {'X': 'face'},
        'b': {},
        'c': {'X': 'present'},
    }


def test_truth_is_keyed_by_the_librarys_own_image_ids_whatever_their_spelling():
    uid = uuid.UUID(int=5)
    out = m.by_image({'a': {'X': 'face'}}, [{'file': 'a', 'image_id': str(uid)}, {'file': 'b'}])
    assert out == {uid.hex: {'X': 'face'}}


def test_a_dump_round_trips():
    lib = m.Library(tuple(_event()), ((1, 2), (1, 3)))
    dump = json.loads(json.dumps(m.dump_of(lib, {'library': 'pe'})))
    assert m.library_of(dump) == lib
    assert dump['kind'] == m.DUMP_KIND


# ------------------------------------------------------------------ the statements


def test_the_statements_format_and_page_by_key_never_by_offset():
    photos = m._PHOTOS_SQL.format(where='TRUE', covered='FALSE')
    placed = m._PLACED_SQL.format(member=' AND TRUE')
    for sql in (photos, placed):
        assert 'OFFSET' not in sql.upper()
        assert 'LIMIT :limit' in sql
        assert not re.search(r'\{|\}', sql)
    assert 'ORDER BY s.photo_key' in photos
    assert '(m.entity_key, m.subject_key) >' in placed
