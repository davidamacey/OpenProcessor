"""The ``keep_out_union`` row (scripts/bench/_eval_keep_out.py): the extra ordinary photos kept out over one
baseline, read on the one-sided Wilson upper bound; the baseline written once; the refusals that stop a
false pass; the row's place in EK10's script (chosen by name, no longer a stub)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench import _eval_keep_out as ko, library_eval_understand as lu
from scripts.bench._eval_api import EXIT_TOO_FEW
from scripts.bench._eval_run_ch9 import UnregisteredBarError
from src.db.queries.library_filter.meanings import KEEP_OUT_SQL, UTILITY_MEMBER_SQL


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

BARS = {b.name: b for b in ko.keep_out_bars()}
ORDINARY = 400


def _id(n: int) -> str:
    return f'{n:032x}'


def _truth_file(path: Path, *, ordinary: int = ORDINARY) -> Path:
    photos = [
        {'image_id': _id(i), 'file': f'o{i}.jpg', 'set': 'fill', 'classes': []}
        for i in range(ordinary)
    ]
    photos += [
        {'image_id': _id(1000), 'file': 'a.jpg', 'set': 'utility', 'classes': ['screenshot']},
        {
            'image_id': _id(1001),
            'file': 'b.jpg',
            'set': 'utility',
            'classes': ['screenshot', 'document'],
        },
        {'image_id': _id(1002), 'file': 'c.jpg', 'set': 'utility', 'classes': ['receipt']},
    ]
    path.write_text(json.dumps({'schema': ko.TRUTH_SCHEMA, 'photos': photos}))
    return path


def _reader(kept: set[int], *, analysed: bool = True, absent: int = 0) -> Any:
    def read(ids: Sequence[str]) -> ko.Reading:
        found = frozenset(ids[absent:])
        return ko.Reading(
            found, found if analysed else frozenset(), frozenset(_id(i) for i in kept) & found
        )

    return read


def _baseline(tmp_path: Path, kept: set[int], project: str = 'p') -> Path:
    truth = _truth_file(tmp_path / 'truth.json')
    path = tmp_path / ko.BASELINE_FILE
    assert ko.write_baseline(_reader(kept), truth, path, project) == 0
    return path


def _row(tmp_path: Path, kept: set[int], baseline: set[int], **reader: Any) -> list[dict[str, Any]]:
    path = _baseline(tmp_path, baseline)
    return ko.row_keep_out_union(_reader(kept, **reader), BARS, 'p', tmp_path / 'truth.json', path)


def test_extra_photos_are_counted_over_the_baseline_not_in_total(tmp_path: Path) -> None:
    baseline = set(range(40))  # 10 percent of the ordinary photos already kept out today
    (extra, ledger) = _row(tmp_path, baseline | {100, 101}, baseline)
    assert (extra['k'], extra['n']) == (2, ORDINARY)
    assert ledger['ordinary_kept_out_now'] == 42
    assert ledger['ordinary_kept_out_baseline'] == 40


def test_the_bar_reads_the_one_sided_wilson_upper_bound(tmp_path: Path) -> None:
    (none, _) = _row(tmp_path, set(), set())
    assert (none['verdict'], none['k']) == ('pass', 0)
    assert none['upper95'] == pytest.approx(2.706 / (ORDINARY + 2.706), rel=1e-3)


def test_a_rate_under_the_point_with_an_upper_bound_over_it_fails(tmp_path: Path) -> None:
    """3 of 400 is 0.75 percent, under the point, but its upper bound is over 1.0 percent."""
    (row, _) = _row(tmp_path, {0, 1, 2}, set())
    assert row['rate'] < ko.MAX_EXTRA < row['upper95']
    assert row['verdict'] == 'fail'


def test_a_truth_with_too_few_ordinary_photos_is_too_few(tmp_path: Path) -> None:
    truth = _truth_file(tmp_path / 'truth.json', ordinary=ko.MIN_ORDINARY - 1)
    base = tmp_path / ko.BASELINE_FILE
    ko.write_baseline(_reader(set()), truth, base, 'p')
    (row, _) = ko.row_keep_out_union(_reader(set()), BARS, 'p', truth, base)
    assert row['verdict'] == 'too_few'


def test_a_released_photo_is_not_negative_extra_but_the_ledger_lists_it(tmp_path: Path) -> None:
    (extra, ledger) = _row(tmp_path, {1}, {1, 2, 3})
    assert extra['k'] == 0
    assert ledger['ordinary_released_since_baseline'] == 2


def test_the_ledger_gives_the_recall_of_the_union_per_kind_now_and_at_the_baseline(
    tmp_path: Path,
) -> None:
    (_, ledger) = _row(tmp_path, {1000, 1001}, {1000, 1002})
    now, then = ledger['utility_recall_now'], ledger['utility_recall_baseline']
    assert now['screenshot'] == {'k': 2, 'n': 2}
    assert now['document'] == {'k': 1, 'n': 1}
    assert now['receipt'] == {'k': 0, 'n': 1}
    assert now['any'] == {'k': 2, 'n': 3}
    assert then['screenshot'] == {'k': 1, 'n': 2}
    assert then['any'] == {'k': 2, 'n': 3}


def test_a_photo_with_two_classes_counts_once_in_any(tmp_path: Path) -> None:
    (_, ledger) = _row(tmp_path, {1001}, set())
    assert ledger['utility_recall_now']['any'] == {'k': 1, 'n': 3}


# ------------------------------------------------------------------ the baseline


def test_a_baseline_that_exists_is_never_overwritten(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _baseline(tmp_path, {1})
    before = path.read_text()
    with pytest.raises(SystemExit) as exc:
        ko.write_baseline(_reader({2}), tmp_path / 'truth.json', path, 'p')
    assert exc.value.code == EXIT_TOO_FEW
    assert 'written once' in capsys.readouterr().err
    assert path.read_text() == before


def test_a_baseline_of_another_project_or_other_photos_is_refused(tmp_path: Path) -> None:
    path = _baseline(tmp_path, set())
    truth = tmp_path / 'truth.json'
    with pytest.raises(SystemExit) as exc:
        ko.row_keep_out_union(_reader(set()), BARS, 'other', truth, path)
    assert exc.value.code == EXIT_TOO_FEW
    _truth_file(truth, ordinary=ORDINARY + 1)
    with pytest.raises(SystemExit) as exc:
        ko.row_keep_out_union(_reader(set()), BARS, 'p', truth, path)
    assert exc.value.code == EXIT_TOO_FEW


def test_photos_the_meanings_build_has_not_closed_stop_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        _row(tmp_path, set(), set(), analysed=False)
    assert exc.value.code == EXIT_TOO_FEW
    assert 'not through the meanings build' in capsys.readouterr().err


def test_photos_the_library_does_not_hold_stop_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        _row(tmp_path, set(), set(), absent=5)
    assert '5 photos of the truth are not in project' in capsys.readouterr().err


def test_without_a_truth_or_a_baseline_the_row_is_not_measured(tmp_path: Path) -> None:
    (row,) = ko.row_keep_out_union(
        _reader(set()), BARS, 'p', tmp_path / 'truth.json', tmp_path / ko.BASELINE_FILE
    )
    assert (row['bar'], row['verdict']) == (ko.EXTRA, 'not_measured')
    assert 'truth missing' in row['reason']
    assert '--understand-manifest' in row['reason'], 'the refusal names the command that makes it'
    truth = _truth_file(tmp_path / 'truth.json')
    (row,) = ko.row_keep_out_union(_reader(set()), BARS, 'p', truth, tmp_path / ko.BASELINE_FILE)
    assert 'baseline missing' in row['reason']
    assert '--keep-out-write-baseline' in row['reason']


def test_a_truth_of_another_schema_is_refused(tmp_path: Path) -> None:
    bad = tmp_path / 'truth.json'
    bad.write_text(json.dumps({'schema': 'something/1', 'photos': []}))
    with pytest.raises(SystemExit) as exc:
        ko.read_truth(bad)
    assert exc.value.code == EXIT_TOO_FEW


def test_the_bar_must_be_registered(tmp_path: Path) -> None:
    path = _baseline(tmp_path, set())
    with pytest.raises(UnregisteredBarError):
        ko.row_keep_out_union(_reader(set()), {}, 'p', tmp_path / 'truth.json', path)


# ------------------------------------------------------------------ the statement


def test_the_statement_uses_the_created_output_rules_own_fragments() -> None:
    assert UTILITY_MEMBER_SQL in ko.STATEMENT
    assert f'NOT ({KEEP_OUT_SQL})' in ko.STATEMENT
    assert 'photo_state s' in ko.STATEMENT
    assert 'p.project_id = %(project)s::uuid' in ko.STATEMENT


# ------------------------------------------------------------------ EK10's script


def test_the_row_is_registered_and_is_no_longer_a_stub() -> None:
    assert 'keep_out_union' not in lu.STUB_ROWS
    assert 'keep_out_union' in lu.ROW_FUNCS
    assert {b.name for b in lu.ROW_BARS['keep_out_union']} == {ko.EXTRA}
    (bar,) = lu.ROW_BARS['keep_out_union']
    assert (bar.point, bar.bound, bar.side) == (0.01, 0.01, 'upper')


def test_all_does_not_run_the_row_it_is_chosen_by_name() -> None:
    assert 'keep_out_union' not in lu.rows_chosen(['all'])
    assert 'keep_out_union' in lu.OWN_PROJECT_ROWS


def test_the_row_reads_no_understand_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    def fake(
        reader: Any, bars: Any, project: str, truth: Path, baseline: Path
    ) -> list[dict[str, Any]]:
        seen.append(f'{project}:{truth.name}:{baseline.name}')
        return [ko.row_extra(BARS, 0, ORDINARY)]

    monkeypatch.setattr(ko, 'row_keep_out_union', fake)
    args = lu.build_parser().parse_args(
        ['--row', 'keep_out_union', '--project', 'p', '--work', str(tmp_path)]
    )
    assert lu.run_rows(args, api=object()) == 0
    assert seen == [f'p:{ko.TRUTH_FILE}:{ko.BASELINE_FILE}']


def test_write_baseline_takes_exactly_one_project(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        lu.main(
            [
                '--keep-out-write-baseline',
                '--project',
                'a',
                '--project',
                'b',
                '--work',
                str(tmp_path),
            ]
        )
