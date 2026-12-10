"""report: allowlist privacy, per-pair accuracy gate, medians with intervals, paired ratios, evidence whitelist."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from scripts.research.bench3 import paths, report


if TYPE_CHECKING:
    from pathlib import Path


# pass positions inside one A B C C B A block
_POS = {'A': (0, 5), 'B': (1, 4), 'C': (2, 3)}
_EQUAL = {'equal_work': True, 'private': False}


def _stack(stack: str, blocks: list[float], void: str | None = None) -> dict[str, Any]:
    passes = [[b * 6 + pos, value] for b, value in enumerate(blocks) for pos in _POS[stack]]
    return {'passes': passes, 'void': void, 'spread': 0.0}


def _row(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        'kind': 'photo',
        'level': 'L1',
        'unit': 'images/s',
        'set_name': 'coco_val2017_2000',
        'reference': '',
        'accuracy_group': '',
    }
    return {**base, **kw}


def _hold(
    hold_id: str, rows: dict[str, dict[str, Any]], evidence: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        'hold_id': hold_id,
        'restart_id': hold_id,
        'date': 'd',
        'gpu_index': 0,
        'evidence': evidence or {'driver': '620.70', 'cuda': '13.5'},
        'rows': rows,
    }


def _photo_row(**kw: Any) -> dict[str, Any]:
    return {
        **_row(**kw),
        'stacks': {
            'A': _stack('A', [100.0, 101.0, 99.0]),
            'B': _stack('B', [200.0, 201.0, 199.0]),
            'C': _stack('C', [400.0, 401.0, 399.0]),
        },
    }


def _write(tmp_path: Path, holds: list[dict[str, Any]]) -> list[Path]:
    files = []
    for h in holds:
        f = tmp_path / f'hold_summary_{h["hold_id"]}.json'
        f.write_text(json.dumps(h))
        files.append(f)
    return files


def _split(
    tmp_path: Path,
    holds: list[dict[str, Any]],
    accuracy: dict[str, Any] | None = None,
    bl1: str | None = 'sec-H-3',
) -> tuple[dict[str, Any], dict[str, Any]]:
    files = _write(tmp_path, holds)
    rows = report.load_holds(files)
    return report.split(rows, accuracy or {}, holds[0]['evidence'], 'd', bl1)


def _acc(**pairs: dict[str, Any]) -> dict[str, Any]:
    return {'photo': {'pairs': {k.replace('_', '-'): v for k, v in pairs.items()}}}


ALL_EQUAL = _acc(A_B=_EQUAL, A_C=_EQUAL, B_C=_EQUAL)


def test_a_photo_row_is_publishable_with_paired_ratios_and_medians(tmp_path: Path) -> None:
    holds = [_hold('h1', {'r': _photo_row()}), _hold('h2', {'r': _photo_row()})]
    pub, _ = _split(tmp_path, holds, ALL_EQUAL)
    row = pub['rows']['r']
    assert set(row['stacks']) == {'A', 'B', 'C'}
    assert row['stacks']['C']['median'] == pytest.approx(400.0)
    assert row['stacks']['C']['restarts'] == 2
    ratio = row['comparisons']['C-A']
    assert ratio['status'] == 'compared'
    assert ratio['ratio'] == pytest.approx(4.0, rel=0.02)
    assert ratio['lo'] <= ratio['ratio'] <= ratio['hi']
    assert row['direction'] == 'higher_is_better'


def test_fewer_than_three_blocks_give_no_ratio(tmp_path: Path) -> None:
    row = {**_row(), 'stacks': {s: _stack(s, [100.0, 100.0]) for s in 'AB'}}
    pub, _ = _split(tmp_path, [_hold('h1', {'r': row})], _acc(A_B=_EQUAL))
    assert pub['rows']['r']['comparisons']['B-A']['status'] == 'insufficient'


def test_a_pair_that_fails_accuracy_is_not_compared_even_when_each_stack_passes_elsewhere(
    tmp_path: Path,
) -> None:
    # A-B and B-C pass, A-C fails: no stack is "bad" on its own, but the C-A ratio must not be given
    acc = _acc(A_B=_EQUAL, B_C=_EQUAL, A_C={'equal_work': False, 'private': False})
    pub, priv = _split(tmp_path, [_hold('h1', {'r': _photo_row()})], acc)
    comp = pub['rows']['r']['comparisons']
    assert comp['C-A']['status'] == 'not equal work'
    assert 'ratio' not in comp['C-A']
    assert comp['B-A']['status'] == 'compared'
    assert comp['C-B']['status'] == 'compared'
    assert priv['rows']['r']['comparisons']['C-A']['status'] == 'not equal work'


def test_a_missing_accuracy_file_or_pair_fails_closed(tmp_path: Path) -> None:
    holds = [_hold('h1', {'r': _photo_row()})]
    pub, priv = _split(tmp_path, holds, {})
    assert {c['status'] for c in priv['rows']['r']['comparisons'].values()} == {'accuracy missing'}
    assert pub['rows']['r']['comparisons'] == {}
    pub, priv = _split(tmp_path, holds, _acc(A_B=_EQUAL))
    assert priv['rows']['r']['comparisons']['C-A']['status'] == 'accuracy missing'
    assert 'C-A' not in pub['rows']['r']['comparisons']
    assert pub['rows']['r']['comparisons']['B-A']['status'] == 'compared'


def test_stack_b_l4_rows_are_private_whatever_the_kind_label(tmp_path: Path) -> None:
    video = {
        **_row(kind='vram', level='L4', unit='MiB', set_name='video_set_v'),
        'stacks': {'B': _stack('B', [1.0] * 3), 'C': _stack('C', [2.0] * 3)},
    }
    pub, priv = _split(tmp_path, [_hold('h1', {'v': video})], _acc(B_C=_EQUAL))
    assert set(pub['rows']['v']['stacks']) == {'C'}
    assert pub['rows']['v']['withheld'] == 1
    assert pub['rows']['v']['comparisons'] == {}
    assert set(priv['rows']['v']['stacks']) == {'B', 'C'}
    assert priv['rows']['v']['comparisons']['C-B']['private'] is True
    assert 'B' not in json.dumps(pub['rows']['v']['stacks'])


def test_a_photo_row_on_set_p_is_private_for_every_stack(tmp_path: Path) -> None:
    pub, priv = _split(tmp_path, [_hold('h1', {'r': _photo_row(set_name='set_p')})], ALL_EQUAL)
    assert pub['rows']['r']['stacks'] == {}
    assert set(priv['rows']['r']['stacks']) == {'A', 'B', 'C'}


def test_a_row_scored_against_deepstream_is_private(tmp_path: Path) -> None:
    pub, _ = _split(tmp_path, [_hold('h1', {'r': _photo_row(reference='deepstream')})], ALL_EQUAL)
    assert pub['rows']['r']['stacks'] == {}


def test_a_private_accuracy_pair_keeps_its_comparison_out_of_the_publishable_file(
    tmp_path: Path,
) -> None:
    acc = _acc(A_B=_EQUAL, A_C={'equal_work': True, 'private': True}, B_C=_EQUAL)
    pub, priv = _split(tmp_path, [_hold('h1', {'r': _photo_row()})], acc)
    assert 'C-A' not in pub['rows']['r']['comparisons']
    assert 'C-A' in priv['rows']['r']['comparisons']


def test_stack_b_figures_wait_for_the_licence_record(tmp_path: Path) -> None:
    pub, _ = _split(tmp_path, [_hold('h1', {'r': _photo_row()})], ALL_EQUAL, bl1=None)
    row = pub['rows']['r']
    assert set(row['stacks']) == {'A', 'C'}
    assert set(row['comparisons']) == {'C-A'}
    assert pub['bl1_record'].startswith('pending')


def test_the_evidence_is_a_whitelist(tmp_path: Path) -> None:
    evidence = {
        'driver': '620.70',
        'command': ['/opt/bench/run.sh', '--secret'],
        'hostname': 'box',
        'image_digests': {'A': 'sha256:ab'},
    }
    pub, priv = _split(tmp_path, [_hold('h1', {'r': _photo_row()}, evidence)], ALL_EQUAL)
    assert set(pub['evidence']) == {'driver', 'image_digests'}
    assert 'command' in priv['evidence']


@pytest.mark.parametrize('leak', ['/srv/photos', '/opt/x/y', 'artifacts_local/y', 'box.lan'])
def test_a_path_or_host_in_a_whitelisted_value_refuses_the_publishable_file(leak: str) -> None:
    with pytest.raises(report.PrivacyLeakError):
        report.public_evidence({'tuning': {'note': leak}}, host='box')


def test_the_machines_own_host_name_is_refused() -> None:
    with pytest.raises(report.PrivacyLeakError):
        report.public_evidence({'tuning': {'note': 'ran on thebox today'}}, host='thebox')


def test_holds_that_disagree_on_a_label_are_refused(tmp_path: Path) -> None:
    a = _hold('h1', {'r': _photo_row()})
    b = _hold('h2', {'r': _photo_row(unit='ms')})
    with pytest.raises(ValueError, match='disagree'):
        report.load_holds(_write(tmp_path, [a, b]))


def test_a_void_stack_in_one_hold_is_left_out_of_the_pool_and_named(tmp_path: Path) -> None:
    bad = _photo_row()
    bad['stacks']['B'] = _stack('B', [200.0] * 3, void='spread 40.0% is above 10%')
    pub, _ = _split(
        tmp_path, [_hold('h1', {'r': bad}), _hold('h2', {'r': _photo_row()})], ALL_EQUAL
    )
    b = pub['rows']['r']['stacks']['B']
    assert b['void_holds'] == ['h1: spread 40.0% is above 10%']
    assert b['n'] == 6.0


def test_a_lower_is_better_row_is_labelled(tmp_path: Path) -> None:
    row = {**_row(unit='ms'), 'stacks': {s: _stack(s, [5.0] * 3) for s in 'AB'}}
    pub, _ = _split(tmp_path, [_hold('h1', {'r': row})], _acc(A_B=_EQUAL))
    assert pub['rows']['r']['direction'] == 'lower_is_better'


def test_outputs_only_under_artifacts_local(tmp_path: Path) -> None:
    files = _write(tmp_path, [_hold('h1', {'r': _photo_row()})])
    with pytest.raises(paths.NotPrivatePathError):
        report.write_outputs(files, ALL_EQUAL, tmp_path / 'docs')
    out = tmp_path / 'artifacts_local' / 'o'
    report.write_outputs(files, ALL_EQUAL, out)
    assert (out / 'publishable.json').is_file()
    assert (out / 'private.json').is_file()


def test_main_reads_accuracy_files_by_group(tmp_path: Path) -> None:
    files = _write(tmp_path, [_hold('h1', {'r': _photo_row()})])
    acc = tmp_path / 'acc.json'
    acc.write_text(json.dumps(ALL_EQUAL['photo']))
    out = tmp_path / 'artifacts_local' / 'o'
    code = report.main(
        [
            '--summary',
            str(files[0]),
            '--accuracy',
            f'photo={acc}',
            '--bl1-record',
            'x',
            '--out',
            str(out),
        ]
    )
    assert code == 0
    pub = json.loads((out / 'publishable.json').read_text())
    assert pub['rows']['r']['comparisons']['C-A']['status'] == 'compared'
