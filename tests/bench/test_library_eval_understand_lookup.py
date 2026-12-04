"""The look-up row of library_eval_understand: RQ12's held-out photos in the library, the judge files, the score."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench import (
    _eval_understand_data as data,
    _eval_understand_lookup as lk,
    library_eval_understand as lu,
)
from scripts.research.lookup import score as rq12


if TYPE_CHECKING:
    from pathlib import Path


def items(per_set: dict[str, int], root: Path) -> list[rq12.Item]:
    out = []
    for name, count in per_set.items():
        for i in range(count):
            path = root / f'{name}_{i}.jpg'
            path.write_bytes(f'{name}{i}'.encode())
            out.append(rq12.Item(f'{name}/{i}', name, path, f'label of {name} {i}'))
    return out


def test_the_held_out_photos_are_rq12s_300(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    every = items({'plantnet': 200, 'landmark': 100, 'cub': 100}, tmp_path)
    monkeypatch.setattr(rq12, 'load_items', lambda *_: every)
    held = lk.held_out_items(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path)
    assert Counter(i.set for i in held) == {'plantnet': 150, 'landmark': 75, 'cub': 75}
    assert held == rq12.stratified_split(every)[1]


def test_prepare_lists_each_held_out_photo_with_its_label_and_copies_it(tmp_path: Path) -> None:
    work = tmp_path / 'work'
    work.mkdir()
    found = items({'plantnet': 2, 'cub': 1}, tmp_path)
    manifest: dict[str, Any] = {'photos': [{'file': 'f00000.jpg', 'kind': 'face'}]}
    assert lk.add_lookup_photos(manifest, work, found) == 3
    added = [p for p in manifest['photos'] if p['kind'] == 'lookup']
    assert {p['label'] for p in added} == {i.label for i in found}
    assert all((work / p['file']).is_file() for p in added)
    by_label = {i.label: i.path.read_bytes() for i in found}
    assert all((work / p['file']).read_bytes() == by_label[p['label']] for p in added)
    assert lk.add_lookup_photos(manifest, work, found) == 0  # a second prepare adds nothing


def lookup_ctx(tmp_path: Path, photos: int = 4, **fields: Any) -> lu.Ctx:
    manifest = {
        'photos': [
            {
                'file': f'lookup/p{i}.jpg',
                'kind': 'lookup',
                'image_id': f'img{i}',
                'set': 'plantnet',
                'label': f'label {i}',
            }
            for i in range(photos)
        ]
    }

    class Api:
        def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
            return {'id': path.rsplit('/', 2)[-2]}

        def get(self, path: str, **_: Any) -> dict[str, Any]:
            return {'state': 'done', 'answer': f'answer of {path.split("/")[-3]}'}

    return lu.Ctx(
        Api(), 'p', tmp_path, data.Sets({}, [], [], []), manifest, lookup_rate=(0.5, 300), **fields
    )


def right_rate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return next(r for r in rows if r['bar'] == 'lookup_right_rate')


@pytest.fixture(autouse=True)
def _no_timing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lu, '_lookup_timing', lambda _ctx: [1.0] * 20)


def test_without_verdicts_the_row_writes_the_answers_and_the_blind_judge_sheets(
    tmp_path: Path,
) -> None:
    ctx = lookup_ctx(tmp_path)
    row = right_rate(lu.row_lookup(ctx, lu.bars_by_name('lookup')))
    assert row['verdict'] == 'not_measured'
    answers = [json.loads(x) for x in (tmp_path / lk.ANSWERS_FILE).read_text().splitlines()]
    assert [a['file'] for a in answers] == [f'lookup/p{i}.jpg' for i in range(4)]
    assert all(a['case'] == lk.case_of(a['file']) for a in answers)
    sheets = sorted((tmp_path / lk.SHEETS_DIR).glob('sheet_*.json'))
    cases = [c for s in sheets for c in json.loads(s.read_text())['cases']]
    assert len(cases) == 4
    assert {'case', 'set', 'label', 'answer'} <= set(cases[0])
    assert 'file' not in cases[0]  # blind: the judge sees no path, model or key


def verdict_file(path: Path, rights: dict[int, bool]) -> Path:
    path.write_text(
        json.dumps(
            [{'case': lk.case_of(f'lookup/p{i}.jpg'), 'right': r} for i, r in rights.items()]
        )
    )
    return path


def test_a_photo_with_no_settled_verdict_is_not_scored_and_a_settlement_completes_it(
    tmp_path: Path,
) -> None:
    a = verdict_file(tmp_path / 'a.json', {0: True, 1: True, 2: False, 3: False})
    b = verdict_file(tmp_path / 'b.json', {0: True, 1: False, 2: False, 3: False})
    ctx = lookup_ctx(tmp_path, lookup_verdicts=[a, b])
    row = right_rate(lu.row_lookup(ctx, lu.bars_by_name('lookup')))
    assert row['verdict'] == 'not_measured'
    assert '1 of 4' in row['reason']
    settled = verdict_file(tmp_path / 's.json', {1: True})
    ctx = lookup_ctx(tmp_path, lookup_verdicts=[a, b], lookup_settled=settled)
    row = right_rate(lu.row_lookup(ctx, lu.bars_by_name('lookup')))
    assert (row['k'], row['n']) == (2, 4)


def test_one_judge_file_stands_as_the_verdicts(tmp_path: Path) -> None:
    only = verdict_file(tmp_path / 'a.json', {0: True, 1: True, 2: True, 3: False})
    row = right_rate(
        lu.row_lookup(lookup_ctx(tmp_path, lookup_verdicts=[only]), lu.bars_by_name('lookup'))
    )
    assert (row['k'], row['n']) == (3, 4)


def test_a_library_without_the_held_out_photos_says_how_to_prepare_them(tmp_path: Path) -> None:
    ctx = lookup_ctx(tmp_path, photos=0)
    row = right_rate(lu.row_lookup(ctx, lu.bars_by_name('lookup')))
    assert row['verdict'] == 'not_measured'
    assert '--plantnet-root' in row['reason']


def test_prepare_refuses_some_but_not_all_of_the_three_data_roots(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = argparse.Namespace(plantnet_root=tmp_path, gldv2_root=None, cub_root=None)
    assert lu.prepare_library(args) == lu.EXIT_PRECONDITION
    assert 'go together' in capsys.readouterr().err
