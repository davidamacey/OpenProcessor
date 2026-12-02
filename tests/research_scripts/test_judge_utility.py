"""Hosted-judge inputs and merge for runs RQ8 and RQ10 (scripts/research/utility_probe/judge_utility.py).

Tiny synthetic photos prove the plumbing; the verdict files are read back by the runs' own loaders.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from PIL import Image

from scripts.research.judge_stats import cohens_kappa
from scripts.research.utility_probe import fit, judge_utility as ju, kinds_whiteboard_slide as kws


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def _jpg(path: Path, shade: int = 128) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new('RGB', (60, 40), (shade, 80, 200 - shade // 2)).save(path, 'JPEG')


@pytest.fixture
def rq8_data(tmp_path: Path) -> dict[str, Path]:
    """20 whiteboard-labelled and 20 presentation-labelled photos, a television photo and a missing file."""
    oi = tmp_path / 'oi'
    photos = [{'image_id': f'w{i:02}', 'labels': ['Whiteboard']} for i in range(20)]
    photos += [{'image_id': f'p{i:02}', 'labels': ['Presentation']} for i in range(20)]
    photos += [{'image_id': 'tv00', 'labels': ['Television']}]
    for p in photos:
        _jpg(oi / f'{p["image_id"]}.jpg', shade=len(p['image_id']) * 20)
    pin = tmp_path / 'pin.json'
    pin.write_text(json.dumps({'photos': photos}))
    return {'pin': pin, 'oi': oi, 'tmp': tmp_path}


@pytest.fixture
def rq10_data(tmp_path: Path) -> dict[str, Path]:
    """The fixture of test_utility_probe: a1 screenshot, a2 truth screenshot, a3 and a4 hard negatives."""
    oi, truth_dir = tmp_path / 'oi', tmp_path / 'truth_oi'
    pin = [
        {'image_id': 'a1', 'labels': ['Screenshot']},
        {'image_id': 'a2', 'labels': ['Screenshot']},
        {'image_id': 'a3', 'labels': ['Television']},
        {'image_id': 'a4', 'labels': ['Poster', 'Screenshot']},
        {'image_id': 'a5', 'labels': ['Whiteboard']},
        {'image_id': 'a6', 'labels': ['Computer monitor']},
    ]
    truth: list[dict[str, Any]] = [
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
            'file': 'images/test/a6.jpg',
            'set': 'utility',
            'classes': ['screenshot'],
        },
        {'image_id': 'w4', 'file': 'images/test/t7.jpg', 'set': 'utility', 'classes': []},
    ]
    for p in pin:
        _jpg(oi / f'{p["image_id"]}.jpg')
    for t in truth:
        _jpg(truth_dir / t['file'])
    pin_path, truth_path, rico = (
        tmp_path / 'pin.json',
        tmp_path / 'truth.json',
        tmp_path / 'rico.json',
    )
    pin_path.write_text(json.dumps({'photos': pin}))
    truth_path.write_text(json.dumps({'photos': truth}))
    rico.write_text(json.dumps({'photos': []}))
    coco = tmp_path / 'coco'
    coco.mkdir()
    for k in range(6):
        _jpg(coco / f'{k:012d}.jpg')
    return {'pin': pin_path, 'oi': oi, 'truth': truth_path, 'truth_oi': truth_dir, 'rico': rico,
            'coco': coco, 'tmp': tmp_path}  # fmt: skip


def _rq8_candidates(d: dict[str, Path]) -> list[ju.Candidate]:
    return ju.rq8_candidates(d['pin'], d['oi'])


def _rq10_candidates(d: dict[str, Path]) -> list[ju.Candidate]:
    return ju.rq10_candidates(d['pin'], d['oi'], d['truth'], d['truth_oi'])


def _make(run: str, cands: list[ju.Candidate], tmp: Path) -> tuple[Path, Path, dict]:
    out, key_path = tmp / 'judges' / run, tmp / 'keys' / f'{run}.json'
    key = ju.write_sheets(run, cands, out, key_path, seed=3)
    return out, key_path, key


def _answer(
    judge_dir: Path, key: dict, word_for: Callable[[str, str, str], str | None], *, skip: tuple = ()
) -> None:
    (judge_dir / 'verdicts').mkdir(parents=True, exist_ok=True)
    for sid, sheet in key['sheets'].items():
        if sid in skip:
            continue
        cells = {}
        for cell, info in sheet['cells'].items():
            word = word_for(sheet['task'], cell, info['id'])
            if word is not None:
                cells[cell] = word
        (judge_dir / 'verdicts' / f'{sid}.json').write_text(
            json.dumps({'sheet': sid, 'cells': cells})
        )


# ------------------------------------------------------------------ sheets: judge folder and key


def test_the_key_never_lands_in_the_judge_folder(rq8_data):
    cands = _rq8_candidates(rq8_data)
    out = rq8_data['tmp'] / 'judges'
    with pytest.raises(ValueError, match='outside the judge folder'):
        ju.write_sheets('rq8', cands, out, out / 'key.json', seed=1)
    out, key_path, _ = _make('rq8', cands, rq8_data['tmp'])
    assert key_path.is_file()
    assert out.resolve() not in key_path.resolve().parents
    files = [p for p in out.rglob('*') if p.is_file()]
    assert files
    for f in files:
        text = f.read_bytes()
        if f.suffix != '.png':
            for c in cands:
                assert c.id.encode() not in text, f'{c.id} named in {f.name}'
            for label in (b'Whiteboard', b'Presentation', b'Television', b'openimages'):
                assert label not in text, f'{label!r} in {f.name}'
    assert not list(out.rglob('key*'))
    assert not list(out.rglob('*.manifest*'))


def test_layout_is_pending_png_and_prompt_plus_verdicts_dir_and_brief(rq8_data):
    out, _, key = _make('rq8', _rq8_candidates(rq8_data), rq8_data['tmp'])
    assert (out / 'verdicts').is_dir()
    assert (out / 'JUDGE_BRIEF.md').is_file()
    assert sorted(p.name for p in (out / 'pending').glob('*.png')) == sorted(
        f'{s}.png' for s in key['sheets']
    )
    for sid in key['sheets']:
        text = (out / 'pending' / f'{sid}.prompt.txt').read_text()
        assert f'"sheet": "{sid}"' in text
        for word in kws.VERDICTS:
            assert f'"{word}"' in text
        assert kws.JUDGE_QUESTION in text


def test_sheets_hold_sixteen_cells_in_a_seeded_shuffle_that_mixes_labels(rq8_data):
    cands = _rq8_candidates(rq8_data)  # 40 photos, 20 of each label
    _, _, key = _make('rq8', cands, rq8_data['tmp'])
    sizes = sorted(len(s['cells']) for s in key['sheets'].values())
    assert sizes == [8, 16, 16]
    first = next(iter(sorted(key['sheets'].items())))[1]
    assert {i['id'][0] for i in first['cells'].values()} == {'w', 'p'}
    again = ju.write_sheets(
        'rq8', cands, rq8_data['tmp'] / 'j2', rq8_data['tmp'] / 'k2.json', seed=3
    )
    assert again['sheets'] == key['sheets']
    other = ju.write_sheets(
        'rq8', cands, rq8_data['tmp'] / 'j3', rq8_data['tmp'] / 'k3.json', seed=4
    )
    assert other['sheets'] != key['sheets']


def test_a_missing_or_unreadable_image_is_reported_not_faked(rq8_data):
    (rq8_data['oi'] / 'w03.jpg').unlink()
    (rq8_data['oi'] / 'p04.jpg').write_bytes(b'not an image')
    _, _, key = _make('rq8', _rq8_candidates(rq8_data), rq8_data['tmp'])
    assert sorted(m['id'] for m in key['missing']) == ['p04', 'w03']
    on_sheets = {c['id'] for s in key['sheets'].values() for c in s['cells'].values()}
    assert on_sheets.isdisjoint({'w03', 'p04'})
    assert len(on_sheets) == 38


def test_rq10_has_two_tasks_with_no_overlap_and_mirrors_the_rows_rules(rq10_data):
    cands = _rq10_candidates(rq10_data)
    by_task = {t: {c.id for c in cands if c.task == t} for t in ju.RUN_TASKS['rq10']}
    # a3 and a6-labelled photos judge as negatives only when not a screenshot of the truth (a6 is one)
    assert by_task['screenshot_negatives'] == {'a3'}
    assert by_task['screenshot_kinds'] == {'a1', 'a2', 'a4', 'a6', 't9'}
    truth_path = next(c.path for c in cands if c.id == 'a2')
    assert truth_path == rq10_data['truth_oi'] / 'images/test/a2.jpg'
    _, _, key = _make('rq10', cands, rq10_data['tmp'])
    assert {s['task'] for s in key['sheets'].values()} == set(ju.RUN_TASKS['rq10'])


def test_the_brief_names_every_word_and_the_reply_format(rq10_data):
    out, _, _ = _make('rq10', _rq10_candidates(rq10_data), rq10_data['tmp'])
    text = (out / 'JUDGE_BRIEF.md').read_text()
    for name in ju.RUN_TASKS['rq10']:
        for word, definition in ju.TASKS[name].words.items():
            assert f'`{word}`: {definition}' in text
    assert '{"sheet": "<sheet id>", "cells": {"1": "<word>"' in text


# ------------------------------------------------------------------ merge


def _rq8_world(d: dict[str, Path]):
    _, key_path, key = _make('rq8', _rq8_candidates(d), d['tmp'])
    truth = {'w': 'whiteboard', 'p': 'slide'}
    return key, key_path, lambda task, cell, pid: truth[pid[0]]


def test_agreeing_judges_give_all_verdicts_and_kappa_one_or_none(rq8_data):
    key, _, word = _rq8_world(rq8_data)
    a, b = rq8_data['tmp'] / 'A', rq8_data['tmp'] / 'B'
    _answer(a, key, word)
    _answer(b, key, word)
    (aa, pa), (ab, pb) = ju.read_judge(a, key), ju.read_judge(b, key)
    assert pa == pb == []
    res = ju.merge(key, aa, ab, {})
    assert res['disagreements'] == []
    assert len(res['final']['whiteboard_slide']) == 40
    assert res['stats']['whiteboard_slide']['observed_agreement'] == 1.0
    assert res['stats']['whiteboard_slide']['cohens_kappa'] == pytest.approx(1.0)


def test_disagreements_are_listed_and_stay_out_until_settled(rq8_data):
    key, _, word = _rq8_world(rq8_data)
    flip = {'w00': 'contains', 'p00': 'neither', 'w01': 'contains'}
    a, b = rq8_data['tmp'] / 'A', rq8_data['tmp'] / 'B'
    _answer(a, key, word)
    _answer(b, key, lambda t, c, pid: flip.get(pid, word(t, c, pid)))
    aa, ab = ju.read_judge(a, key)[0], ju.read_judge(b, key)[0]
    res = ju.merge(key, aa, ab, {})
    got = {d['id']: (d['judge_a'], d['judge_b']) for d in res['disagreements']}
    assert got == {'w00': ('whiteboard', 'contains'), 'p00': ('slide', 'neither'),
                   'w01': ('whiteboard', 'contains')}  # fmt: skip
    assert all(d['path'].endswith('.jpg') for d in res['disagreements'])
    assert set(res['final']['whiteboard_slide']).isdisjoint(got)
    stats = res['stats']['whiteboard_slide']
    assert stats['agreed'] == 37
    # the stats are the repo's own kappa over the 40 paired answers
    ya = [word(None, None, f'{"w" if i < 20 else "p"}{i % 20:02}') for i in range(40)]
    yb = [flip.get(f'{"w" if i < 20 else "p"}{i % 20:02}', ya[i]) for i in range(40)]
    assert stats['cohens_kappa'] == pytest.approx(cohens_kappa(ya, yb))
    settled = ju.merge(key, aa, ab, {'w00': 'whiteboard', 'p00': 'neither', 'w01': 'neither'})
    assert len(settled['disagreements']) == 0
    assert settled['final']['whiteboard_slide']['p00'] == 'neither'
    assert settled['stats']['whiteboard_slide']['settled'] == 3


def test_a_missing_file_or_invalid_word_is_a_problem_and_never_a_verdict(rq8_data):
    key, _, word = _rq8_world(rq8_data)
    sids = sorted(key['sheets'])
    a, b = rq8_data['tmp'] / 'A', rq8_data['tmp'] / 'B'
    _answer(a, key, word)
    bad = next(iter(key['sheets'][sids[-1]]['cells'].values()))['id']
    _answer(b, key, lambda t, c, pid: 'maybe' if pid == bad else word(t, c, pid), skip=(sids[0],))
    answers_b, problems_b = ju.read_judge(b, key)
    assert {'sheet': sids[0], 'problem': 'no answer file'} in problems_b
    assert any('invalid word' in p['problem'] for p in problems_b)
    res = ju.merge(key, ju.read_judge(a, key)[0], answers_b, {})
    first_sheet_ids = {c['id'] for c in key['sheets'][sids[0]]['cells'].values()}
    undecided = {d['id'] for d in res['disagreements']}
    assert first_sheet_ids <= undecided
    assert bad in undecided
    assert all(d['judge_b'] is None for d in res['disagreements'] if d['id'] in first_sheet_ids)


def test_an_answer_naming_another_sheet_is_refused(rq8_data):
    key, _, word = _rq8_world(rq8_data)
    a = rq8_data['tmp'] / 'A'
    _answer(a, key, word)
    sid = sorted(key['sheets'])[0]
    (a / 'verdicts' / f'{sid}.json').write_text(json.dumps({'sheet': 'sother', 'cells': {}}))
    answers, problems = ju.read_judge(a, key)
    assert sid not in answers
    assert {'sheet': sid, 'problem': 'answer names another sheet'} in problems


def test_a_settlement_must_be_a_photo_of_the_run_and_an_allowed_word(rq8_data):
    key, _, _ = _rq8_world(rq8_data)
    with pytest.raises(ValueError, match='not a photo'):
        ju.merge(key, {}, {}, {'zzz': 'slide'})
    with pytest.raises(ValueError, match='not one of'):
        ju.merge(key, {}, {}, {'w00': 'screenshot'})


def test_judge_replies_wrapped_in_a_code_fence_are_read(rq8_data):
    key, _, word = _rq8_world(rq8_data)
    a = rq8_data['tmp'] / 'A'
    _answer(a, key, word)
    sid = sorted(key['sheets'])[0]
    f = a / 'verdicts' / f'{sid}.json'
    f.write_text('```json\n' + f.read_text() + '\n```')
    answers, problems = ju.read_judge(a, key)
    assert sid in answers
    assert problems == []


# ------------------------------------------------------------------ the files the runs read


def _merge_cli(run: str, key_path: Path, a: Path, b: Path, out: Path, *extra: str) -> None:
    argv = ['merge', '--run', run, '--key', str(key_path), '--judge-a', str(a), '--judge-b', str(b),
            '--out', str(out), *extra]  # fmt: skip
    assert ju.main(argv) == 0


def test_rq8_verdict_file_is_read_by_the_kinds_module(rq8_data):
    key, key_path, word = _rq8_world(rq8_data)
    a, b = rq8_data['tmp'] / 'A', rq8_data['tmp'] / 'B'
    _answer(a, key, word)
    _answer(b, key, word)
    out = rq8_data['tmp'] / 'merged'
    _merge_cli('rq8', key_path, a, b, out)
    coco = rq8_data['tmp'] / 'coco'
    coco.mkdir()
    for k in range(4):
        _jpg(coco / f'{k}.jpg')
    for kind in kws.KIND_NAMES:
        rows = kws.assemble(
            kind, oi_pin=rq8_data['pin'], oi_dir=rq8_data['oi'], verdicts=out / 'verdicts.json',
            coco_dir=coco, coco_n=3, seed=1,
        )  # fmt: skip
        assert sum(kind in r.positive_for for r in rows) == 20
    assert (
        json.loads((out / 'report.json').read_text())['stats']['whiteboard_slide']['agreed'] == 40
    )


def test_rq10_verdict_and_kind_files_are_read_by_the_screenshot_rows(rq10_data):
    cands = _rq10_candidates(rq10_data)
    _, key_path, key = _make('rq10', cands, rq10_data['tmp'])
    kinds = {'a1': 'game', 'a2': 'social', 'a4': 'web', 'a6': 'other', 't9': 'phone'}

    def word(task: str, _cell: str, pid: str) -> str:
        return 'ordinary' if task == 'screenshot_negatives' else kinds[pid]

    a, b = rq10_data['tmp'] / 'A', rq10_data['tmp'] / 'B'
    _answer(a, key, word)
    _answer(b, key, word)
    merged = rq10_data['tmp'] / 'merged'
    _merge_cli('rq10', key_path, a, b, merged)
    assert json.loads((merged / 'verdicts.json').read_text()) == {'a3': 'ordinary'}
    assert json.loads((merged / 'kinds.json').read_text()) == {
        'a1': 'game',
        'a2': 'social',
        'a4': 'web',
        't9': 'phone',
    }
    rows = {
        r.id: r
        for r in fit.assemble_screenshot(
            oi_pin=rq10_data['pin'], oi_dir=rq10_data['oi'], rico_pin=rq10_data['rico'],
            rico_dir=rq10_data['tmp'], judged_truth=rq10_data['truth'],
            truth_oi_dir=rq10_data['truth_oi'], truth_coco_dir=rq10_data['tmp'],
            verdicts=merged / 'verdicts.json', kinds=merged / 'kinds.json',
            coco_dir=rq10_data['coco'], coco_n=2, seed=1,
        )
    }  # fmt: skip
    assert rows['oi:a3'].role == 'hard_negative'
    assert {i: rows[f'oi:{i}'].subkind for i in kinds} == {**kinds, 'a6': ''}
    assert all(rows[f'oi:{i}'].positive_for == {'screenshot'} for i in kinds)


def test_merge_refuses_the_key_of_another_run(rq8_data, rq10_data):
    _, key_path, _ = _make('rq8', _rq8_candidates(rq8_data), rq8_data['tmp'])
    with pytest.raises(SystemExit, match='key of run'):
        _merge_cli('rq10', key_path, rq8_data['tmp'], rq8_data['tmp'], rq8_data['tmp'] / 'o')


def test_sheets_command_prints_counts_and_writes_the_key_apart(rq8_data, capsys):
    out, key_path = rq8_data['tmp'] / 'judge_out', rq8_data['tmp'] / 'apart' / 'key.json'
    argv = ['sheets', '--run', 'rq8', '--out', str(out), '--key', str(key_path),
            '--oi-pin', str(rq8_data['pin']), '--oi-dir', str(rq8_data['oi'])]  # fmt: skip
    assert ju.main(argv) == 0
    counts = json.loads(capsys.readouterr().out.split('\nkey at')[0])
    assert counts == {'whiteboard_slide': {'sheets': 3, 'photos': 40, 'missing': 0}}
    assert key_path.is_file()
    assert not (out / 'key.json').exists()


def test_not_a_screenshot_is_an_answer_but_never_a_kind(rq10_data):
    cands = _rq10_candidates(rq10_data)
    _, key_path, key = _make('rq10', cands, rq10_data['tmp'])

    def word(task: str, _cell: str, pid: str) -> str:
        if task == 'screenshot_negatives':
            return 'ordinary'
        return 'not_screenshot' if pid == 'a1' else 'game'

    a, b = rq10_data['tmp'] / 'A', rq10_data['tmp'] / 'B'
    _answer(a, key, word)
    _answer(b, key, word)
    merged = rq10_data['tmp'] / 'merged'
    _merge_cli('rq10', key_path, a, b, merged)
    assert 'a1' not in json.loads((merged / 'kinds.json').read_text())
    assert not json.loads((merged / 'disagreements.json').read_text())


def test_not_screenshot_photos_are_listed_and_dropped_from_the_rows(rq10_data):
    cands = _rq10_candidates(rq10_data)
    _, key_path, key = _make('rq10', cands, rq10_data['tmp'])

    def word(task: str, _cell: str, pid: str) -> str:
        if task == 'screenshot_negatives':
            return 'ordinary'
        return 'not_screenshot' if pid == 'a1' else 'game'

    a, b = rq10_data['tmp'] / 'A', rq10_data['tmp'] / 'B'
    _answer(a, key, word)
    _answer(b, key, word)
    merged = rq10_data['tmp'] / 'merged'
    _merge_cli('rq10', key_path, a, b, merged)
    assert json.loads((merged / 'excluded.json').read_text()) == ['a1']
    rows = {
        r.id
        for r in fit.assemble_screenshot(
            oi_pin=rq10_data['pin'], oi_dir=rq10_data['oi'], rico_pin=rq10_data['rico'],
            rico_dir=rq10_data['tmp'], judged_truth=rq10_data['truth'],
            truth_oi_dir=rq10_data['truth_oi'], truth_coco_dir=rq10_data['tmp'],
            verdicts=merged / 'verdicts.json', kinds=merged / 'kinds.json',
            excluded=merged / 'excluded.json',
            coco_dir=rq10_data['coco'], coco_n=2, seed=1,
        )
    }  # fmt: skip
    assert 'oi:a1' not in rows
    assert 'oi:a2' in rows
