"""Run RQ8 plumbing (scripts/research/utility_probe/kinds_whiteboard_slide.py): the data of the two kinds.

Synthetic pins and arrays prove the plumbing only; no quality claim rests on them.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from scripts.research.utility_probe import fit, kinds_whiteboard_slide as kws


if TYPE_CHECKING:
    from pathlib import Path


def _photo(stem: str, *labels: str) -> dict:
    return {'image_id': stem, 'labels': list(labels)}


@pytest.fixture
def data(tmp_path: Path) -> dict[str, Path]:
    """60 whiteboard-labelled and 60 slide-labelled photos, a COCO folder and an LPM folder."""
    photos = [_photo(f'w{i:03}', 'Whiteboard') for i in range(60)]
    photos += [_photo(f's{i:03}', 'Presentation') for i in range(60)]
    photos += [_photo('b000', 'Whiteboard', 'Presentation'), _photo('t000', 'Television')]
    pin = tmp_path / 'pin.json'
    pin.write_text(json.dumps({'photos': photos}))
    coco = tmp_path / 'coco'
    coco.mkdir()
    for i in range(40):
        (coco / f'{i:012}.jpg').write_bytes(b'')
    lpm = tmp_path / 'lpm'
    lpm.mkdir()
    for i in range(6):
        (lpm / f'frame{i}.png').write_bytes(b'')
    (lpm / 'notes.txt').write_text('not a frame')
    return {'pin': pin, 'coco': coco, 'lpm': lpm, 'tmp': tmp_path}


def _verdicts(path: Path, **by_stem: str) -> Path:
    path.write_text(json.dumps(by_stem))
    return path


def _assemble(data: dict[str, Path], kind: str, verdicts: dict[str, str], **kw):
    return kws.assemble(
        kind,
        oi_pin=data['pin'],
        oi_dir=data['tmp'] / 'oi',
        verdicts=_verdicts(data['tmp'] / 'v.json', **verdicts),
        coco_dir=data['coco'],
        coco_n=kw.pop('coco_n', 10),
        seed=kw.pop('seed', 1),
        **kw,
    )


# ------------------------------------------------------------------ numbers-only slides never train


def test_an_lpm_slide_in_the_training_half_is_refused(data):
    rows = _assemble(data, 'slide', {f's{i:03}': 'slide' for i in range(10)}, lpm_dir=data['lpm'])
    by_id = {r.id: r for r in rows}
    lpm = [r for r in rows if r.set == 'lpm']
    assert len(lpm) == 6
    assert {r.restriction for r in lpm} == {'numbers_only'}
    assert all(r.positive_for == {'slide'} for r in lpm)
    with pytest.raises(fit.TrainingLeakError, match='numbers_only'):
        fit.check_training_half(by_id, [lpm[0].id])


def test_lpm_frames_go_to_the_held_out_half_whole(data):
    rows = _assemble(data, 'slide', {f's{i:03}': 'slide' for i in range(10)}, lpm_dir=data['lpm'])
    tune, held = fit.split_rows(rows, seed=1)
    lpm_ids = {r.id for r in rows if r.set == 'lpm'}
    assert lpm_ids.isdisjoint(tune)
    assert lpm_ids <= set(held)


def test_lpm_frames_are_only_slide_positives(data):
    rows = _assemble(data, 'whiteboard', {'w000': 'whiteboard'}, lpm_dir=data['lpm'])
    assert not [r for r in rows if r.set == 'lpm']


# ------------------------------------------------------------------ "of" is not "with"


def test_a_photo_judged_contains_a_board_is_a_negative(data):
    verdicts = {'w000': 'whiteboard', 'w001': 'contains', 's000': 'slide', 's001': 'contains'}
    for kind, positive, negative in (('whiteboard', 'w000', 'w001'), ('slide', 's000', 's001')):
        by_id = {r.id: r for r in _assemble(data, kind, verdicts)}
        assert by_id[f'oi:{positive}'].positive_for == {kind}
        assert by_id[f'oi:{positive}'].role == 'positive'
        assert by_id[f'oi:{negative}'].positive_for == frozenset()
        assert by_id[f'oi:{negative}'].role == 'hard_negative'
        assert by_id[f'oi:{negative}'].restriction == 'fit'


def test_the_open_images_label_alone_makes_nothing_a_positive(data):
    rows = _assemble(data, 'whiteboard', {})
    assert not [r for r in rows if r.set == 'openimages']
    assert not [r for r in rows if r.positive_for]


def test_neither_is_a_judged_ordinary_negative_and_the_other_kind_is_left_out(data):
    verdicts = {'w000': 'neither', 'w001': 'slide', 's000': 'whiteboard', 'b000': 'whiteboard'}
    by_id = {r.id: r for r in _assemble(data, 'whiteboard', verdicts)}
    assert by_id['oi:w000'].role == 'judged_ordinary'
    assert by_id['oi:w000'].positive_for == frozenset()
    assert 'oi:w001' not in by_id
    assert by_id['oi:s000'].positive_for == {'whiteboard'}
    assert by_id['oi:b000'].positive_for == {'whiteboard'}


def test_an_unknown_verdict_or_unknown_photo_is_refused(data):
    with pytest.raises(ValueError, match='verdict'):
        _assemble(data, 'slide', {'s000': 'maybe'})
    with pytest.raises(ValueError, match='not a candidate'):
        _assemble(data, 'slide', {'t000': 'slide'})
    with pytest.raises(ValueError, match='not a candidate'):
        _assemble(data, 'slide', {'zzz': 'contains'})


def test_coco_negatives_are_seeded_and_match_the_screenshot_run(data):
    a = _assemble(data, 'slide', {}, coco_n=12, seed=7)
    b = _assemble(data, 'slide', {}, coco_n=12, seed=7)
    c = _assemble(data, 'slide', {}, coco_n=12, seed=8)
    assert [r.id for r in a] == [r.id for r in b]
    assert [r.id for r in a] != [r.id for r in c]
    assert len(a) == 12
    assert {r.role for r in a} == {'ordinary'}
    assert all(r.id == f'coco:{r.path.rsplit("/", 1)[-1]}' for r in a)


# ------------------------------------------------------------------ the stop rule and the registration


def test_fewer_than_100_judged_positives_stops_the_run(data):
    verdicts = {f'w{i:03}': 'whiteboard' for i in range(60)}
    rows = _assemble(data, 'whiteboard', verdicts, lpm_dir=data['lpm'])
    with pytest.raises(fit.TooFewPositivesError, match='100'):
        kws.check_judged_positives(rows, 'whiteboard')
    kws.check_judged_positives(rows, 'whiteboard', minimum=60)


def test_numbers_only_frames_do_not_count_toward_the_stop_rule(data):
    rows = _assemble(data, 'slide', {'s000': 'slide'}, lpm_dir=data['lpm'])
    with pytest.raises(fit.TooFewPositivesError):
        kws.check_judged_positives(rows, 'slide', minimum=7)
    kws.check_judged_positives(rows, 'slide', minimum=1)


def test_both_kinds_are_registered_with_the_shipped_meanings():
    for kind in ('whiteboard', 'slide'):
        spec = fit.KINDS[kind]
        assert spec.meaning == kind
        assert spec.added_phrases == ()
        assert fit.shipped_meaning(spec.meaning)['phrases']


def test_the_candidates_are_the_board_and_presentation_photos(data):
    found = kws.candidates(data['pin'], data['tmp'] / 'oi')
    assert {c['id'] for c in found} == (
        {f'w{i:03}' for i in range(60)} | {f's{i:03}' for i in range(60)} | {'b000'}
    )
    assert all(c['path'].endswith(f'{c["id"]}.jpg') for c in found)
    assert kws.JUDGE_QUESTION in kws.JUDGE_PROMPT


# ------------------------------------------------------------------ the shared script accepts the rows end to end


def test_the_rows_run_through_the_shared_fit_with_the_cards_floor(data):
    rng = np.random.default_rng(3)
    verdicts = {f'w{i:03}': 'whiteboard' for i in range(60)}
    rows = _assemble(data, 'whiteboard', verdicts, coco_n=40)
    vectors = {}
    for r in rows:
        v = rng.normal(size=8) + (3.0 * np.eye(8)[0] if 'whiteboard' in r.positive_for else 0)
        vectors[r.id] = (v / np.linalg.norm(v)).astype(np.float32)
    phrases = {'shipped': np.eye(8, dtype=np.float32)[:2], 'added': np.zeros((0, 8), np.float32)}
    with pytest.raises(fit.TooFewPositivesError, match='300'):
        fit.run_kind(rows, 'whiteboard', vectors, phrases, shipped_cut=None)
    assert kws.MIN_TRAIN_POSITIVES == 50
    with pytest.raises(fit.TooFewPositivesError, match='fewer than 50'):  # 30 in the tune half
        kws.run_kind_with_card_floor(rows, 'whiteboard', vectors, phrases, shipped_cut=None)
    result = kws.run_kind_with_card_floor(
        rows, 'whiteboard', vectors, phrases, shipped_cut=None, min_positives=20
    )
    assert result.report['tune_positives'] == 30
    assert result.report['held_positives'] == 30
    assert result.report['arms']['probe']['held']['recall']['rate'] >= 0.9


def test_the_driver_hands_the_shared_commands_the_registered_kinds(data, capsys):
    rows = _assemble(data, 'whiteboard', {'w000': 'whiteboard', 'w001': 'contains'})
    path = data['tmp'] / 'rows.json'
    fit.write_rows(path, rows)
    assert kws.main(['dry-run', '--rows', str(path), '--kind', 'whiteboard']) == 0
    out = json.loads(capsys.readouterr().out)
    assert out['rows'] == len(rows)
    assert out['positives'] == 1


def test_the_rows_command_writes_the_file_and_signals_a_short_stop(data, capsys):
    out = data['tmp'] / 'rows_slide.json'
    verdicts = _verdicts(data['tmp'] / 'vv.json', s000='slide', s001='contains')
    code = kws.main(
        [
            'rows', '--kind', 'slide', '--out', str(out), '--verdicts', str(verdicts),
            '--oi-pin', str(data['pin']), '--oi-dir', str(data['tmp'] / 'oi'),
            '--coco-dir', str(data['coco']), '--coco-n', '5',
        ]
    )  # fmt: skip
    assert code == kws.EXIT_STOP
    assert len(fit.read_rows(out)) == 7
    assert 'STOP' in capsys.readouterr().err


def test_the_fit_command_runs_with_the_cards_floor(data, monkeypatch):
    monkeypatch.setattr(fit, 'run_kind', fit.run_kind)  # main() swaps it; the fixture restores it
    monkeypatch.setattr(kws, 'MIN_TRAIN_POSITIVES', 20)
    rng = np.random.default_rng(5)
    rows = _assemble(data, 'whiteboard', {f'w{i:03}': 'whiteboard' for i in range(60)}, coco_n=40)
    ids = [r.id for r in rows]
    vecs = np.stack(
        [rng.normal(size=8) + (3.0 * np.eye(8)[0] if r.positive_for else 0) for r in rows]
    ).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    work = data['tmp'] / 'work'
    work.mkdir()
    for model in fit.MODELS:
        np.savez(fit.vector_path(work, model.key), ids=np.array(ids), vectors=vecs)
        np.savez(
            fit.phrase_path(work, model.key, 'whiteboard'),
            shipped=np.eye(8, dtype=np.float32)[:2],
            added=np.zeros((0, 8), np.float32),
        )
    fit.write_rows(work / 'rows.json', rows)
    code = kws.main(
        ['fit', '--rows', str(work / 'rows.json'), '--vectors-dir', str(work),
         '--kind', 'whiteboard', '--out-dir', str(work / 'out')]
    )  # fmt: skip
    assert code == 0
    report = json.loads((work / 'out' / 'report_whiteboard.json').read_text())
    assert set(report['models']) == {m.key for m in fit.MODELS}
