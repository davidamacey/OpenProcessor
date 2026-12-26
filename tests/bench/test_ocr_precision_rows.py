"""Offline tests of the tools that turn an FP32 against FP16 run of the engine into evidence rows (no engine, no GPU)."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from scripts.bench import (
    ocr_precision_accuracy as acc,
    ocr_precision_compare as compare,
    ocr_precision_rows as rows_tool,
    ocr_precision_run as runner,
)
from scripts.codegen import _precision_rows as rules
from src.clients.frame_engine import EngineAnswer
from src.domain import frame_engine_outputs as out


if TYPE_CHECKING:
    from types import ModuleType


DET, REC = 'paddleocr_det_trt_uint8', 'paddleocr_rec_trt_uint8'
SETS = ('cocotext400', 'textocr400', 'coco200', 'large')
CODEGEN = Path(__file__).resolve().parents[2] / 'scripts' / 'codegen'


def contract(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The contract script, loaded as its hook runs it: from its own folder."""
    monkeypatch.syspath_prepend(str(CODEGEN))
    return importlib.import_module('precision_accuracy_contract')


def table(
    photos: int,
    all_: tuple[int, int, int],
    sure: tuple[int, int],
    none: tuple[int, int],
) -> dict[str, Any]:
    """One set table of ``summary.json``: (FP32 lines, found, identical), (sure found, identical), (empty, false)."""
    full = {'fp32_lines': all_[0], 'matched': all_[1], 'equal_text': all_[2]}
    return {
        'photos': photos,
        'all': full if any(all_) or none[1] else {'fp32_lines': 0, 'fp16_lines': 0},
        'sure': {'fp32_lines': sure[0], 'matched': sure[0], 'equal_text': sure[1]}
        if sure[0]
        else {'fp32_lines': 0, 'fp16_lines': 0},
        'photos_fp32_none': none[0],
        'fp16_lines_where_fp32_none': none[1],
    }


def summary() -> dict[str, Any]:
    """The figures of the run of 24 December (``10_fp16_ocr_accuracy.md``), with the two counts per set it lacked
    on the small sets set to zero false lines."""
    score = {'fp32': 0.5407, 'fp16': 0.5400, 'kept': 0.9987}
    accuracy = dict.fromkeys(
        ('det_word_hmean', 'det_line_hmean', 'e2e_line_hmean', 'e2e_word_accuracy'), score
    )
    return {
        'failed': {'fp32_run1/cocotext400': [], 'fp16_run1/cocotext400': []},
        'sets': {
            'cocotext400': table(400, (3053, 3044, 2964), (2803, 2752), (50, 0)),
            'textocr400': table(400, (7044, 7036, 6818), (6534, 6379), (20, 0)),
            'coco200': table(200, (342, 340, 325), (260, 253), (80, 0)),
            'large_text': table(373, (2077, 2058, 1928), (1415, 1372), (0, 0)),
            'large_no_text': table(175, (0, 0, 0), (0, 0), (175, 1)),
        },
        'accuracy': {'cocotext400': accuracy, 'textocr400': accuracy},
    }


def metrics_page(
    *, non_finite: int = 0, precision: str = 'fp16', executor: str = 'tensorrt'
) -> str:
    lines = []
    for model in (DET, REC):
        lines.append(f'op_frame_engine_model_fp16_non_finite_total{{model="{model}"}} {non_finite}')
        lines.append(
            f'op_frame_engine_model_accuracy_ratio{{model="{model}",executor="{executor}",'
            f'precision="{precision}",metric="none",card="",dataset=""}} -1.0'
        )
    return '\n'.join([*lines, '# EOF', ''])


def inputs(
    tmp_path: Path, doc: dict[str, Any], before: str | None = None, after: str | None = None
) -> list[str]:
    """The tool's command line over a small run folder."""
    (tmp_path / 'summary.json').write_text(json.dumps(doc))
    (tmp_path / 'before.txt').write_text(metrics_page() if before is None else before)
    (tmp_path / 'after.txt').write_text(metrics_page() if after is None else after)
    args = []
    for flag, model, digest in (('--det-model', DET, 'a' * 64), ('--rec-model', REC, 'b' * 64)):
        (tmp_path / model).mkdir(exist_ok=True)
        (tmp_path / model / 'model.json').write_text(json.dumps({'source': {'sha256': digest}}))
        args += [flag, str(tmp_path / model)]
    for set_id in SETS:
        (tmp_path / f'{set_id}.txt').write_text(f'{set_id}/1.jpg\n')
        args += ['--dataset-file', f'{set_id}={tmp_path / f"{set_id}.txt"}']
    (tmp_path / 'measured').mkdir(exist_ok=True)
    return [
        *args,
        '--summary', str(tmp_path / 'summary.json'),
        '--metrics-before', str(tmp_path / 'before.txt'),
        '--metrics-after', str(tmp_path / 'after.txt'),
        '--out', str(tmp_path / 'measured' / 'rows.json'),
        '--executor', 'tensorrt',
        '--card', 'NVIDIA RTX A6000',
        '--card-class', 'sm86',
        '--tool-commit', 'abc',
        '--measured-on', '2026-12-26',
    ]  # fmt: skip


def written(tmp_path: Path) -> dict[str, Any]:
    return json.loads((tmp_path / 'measured' / 'rows.json').read_text())


def agreement_row(doc: dict[str, Any], network: str, set_id: str) -> dict[str, Any]:
    (row,) = [
        r for r in doc['agreement'] if r['network'] == network and r['dataset']['name'] == set_id
    ]
    return row


def test_a_results_file_becomes_rows_the_contract_takes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert rows_tool.main(inputs(tmp_path, summary())) == 0
    doc = written(tmp_path)
    assert len(doc['agreement']) == 8  # two networks, four sets
    assert len(doc['entries']) == 8  # four scores, on the two sets with true text
    assert {e['source'] for e in doc['entries']} == {'product_path'}
    for network in ('ocr_det', 'ocr_rec'):  # what the engine needs to switch a network on
        assert rules.passing_cases(doc['entries'], doc['agreement'], network, 'tensorrt')
    assert (
        json.loads(contract(monkeypatch).render(('measured',), tmp_path))['agreement']
        == doc['agreement']
    )


def test_the_large_row_joins_the_photos_with_and_without_lines(tmp_path: Path) -> None:
    rows_tool.main(inputs(tmp_path, summary()))
    row = agreement_row(written(tmp_path), 'ocr_rec', 'large')
    assert (row['fp32_lines'], row['lines_found'], row['identical_lines']) == (2077, 2058, 1928)
    assert (row['sure_lines'], row['sure_identical_lines']) == (1415, 1372)
    assert (row['photos_without_fp32_lines'], row['false_lines']) == (175, 1)
    assert row['lines_found_share'] == pytest.approx(0.99085, abs=1e-4)
    assert row['identical_share'] == pytest.approx(0.9368, abs=1e-4)
    assert row['sure_identical_share'] == pytest.approx(0.9696, abs=1e-4)
    assert row['dataset']['items'] == 548
    assert row['identical_floor'] == 0.9
    assert agreement_row(written(tmp_path), 'ocr_rec', 'coco200')['identical_floor'] is None


def test_a_row_names_its_weights_by_the_models_own_digest(tmp_path: Path) -> None:
    rows_tool.main(inputs(tmp_path, summary()))
    doc = written(tmp_path)
    assert agreement_row(doc, 'ocr_det', 'large')['weights_sha256'] == 'a' * 64
    assert {(e['network'], e['weights_sha256'], e['metric']) for e in doc['entries']} == {
        ('ocr_det', 'a' * 64, 'det_line_hmean'),
        ('ocr_det', 'a' * 64, 'det_word_hmean'),
        ('ocr_rec', 'b' * 64, 'e2e_line_hmean'),
        ('ocr_rec', 'b' * 64, 'e2e_word_accuracy'),
    }


def test_the_overflow_counter_of_the_run_is_taken_and_fails_the_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = inputs(tmp_path, summary(), metrics_page(non_finite=1), metrics_page(non_finite=3))
    assert rows_tool.main(args) == 1
    assert agreement_row(written(tmp_path), 'ocr_det', 'large')['fp16_non_finite'] == 2
    assert 'fp16_non_finite 2 is above' in capsys.readouterr().err


@pytest.mark.parametrize(
    ('after', 'word'),
    [
        (metrics_page(precision='fp32'), 'fp16'),
        (metrics_page(executor='rust'), 'tensorrt'),
        (
            '\n'.join(x for x in metrics_page().splitlines() if 'non_finite' not in x),
            'op_frame_engine_model_fp16_non_finite_total',
        ),
    ],
    ids=['fp32-arm', 'other-executor', 'no-counter'],
)
def test_a_metrics_page_that_does_not_show_the_fp16_arm_makes_no_row(
    tmp_path: Path, after: str, word: str
) -> None:
    with pytest.raises(SystemExit, match=word):
        rows_tool.main(inputs(tmp_path, summary(), after=after))
    assert not (tmp_path / 'measured' / 'rows.json').exists()


def test_a_counter_that_went_back_means_a_restart_and_makes_no_row(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match='restarted'):
        rows_tool.main(inputs(tmp_path, summary(), before=metrics_page(non_finite=4)))


def test_a_photo_that_failed_makes_no_row(tmp_path: Path) -> None:
    doc = summary()
    doc['failed']['fp16_run1/cocotext400'] = ['a.jpg: call_error']
    with pytest.raises(SystemExit, match=r'a\.jpg'):
        rows_tool.main(inputs(tmp_path, doc))


def test_a_results_file_without_a_figure_is_refused_by_its_path(tmp_path: Path) -> None:
    doc = summary()
    del doc['sets']['coco200']['photos_fp32_none']
    with pytest.raises(SystemExit, match=r'sets\.coco200\.photos_fp32_none'):
        rows_tool.main(inputs(tmp_path, doc))


# ------------------------------------------------------------------ the chain: answers -> summary -> rows


def line(text: str, rec: float = 0.9) -> dict[str, Any]:
    quad = [[0.0, 0.0], [100.0, 0.0], [100.0, 20.0], [0.0, 20.0]]
    return {'quad': quad, 'text': text, 'rec': rec, 'char_min': rec, 'score': 0.8}


def answer(name: str, lines: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'file': name,
        'status': 'ok',
        'route': 'gpu',
        'ok': True,
        'branches': {},
        'size': [640, 480],
        'overflow': 0,
        'lines': lines,
    }


def run_folder(root: Path) -> Path:
    """Five arms over five tiny sets: one line everywhere, one large photo and one COCO photo without any."""
    sets: dict[str, list[tuple[str, list[dict[str, Any]]]]] = {
        'large_candidates': [('big/1.jpg', [line('STOP')])],
        'large_extra': [('big/2.jpg', [])],
        'cocotext400': [('c/000000000007.jpg', [line('STOP')])],
        'textocr400': [('t/abc.jpg', [line('STOP')])],
        'coco200': [('k/1.jpg', [line('STOP')]), ('k/2.jpg', [])],
    }
    arms = ('fp32_run1', 'fp32_run2', 'fp32_run3_reversed', 'fp16_run1', 'fp16_run2_reversed')
    for arm in arms:
        (root / 'answers' / arm).mkdir(parents=True)
        for name, photos in sets.items():
            text = ''.join(json.dumps(answer(f, lines)) + '\n' for f, lines in photos)
            (root / 'answers' / arm / f'{name}.jsonl').write_text(text)
    box = [0, 0, 100, 20]
    (root / 'coco_text.json').write_text(
        json.dumps(
            {
                'imgToAnns': {'7': [1]},
                'anns': {
                    '1': {
                        'bbox': box,
                        'legibility': 'legible',
                        'language': 'english',
                        'utf8_string': 'STOP',
                    }
                },
            }
        )
    )
    (root / 'textocr.json').write_text(
        json.dumps(
            {'imgToAnns': {'abc': ['x']}, 'anns': {'x': {'bbox': box, 'utf8_string': 'STOP'}}}
        )
    )
    return root


def compared(root: Path) -> dict[str, Any]:
    args = [
        '--run',
        str(root),
        '--coco-text',
        str(root / 'coco_text.json'),
        '--textocr',
        str(root / 'textocr.json'),
    ]
    compare.main(args)
    return json.loads((root / 'results' / 'summary.json').read_text())


def test_the_comparison_counts_false_lines_where_fp32_finds_none(tmp_path: Path) -> None:
    root = run_folder(tmp_path)
    (root / 'answers' / 'fp16_run1' / 'coco200.jsonl').write_text(
        ''.join(json.dumps(answer(f, [line('STOP')])) + '\n' for f in ('k/1.jpg', 'k/2.jpg'))
    )
    coco = compared(root)['sets']['coco200']
    assert (coco['photos_fp32_none'], coco['fp16_lines_where_fp32_none']) == (1, 1)


def test_two_arms_that_do_not_hold_the_same_photos_are_refused(tmp_path: Path) -> None:
    root = run_folder(tmp_path)
    (root / 'answers' / 'fp16_run1' / 'large_extra.jsonl').unlink()
    with pytest.raises(SystemExit, match=r'big/2\.jpg'):
        compared(root)


def test_the_comparisons_output_is_what_the_row_tool_reads(tmp_path: Path) -> None:
    doc = compared(run_folder(tmp_path / 'run'))
    (tmp_path / 'tool').mkdir()
    assert rows_tool.main(inputs(tmp_path / 'tool', doc)) == 0
    large = agreement_row(written(tmp_path / 'tool'), 'ocr_det', 'large')
    assert (large['fp32_lines'], large['lines_found'], large['photos_without_fp32_lines']) == (
        1,
        1,
        1,
    )


def test_an_illegible_textocr_word_is_a_region_nobody_is_judged_on(tmp_path: Path) -> None:
    path = tmp_path / 't.json'
    path.write_text(
        json.dumps(
            {
                'imgToAnns': {'p': ['1', '2']},
                'anns': {
                    '1': {'bbox': [0, 0, 10, 10], 'utf8_string': 'EXIT'},
                    '2': {'bbox': [50, 0, 10, 10], 'utf8_string': '.'},
                },
            }
        )
    )
    truth = acc.textocr_truth(path, ['photos/p.jpg'])['photos/p.jpg']
    assert [w['text'] for w in truth['words']] == ['EXIT']
    assert truth['dont_care'] == [[50, 0, 60, 10]]


def test_the_runner_keeps_each_line_of_an_answer() -> None:
    outputs = {
        out.SIZE: np.array([640, 480]),
        out.OCR_OVERFLOW: np.array([0]),
        out.OCR_QUADS: np.array([[0, 0, 4, 0, 4, 2, 0, 2]], np.float32),
        out.OCR_TEXTS: np.array([b'STOP'], object),
        out.OCR_SCORES: np.array([0.75], np.float32),
        out.OCR_CHAR_MIN: np.array([0.5], np.float32),
        out.OCR_DET_SCORES: np.array([0.625], np.float32),
    }
    row = runner.row_of('a.jpg', EngineAnswer('ok', 'gpu', {'ocr': ('ok', '')}, outputs))
    assert row['size'] == [640, 480]
    assert row['lines'] == [
        {
            'quad': [[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]],
            'text': 'STOP',
            'rec': 0.75,
            'char_min': 0.5,
            'score': 0.625,
        }
    ]
