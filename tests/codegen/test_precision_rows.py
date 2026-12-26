"""The contract check of the precision evidence: one row per case, and the bars of a text reading row."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import precision_accuracy_contract as gen
import pytest


if TYPE_CHECKING:
    from pathlib import Path


DET = 'eb13b44b25bb36f89528b68720af8a61d9cf381176107f465db1757b65d086e1'
OTHER = '0' * 64


def entry(**over: Any) -> dict[str, Any]:
    """One accuracy row that passes: 0.5 at FP32 and at FP16."""
    row: dict[str, Any] = {
        'network': 'ocr_det',
        'model': 'paddleocr_det_trt_uint8',
        'weights_sha256': DET,
        'executor': 'tensorrt',
        'precision': 'fp16',
        'card_class': 'sm86',
        'card': 'NVIDIA RTX A6000',
        'metric': 'det_line_hmean',
        'source': 'product_path',
        'fp32_value': 0.5,
        'served_value': 0.5,
        'ratio': 1.0,
        'delta_points': 0.0,
        'dataset': {
            'name': 'cocotext400',
            'unit': 'photos',
            'items': 400,
            'files': [{'name': 'list.txt', 'sha256': OTHER}],
        },
        'tool_commit': 'abc',
        'measured_on': '2026-12-26',
    }
    return row | over


def agreement(set_id: str = 'large', **over: Any) -> dict[str, Any]:
    """One text reading row that clears every floor: 999 of 1000 lines found, 960 identical, 970 of 980 sure ones."""
    large = set_id == 'large'
    row: dict[str, Any] = {
        'network': 'ocr_det',
        'model': 'paddleocr_det_trt_uint8',
        'weights_sha256': DET,
        'executor': 'tensorrt',
        'precision': 'fp16',
        'card_class': 'sm86',
        'card': 'NVIDIA RTX A6000',
        'dataset': {
            'name': set_id,
            'unit': 'photos',
            'items': 400,
            'files': [{'name': 'list.txt', 'sha256': OTHER}],
        },
        'fp32_lines': 1000,
        'lines_found': 999,
        'lines_found_share': 0.999,
        'lines_found_floor': 0.985,
        'lines_found_pooled_floor': 0.99,
        'identical_lines': 960,
        'identical_share': 960 / 999,
        'identical_floor': 0.9 if large else None,
        'sure_lines': 980,
        'sure_identical_lines': 970,
        'sure_identical_share': 970 / 980,
        'sure_identical_floor': 0.95 if large else None,
        'photos_without_fp32_lines': 100,
        'false_lines': 0,
        'false_lines_per_100': 0.0,
        'false_lines_per_100_ceiling': 1.0,
        'fp16_non_finite': 0,
        'fp16_non_finite_ceiling': 0,
        'tool_commit': 'abc',
        'measured_on': '2026-12-26',
    }
    return row | over


def all_sets(**over: Any) -> list[dict[str, Any]]:
    return [agreement(s, **over) for s in ('cocotext400', 'textocr400', 'coco200', 'large')]


def with_large(**over: Any) -> list[dict[str, Any]]:
    return [*all_sets()[:3], agreement('large', **over)]


def folder(base: Path, name: str, entries: list[dict[str, Any]], rows: list[dict[str, Any]]) -> str:
    (base / name).mkdir()
    (base / name / 'rows.json').write_text(json.dumps({'entries': entries, 'agreement': rows}))
    return name


def refusal(
    tmp_path: Path, rows: list[dict[str, Any]], entries: list[dict[str, Any]] | None = None
) -> str:
    name = folder(tmp_path, 'm', entries or [], rows)
    with pytest.raises(ValueError, match=r'^(rust|tensorrt) ') as raised:
        gen.render((name,), tmp_path)
    return str(raised.value)


def test_passing_rows_are_rendered_beside_the_accuracy_entries(tmp_path: Path) -> None:
    name = folder(tmp_path, 'm', [entry()], all_sets())
    doc = json.loads(gen.render((name,), tmp_path))
    assert doc['entries'] == [entry()]
    assert doc['agreement'] == all_sets()


def test_the_committed_measurements_render_at_schema_2_with_no_text_reading_row() -> None:
    doc = json.loads(gen.render())
    assert set(doc) == {'schema', 'bar', 'entries', 'agreement'}
    assert doc['schema'] == 2
    assert doc['agreement'] == []
    assert {e['source'] for e in doc['entries']} == {'model_harness'}


@pytest.mark.parametrize(
    'other',
    [
        {'card': 'NVIDIA GeForce RTX 3080 Ti'},
        {'dataset': entry()['dataset'] | {'name': 'textocr400'}},
        {'weights_sha256': OTHER},
        {'executor': 'rust'},
    ],
    ids=['card', 'dataset', 'weights', 'executor'],
)
def test_accuracy_rows_that_differ_in_one_part_of_the_key_are_both_kept(
    tmp_path: Path, other: dict[str, Any]
) -> None:
    name = folder(tmp_path, 'm', [entry(), entry(**other)], [])
    assert len(json.loads(gen.render((name,), tmp_path))['entries']) == 2


@pytest.mark.parametrize(
    'other',
    [{'card': 'NVIDIA GeForce RTX 3080 Ti'}, {'weights_sha256': OTHER}],
    ids=['card', 'weights'],
)
def test_text_reading_rows_of_another_card_or_weights_are_their_own_row_set(
    tmp_path: Path, other: dict[str, Any]
) -> None:
    name = folder(tmp_path, 'm', [], all_sets() + all_sets(**other))
    assert len(json.loads(gen.render((name,), tmp_path))['agreement']) == 8


def test_the_same_key_twice_is_refused_even_across_two_measurement_folders(tmp_path: Path) -> None:
    names = (folder(tmp_path, 'a', [entry()], []), folder(tmp_path, 'b', [entry()], []))
    with pytest.raises(ValueError, match='listed twice'):
        gen.render(names, tmp_path)
    assert 'listed twice' in refusal(tmp_path, [*all_sets(), agreement('large')])


@pytest.mark.parametrize(
    'field',
    [
        'fp32_lines',
        'lines_found',
        'identical_lines',
        'identical_share',
        'sure_identical_lines',
        'sure_identical_share',
        'false_lines',
        'false_lines_per_100',
        'fp16_non_finite',
        'lines_found_floor',
        'identical_floor',
    ],
)
def test_a_row_without_a_field_is_refused_by_name(tmp_path: Path, field: str) -> None:
    rows = all_sets()
    del rows[3][field]
    assert f'{field} is missing' in refusal(tmp_path, rows)


def test_an_unknown_field_is_refused_by_name(tmp_path: Path) -> None:
    assert 'surprise is not a field' in refusal(tmp_path, with_large(surprise=1))


@pytest.mark.parametrize(
    ('over', 'field'),
    [
        (
            {'lines_found': 984, 'lines_found_share': 0.984, 'identical_share': 960 / 984},
            'lines_found_share',
        ),
        ({'identical_lines': 899, 'identical_share': 899 / 999}, 'identical_share'),
        ({'sure_identical_lines': 930, 'sure_identical_share': 930 / 980}, 'sure_identical_share'),
        ({'false_lines': 5, 'false_lines_per_100': 5.0}, 'false_lines_per_100'),
        ({'fp16_non_finite': 1}, 'fp16_non_finite'),
    ],
    ids=['lines-found', 'identical', 'sure-identical', 'false-lines', 'non-finite'],
)
def test_a_figure_past_its_bar_is_refused_by_name(
    tmp_path: Path, over: dict[str, Any], field: str
) -> None:
    assert f': {field} ' in refusal(tmp_path, with_large(**over))


def test_each_set_may_pass_while_the_pooled_lines_found_does_not(tmp_path: Path) -> None:
    rows = all_sets(lines_found=986, lines_found_share=0.986, identical_share=960 / 986)
    message = refusal(tmp_path, rows)
    assert 'pooled lines found 0.986' in message
    assert 'lines_found_pooled_floor' in message


def test_figures_exactly_at_their_bars_pass(tmp_path: Path) -> None:
    rows = with_large(
        lines_found=985,
        lines_found_share=0.985,
        identical_lines=887,
        identical_share=887 / 985,
        sure_lines=900,
        sure_identical_lines=855,
        sure_identical_share=0.95,
        false_lines=4,
        false_lines_per_100=4.0,
    )
    # 3 * 999 + 985 of 4000 is 0.9955, and 4 false lines over 400 photos is 1 per 100; 887 of 985 is 0.9005
    name = folder(tmp_path, 'm', [], rows)
    assert gen.render((name,), tmp_path)


def test_false_lines_are_judged_over_every_photo_where_fp32_finds_none(tmp_path: Path) -> None:
    rows = with_large(false_lines=5, false_lines_per_100=5.0)  # 5 over 400 photos of the four sets
    assert 'false_lines_per_100 1.25' in refusal(tmp_path, rows)


@pytest.mark.parametrize(
    'field', ['lines_found_floor', 'identical_floor', 'false_lines_per_100_ceiling']
)
def test_a_row_cannot_loosen_its_own_bar(tmp_path: Path, field: str) -> None:
    loose = 100.0 if field.endswith('ceiling') else 0.1
    assert f': {field} ' in refusal(tmp_path, with_large(**{field: loose}))


def test_a_share_that_is_not_its_counts_share_is_refused(tmp_path: Path) -> None:
    assert ': identical_share ' in refusal(tmp_path, with_large(identical_share=0.99))


def test_large_photos_with_no_sure_line_cannot_pass(tmp_path: Path) -> None:
    rows = with_large(sure_lines=0, sure_identical_lines=0, sure_identical_share=None)
    assert 'sure_identical_share' in refusal(tmp_path, rows)


def test_a_row_set_with_a_set_missing_is_refused_by_name(tmp_path: Path) -> None:
    assert 'no row for the set textocr400' in refusal(
        tmp_path, [r for r in all_sets() if r['dataset']['name'] != 'textocr400']
    )


def test_a_set_outside_the_four_is_refused(tmp_path: Path) -> None:
    rows = [*all_sets(), agreement('holiday')]
    assert 'holiday' in refusal(tmp_path, rows)


def test_the_check_command_fails_and_names_the_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    folder(tmp_path, 'm', [], with_large(fp16_non_finite=2))
    monkeypatch.setattr(gen, 'BENCH', tmp_path)
    monkeypatch.setattr(gen, 'MEASUREMENTS', ('m',))
    assert gen.main(['--check']) == 1
    assert 'fp16_non_finite 2' in capsys.readouterr().err


def test_a_network_that_reads_no_text_is_refused(tmp_path: Path) -> None:
    assert "network 'ocr_dett' is not" in refusal(tmp_path, all_sets(network='ocr_dett'))
