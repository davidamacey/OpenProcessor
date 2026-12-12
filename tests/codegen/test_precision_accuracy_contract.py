"""precision_accuracy_contract.py: the evidence file is rendered from the committed measurements, never by hand."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

import precision_accuracy_contract as gen
import pytest


if TYPE_CHECKING:
    from pathlib import Path


COMMITTED = json.loads(gen.OUT.read_text(encoding='utf-8'))
SHA = re.compile(r'[0-9a-f]{64}')


def test_the_committed_file_is_what_the_generator_renders() -> None:
    assert gen.OUT.read_text(encoding='utf-8') == gen.render()
    assert gen.main(['--check']) == 0


def test_a_stale_file_fails_the_check(tmp_path: Path) -> None:
    stale = tmp_path / 'precision_accuracy.json'
    stale.write_text('{}\n', encoding='utf-8')
    assert gen.main(['--check', '--out', str(stale)]) == 1


def test_every_entry_is_consistent_with_its_scores() -> None:
    assert COMMITTED['bar'] == gen.BAR
    for e in COMMITTED['entries']:
        assert e['metric'] in gen.METRICS
        assert gen.METRICS[e['metric']]['network'] == e['network']
        assert gen.ratio_of(e['metric'], e['fp32_value'], e['served_value']) == pytest.approx(
            e['ratio'], abs=1e-12
        )
        assert SHA.fullmatch(e['weights_sha256'])
        assert all(SHA.fullmatch(f['sha256']) for f in e['dataset']['files'])


def test_both_executors_and_every_metric_have_a_row() -> None:
    keys = {(e['network'], e['executor'], e['metric']) for e in COMMITTED['entries']}
    assert len(keys) == len(COMMITTED['entries']) == 8
    assert {k[1] for k in keys} == {'rust', 'tensorrt'}


def test_an_error_rate_ratio_is_fp32_error_over_served_error() -> None:
    assert gen.ratio_of('rec_cer', 0.01, 0.02) == pytest.approx(0.5)
    assert gen.ratio_of('rec_word_accuracy', 0.9, 0.45) == pytest.approx(0.5)
    assert (
        gen.delta_points_of('rec_cer', 0.01, 0.02) < 0 < gen.delta_points_of('rec_cer', 0.02, 0.01)
    )


def test_the_measured_ocr_cells_all_pass_the_bar() -> None:
    entries: list[dict[str, Any]] = COMMITTED['entries']
    assert all(e['ratio'] >= gen.BAR for e in entries)
