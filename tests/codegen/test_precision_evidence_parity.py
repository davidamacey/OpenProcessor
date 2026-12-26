"""The Python check of the precision evidence takes and refuses the documents the engine's reader does.

The cases are one file, read here and by ``engine/crates/frame_engine/src/models/accuracy/tests.rs``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from scripts.codegen import _precision_rows as rules


GOLDEN = (
    Path(__file__).resolve().parents[2]
    / 'engine/crates/frame_engine/tests/golden/precision_evidence_cases.json'
)
CASES: dict[str, Any] = json.loads(GOLDEN.read_text(encoding='utf-8'))


def _parent(doc: Any, pointer: str) -> tuple[Any, Any]:
    """The container a JSON pointer's last segment is in, and that segment as its index or key."""
    *way, last = pointer.lstrip('/').split('/')
    at = doc
    for part in way:
        at = at[int(part)] if isinstance(at, list) else at[part]
    return at, int(last) if isinstance(at, list) else last


def _document(case: dict[str, Any]) -> dict[str, Any]:
    doc: dict[str, Any] = copy.deepcopy(CASES['base'])
    for op in case['patch']:
        if 'set' in op:
            at, key = _parent(doc, op['set'])
            at[key] = copy.deepcopy(op['value'])
        elif 'remove' in op:
            at, key = _parent(doc, op['remove'])
            del at[key]
        else:
            at, key = _parent(doc, op['copy'])
            at.append(copy.deepcopy(at[key]))
    return doc


@pytest.mark.parametrize('case', CASES['cases'], ids=[c['name'] for c in CASES['cases']])
def test_a_document_is_taken_or_refused_as_the_case_says(case: dict[str, Any]) -> None:
    problems = rules.file_problems(_document(case))
    if case['accept']:
        assert problems == []
    else:
        assert problems
        assert case.get('says', '') in ' | '.join(problems)


def _full_row_set(network: str, **over: Any) -> tuple[list[Any], list[Any]]:
    """The base rows as a full row set of ``network``: both scores on both truth sets, the four agreement rows."""
    metrics = {
        'ocr_det': ('det_line_hmean', 'det_word_hmean'),
        'ocr_rec': ('e2e_line_hmean', 'e2e_word_accuracy'),
    }[network]
    base = CASES['base']
    entries = [
        base['entries'][0]
        | {'network': network, 'metric': metric}
        | {'dataset': base['entries'][0]['dataset'] | {'name': set_id}}
        | over
        for metric in metrics
        for set_id in ('cocotext400', 'textocr400')
    ]
    agreement = [row | {'network': network} | over for row in base['agreement']]
    return entries, agreement


@pytest.mark.parametrize('network', ['ocr_det', 'ocr_rec'])
def test_a_full_row_set_is_a_passing_case_of_its_network_and_executor_only(network: str) -> None:
    entries, agreement = _full_row_set(network)
    other = 'ocr_rec' if network == 'ocr_det' else 'ocr_det'
    assert rules.passing_cases(entries, agreement, network, 'tensorrt') == [
        (entries[0]['weights_sha256'], 'sm86')
    ]
    assert rules.passing_cases(entries, agreement, network, 'rust') == []
    assert rules.passing_cases(entries, agreement, other, 'tensorrt') == []


def test_one_missed_score_fails_the_case_and_a_missing_one_leaves_no_row_set() -> None:
    entries, agreement = _full_row_set('ocr_det')
    missed = [*entries[1:], entries[0] | {'served_value': 0.4945, 'ratio': 0.989}]
    assert rules.passing_cases(missed, agreement, 'ocr_det', 'tensorrt') == []
    assert rules.passing_cases(entries[1:], agreement, 'ocr_det', 'tensorrt') == []
    assert rules.passing_cases(entries, [], 'ocr_det', 'tensorrt') == []


def test_the_model_harness_rows_are_no_row_set() -> None:
    entries, agreement = _full_row_set('ocr_det', source='model_harness')
    entries = [e | {'source': 'model_harness'} for e in entries]
    agreement = [{k: v for k, v in row.items() if k != 'source'} for row in agreement]
    assert rules.passing_cases(entries, agreement, 'ocr_det', 'tensorrt') == []


def test_the_committed_evidence_switches_nothing() -> None:
    committed = json.loads(
        (Path(__file__).resolve().parents[2] / 'contracts/json/precision_accuracy.json').read_text()
    )
    assert rules.file_problems(committed) == []
    for network in ('ocr_det', 'ocr_rec'):
        for executor in ('rust', 'tensorrt'):
            assert (
                rules.passing_cases(committed['entries'], committed['agreement'], network, executor)
                == []
            )
