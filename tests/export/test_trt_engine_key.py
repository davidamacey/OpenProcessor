"""export/trt/engine_key.py: the key of an engine and every refusal of plan 09 section 4.4.

The refusals are checked on a folder written to disk, one case per field, with both values in the text, and the
cases are the shared golden file the Rust reader replays (``scripts/codegen/frame_engine_trt_goldens.py``).
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'export'))

from trt import engine_key as ek

from scripts.codegen import frame_engine_trt_goldens as goldens


GOLDEN = json.loads(goldens.GOLDEN.read_text())
CASES = {case['name']: case for case in GOLDEN['cases']}


def _expected(case: dict[str, Any]) -> ek.Expected:
    return ek.Expected(
        **{**case['expected'], 'shapes': tuple(tuple(s) for s in case['expected']['shapes'])}
    )


def _check(case: dict[str, Any], tmp_path: Path) -> ek.EngineRefusalError | None:
    folder = tmp_path / case['folder']
    goldens.write_folder(folder, case['files'])
    try:
        ek.check_engine(folder, _expected(case))
    except ek.EngineRefusalError as refusal:
        return refusal
    return None


def test_the_golden_file_is_what_the_writer_derives() -> None:
    assert goldens.GOLDEN.read_text() == goldens.render(goldens.document())


@pytest.mark.parametrize('name', sorted(CASES))
def test_every_case_gets_the_refusal_the_golden_records(name: str, tmp_path: Path) -> None:
    case = CASES[name]
    got = _check(case, tmp_path)
    want = case['refusal']
    if want is None:
        assert got is None
    else:
        assert got is not None, f'{name}: the engine was accepted'
        assert {
            'status': got.status,
            'field': got.field,
            'expected': got.expected,
            'found': got.found,
        } == want


@pytest.mark.parametrize(
    ('name', 'status', 'field'),
    [
        ('no_engine_json', 'missing', 'engine.json'),
        ('no_engine_plan', 'missing', 'engine.plan'),
        ('engine_json_not_json', 'corrupt', 'engine.json'),
        ('engine_json_missing_field', 'corrupt', 'engine.json'),
        ('other_schema', 'stale', 'schema_version'),
        ('plan_bytes_changed', 'corrupt', 'plan_sha256'),
        ('tampered_trt_version_under_the_old_key', 'corrupt', 'key'),
        ('folder_renamed', 'corrupt', 'key'),
        ('other_model', 'stale', 'model'),
        ('other_version', 'stale', 'version'),
        ('model_json_changed', 'stale', 'model_json_sha256'),
        ('safetensors_changed', 'stale', 'safetensors_sha256'),
        ('source_changed', 'stale', 'source_sha256'),
        ('other_trt_version', 'stale', 'trt.version'),
        ('other_compute_capability', 'stale', 'card.compute_capability'),
        ('other_card_same_capability', 'stale', 'card.name'),
        ('other_precision', 'stale', 'build.precision'),
        ('strict_fp32_asked_for_tf32_engine', 'stale', 'build.tf32'),
        ('shape_without_a_profile', 'stale', 'profiles'),
        ('batch_above_the_profile_maximum', 'stale', 'profiles'),
    ],
)
def test_each_refusal_names_its_status_field_and_both_values(
    name: str, status: str, field: str, tmp_path: Path
) -> None:
    got = _check(CASES[name], tmp_path)
    assert got is not None, f'{name}: the engine was accepted'
    assert (got.status, got.field) == (status, field)
    assert got.expected != got.found
    assert got.expected in str(got)
    assert got.found in str(got)


def test_a_stale_trt_version_names_both_versions(tmp_path: Path) -> None:
    got = _check(CASES['other_trt_version'], tmp_path)
    assert got is not None
    assert (got.expected, got.found) == ('11.5.0.64', '11.5.0.63')


def test_the_checks_run_in_the_documented_order(tmp_path: Path) -> None:
    # a folder that is wrong in two ways reports the earlier check: a changed plan before a stale model
    case = copy.deepcopy(CASES['model_json_changed'])
    case['files'][ek.ENGINE_PLAN] += ' edited'
    got = _check(case, tmp_path)
    assert got is not None
    assert got.field == 'plan_sha256'
    assert ek.CHECK_ORDER.index('plan_sha256') < ek.CHECK_ORDER.index('model_json_sha256')


def test_the_key_is_the_first_16_hex_digits_of_the_digest_of_the_keyed_fields() -> None:
    example = GOLDEN['key_example']
    model = ek.EngineJson.model_validate(example['engine'])
    assert ek.key_digest(model) == example['digest']
    assert ek.key_name(model) == example['digest'][:16] == example['key']
    assert (
        ek.key_digest(model)
        == __import__('hashlib').sha256(example['canonical_text'].encode()).hexdigest()
    )
    assert ' ' not in example['canonical_text'].replace('NVIDIA RTX A6000', '')


@pytest.mark.parametrize(
    'change',
    [
        lambda d: d['trt'].update(version='11.5.0.64'),
        lambda d: d['card'].update(name='Another card'),
        lambda d: d['build'].update(optimization_level=4),
        lambda d: d['profiles'][0].update(max=64),
        lambda d: d.update(onnx_sha256='b' * 64),
    ],
)
def test_a_keyed_field_changes_the_key(change: Any) -> None:
    base = goldens.base_engine()
    other = copy.deepcopy(base)
    change(other)
    assert ek.key_name(ek.EngineJson.model_validate(other)) != ek.key_name(
        ek.EngineJson.model_validate(base)
    )


def test_a_field_outside_the_key_does_not_change_it() -> None:
    base = goldens.base_engine()
    other = {**base, 'model_json_sha256': 'c' * 64, 'weights_bytes': 1}
    assert ek.key_name(ek.EngineJson.model_validate(other)) == ek.key_name(
        ek.EngineJson.model_validate(base)
    )


def test_engine_json_round_trips_through_its_text() -> None:
    model = ek.EngineJson.model_validate(goldens.base_engine())
    assert ek.EngineJson.model_validate_json(ek.render(model)) == model


@pytest.mark.parametrize(
    'bad',
    [
        {'build': {'precision': 'fp16', 'autocast': None, 'calibration_sha256': None}},
        {'build': {'precision': 'fp32'}},
        {
            'profiles': [
                {'shape': [640, 640], 'min': 4, 'opt': 2, 'max': 8, 'device_memory_bytes': 0}
            ]
        },
        {'card': {'compute_capability': '8', 'name': 'x'}},
        {'card': {'compute_capability': '8.6', 'name': 'café'}},
        {'trt': {'version': '11.5'}},
        {'unknown_field': 1},
    ],
)
def test_a_document_the_schema_forbids_is_not_an_engine(bad: dict[str, Any]) -> None:
    doc = goldens.base_engine()
    for field, change in bad.items():
        doc[field] = {**doc[field], **change} if isinstance(change, dict) else change
    with pytest.raises(ValidationError):
        ek.EngineJson.model_validate(doc)


def test_a_float_where_an_integer_belongs_is_refused() -> None:
    doc = goldens.base_engine()
    doc['plan_bytes'] = 12.5
    with pytest.raises(ValidationError):
        ek.EngineJson.model_validate(doc)


def test_the_verdict_names_the_folder_that_got_furthest(tmp_path: Path) -> None:
    trt_dir = tmp_path / 'trt'
    goldens.write_folder(trt_dir / ('b' * 16), CASES['plan_bytes_changed']['files'])
    stale = CASES['model_json_changed']
    goldens.write_folder(trt_dir / stale['folder'], stale['files'])
    got = ek.verdict(trt_dir, _expected(stale))
    assert got.current is None
    assert got.refusal is not None
    assert got.refusal.field == 'model_json_sha256'


def test_the_verdict_finds_the_current_folder_among_others(tmp_path: Path) -> None:
    trt_dir = tmp_path / 'trt'
    goldens.write_folder(trt_dir / ('b' * 16), CASES['plan_bytes_changed']['files'])
    current = CASES['current']
    goldens.write_folder(trt_dir / current['folder'], current['files'])
    (trt_dir / '.tmp-build').mkdir()
    got = ek.verdict(trt_dir, _expected(current))
    assert got.current == trt_dir / current['folder']
    assert got.refusal is None


def test_an_empty_or_absent_trt_folder_is_missing(tmp_path: Path) -> None:
    for trt_dir in (tmp_path / 'nope', tmp_path):
        got = ek.verdict(trt_dir, _expected(CASES['current']))
        assert got.current is None
        assert got.refusal is not None
        assert got.refusal.status == 'missing'
