"""export/trt/engine_key.py: the key of an engine, the strict reader and every refusal of plan 09 section 4.4.

The refusals are checked on a folder written to disk, one case per field, with both values in the text, and the
cases are the shared golden files the Rust reader replays (``scripts/codegen/frame_engine_trt_goldens.py``). The
``found`` text of every refusal is built by the reader itself; a test pins the exact words for the malformed
documents.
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

from trt import build_engines as be, engine_key as ek

from scripts.codegen import frame_engine_trt_goldens as goldens


GOLDEN = json.loads(goldens.GOLDEN.read_text())
CASES = {case['name']: case for case in GOLDEN['cases']}
VERDICTS = {case['name']: case for case in GOLDEN['verdict_cases']}
NEEDED = {case['name']: case for case in json.loads(goldens.NEEDED_GOLDEN.read_text())['cases']}


def _check(case: dict[str, Any], tmp_path: Path) -> ek.EngineRefusalError | None:
    folder = goldens.write_folder(tmp_path, case)
    try:
        ek.check_engine(folder, goldens.expected_from_json(case['expected']))
    except ek.EngineRefusalError as refusal:
        return refusal
    return None


def test_the_golden_files_are_what_the_writers_derive() -> None:
    assert goldens.GOLDEN.read_text() == goldens.render(goldens.document())
    assert goldens.NEEDED_GOLDEN.read_text() == goldens.render(goldens.needed_document())
    assert goldens.main(['--check']) == 0


@pytest.mark.parametrize('name', sorted(CASES))
def test_every_case_gets_the_refusal_the_golden_records(name: str, tmp_path: Path) -> None:
    case = CASES[name]
    got = _check(case, tmp_path)
    want = case['refusal']
    if want is None:
        assert got is None
    else:
        assert got is not None, f'{name}: the engine was accepted'
        assert goldens._refusal_dict(got) == want


def test_a_profile_built_for_a_larger_batch_is_stale(tmp_path: Path) -> None:
    refusal = _check(CASES['profile_built_for_a_larger_batch'], tmp_path)
    assert refusal is not None, 'a batch-64 profile was accepted for a batch-16 config'
    assert (refusal.status, refusal.field) == ('stale', 'profiles')


@pytest.mark.parametrize(
    ('name', 'status', 'field'),
    [
        ('no_engine_json', 'missing', 'engine.json'),
        ('no_engine_plan', 'missing', 'engine.plan'),
        ('plan_is_a_symlink', 'corrupt', 'symlink'),
        ('engine_json_is_a_symlink', 'corrupt', 'symlink'),
        ('folder_is_a_symlink', 'corrupt', 'symlink'),
        ('engine_json_not_json', 'corrupt', 'engine.json'),
        ('duplicate_key', 'corrupt', 'engine.json'),
        ('nan_number', 'corrupt', 'engine.json'),
        ('tf32_is_yes', 'corrupt', 'engine.json'),
        ('schema_version_true', 'corrupt', 'engine.json'),
        ('schema_version_1_is_stale', 'stale', 'schema_version'),
        ('a_range_that_is_not_ordered', 'corrupt', 'engine.json'),
        ('shape_opt_missing', 'corrupt', 'engine.json'),
        ('a_profile_with_the_old_shape_field', 'corrupt', 'engine.json'),
        ('plan_bytes_changed', 'corrupt', 'plan_sha256'),
        ('tampered_trt_version_under_the_old_key', 'corrupt', 'key'),
        ('folder_renamed', 'corrupt', 'key'),
        ('other_model', 'stale', 'model'),
        ('other_version', 'stale', 'version'),
        ('model_json_changed', 'stale', 'model_json_sha256'),
        ('safetensors_changed', 'stale', 'safetensors_sha256'),
        ('source_changed', 'stale', 'source_sha256'),
        ('onnx_changed', 'stale', 'onnx_sha256'),
        ('other_trt_version', 'stale', 'trt.version'),
        ('other_trt_library', 'stale', 'trt.lib_version'),
        ('other_cuda_flavour', 'stale', 'trt.cuda'),
        ('other_compute_capability', 'stale', 'card.compute_capability'),
        ('other_card_same_capability', 'stale', 'card.name'),
        ('other_precision', 'stale', 'build.precision'),
        ('strict_fp32_asked_for_tf32_engine', 'stale', 'build.tf32'),
        ('recipe_stale', 'stale', 'build.recipe'),
        ('autocast_changed', 'stale', 'build.autocast'),
        ('calibration_changed', 'stale', 'build.calibration_sha256'),
        ('shape_without_a_profile', 'stale', 'profiles'),
        ('a_range_wanted_of_a_fixed_engine', 'stale', 'profiles'),
        ('a_fixed_shape_wanted_of_a_range_engine', 'stale', 'profiles'),
        ('a_range_with_another_opt', 'stale', 'profiles'),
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


@pytest.mark.parametrize(
    ('name', 'found'),
    [
        ('engine_json_not_json', 'not JSON'),
        ('engine_json_empty', 'not JSON'),
        ('duplicate_key', 'duplicate key family'),
        ('nan_number', 'non-finite number at weights_bytes'),
        ('infinite_number', 'non-finite number at weights_bytes'),
        ('document_is_an_array', 'wrong type at $'),
        ('schema_version_missing', 'missing field schema_version'),
        ('schema_version_true', 'wrong type at schema_version'),
        ('schema_version_float', 'wrong type at schema_version'),
        ('missing_field', 'missing field card'),
        ('unknown_field', 'unknown field extra'),
        ('tf32_is_yes', 'wrong type at build.tf32'),
        ('tf32_is_one', 'wrong type at build.tf32'),
        ('plan_bytes_is_a_float', 'wrong type at plan_bytes'),
        ('a_nested_field_of_a_list_has_the_wrong_type', 'wrong type at profiles[0].min'),
        ('a_range_that_is_not_ordered', 'invalid value at profiles[0]'),
        ('a_shape_with_a_zero_side', 'invalid value at profiles[0]'),
        ('a_shape_with_three_numbers', 'invalid value at profiles[0].shape_min'),
        ('a_shape_with_a_float', 'wrong type at profiles[0].shape_max[1]'),
        ('shape_opt_missing', 'missing field profiles[0].shape_opt'),
        ('a_profile_with_the_old_shape_field', 'unknown field profiles[0].shape'),
        ('an_unknown_layout', 'invalid value at io.outputs[0].layout'),
        ('a_value_the_schema_forbids', 'invalid value at source_sha256'),
    ],
)
def test_a_malformed_document_is_refused_in_words_the_reader_builds(
    name: str, found: str, tmp_path: Path
) -> None:
    got = _check(CASES[name], tmp_path)
    assert got is not None
    assert (got.status, got.field, got.expected, got.found) == (
        'corrupt',
        'engine.json',
        'schema 2',
        found,
    )


def test_a_profiles_refusal_prints_each_range_with_its_opt_and_batch(tmp_path: Path) -> None:
    got = _check(CASES['a_range_with_another_opt'], tmp_path)
    assert got is not None
    assert (got.expected, got.found) == (
        '32x32..1920x1920 (opt 640x640) batch 1..=32',
        '32x32..1920x1920 (opt 736x992) batch 1..=32',
    )
    got = _check(CASES['a_fixed_shape_wanted_of_a_range_engine'], tmp_path / 'fixed')
    assert got is not None
    assert got.expected == '736x992..736x992 (opt 736x992) batch 1..=32'
    assert got.found == '32x32..1920x1920 (opt 736x992) batch 1..=32'


def test_a_range_covers_only_the_same_three_shapes_and_the_same_largest_batch() -> None:
    engine = ek.EngineJson.model_validate(CASES['current_fp32_range']['files'][ek.ENGINE_JSON])
    ocr = ek.ShapeRange(min=(32, 32), opt=(736, 992), max=(1920, 1920))
    assert ek.covers(engine, ocr, 32)
    assert not ek.covers(engine, ocr, 16)
    assert not ek.covers(engine, ek.ShapeRange(min=(32, 32), opt=(640, 640), max=(1920, 1920)), 32)
    assert not ek.covers(engine, ek.ShapeRange.fixed((736, 992)), 32)
    fixed = ek.EngineJson.model_validate(CASES['current']['files'][ek.ENGINE_JSON])
    assert ek.covers(fixed, ek.ShapeRange.fixed((640, 640)), 32)
    assert not ek.covers(fixed, ocr, 32)


def test_a_fixed_shape_is_the_range_with_three_equal_ends() -> None:
    fixed = ek.ShapeRange.fixed((640, 384))
    assert (fixed.min, fixed.opt, fixed.max) == ((640, 384),) * 3
    profile = CASES['current']['files'][ek.ENGINE_JSON]['profiles'][0]
    assert profile['shape_min'] == profile['shape_opt'] == profile['shape_max'] == [640, 640]
    assert 'shape' not in profile


def test_an_engine_json_of_schema_1_is_stale_and_no_reader_is_left_for_it(tmp_path: Path) -> None:
    got = _check(CASES['schema_version_1_is_stale'], tmp_path)
    assert got is not None
    assert (got.status, got.field, got.expected, got.found) == ('stale', 'schema_version', '2', '1')
    assert ek.SCHEMA_VERSION == 2


def test_a_symlink_names_what_is_linked(tmp_path: Path) -> None:
    got = _check(CASES['plan_is_a_symlink'], tmp_path)
    assert got is not None
    assert got.found == 'engine.plan is a symbolic link'


def test_the_checks_run_in_the_documented_order(tmp_path: Path) -> None:
    # a folder that is wrong in two ways reports the earlier check: a changed plan before a stale model
    case = copy.deepcopy(CASES['model_json_changed'])
    case['files'][ek.ENGINE_PLAN] += ' edited'
    got = _check(case, tmp_path)
    assert got is not None
    assert got.field == 'plan_sha256'
    assert ek.CHECK_ORDER.index('plan_sha256') < ek.CHECK_ORDER.index('model_json_sha256')


def test_the_golden_names_the_order_and_the_recipe() -> None:
    assert GOLDEN['check_order'] == list(ek.CHECK_ORDER)
    assert GOLDEN['recipe_version'] == ek.RECIPE_VERSION


@pytest.mark.parametrize('name', sorted(VERDICTS))
def test_the_engine_that_runs_is_the_one_the_golden_names(name: str, tmp_path: Path) -> None:
    case = VERDICTS[name]
    trt_dir = tmp_path / 'trt'
    trt_dir.mkdir()
    for spec in case['folders']:
        goldens.write_folder(trt_dir, spec)
    got = ek.verdict(trt_dir, goldens.expected_from_json(case['expected']))
    assert (got.current.name if got.current else None) == case['result']['current']
    assert goldens._refusal_dict(got.refusal) == case['result']['refusal']


def test_of_two_current_engines_the_newest_built_at_runs_whatever_the_folder_names() -> None:
    for name in ('the_newest_built_at_wins', 'the_newest_wins_whatever_the_folder_names'):
        key = VERDICTS[name]['result']['current']
        assert key is not None
        built = {
            spec['folder']: spec['files'][ek.ENGINE_JSON]['built_at']
            for spec in VERDICTS[name]['folders']
        }
        assert built[key] == max(built.values())


def test_a_tie_in_built_at_goes_to_the_greatest_folder_name() -> None:
    result = VERDICTS['the_greatest_folder_name_wins_a_tie']['result']['current']
    assert result == max(
        s['folder'] for s in VERDICTS['the_greatest_folder_name_wins_a_tie']['folders']
    )


def test_a_scratch_folder_never_wins() -> None:
    result = VERDICTS['scratch_folders_are_skipped']['result']
    assert result['current'] is None
    assert result['refusal']['status'] == 'missing'


# ---------------------------------------------------------------------------------------- the key


@pytest.mark.parametrize('index', [0, 1])
def test_the_key_is_the_first_16_hex_digits_of_the_digest_of_the_keyed_fields(index: int) -> None:
    example = GOLDEN['key_examples'][index]
    model = ek.EngineJson.model_validate(example['engine'])
    assert ek.key_digest(model) == example['digest']
    assert ek.key_name(model) == example['digest'][:16] == example['key']
    assert ek.canonical_json(ek.keyed(model)) == example['canonical_text']
    assert (
        ek.key_digest(model)
        == __import__('hashlib').sha256(example['canonical_text'].encode()).hexdigest()
    )


def test_the_examples_cover_fp16_and_fp32_with_null_bake_fields() -> None:
    fp16, fp32 = (e['engine'] for e in GOLDEN['key_examples'])
    assert (fp16['build']['precision'], fp32['build']['precision']) == ('fp16', 'fp32')
    assert fp32['build']['autocast'] is None
    assert fp32['build']['calibration_sha256'] is None
    assert '"autocast":null' in GOLDEN['key_examples'][1]['canonical_text']


def test_the_keyed_text_holds_the_inputs_only() -> None:
    keyed = json.loads(GOLDEN['key_examples'][0]['canonical_text'])
    assert sorted(keyed) == [
        'build',
        'card',
        'onnx_sha256',
        'profiles',
        'safetensors_sha256',
        'source_sha256',
        'trt',
    ]
    assert 'tool' not in keyed['build']
    assert all(
        sorted(p) == ['max', 'min', 'opt', 'shape_max', 'shape_min', 'shape_opt']
        for p in keyed['profiles']
    )


@pytest.mark.parametrize(
    'change',
    [
        lambda d: d['trt'].update(version='11.5.0.64'),
        lambda d: d['trt'].update(lib_version=110600),
        lambda d: d['trt'].update(cuda='cu12'),
        lambda d: d['card'].update(name='Another card'),
        lambda d: d['build'].update(optimization_level=4),
        lambda d: d['build'].update(recipe=ek.RECIPE_VERSION + 1),
        lambda d: d['build'].update(calibration_sha256='b' * 64),
        lambda d: d['build']['autocast'].update(data_max=65504),
        lambda d: d['profiles'][0].update(max=64),
        lambda d: d['profiles'][0].update(shape_opt=[640, 640], shape_max=[704, 640]),
        lambda d: d['profiles'][0].update(shape_min=[320, 320]),
        lambda d: d.update(onnx_sha256='b' * 64),
    ],
)
def test_an_input_of_the_build_changes_the_key(change: Any) -> None:
    base = goldens.base_engine()
    other = copy.deepcopy(base)
    change(other)
    assert ek.key_name(ek.EngineJson.model_validate(other)) != ek.key_name(
        ek.EngineJson.model_validate(base)
    )


@pytest.mark.parametrize(
    'change',
    [
        lambda d: d.update(model_json_sha256='c' * 64),
        lambda d: d.update(weights_bytes=1),
        lambda d: d.update(built_at='2027-01-01T00:00:00Z'),
        lambda d: d['build'].update(tool='d' * 64),
        lambda d: d['profiles'][0].update(device_memory_bytes=1),
        lambda d: d['profiles'][0]['outputs'][0].update(shape=[1, 1, 1, 1]),
        lambda d: d['io']['outputs'][0].update(shape=[-1, 1, 1, 1]),
    ],
)
def test_what_the_build_measured_or_recorded_does_not_change_the_key(change: Any) -> None:
    base = goldens.base_engine()
    other = copy.deepcopy(base)
    change(other)
    assert ek.key_name(ek.EngineJson.model_validate(other)) == ek.key_name(
        ek.EngineJson.model_validate(base)
    )


def test_engine_json_round_trips_through_its_text() -> None:
    model = ek.EngineJson.model_validate(goldens.base_engine())
    assert ek.parse_engine_json(ek.render(model)) == model


def test_a_profile_records_the_resolved_output_shapes_of_a_one_and_a_three_profile_model() -> None:
    one = CASES['current_one_profile']['files'][ek.ENGINE_JSON]
    three = CASES['current_three_profiles']['files'][ek.ENGINE_JSON]
    assert [len(p['outputs']) for p in one['profiles']] == [2]
    assert [len(p['outputs']) for p in three['profiles']] == [2, 2, 2]
    # [max batch, anchors, C] at 384 x 640: 48 * 80 + 24 * 40 + 12 * 20 rows
    assert three['profiles'][1]['outputs'][0]['shape'] == [32, 5040, 64]
    # the engine-level shapes are what TensorRT reports, free where the engine does not fix them
    assert three['io']['outputs'][0]['shape'][0] == -1


@pytest.mark.parametrize(
    'bad',
    [
        {'build': {'precision': 'fp16', 'autocast': None, 'calibration_sha256': None}},
        {'build': {'precision': 'fp32'}},
        {'profiles': [{'min': 4, 'opt': 2, 'max': 8}]},
        {'profiles': [{'shape_min': [704, 640], 'shape_opt': [640, 640]}]},
        {'profiles': [{'shape_min': [0, 640], 'shape_opt': [0, 640], 'shape_max': [0, 640]}]},
        {'card': {'compute_capability': '8', 'name': 'x'}},
        {'card': {'compute_capability': '8.6', 'name': 'café'}},
        {'trt': {'version': '11.5'}},
        {'unknown_field': 1},
        {'built_at': 'yesterday'},
    ],
)
def test_a_document_the_schema_forbids_is_not_an_engine(bad: dict[str, Any]) -> None:
    doc = goldens.base_engine()
    for field, change in bad.items():
        if field == 'profiles':
            doc[field][0].update(change[0])
        else:
            doc[field] = {**doc[field], **change} if isinstance(change, dict) else change
    with pytest.raises(ValidationError):
        ek.EngineJson.model_validate(doc)


def test_a_float_where_an_integer_belongs_is_refused() -> None:
    doc = goldens.base_engine()
    doc['plan_bytes'] = 12.5
    with pytest.raises(ValidationError):
        ek.EngineJson.model_validate(doc)


def test_the_strict_reader_refuses_what_serde_would() -> None:
    with pytest.raises(ek.JsonRefusedError, match='duplicate key a'):
        ek.loads_strict('{"a": 1, "a": 2}')
    with pytest.raises(ek.JsonRefusedError, match=r'non-finite number at x\[1\]'):
        ek.loads_strict('{"x": [1, Infinity]}')
    with pytest.raises(ek.JsonRefusedError, match='not JSON'):
        ek.loads_strict('{')
    assert ek.loads_strict('{"a": {"a": 1}}') == {
        'a': {'a': 1}
    }  # the same name at another depth is fine


def test_the_golden_engines_say_which_map_each_output_fills() -> None:
    engine = CASES['current']['files'][ek.ENGINE_JSON]
    assert [i['layout'] for i in engine['io']['inputs']] == ['nchw']
    assert [(o['name'], o['layout'], o['role']) for o in engine['io']['outputs']] == [
        ('box_rows', 'nrc', 'box'),
        ('cls_rows', 'nrc', 'cls'),
    ]
    assert all(
        o['levels'] == [8, 16, 32] and len(o['sources']) == 3 for o in engine['io']['outputs']
    )
    assert [c['shape'] for c in engine['cut']] == [[-1, -1, 64], [-1, -1, 80]]
    assert engine['io']['outputs'][0]['shape'] == [-1, 8400, 64]


def test_two_outputs_of_one_size_are_told_apart_by_identity_and_not_by_size() -> None:
    engine = ek.EngineJson.model_validate(
        CASES['current_with_two_equal_size_outputs']['files'][ek.ENGINE_JSON]
    )
    box, cls = engine.io.outputs
    assert box.shape == cls.shape
    assert (box.role, cls.role) == ('box', 'cls')
    assert box.sources != cls.sources
    assert CASES['current_with_two_equal_size_outputs']['refusal'] is None


@pytest.mark.parametrize('field', ['role', 'levels', 'sources'])
def test_an_output_that_does_not_say_what_it_fills_is_not_an_engine(field: str) -> None:
    doc = goldens.base_engine()
    del doc['io']['outputs'][0][field]
    with pytest.raises(ValidationError, match=field):
        ek.EngineJson.model_validate(doc)


def test_the_recipe_version_is_the_number_the_golden_pins() -> None:
    assert goldens.base_engine()['build']['recipe'] == ek.RECIPE_VERSION == 3


# ------------------------------------------------------------------------------ the request line


@pytest.mark.parametrize('name', sorted(NEEDED))
def test_every_request_line_gets_the_answer_the_golden_records(name: str) -> None:
    case = NEEDED[name]
    if 'refused' in case:
        with pytest.raises(be.BuildError) as refusal:
            be.Needed.parse(case['line'])
        assert str(refusal.value) == case['refused']
    else:
        needed = be.Needed.parse(case['line'])
        assert needed.precision == case['accepted']['precision']
        assert [
            {'min': list(r.min), 'opt': list(r.opt), 'max': list(r.max)} for r in needed.profiles
        ] == case['accepted']['profiles']


@pytest.mark.parametrize(
    ('name', 'text'),
    [
        ('not_json', 'not JSON'),
        ('duplicate_key', 'duplicate key family'),
        ('nan_number', 'non-finite number at max_batch'),
        ('not_an_object', 'wrong type at $'),
        ('missing_field', 'missing field opt_batch'),
        ('unknown_field', 'unknown field extra'),
        ('version_is_a_float', 'wrong type at version'),
        ('version_is_a_string', 'wrong type at version'),
        ('version_is_a_bool', 'wrong type at version'),
        ('model_with_a_path_part', 'invalid value at model'),
        ('model_too_long', 'invalid value at model'),
        ('the_old_shapes_field', 'unknown field shapes'),
        ('no_profiles', 'invalid value at profiles'),
        ('profiles_is_not_a_list', 'wrong type at profiles'),
        ('a_profile_that_is_not_an_object', 'wrong type at profiles[0]'),
        ('a_profile_without_opt', 'missing field profiles[0].opt'),
        ('a_profile_with_an_unknown_key', 'unknown field profiles[0].step'),
        ('an_axis_that_is_not_a_list', 'wrong type at profiles[0].min'),
        ('an_axis_with_three_numbers', 'invalid value at profiles[0].min'),
        ('an_axis_with_a_float', 'wrong type at profiles[0].opt[1]'),
        ('an_axis_of_zero', 'invalid value at profiles[0].max'),
        ('a_range_not_ordered_on_one_axis', 'invalid value at profiles[0]'),
        ('a_range_twice', 'invalid value at profiles'),
        ('opt_above_max', 'invalid value at opt_batch'),
    ],
)
def test_a_malformed_request_line_is_refused_in_the_readers_own_words(name: str, text: str) -> None:
    assert NEEDED[name]['refused'] == text


@pytest.mark.parametrize(
    ('name', 'ok'),
    [
        ('yolo26_small_trt', True),
        ('a', True),
        ('a.b-c_d', True),
        ('a' * 128, True),
        ('a' * 129, False),
        ('', False),
        ('../x', False),
        ('a/b', False),
        ('.x', False),
        ('-x', False),
        ('a b', False),
        ('café', False),
        ('a\x00b', False),
    ],
)
def test_a_model_name_follows_the_repository_rule(name: str, ok: bool) -> None:
    assert be.valid_model_name(name) is ok
