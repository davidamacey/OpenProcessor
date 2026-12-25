"""The generated frame engine contract (``contracts/json/frame_engine_*.json``) against the Python
wire module and the API's client.

The engine answers the contract on the wire; ``tests/native/`` holds it to the contract (check
order, request rules, metadata, readiness) and ``engine/crates/frame_engine/tests/`` to the plan and source
cases. What stays here is what only Python defines: the plan parser of
``src/domain/frame_engine_wire.py`` and the channel options of ``src/clients/frame_engine.py``, and
the reference reading of the ``source`` rules.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.domain import frame_engine_outputs as engine_out, frame_engine_wire as wire


CONTRACTS = Path(__file__).resolve().parents[1] / 'contracts' / 'json'
PROTOCOL = json.loads((CONTRACTS / 'frame_engine_v1.json').read_text(encoding='utf-8'))
CASES = json.loads((CONTRACTS / 'frame_engine_plan_cases.json').read_text(encoding='utf-8'))[
    'cases'
]
SOURCE_CASES = json.loads(
    (CONTRACTS / 'frame_engine_source_cases.json').read_text(encoding='utf-8')
)['cases']
READ_BY_KEY = PROTOCOL['read_by_key']


def test_every_plan_fault_has_a_case_and_every_case_is_what_parse_plan_answers() -> None:
    faults = {c['fault'] for c in CASES if 'fault' in c}
    assert faults == set(PROTOCOL['plan']['faults'])
    for case in CASES:
        if 'fault' in case:
            with pytest.raises(wire.EnginePlanError) as err:
                wire.parse_plan(
                    case['plan'], has_boxes=case['has_boxes'], derived_work=case['derived_work']
                )
            assert err.value.fault == case['fault'], case['id']
            if case['fault'] == 'bad_json':
                assert 'message' not in case, case['id']
            else:
                assert str(err.value) == case['message'], case['id']
        else:
            plan = wire.parse_plan(
                case['plan'], has_boxes=case['has_boxes'], derived_work=case['derived_work']
            )
            assert case['parsed'] == json.loads(plan.to_json()), case['id']


def test_the_four_quirks_are_cases_with_the_answers_the_plan_orders() -> None:
    by_id = {c['id']: c for c in CASES}
    quirks = {k: v for k, v in by_id.items() if k.startswith('quirk_')}
    assert {v['fault'] for k, v in quirks.items() if 'version' in k and 'duplicate' not in k
            and 'nan' not in k and 'infinity' not in k} == {'bad_version'}  # fmt: skip
    for key in ('quirk_nan_size', 'quirk_infinity_fill', 'quirk_minus_infinity_version',
                'quirk_duplicate_version', 'quirk_duplicate_nested'):  # fmt: skip
        assert quirks[key]['fault'] == 'bad_json'
    assert {'quirk_version_true', 'quirk_version_one_point_zero'} <= set(quirks)
    assert 'fault' not in by_id['same_key_in_different_objects_is_fine']


def test_the_json_rules_in_the_contract_name_the_faults_the_parser_raises() -> None:
    rules = PROTOCOL['plan']['json_rules']
    assert rules == {
        'version_is_the_integer': 1,
        'nan_and_infinity_literals': 'bad_json',
        'duplicate_keys': 'bad_json',
        'version_other_than_the_integer': 'bad_version',
    }
    assert rules['version_is_the_integer'] == wire.PROTOCOL_VERSION


def test_the_ping_policy_is_what_the_api_channels_are_set_to() -> None:
    from src.clients import frame_engine as client

    policy = PROTOCOL['ping_policy']
    assert policy['client_keepalive_time_ms'] == client.ENGINE_KEEPALIVE_TIME_MS
    assert dict(client.ENGINE_CHANNEL_OPTIONS)['grpc.keepalive_permit_without_calls'] == 1
    assert policy['client_pings_without_calls'] is True
    assert policy['server_min_ping_interval_ms'] <= policy['client_keepalive_time_ms']


def test_the_model_version_is_the_protocol_version() -> None:
    assert PROTOCOL['model']['version'] == str(wire.PROTOCOL_VERSION)


def test_the_frame_is_one_int32_the_engine_answers_beside_the_size_of_a_decoded_photo() -> None:
    outputs = {t['name']: t for t in PROTOCOL['outputs']}
    assert (outputs['frame']['datatype'], outputs['frame']['shape']) == ('INT32', [1])
    assert engine_out.FRAME == 'frame'
    assert engine_out.OUTPUT_DATATYPES[engine_out.FRAME] == 'INT32'
    # like ``size``: not one of the three every answer carries, and no branch's output
    assert 'frame' not in PROTOCOL['always_present_outputs']
    assert all('frame' not in names for names in PROTOCOL['branch_outputs'].values())
    assert 'frame' not in wire.expected_outputs(wire.parse_plan(_FRAME_PLAN, has_boxes=False))
    assert '``frame``' in (wire.__doc__ or '')


_FRAME_PLAN = json.dumps(
    {
        'version': 1,
        'branches': ['detect'],
        'detector': {'model': 'd', 'input_size': 640, 'letterbox_fill': 114},
    }
)


# ---------------------------------------------------------------------------- read by key
# The engine's optional ``source`` input (plan 17 N2). No Python function says what a ``source``
# document means: the cases are a table, and the
# reference below is a second, independent reading of the rules written out in the generator's
# docstring, so a wrong row of the table fails here before it can mislead the Rust sides.

_LOCAL_ROOTS = frozenset(READ_BY_KEY['local_roots']) - {'projects/<project key>/originals'}
_OBJECT_STORE_ROOTS = frozenset({'projects', 'models', 'bakeoff_results', 'cache'})
_LOWER_HEX = frozenset('0123456789abcdef')
_FIELDS = ('key', 'size', 'imohash')
_MAX_SIZE = 2**53 - 1


def _no_repeats(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, value in pairs:
        if name in out:
            raise ValueError(name)
        out[name] = value
    return out


def _refuse_constant(name: str) -> Any:
    raise ValueError(name)


def _key_fault(key: str) -> str | None:
    parts = key.split('/')
    structural = (
        not key
        or '\\' in key
        or any(p in ('', '.', '..') or any(ord(c) < 32 or ord(c) == 127 for c in p) for p in parts)
    )
    if structural:
        return 'bad_key'
    if parts[0] not in _LOCAL_ROOTS | _OBJECT_STORE_ROOTS:
        return 'unknown_root'
    if len(parts) == 1:
        return 'bad_key'
    kept = _is_original(parts) or _is_video_still(parts) or _is_poster_rendition(parts)
    return None if parts[0] in _LOCAL_ROOTS or kept else 'unknown_root'


def _plain_project(project: str) -> bool:
    """A project key with no sign and no leading zero that fits 63 bits."""
    plain = project.isascii() and project.isdigit() and (project == '0' or project[0] != '0')
    return plain and int(project) < 2**63


def _is_video_still(parts: list[str]) -> bool:
    """``projects/<project key>/derived/video/<32 hex>/stills/<9 digits>.jpg``."""
    if len(parts) != 7 or parts[0] != 'projects' or parts[2:4] != ['derived', 'video']:
        return False
    _, project, _, _, video, folder, name = parts
    stem, dot, extension = name.partition('.')
    return (
        _plain_project(project)
        and len(video) == 32
        and set(video) <= _LOWER_HEX
        and folder == 'stills'
        and len(stem) == 9
        and stem.isascii()
        and stem.isdigit()
        and (dot, extension) == ('.', 'jpg')
    )


def _is_poster_rendition(parts: list[str]) -> bool:
    """``projects/<project key>/derived/thumbs/<32 hex>/<rendition>.jpg``, a rendition of the table."""
    if len(parts) != 6 or parts[0] != 'projects' or parts[2:4] != ['derived', 'thumbs']:
        return False
    _, project, _, _, image, name = parts
    renditions = {f'{r}.jpg' for r in ('grid_360', 'mid_720', 'preview_1600')}
    return (
        _plain_project(project)
        and len(image) == 32
        and set(image) <= _LOWER_HEX
        and name in renditions
    )


def _is_original(parts: list[str]) -> bool:
    """``projects/<project key>/originals/<xx>/<sha256>``: a project key with no sign and no
    leading zero that fits 63 bits, 64 lowercase hex characters, ``<xx>`` their first two."""
    if len(parts) != 5 or parts[0] != 'projects' or parts[2] != 'originals':
        return False
    _, project, _, prefix, digest = parts
    return (
        _plain_project(project)
        and len(prefix) == 2
        and len(digest) == 64
        and set(digest) <= _LOWER_HEX
        and digest.startswith(prefix)
    )


def _field_fault(doc: dict[str, Any]) -> str | None:
    """The first field that is not allowed, missing or of the wrong type, in that order."""
    for name in doc:
        if name not in _FIELDS:
            return name
    for name in _FIELDS:
        if name not in doc:
            return name
    kinds = {'key': str, 'size': int, 'imohash': str}
    for name in _FIELDS:
        value = doc[name]
        if not isinstance(value, kinds[name]) or isinstance(value, bool):
            return name
    return None


def _reference_source(text: str) -> dict[str, Any]:
    try:
        doc = json.loads(text, object_pairs_hook=_no_repeats, parse_constant=_refuse_constant)
    except ValueError:
        doc = None
    if not isinstance(doc, dict):
        return {'fault': 'bad_source_json'}
    if (field := _field_fault(doc)) is not None:
        return {'fault': 'bad_source_field', 'message': f'bad_source_field: {field!r}'}
    if (fault := _key_fault(doc['key'])) is not None:
        return {'fault': fault, 'message': f'{fault}: {doc["key"]!r}'}
    digest = doc['imohash']
    claim_fault = (
        'size'
        if not 0 <= doc['size'] <= _MAX_SIZE
        else 'imohash'
        if len(digest) != 32 or any(c not in '0123456789abcdef' for c in digest)
        else None
    )
    if claim_fault is not None:
        return {'fault': 'bad_claim', 'message': f'bad_claim: {claim_fault!r}'}
    return {'key': doc['key'], 'size': doc['size'], 'imohash': digest}


def test_the_source_input_is_the_engines_own_and_not_in_the_base_protocol() -> None:
    assert READ_BY_KEY['supported_by'] == ['native']
    assert READ_BY_KEY['input']['name'] not in {t['name'] for t in PROTOCOL['inputs']}
    assert {r['id'] for r in READ_BY_KEY['request_rules']}.isdisjoint(
        r['id'] for r in PROTOCOL['request_rules']
    )


def test_the_source_photo_statuses_are_new_ones() -> None:
    new = [s['status'] for s in READ_BY_KEY['photo_statuses']]
    assert len(set(new)) == len(new)
    assert set(new).isdisjoint(PROTOCOL['photo_statuses'])


@pytest.mark.parametrize('case', SOURCE_CASES, ids=lambda c: c['id'])
def test_each_source_case_is_what_the_rules_say(case: dict[str, Any]) -> None:
    got = _reference_source(case['text'])
    if 'fault' in case:
        assert got.get('fault') == case['fault']
        assert got.get('message') == case.get('message')
    else:
        assert got == {k: case[k] for k in _FIELDS}
        assert json.loads(case['built']) == got
        assert case['built'] == json.dumps(got, sort_keys=True)


def test_every_document_fault_has_a_case_and_the_root_fault_is_the_engines_own() -> None:
    faults = READ_BY_KEY['source_faults']
    assert faults[-1] == 'root_not_configured'
    assert {c['fault'] for c in SOURCE_CASES if 'fault' in c} == set(faults[:-1])
    assert sum('fault' not in c for c in SOURCE_CASES) >= 5


# --- the tensor models of the front (card P4.4) ---------------------------------------------------

REPO = Path(__file__).resolve().parents[1]
TENSOR_MODELS = {m['name']: m for m in PROTOCOL['tensor_models']}


TRACKED_CONFIGS = sorted((REPO / 'models').glob('*/config.pbtxt'))


def _parsed(path: Path) -> Any:
    """The model's ``config.pbtxt`` as the frame engine's own ``ModelConfig`` message."""
    from google.protobuf import text_format
    from tritonclient.grpc import model_config_pb2

    return text_format.Parse(path.read_text(encoding='utf-8'), model_config_pb2.ModelConfig())


def test_the_two_text_towers_are_the_models_the_python_callers_name() -> None:
    from src.config.settings import ServedModels

    assert {ServedModels.PE_TEXT_MODEL, ServedModels.CLIP_TEXT_MODEL} <= set(TENSOR_MODELS)


def test_every_tracked_model_config_is_a_tensor_model() -> None:
    assert len(TRACKED_CONFIGS) >= 15
    assert set(TENSOR_MODELS) == {p.parent.name for p in TRACKED_CONFIGS}


@pytest.mark.parametrize('path', TRACKED_CONFIGS, ids=lambda p: p.parent.name)
def test_each_tensor_model_is_what_its_frame_engine_config_declares(path: Path) -> None:
    config = _parsed(path)
    assert config.name == path.parent.name
    model = TENSOR_MODELS[config.name]
    assert model['max_batch_size'] == config.max_batch_size >= 1
    for key, entries in (('inputs', config.input), ('outputs', config.output)):
        assert [(t['name'], t['shape']) for t in model[key]] == [
            (e.name, list(e.dims)) for e in entries
        ], (config.name, key)
        assert [t['datatype'] for t in model[key]] == [_KSERVE[e.data_type] for e in entries]


# TYPE_* of ``model_config.proto`` that the tracked configs use, as KServe names
_KSERVE = {2: 'UINT8', 8: 'INT32', 9: 'INT64', 11: 'FP32'}


def test_the_tensor_rules_are_distinct_from_the_photo_rules_and_name_every_refusal() -> None:
    ids = [r['id'] for r in PROTOCOL['tensor_request_rules']]
    assert len(ids) == len(set(ids))
    assert set(ids).isdisjoint(r['id'] for r in PROTOCOL['request_rules'])
    assert {
        'tensor_input_count', 'tensor_unknown_input', 'tensor_missing_input',
        'tensor_unknown_output', 'tensor_datatype', 'tensor_shape', 'tensor_batch_size',
        'tensor_batch_mismatch', 'tensor_byte_size',
    } <= set(ids)  # fmt: skip
    assert [c['status'] for c in PROTOCOL['tensor_check_order']] == [
        'NOT_FOUND',
        'INVALID_ARGUMENT',
        'UNAVAILABLE',
    ]


def test_the_committed_frame_engine_contract_is_what_the_script_renders() -> None:
    """Contract drift: a table edited in the script and not regenerated (or the file by hand)."""
    import sys

    sys.path.insert(0, str(REPO / 'scripts' / 'codegen'))
    import frame_engine_contract

    committed = (CONTRACTS / 'frame_engine_v1.json').read_text(encoding='utf-8')
    assert committed == frame_engine_contract.render_protocol_json()


def test_every_stage_belongs_to_one_plan_branch_or_to_always_or_the_renditions() -> None:
    stage_branch = PROTOCOL['stage_branch']
    assert list(stage_branch) != []
    assert set(stage_branch) == set(PROTOCOL['stages'])
    allowed = {*PROTOCOL['branches'], 'always', 'derivatives'}
    assert set(stage_branch.values()) <= allowed
    # a branch that costs seconds of its own appears in the table
    assert {'detect', 'embed_frame', 'embed_crops', 'faces', 'face_embed', 'ocr', 'signals',
            'region'} <= set(stage_branch.values())  # fmt: skip


def test_the_encoder_wait_is_split_by_branch_and_the_region_branch_has_a_stage() -> None:
    stages = PROTOCOL['stages']
    assert 'embed_pe' not in stages
    assert PROTOCOL['stage_branch']['embed_pe_frame'] == 'embed_frame'
    assert PROTOCOL['stage_branch']['embed_pe_crops'] == 'embed_crops'
    assert PROTOCOL['stage_branch']['region'] == 'region'


def test_the_pose_branch_has_a_stage_and_four_outputs_the_engine_front_serves() -> None:
    assert PROTOCOL['stage_branch']['pose'] == 'pose'
    assert 'pose' in PROTOCOL['stages']
    assert 'pose' in PROTOCOL['branches']
    assert 'pose' in PROTOCOL['built_branches']
    outputs = {o['name']: o for o in PROTOCOL['outputs']}
    assert PROTOCOL['branch_outputs']['pose'] == [
        'pose_boxes',
        'pose_keypoints',
        'pose_scores',
        'pose_classes',
    ]
    assert [outputs[n]['datatype'] for n in PROTOCOL['branch_outputs']['pose']] == [
        'FP32',
        'FP32',
        'FP32',
        'INT32',
    ]


def test_the_classify_branch_has_a_stage_three_outputs_and_the_antialiased_crop_recipe() -> None:
    assert PROTOCOL['stage_branch']['classify_crops'] == 'classify_crops'
    assert PROTOCOL['stages'][-3:] == ['pose', 'classify_crops', 'obb']
    assert 'classify_crops' in PROTOCOL['branches']
    assert 'classify_crops' in PROTOCOL['built_branches']
    names = PROTOCOL['branch_outputs']['classify_crops']
    assert names == ['crop_class_ids', 'crop_class_scores', 'crop_classified']
    outputs = {o['name']: o for o in PROTOCOL['outputs']}
    assert [outputs[n]['datatype'] for n in names] == ['INT32', 'FP32', 'BOOL']
    assert [outputs[n]['shape'] for n in names] == [[-1, -1], [-1, -1], [-1]]
    assert PROTOCOL['plan']['crop_recipes'] == [
        'letterbox',
        'center_crop_bilinear',
        'center_crop_antialias',
    ]


def test_the_obb_branch_has_a_stage_and_four_outputs_with_eight_corner_values() -> None:
    assert PROTOCOL['stage_branch']['obb'] == 'obb'
    assert 'obb' in PROTOCOL['branches']
    assert 'obb' in PROTOCOL['built_branches']
    names = PROTOCOL['branch_outputs']['obb']
    assert names == ['obb_corners', 'obb_boxes', 'obb_scores', 'obb_classes']
    outputs = {o['name']: o for o in PROTOCOL['outputs']}
    assert [outputs[n]['datatype'] for n in names] == ['FP32', 'FP32', 'FP32', 'INT32']
    assert [outputs[n]['shape'] for n in names] == [[-1, 8], [-1, 4], [-1], [-1]]


def test_the_per_plan_series_are_counters_split_by_plan_only() -> None:
    families = {m['name']: m for m in PROTOCOL['metrics']}
    for name in ('op_frame_engine_plan_photos', 'op_frame_engine_plan_seconds'):
        assert families[name]['type'] == 'counter'
        assert families[name]['labels'] == ['plan']


def test_the_video_series_are_listed_with_their_kinds_and_labels() -> None:
    """The video service's series on the engine's endpoint (``video/metrics.rs``): counters by closed lists."""
    families = {m['name']: m for m in PROTOCOL['metrics']}
    expected = {
        'op_frame_engine_video_frames': ('counter', ['kind']),
        'op_frame_engine_video_stage_seconds': ('counter', ['stage']),
        'op_frame_engine_video_stage_calls': ('counter', ['stage']),
        'op_frame_engine_video_blocking_calls': ('counter', ['thread']),
        'op_frame_engine_video_decode_errors': ('counter', []),
        'op_frame_engine_video_runs': ('counter', ['outcome']),
        'op_frame_engine_video_slots_busy': ('gauge', []),
        'op_frame_engine_video_ring_slots': ('gauge', []),
        'op_frame_engine_video_lookahead': ('gauge', []),
    }
    for name, (kind, labels) in expected.items():
        assert (families[name]['type'], families[name]['labels']) == (kind, labels), name
