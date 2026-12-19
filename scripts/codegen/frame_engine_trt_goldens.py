"""The cases the Rust engine reader and the engine request reader are held to, written by the Python writers.

``engine/crates/frame_engine/tests/golden/trt_engine_cases.json`` holds the canonical text and key of an engine
(an FP16 and an FP32 example), one case per refusal of plan 09 section 4.4 (the files of an engine folder, what the
loaded model and the card ask for, and the refusal the reader must give, ``null`` when the engine may run) and one
case per choice between several folders (which engine runs, or the refusal that got furthest). A profile is a range
of shapes (``shape_min``, ``shape_opt``, ``shape_max``; a fixed shape is the range with the three equal, plan 29
section 3.1); the request lines carry ``profiles`` as ``{"min": [h, w], "opt": [h, w], "max": [h, w]}``.
``engine/crates/frame_engine/tests/golden/engines_needed_cases.json`` holds the lines of the request the
frame engine prints (``op-frame-engine engines needed``) and the build reads (``export/trt/build_engines.py``), and
the refusal of each malformed line.

The cases are made by ``export/trt/engine_key.py`` and ``export/trt/build_engines.py``. In every case the
``found`` text of a refusal is NORMATIVE, not an example: the Rust readers replay each case and must answer the
same status, field, expected and found text (the texts are built by the readers, never taken from a JSON or
validation library; their list is in ``engine_key.py``'s docstring). A document with several defects reports any one;
the cases hold single-defect documents.

  python scripts/codegen/frame_engine_trt_goldens.py          # rewrite the goldens
  python scripts/codegen/frame_engine_trt_goldens.py --check  # fail on any difference

``--check`` is run by ``tests/export/test_trt_engine_key.py``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'export'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from trt import engine_key as ek


ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DIR = ROOT / 'engine' / 'crates' / 'frame_engine' / 'tests' / 'golden'
GOLDEN = GOLDEN_DIR / 'trt_engine_cases.json'
NEEDED_GOLDEN = GOLDEN_DIR / 'engines_needed_cases.json'
GENERATED_BY = (
    'scripts/codegen/frame_engine_trt_goldens.py (from export/trt/engine_key.py and '
    'export/trt/build_engines.py); do not edit'
)
PLAN_TEXT = 'engine plan bytes of the golden cases'
OTHER_SHA = '0123456789abcdef' * 4
BUILT_AT = '2026-12-10T12:00:00Z'
SHAPES = ((640, 640), (384, 640), (640, 384))
RANGES = tuple(ek.ShapeRange.fixed(shape) for shape in SHAPES)
#: a true range, the OCR detector's of plan 29 section 3.2
OCR_RANGE = ek.ShapeRange(min=(32, 32), opt=(736, 992), max=(1920, 1920))
#: the strides of the three detector levels, in the order their rows follow each other in a flat buffer
STRIDES = (8, 16, 32)
BOX_CHANNELS = 64  # 4 * reg_max, reg_max 16


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _outputs(
    profile_shape: tuple[int, int], max_batch: int, cls_channels: int = 80
) -> list[dict[str, Any]]:
    """The two flat buffers at a profile: ``[batch][anchors][C]``, the anchors of the three levels one after another."""
    anchors = sum((profile_shape[0] // s) * (profile_shape[1] // s) for s in STRIDES)
    return [
        {'name': 'box_rows', 'shape': [max_batch, anchors, BOX_CHANNELS]},
        {'name': 'cls_rows', 'shape': [max_batch, anchors, cls_channels]},
    ]


def _sources(role: str) -> list[str]:
    branch = 'cv2' if role == 'box' else 'cv3'
    return [
        f'/model.23/one2one_{branch}.{i}/one2one_{branch}.{i}.2/Conv_output_0' for i in range(3)
    ]


def base_engine(
    card_name: str = 'NVIDIA RTX A6000',
    *,
    precision: str = 'fp16',
    ranges: tuple[ek.ShapeRange, ...] = RANGES[:2],
    onnx: str = 'onnx',
    built_at: str = BUILT_AT,
    cls_channels: int = 80,
    profile_max: int = 32,
) -> dict[str, Any]:
    """A valid ``engine.json`` of a YOLO engine built on an A6000 (a document, not a model object)."""
    plan = PLAN_TEXT.encode()
    fp16 = precision == 'fp16'
    return {
        'schema_version': ek.SCHEMA_VERSION,
        'model': 'yolo26_small_trt',
        'version': 1,
        'family': 'yolo',
        'source_sha256': _sha('source'),
        'onnx_sha256': _sha(onnx),
        'model_json_sha256': _sha('model.json'),
        'safetensors_sha256': _sha('model.safetensors'),
        'trt': {'version': '11.5.0.63', 'lib_version': 110500, 'cuda': 'cu13'},
        'card': {'compute_capability': '8.6', 'name': card_name},
        'build': {
            'precision': precision,
            'tf32': True,
            'autocast': (
                {'data_max': 512, 'init_max': 65504, 'nodes_to_exclude': [], 'reason': 'default'}
                if fp16
                else None
            ),
            'optimization_level': 3,
            'recipe': ek.RECIPE_VERSION,
            'calibration_sha256': _sha('calibration') if fp16 else None,
            'tool': _sha('tool'),
        },
        'io': {
            'inputs': [
                {'name': 'images', 'dtype': 'uint8', 'shape': [-1, 3, -1, -1], 'layout': 'nchw'}
            ],
            'outputs': [
                {
                    'name': o['name'],
                    'dtype': 'float32',
                    'shape': [-1, o['shape'][1], o['shape'][2]],
                    'layout': 'nrc',
                    'role': o['name'][:3],
                    'levels': list(STRIDES),
                    'sources': _sources(o['name'][:3]),
                }
                for o in _outputs((640, 640), 8, cls_channels)
            ],
        },
        'cut': [
            {
                'tensor': o['name'],
                'buffer': o['name'][:3],
                'shape': [-1, -1, o['shape'][2]],
                'dtype': 'float32',
            }
            for o in _outputs((640, 640), 8, cls_channels)
        ],
        'profiles': [
            {
                'shape_min': list(shapes.min),
                'shape_opt': list(shapes.opt),
                'shape_max': list(shapes.max),
                'min': 1,
                'opt': 16,
                'max': profile_max,
                'device_memory_bytes': 1_000_000 - 100_000 * index,
                'outputs': _outputs(shapes.max, profile_max, cls_channels),
            }
            for index, shapes in enumerate(ranges)
        ],
        'plan_sha256': hashlib.sha256(plan).hexdigest(),
        'plan_bytes': len(plan),
        'weights_bytes': 23_000_000,
        'built_at': built_at,
    }


def expected_of(engine: dict[str, Any]) -> ek.Expected:
    """What a reader that wants exactly this engine asks for (the frame engine's view: no ONNX, no AutoCast,
    no calibration)."""
    return ek.Expected(
        model=engine['model'],
        version=engine['version'],
        source_sha256=engine['source_sha256'],
        model_json_sha256=engine['model_json_sha256'],
        safetensors_sha256=engine['safetensors_sha256'],
        trt_version=engine['trt']['version'],
        trt_lib_version=engine['trt']['lib_version'],
        trt_cuda=engine['trt']['cuda'],
        compute_capability=engine['card']['compute_capability'],
        card_name=engine['card']['name'],
        precision=engine['build']['precision'],
        profiles=tuple(ek.Profile.model_validate(p).shapes() for p in engine['profiles']),
        max_batch=engine['profiles'][0]['max'],
        tf32=engine['build']['tf32'],
    )


def _expected_json(expected: ek.Expected) -> dict[str, Any]:
    """The request as the golden holds it; a field that is not asked is left out."""
    out: dict[str, Any] = {
        'model': expected.model,
        'version': expected.version,
        'source_sha256': expected.source_sha256,
        'model_json_sha256': expected.model_json_sha256,
        'safetensors_sha256': expected.safetensors_sha256,
        'trt_version': expected.trt_version,
        'trt_lib_version': expected.trt_lib_version,
        'trt_cuda': expected.trt_cuda,
        'compute_capability': expected.compute_capability,
        'card_name': expected.card_name,
        'precision': expected.precision,
        'profiles': [_range_json(r) for r in expected.profiles],
        'max_batch': expected.max_batch,
        'tf32': expected.tf32,
        'recipe': expected.recipe,
    }
    if expected.onnx_sha256 is not None:
        out['onnx_sha256'] = expected.onnx_sha256
    if expected.autocast is not None:
        out['autocast'] = expected.autocast.model_dump(mode='json')
    if expected.calibration_sha256 is not None:
        out['calibration_sha256'] = expected.calibration_sha256
    return out


def _range_json(shapes: ek.ShapeRange) -> dict[str, list[int]]:
    return {'min': list(shapes.min), 'opt': list(shapes.opt), 'max': list(shapes.max)}


def expected_from_json(body: dict[str, Any]) -> ek.Expected:
    kwargs = {
        **body,
        'profiles': tuple(
            ek.ShapeRange(
                (r['min'][0], r['min'][1]), (r['opt'][0], r['opt'][1]), (r['max'][0], r['max'][1])
            )
            for r in body['profiles']
        ),
    }
    if 'autocast' in body:
        kwargs['autocast'] = ek.Autocast.model_validate(body['autocast'])
    return ek.Expected(**kwargs)


def _key(engine: dict[str, Any]) -> str:
    return ek.key_name(ek.EngineJson.model_validate(engine))


def _folder_spec(
    engine: dict[str, Any] | None,
    *,
    folder: str | None = None,
    engine_text: str | None = None,
    plan: str | None = PLAN_TEXT,
    links: dict[str, str] | None = None,
    folder_is_symlink: bool = False,
) -> dict[str, Any]:
    files: dict[str, Any] = {}
    if engine_text is not None:
        files[ek.ENGINE_JSON] = engine_text
    elif engine is not None:
        files[ek.ENGINE_JSON] = engine
    if plan is not None:
        files[ek.ENGINE_PLAN] = plan
    spec: dict[str, Any] = {
        'folder': folder or (_key(engine) if engine else 'a' * ek.KEY_LENGTH),
        'files': files,
    }
    if links:
        spec['links'] = links
    if folder_is_symlink:
        spec['folder_is_symlink'] = True
    return spec


def write_folder(root: Path, spec: dict[str, Any]) -> Path:
    """Materialise a folder spec under ``root``: files as documents or raw text, symbolic links, a symlinked folder."""
    real = root / (spec['folder'] + '.real' if spec.get('folder_is_symlink') else spec['folder'])
    real.mkdir(parents=True)
    for name, content in spec['files'].items():
        text = content if isinstance(content, str) else json.dumps(content, indent=2) + '\n'
        (real / name).write_text(text, encoding='utf-8')
    for name, target in spec.get('links', {}).items():
        (real / name).symlink_to(target)
    if spec.get('folder_is_symlink'):
        (root / spec['folder']).symlink_to(real.name)
    return Path(root / spec['folder'])


def _refusal_dict(refusal: ek.EngineRefusalError | None) -> dict[str, str] | None:
    if refusal is None:
        return None
    return {
        'status': refusal.status,
        'field': refusal.field,
        'expected': refusal.expected,
        'found': refusal.found,
    }


def _case(name: str, spec: dict[str, Any], expected: ek.Expected) -> dict[str, Any]:
    """One case: the folder, the request, and the refusal the Python reader gives (computed, never typed)."""
    case = {'name': name, **spec, 'expected': _expected_json(expected), 'refusal': None}
    assert expected_from_json(case['expected']) == expected  # the golden says what the writer asked
    with tempfile.TemporaryDirectory() as scratch:
        folder = write_folder(Path(scratch), spec)
        try:
            ek.check_engine(folder, expected)
        except ek.EngineRefusalError as refusal:
            case['refusal'] = _refusal_dict(refusal)
    return case


def _drop(engine: dict[str, Any], field: str) -> dict[str, Any]:
    return {k: v for k, v in engine.items() if k != field}


def _swap(text: str, old: str, new: str, count: int = -1) -> str:
    """``text.replace`` that fails when there was nothing to replace (a silent no-op would turn a malformed
    case into an accepted one)."""
    if old not in text:
        raise ValueError(f'{old!r} is not in the document being malformed')
    return text.replace(old, new, count)


def _text(engine: dict[str, Any]) -> str:
    return json.dumps(engine, indent=2) + '\n'


def _with_profile(engine: dict[str, Any], **change: Any) -> dict[str, Any]:
    """``engine`` with its first profile's fields replaced or added."""
    first = {**engine['profiles'][0], **change}
    return {**engine, 'profiles': [first, *engine['profiles'][1:]]}


def _without_profile_field(engine: dict[str, Any], field: str) -> dict[str, Any]:
    first = {k: v for k, v in engine['profiles'][0].items() if k != field}
    return {**engine, 'profiles': [first, *engine['profiles'][1:]]}


def cases() -> list[dict[str, Any]]:
    base = base_engine()
    want = expected_of(base)
    key = _key(base)
    out = [_case('current', _folder_spec(base), want)]
    quoted = base_engine('Test "quoted" \\ card')
    out.append(_case('current_with_escaped_characters', _folder_spec(quoted), expected_of(quoted)))
    one = base_engine(ranges=RANGES[:1])
    out.append(_case('current_one_profile', _folder_spec(one), expected_of(one)))
    three = base_engine(ranges=RANGES)
    out.append(_case('current_three_profiles', _folder_spec(three), expected_of(three)))
    fp32 = base_engine(precision='fp32')
    out.append(_case('current_fp32', _folder_spec(fp32), expected_of(fp32)))
    ranged = base_engine(precision='fp32', ranges=(OCR_RANGE,))
    out.append(_case('current_fp32_range', _folder_spec(ranged), expected_of(ranged)))
    # Current only at the config's exact max batch: a profile built for a larger batch is stale, not current.
    larger = base_engine(profile_max=64)
    out.append(
        _case(
            'profile_built_for_a_larger_batch',
            _folder_spec(larger),
            replace(expected_of(larger), max_batch=16),
        )
    )
    equal = base_engine(cls_channels=BOX_CHANNELS)
    out.append(
        _case('current_with_two_equal_size_outputs', _folder_spec(equal), expected_of(equal))
    )

    out.append(_case('no_engine_json', _folder_spec(None, folder=key), want))
    out.append(_case('no_engine_plan', _folder_spec(base, plan=None), want))
    out.append(_case('plan_bytes_changed', _folder_spec(base, plan=PLAN_TEXT + ' '), want))
    out.append(_case('folder_renamed', _folder_spec(base, folder='f' * ek.KEY_LENGTH), want))
    out.append(
        _case(
            'plan_is_a_symlink',
            _folder_spec(base, plan=None, links={'engine.plan': 'elsewhere'})
            | {'files': {ek.ENGINE_JSON: base, 'elsewhere': PLAN_TEXT}},
            want,
        )
    )
    out.append(
        _case(
            'engine_json_is_a_symlink',
            {
                'folder': key,
                'files': {ek.ENGINE_PLAN: PLAN_TEXT, 'elsewhere': base},
                'links': {ek.ENGINE_JSON: 'elsewhere'},
            },
            want,
        )
    )
    out.append(_case('folder_is_a_symlink', _folder_spec(base, folder_is_symlink=True), want))
    tampered = copy.deepcopy(base)
    tampered['trt']['version'] = '11.6.0.1'
    out.append(
        _case(
            'tampered_trt_version_under_the_old_key',
            _folder_spec(tampered, folder=key),
            replace(want, trt_version='11.6.0.1'),
        )
    )

    # a malformed engine.json: one defect each, the text is built by the reader
    good = _text(base)
    malformed = {
        'engine_json_not_json': '{no',
        'engine_json_empty': '',
        'duplicate_key': _swap(
            good, '"family": "yolo",', '"family": "yolo",\n  "family": "yolo",', 1
        ),
        'nan_number': _swap(good, '"weights_bytes": 23000000', '"weights_bytes": NaN', 1),
        'infinite_number': _swap(good, '"weights_bytes": 23000000', '"weights_bytes": 1e999', 1),
        'document_is_an_array': '[]',
        'schema_version_missing': _text(_drop(base, 'schema_version')),
        'schema_version_true': _swap(good, '"schema_version": 2', '"schema_version": true', 1),
        'schema_version_1_is_stale': _swap(good, '"schema_version": 2', '"schema_version": 1', 1),
        'schema_version_float': _swap(good, '"schema_version": 2', '"schema_version": 2.0', 1),
        'missing_field': _text(_drop(base, 'card')),
        'unknown_field': _text({**base, 'extra': 1}),
        'tf32_is_yes': _swap(good, '"tf32": true', '"tf32": "yes"', 1),
        'tf32_is_one': _swap(good, '"tf32": true', '"tf32": 1', 1),
        'plan_bytes_is_a_float': _swap(
            good, f'"plan_bytes": {base["plan_bytes"]}', f'"plan_bytes": {base["plan_bytes"]}.5', 1
        ),
        'a_nested_field_of_a_list_has_the_wrong_type': _text(
            {**base, 'profiles': [{**base['profiles'][0], 'min': '1'}, base['profiles'][1]]}
        ),
        'a_range_that_is_not_ordered': _text(_with_profile(base, shape_min=[704, 640])),
        'a_shape_with_a_zero_side': _text(
            _with_profile(base, shape_min=[0, 640], shape_opt=[0, 640], shape_max=[0, 640])
        ),
        'a_shape_with_three_numbers': _text(_with_profile(base, shape_min=[640, 640, 3])),
        'a_shape_with_a_float': _swap(
            good,
            '"shape_max": [\n        640,\n        640\n      ]',
            '"shape_max": [\n        640,\n        640.5\n      ]',
            1,
        ),
        'shape_opt_missing': _text(_without_profile_field(base, 'shape_opt')),
        'a_profile_with_the_old_shape_field': _text(_with_profile(base, shape=[640, 640])),
        'an_unknown_layout': _swap(good, '"layout": "nrc"', '"layout": "nhwc"', 1),
        'a_value_the_schema_forbids': _text({**base, 'source_sha256': 'not a digest'}),
    }
    for name, text in malformed.items():
        out.append(_case(name, _folder_spec(None, folder=key, engine_text=text), want))

    # a range is its three shapes: a wanted range that is only near one built is stale (plan 29 section 3.3)
    for name, engine, wanted in (
        ('a_range_wanted_of_a_fixed_engine', base_engine(ranges=RANGES[:1]), (OCR_RANGE,)),
        (
            'a_fixed_shape_wanted_of_a_range_engine',
            ranged,
            (ek.ShapeRange.fixed(OCR_RANGE.opt),),
        ),
        (
            'a_range_with_another_opt',
            ranged,
            (replace(OCR_RANGE, opt=(640, 640)),),
        ),
    ):
        out.append(
            _case(
                name,
                _folder_spec(engine),
                replace(expected_of(engine), profiles=wanted),
            )
        )
    for name, change in (
        ('other_model', {'model': 'yolov11_small_trt_end2end'}),
        ('other_version', {'version': 2}),
        ('model_json_changed', {'model_json_sha256': OTHER_SHA}),
        ('safetensors_changed', {'safetensors_sha256': OTHER_SHA}),
        ('source_changed', {'source_sha256': OTHER_SHA}),
        ('onnx_changed', {'onnx_sha256': OTHER_SHA}),
        ('other_trt_version', {'trt_version': '11.5.0.64'}),
        ('other_trt_library', {'trt_lib_version': 110600}),
        ('other_cuda_flavour', {'trt_cuda': 'cu12'}),
        ('other_compute_capability', {'compute_capability': '8.9'}),
        ('other_card_same_capability', {'card_name': 'NVIDIA GeForce RTX 3080 Ti'}),
        ('other_precision', {'precision': 'fp32'}),
        ('strict_fp32_asked_for_tf32_engine', {'tf32': False}),
        ('recipe_stale', {'recipe': ek.RECIPE_VERSION + 1}),
        (
            'autocast_changed',
            {
                'autocast': ek.Autocast(
                    data_max=65504, init_max=65504, nodes_to_exclude=[], reason='box maps'
                )
            },
        ),
        ('calibration_changed', {'calibration_sha256': OTHER_SHA}),
        ('shape_without_a_profile', {'profiles': (RANGES[0], RANGES[2])}),
        ('batch_above_the_profile_maximum', {'max_batch': 64}),
    ):
        out.append(_case(name, _folder_spec(base, folder=key), replace(want, **change)))
    return out


def verdict_cases() -> list[dict[str, Any]]:
    """Which engine runs when a model's ``trt/`` folder holds several."""

    folder_of = _folder_spec

    older = base_engine(onnx='older', built_at='2026-12-01T00:00:00Z')
    newer = base_engine(onnx='newer', built_at='2026-12-02T00:00:00Z')
    tie_a = base_engine(onnx='tie a', built_at=BUILT_AT)
    tie_b = base_engine(onnx='tie b', built_at=BUILT_AT)
    base = base_engine()
    want = expected_of(base)
    other_weights = replace(want, model_json_sha256=OTHER_SHA)
    other_card = replace(want, card_name='Another card')

    def case(name: str, folders: list[dict[str, Any]], expected: ek.Expected) -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as scratch:
            trt_dir = Path(scratch) / 'trt'
            trt_dir.mkdir()
            for spec in folders:
                write_folder(trt_dir, spec)
            got = ek.verdict(trt_dir, expected)
        return {
            'name': name,
            'folders': folders,
            'expected': _expected_json(expected),
            'result': {
                'current': got.current.name if got.current else None,
                'refusal': _refusal_dict(got.refusal),
            },
        }

    return [
        case('no_folders', [], want),
        case('the_newest_built_at_wins', [folder_of(older), folder_of(newer)], want),
        case(
            'the_newest_wins_whatever_the_folder_names', [folder_of(newer), folder_of(older)], want
        ),
        case('the_greatest_folder_name_wins_a_tie', [folder_of(tie_a), folder_of(tie_b)], want),
        case(
            'scratch_folders_are_skipped',
            [
                folder_of(base, folder='.tmp-1-2-abcdef'),
                folder_of(base, folder='.old-' + _key(base) + '-1'),
            ],
            want,
        ),
        case(
            'a_stale_folder_beside_a_current_one',
            [folder_of(older), folder_of(newer)],
            replace(want, onnx_sha256=newer['onnx_sha256']),
        ),
        case(
            'the_folder_that_got_furthest_names_the_refusal',
            [
                folder_of(base_engine(onnx='a'), plan=PLAN_TEXT + ' '),
                folder_of(base_engine(onnx='b')),
                folder_of(base_engine(onnx='c')),
            ],
            other_card,
        ),
        case(
            'a_tie_in_the_ranking_names_the_greatest_folder',
            [folder_of(older), folder_of(newer)],
            other_weights,
        ),
        case(
            'a_broken_folder_beside_a_good_one',
            [folder_of(None, folder='b' * 16), folder_of(base)],
            want,
        ),
    ]


def key_examples() -> list[dict[str, Any]]:
    out = []
    for precision in ('fp16', 'fp32'):
        engine = base_engine(precision=precision, ranges=RANGES)
        model = ek.EngineJson.model_validate(engine)
        out.append(
            {
                'engine': engine,
                'canonical_text': ek.canonical_json(ek.keyed(model)),
                'digest': ek.key_digest(model),
                'key': ek.key_name(model),
            }
        )
    return out


def document() -> dict[str, Any]:
    return {
        'generated_by': GENERATED_BY,
        'canonical': (
            'sorted keys, no white space, ASCII only, integers only; digest = SHA-256 of the UTF-8 text of the '
            'keyed fields (build without tool, profiles as shape_min/shape_opt/shape_max/min/opt/max); key = first 16 hex digits'
        ),
        'normative': 'the found text of every refusal is normative',
        'check_order': list(ek.CHECK_ORDER),
        'recipe_version': ek.RECIPE_VERSION,
        'key_examples': key_examples(),
        'cases': cases(),
        'verdict_cases': verdict_cases(),
    }


def needed_document() -> dict[str, Any]:
    from trt import build_engines as be

    from src.config.settings import TritonModelConfig

    def fixed(*shapes: tuple[int, int]) -> list[dict[str, list[int]]]:
        return [_range_json(ek.ShapeRange.fixed(shape)) for shape in shapes]

    one = fixed((64, 64))[0]
    good = {
        'model': 'yolo26_small_trt',
        'version': 1,
        'family': 'yolo',
        'precision': 'fp16',
        'profiles': fixed((640, 640), (384, 640), (640, 384)),
        'max_batch': 32,
        'opt_batch': 16,
        'required': False,
    }
    rec_range = ek.ShapeRange(min=(48, 16), opt=(48, 320), max=(48, 2048))
    texts: dict[str, str] = {
        'accepted': json.dumps(good),
        # the family set to `tensorrt`: the engine refuses the model without this engine
        'accepted_required': json.dumps({**good, 'required': True}),
        'accepted_fp32_one_shape': json.dumps(
            {**good, 'precision': 'fp32', 'profiles': fixed((640, 640))}
        ),
        # the one-network families (plan 09 section 3.4): an FP16 engine of each, as the frame engine
        # asks for it next to its FP32 rerun engine
        'accepted_pe_fp16': json.dumps(
            {
                **good,
                'model': TritonModelConfig.PE_CROP_MODEL,
                'family': 'pe',
                'profiles': fixed((224, 224)),
            }
        ),
        'accepted_clip_fp16': json.dumps(
            {
                **good,
                'model': TritonModelConfig.CLIP_IMAGE_MODEL,
                'family': 'clip',
                'profiles': fixed((256, 256)),
            }
        ),
        'accepted_ocr_det_fp16': json.dumps(
            {
                **good,
                'model': 'paddleocr_det_trt_uint8',
                'family': 'ocr',
                'profiles': fixed((480, 480), (480, 640), (640, 480), (640, 640)),
            }
        ),
        'accepted_ocr_rec_fp16': json.dumps(
            {
                **good,
                'model': 'paddleocr_rec_trt_uint8',
                'family': 'ocr',
                'profiles': fixed((48, 96), (48, 160), (48, 224)),
            }
        ),
        # the OCR networks as one range each (plan 29 section 3.2)
        'accepted_ocr_det_fp32_range': json.dumps(
            {
                **good,
                'model': 'paddleocr_det_trt_uint8',
                'family': 'ocr',
                'precision': 'fp32',
                'profiles': [_range_json(OCR_RANGE)],
                'max_batch': 1,
                'opt_batch': 1,
            }
        ),
        'accepted_ocr_rec_fp32_range': json.dumps(
            {
                **good,
                'model': 'paddleocr_rec_trt_uint8',
                'family': 'ocr',
                'precision': 'fp32',
                'profiles': [_range_json(rec_range)],
                'max_batch': 16,
                'opt_batch': 16,
            }
        ),
        'accepted_plate_fp16': json.dumps(
            {**good, 'model': 'plate_reader', 'family': 'plate', 'profiles': fixed((64, 128))}
        ),
        'not_json': '{no',
        'duplicate_key': _swap(
            json.dumps(good), '"family": "yolo", ', '"family": "yolo", "family": "yolo", '
        ),
        'nan_number': _swap(json.dumps(good), '"max_batch": 32', '"max_batch": NaN'),
        'not_an_object': '[]',
        'missing_field': json.dumps({k: v for k, v in good.items() if k != 'opt_batch'}),
        'unknown_field': json.dumps({**good, 'extra': 1}),
        'the_old_shapes_field': json.dumps(
            {**{k: v for k, v in good.items() if k != 'profiles'}, 'shapes': [[640, 640]]}
        ),
        'required_is_a_string': json.dumps({**good, 'required': 'true'}),
        'required_is_a_number': json.dumps({**good, 'required': 1}),
        'version_is_a_float': json.dumps({**good, 'version': 1.0}),
        'version_is_a_string': json.dumps({**good, 'version': '1'}),
        'version_is_a_bool': json.dumps({**good, 'version': True}),
        'version_is_zero': json.dumps({**good, 'version': 0}),
        'model_with_a_path_part': json.dumps({**good, 'model': '../escape'}),
        'model_starting_with_a_dot': json.dumps({**good, 'model': '.hidden'}),
        'model_too_long': json.dumps({**good, 'model': 'a' * 129}),
        'precision_int8': json.dumps({**good, 'precision': 'int8'}),
        'unknown_family': json.dumps({**good, 'family': 'clip_text'}),
        'no_profiles': json.dumps({**good, 'profiles': []}),
        'profiles_is_not_a_list': json.dumps({**good, 'profiles': one}),
        'a_profile_that_is_not_an_object': json.dumps({**good, 'profiles': [[64, 64]]}),
        'a_profile_without_opt': json.dumps(
            {**good, 'profiles': [{k: v for k, v in one.items() if k != 'opt'}]}
        ),
        'a_profile_with_an_unknown_key': json.dumps(
            {**good, 'profiles': [{**one, 'step': [32, 32]}]}
        ),
        'an_axis_that_is_not_a_list': json.dumps({**good, 'profiles': [{**one, 'min': 64}]}),
        'an_axis_with_three_numbers': json.dumps(
            {**good, 'profiles': [{**one, 'min': [64, 64, 3]}]}
        ),
        'an_axis_with_a_float': json.dumps({**good, 'profiles': [{**one, 'opt': [64, 64.0]}]}),
        'an_axis_of_zero': json.dumps({**good, 'profiles': [{**one, 'max': [0, 64]}]}),
        'a_range_not_ordered_on_one_axis': json.dumps(
            {**good, 'profiles': [{'min': [64, 64], 'opt': [32, 64], 'max': [96, 64]}]}
        ),
        'a_range_twice': json.dumps({**good, 'profiles': [one, one]}),
        'a_true_range_twice': json.dumps(
            {**good, 'profiles': [_range_json(OCR_RANGE), _range_json(OCR_RANGE)]}
        ),
        'opt_above_max': json.dumps({**good, 'opt_batch': 33}),
        'max_batch_zero': json.dumps({**good, 'max_batch': 0, 'opt_batch': 0}),
    }
    cases_out = []
    for name, line in texts.items():
        try:
            needed = be.Needed.parse(line)
            result: dict[str, Any] = {
                'accepted': {
                    'precision': needed.precision,
                    'profiles': [_range_json(r) for r in needed.profiles],
                }
            }
        except be.BuildError as refusal:
            result = {'refused': str(refusal)}
        cases_out.append({'name': name, 'line': line, **result})
    return {
        'generated_by': GENERATED_BY,
        'normative': 'the refusal text of every line is normative',
        'model_name_rule': 'ASCII letters, digits, "_", "-", "."; starts with a letter or digit; at most 128 bytes',
        'cases': cases_out,
    }


def render(doc: dict[str, Any]) -> str:
    return json.dumps(doc, sort_keys=True, separators=(',', ':')) + '\n'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        '--check', action='store_true', help='fail on any difference, write nothing'
    )
    args = parser.parse_args(argv)
    wanted = {GOLDEN: render(document()), NEEDED_GOLDEN: render(needed_document())}
    stale = [p for p, text in wanted.items() if not p.exists() or p.read_text() != text]
    if args.check:
        for path in stale:
            print(f'{path} differs from its writer; run this script without --check')
        return 1 if stale else 0
    for path in stale:
        path.write_text(wanted[path])
    return 0


if __name__ == '__main__':
    sys.exit(main())
