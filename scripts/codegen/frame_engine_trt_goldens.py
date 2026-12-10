"""The ``engine.json`` cases the Rust engine reader is held to, written by the Python writer.

``engine/crates/frame_engine/tests/golden/trt_engine_cases.json`` holds the canonical text and key of an
engine, and one case per refusal of plan 09 section 4.4: the files of an engine folder, what the loaded model
and the card ask for, and the refusal the reader must give (``null`` when the engine may run). The cases are
made by ``export/trt/engine_key.py``, the writer of ``engine.json``; the Rust reader (lane v8-trt-exec) replays
every case and must answer the same status, field, expected and found text.

  python scripts/codegen/frame_engine_trt_goldens.py          # rewrite the golden
  python scripts/codegen/frame_engine_trt_goldens.py --check  # fail on any difference

``--check`` is run by ``tests/export/test_trt_engine_key.py``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'export'))

from trt import engine_key as ek


ROOT = Path(__file__).resolve().parents[2]


GOLDEN = ROOT / 'engine' / 'crates' / 'frame_engine' / 'tests' / 'golden' / 'trt_engine_cases.json'
GENERATED_BY = (
    'scripts/codegen/frame_engine_trt_goldens.py (from export/trt/engine_key.py); do not edit'
)
PLAN_TEXT = 'engine plan bytes of the golden cases'
OTHER_SHA = '0123456789abcdef' * 4


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def base_engine(card_name: str = 'NVIDIA RTX A6000') -> dict[str, Any]:
    """A valid ``engine.json`` of an FP16 YOLO engine built on an A6000 (a document, not a model object)."""
    plan = PLAN_TEXT.encode()
    return {
        'schema_version': 1,
        'model': 'yolo26_small_trt',
        'version': 1,
        'family': 'yolo',
        'source_sha256': _sha('source'),
        'onnx_sha256': _sha('onnx'),
        'model_json_sha256': _sha('model.json'),
        'safetensors_sha256': _sha('model.safetensors'),
        'trt': {'version': '11.5.0.63'},
        'card': {'compute_capability': '8.6', 'name': card_name},
        'build': {
            'precision': 'fp16',
            'tf32': True,
            'autocast': {
                'data_max': 512,
                'init_max': 65504,
                'nodes_to_exclude': [],
                'reason': 'default',
            },
            'optimization_level': 3,
            'calibration_sha256': _sha('calibration'),
            'tool': _sha('tool'),
        },
        'io': {
            'inputs': [{'name': 'images', 'dtype': 'uint8', 'shape': [-1, 3, -1, -1]}],
            'outputs': [{'name': 'box0', 'dtype': 'float32', 'shape': [-1, 64, -1, -1]}],
        },
        'cut': [
            {'tensor': 'box0', 'buffer': 'box.0', 'shape': [-1, 64, -1, -1], 'dtype': 'float32'}
        ],
        'profiles': [
            {'shape': [640, 640], 'min': 1, 'opt': 16, 'max': 32, 'device_memory_bytes': 1_000_000},
            {'shape': [384, 640], 'min': 1, 'opt': 16, 'max': 32, 'device_memory_bytes': 700_000},
        ],
        'plan_sha256': hashlib.sha256(plan).hexdigest(),
        'plan_bytes': len(plan),
        'weights_bytes': 23_000_000,
    }


def expected_of(engine: dict[str, Any]) -> ek.Expected:
    """What a reader that wants exactly this engine asks for."""
    return ek.Expected(
        model=engine['model'],
        version=engine['version'],
        source_sha256=engine['source_sha256'],
        model_json_sha256=engine['model_json_sha256'],
        safetensors_sha256=engine['safetensors_sha256'],
        trt_version=engine['trt']['version'],
        compute_capability=engine['card']['compute_capability'],
        card_name=engine['card']['name'],
        precision=engine['build']['precision'],
        shapes=((640, 640), (384, 640)),
        max_batch=32,
        tf32=engine['build']['tf32'],
    )


def _case(
    name: str,
    engine: dict[str, Any] | None,
    expected: ek.Expected,
    *,
    folder: str | None = None,
    engine_text: str | None = None,
    plan: str | None = PLAN_TEXT,
) -> dict[str, Any]:
    """One case: the files, the request, and the refusal the Python reader gives (computed, never typed)."""
    key = ek.key_name(ek.EngineJson.model_validate(engine)) if engine and folder is None else folder
    files: dict[str, Any] = {}
    if engine_text is not None:
        files[ek.ENGINE_JSON] = engine_text
    elif engine is not None:
        files[ek.ENGINE_JSON] = engine
    if plan is not None:
        files[ek.ENGINE_PLAN] = plan
    case = {
        'name': name,
        'folder': key or 'a' * ek.KEY_LENGTH,
        'files': files,
        'expected': {**asdict(expected), 'shapes': [list(s) for s in expected.shapes]},
        'refusal': None,
    }
    case['refusal'] = _refusal_of(case)
    return case


def _refusal_of(case: dict[str, Any]) -> dict[str, str] | None:
    import tempfile

    expected = ek.Expected(
        **{**case['expected'], 'shapes': tuple(tuple(s) for s in case['expected']['shapes'])}
    )
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch) / case['folder']
        write_folder(folder, case['files'])
        try:
            ek.check_engine(folder, expected)
        except ek.EngineRefusalError as refusal:
            return {
                'status': refusal.status,
                'field': refusal.field,
                'expected': refusal.expected,
                'found': refusal.found,
            }
    return None


def write_folder(folder: Path, files: dict[str, Any]) -> None:
    """Materialise a case's engine folder (``engine.json`` as a document or as raw text)."""
    folder.mkdir(parents=True)
    for name, content in files.items():
        text = content if isinstance(content, str) else json.dumps(content, indent=2) + '\n'
        (folder / name).write_text(text, encoding='utf-8')


def _rekeyed(engine: dict[str, Any]) -> str:
    return ek.key_name(ek.EngineJson.model_validate(engine))


def cases() -> list[dict[str, Any]]:
    base = base_engine()
    want = expected_of(base)
    out = [_case('current', base, want)]
    quoted = base_engine('Test "quoted" \\ card')
    out.append(_case('current_with_escaped_characters', quoted, expected_of(quoted)))

    out.append(_case('no_engine_json', None, want, folder=_rekeyed(base)))
    out.append(_case('no_engine_plan', base, want, plan=None))
    out.append(_case('engine_json_not_json', None, want, folder=_rekeyed(base), engine_text='{no'))
    out.append(_case('engine_json_missing_field', _drop(base, 'card'), want, folder=_rekeyed(base)))
    out.append(_case('other_schema', {**base, 'schema_version': 2}, want, folder=_rekeyed(base)))
    out.append(_case('plan_bytes_changed', base, want, plan=PLAN_TEXT + ' '))
    tampered = copy.deepcopy(base)
    tampered['trt']['version'] = '11.6.0.1'
    out.append(
        _case(
            'tampered_trt_version_under_the_old_key',
            tampered,
            replace(want, trt_version='11.6.0.1'),
            folder=_rekeyed(base),
        )
    )
    out.append(_case('folder_renamed', base, want, folder='f' * ek.KEY_LENGTH))

    for name, change in (
        ('other_model', {'model': 'yolov11_small_trt_end2end'}),
        ('other_version', {'version': 2}),
        ('model_json_changed', {'model_json_sha256': OTHER_SHA}),
        ('safetensors_changed', {'safetensors_sha256': OTHER_SHA}),
        ('source_changed', {'source_sha256': OTHER_SHA}),
        ('other_trt_version', {'trt_version': '11.5.0.64'}),
        ('other_compute_capability', {'compute_capability': '8.9'}),
        ('other_card_same_capability', {'card_name': 'NVIDIA GeForce RTX 3080 Ti'}),
        ('other_precision', {'precision': 'fp32'}),
        ('strict_fp32_asked_for_tf32_engine', {'tf32': False}),
        ('shape_without_a_profile', {'shapes': ((640, 640), (640, 384))}),
        ('batch_above_the_profile_maximum', {'max_batch': 64}),
    ):
        out.append(_case(name, base, replace(want, **change), folder=_rekeyed(base)))
    return out


def _drop(engine: dict[str, Any], field: str) -> dict[str, Any]:
    return {k: v for k, v in engine.items() if k != field}


def document() -> dict[str, Any]:
    base = base_engine()
    model = ek.EngineJson.model_validate(base)
    return {
        'generated_by': GENERATED_BY,
        'canonical': 'sorted keys, no white space, ASCII only, integers only; digest = SHA-256 of the UTF-8 text; key = first 16 hex digits',
        'check_order': list(ek.CHECK_ORDER),
        'key_example': {
            'engine': base,
            'canonical_text': ek.canonical_json(
                {
                    k: model.model_dump(mode='json')[k]
                    for k in (
                        'source_sha256',
                        'onnx_sha256',
                        'safetensors_sha256',
                        'trt',
                        'card',
                        'build',
                        'profiles',
                    )
                }
            ),
            'digest': ek.key_digest(model),
            'key': ek.key_name(model),
        },
        'cases': cases(),
    }


def render(doc: dict[str, Any]) -> str:
    return json.dumps(doc, indent=1, sort_keys=True) + '\n'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        '--check', action='store_true', help='fail on any difference, write nothing'
    )
    args = parser.parse_args(argv)
    text = render(document())
    current = GOLDEN.read_text() if GOLDEN.exists() else ''
    if args.check:
        if current != text:
            print(f'{GOLDEN} differs from engine_key.py; run this script without --check')
            return 1
        return 0
    if current != text:
        GOLDEN.write_text(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
