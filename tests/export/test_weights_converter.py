"""export/weights: a synthetic tiny model converts, verifies on CPU and fails closed on every defect."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jsonschema_rs
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'export'))

from weights import common, reference


SCHEMA = ROOT / 'contracts' / 'json' / 'model_manifest_v1.json'
SOURCE = common.SourceEntry(name='tiny.pt', url='https://example.test/tiny.pt', sha256='a' * 64)
CONVERTER = common.ConverterEntry(name='tiny', version='1', tools={'numpy': np.__version__})


def _tensors() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7)
    return {
        'fc1.weight': rng.standard_normal((4, 3)).astype(np.float32),
        'fc1.bias': rng.standard_normal(4).astype(np.float32),
        'head.weight': rng.standard_normal((2, 4)).astype(np.float32),
        'head.bias': rng.standard_normal(2).astype(np.float32),
    }


def _spec(**changes: object) -> common.ModelSpec:
    fields: dict[str, object] = {
        'name': 'tiny',
        'version': 1,
        'architecture': 'mlp',
        'scale': 'n',
        'input_shape': (1, 3),
        'class_names': ('cat', 'dog'),
        'num_classes': 2,
        'tensor_shapes': {n: tuple(a.shape) for n, a in _tensors().items()},
    }
    fields.update(changes)
    return common.ModelSpec(**fields)  # type: ignore[arg-type]


def _forward(t: dict[str, np.ndarray], x: np.ndarray) -> dict[str, np.ndarray]:
    hidden = np.maximum(x @ t['fc1.weight'].T + t['fc1.bias'], 0)
    return {'fc1': hidden, 'head': hidden @ t['head.weight'].T + t['head.bias']}


def _convert(folder: Path, tensors: dict[str, np.ndarray] | None = None) -> common.ModelSpec:
    common.write_model(folder, tensors or _tensors(), _spec(), SOURCE, CONVERTER)
    return _spec()


def _checks() -> tuple[dict[str, float], dict[str, float]]:
    t = _tensors()
    xs = {
        f'img{i}': np.random.default_rng(i).standard_normal((1, 3)).astype(np.float32)
        for i in (1, 2)
    }
    modules = reference.compare_modules(_forward(t, xs['img1']), _forward(t, xs['img1']))
    outputs = reference.compare_final_outputs(
        {k: _forward(t, x)['head'] for k, x in xs.items()},
        {k: _forward(t, x)['head'] for k, x in xs.items()},
    )
    return modules, outputs


def test_synthetic_model_converts_and_verifies(tmp_path: Path) -> None:
    spec = _convert(tmp_path)
    modules, outputs = _checks()
    done = common.verify_model(tmp_path, spec, module_errors=modules, output_errors=outputs)
    assert done.verification.passed
    assert common.require_loadable(tmp_path) == common.load_manifest(tmp_path)


def test_manifest_round_trips_and_matches_schema(tmp_path: Path) -> None:
    spec = _convert(tmp_path)
    modules, outputs = _checks()
    common.verify_model(tmp_path, spec, module_errors=modules, output_errors=outputs)
    text = (tmp_path / common.MANIFEST_FILE).read_text(encoding='utf-8')
    manifest = common.ModelManifest.model_validate_json(text)
    assert json.loads(manifest.model_dump_json()) == json.loads(text)
    validator = jsonschema_rs.validator_for(json.loads(SCHEMA.read_text(encoding='utf-8')))
    validator.validate(json.loads(text))


def test_unverified_model_is_not_loadable(tmp_path: Path) -> None:
    _convert(tmp_path)
    with pytest.raises(common.VerificationError, match='did not pass'):
        common.require_loadable(tmp_path)


def test_edited_file_is_not_loadable(tmp_path: Path) -> None:
    spec = _convert(tmp_path)
    modules, outputs = _checks()
    common.verify_model(tmp_path, spec, module_errors=modules, output_errors=outputs)
    with (tmp_path / common.MODEL_FILE).open('ab') as f:
        f.write(b'\0')
    with pytest.raises(common.VerificationError, match='SHA-256'):
        common.require_loadable(tmp_path)


@pytest.mark.parametrize(
    ('mutate', 'message'),
    [
        (lambda t: t.pop('head.bias'), 'head.bias: missing from the file'),
        (
            lambda t: t.update({'extra.weight': np.zeros(1, np.float32)}),
            'extra.weight: not expected',
        ),
        (lambda t: t.update({'head.weight': np.zeros((3, 4), np.float32)}), 'head.weight: shape'),
    ],
    ids=['missing-tensor', 'extra-tensor', 'wrong-shape'],
)
def test_structure_defects_fail_closed(tmp_path: Path, mutate, message: str) -> None:
    tensors = _tensors()
    mutate(tensors)
    common.write_model(
        tmp_path,
        tensors,
        _spec(tensor_shapes={n: tuple(a.shape) for n, a in tensors.items()}),
        SOURCE,
        CONVERTER,
    )
    modules, outputs = _checks()
    with pytest.raises(common.VerificationError, match=message):
        common.verify_model(tmp_path, _spec(), module_errors=modules, output_errors=outputs)
    assert not common.load_manifest(tmp_path).verification.passed


def test_class_count_mismatch_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(Exception, match='num_classes'):
        common.write_model(tmp_path, _tensors(), _spec(class_names=('cat',)), SOURCE, CONVERTER)
    _convert(tmp_path / 'ok')
    bad = _spec(class_names=('cat', 'dog', 'owl'))
    assert any('class count 2' in p for p in common.structure_problems(tmp_path / 'ok', bad))


def test_wrong_precision_is_refused(tmp_path: Path) -> None:
    tensors = {n: a.astype(np.float64) for n, a in _tensors().items()}
    with pytest.raises(common.ConversionError, match='not fp32'):
        common.write_model(tmp_path, tensors, _spec(), SOURCE, CONVERTER)


def test_numeric_drift_fails_closed(tmp_path: Path) -> None:
    spec = _convert(tmp_path)
    _, outputs = _checks()
    with pytest.raises(common.VerificationError, match='above rtol'):
        common.verify_model(tmp_path, spec, module_errors={'fc1': 1e-2}, output_errors=outputs)


def test_one_image_is_not_enough(tmp_path: Path) -> None:
    spec = _convert(tmp_path)
    modules, _ = _checks()
    with pytest.raises(common.VerificationError, match='two images'):
        common.verify_model(tmp_path, spec, module_errors=modules, output_errors={'img1': 0.0})


def test_reference_rejects_missing_module_and_shape() -> None:
    a = np.ones((2, 2), np.float32)
    with pytest.raises(reference.ReferenceMismatchError, match='missing'):
        reference.compare_modules({'m': a, 'n': a}, {'m': a})
    with pytest.raises(reference.ReferenceMismatchError, match='shape'):
        reference.compare_modules({'m': a}, {'m': np.ones((2, 3), np.float32)})
    with pytest.raises(reference.ReferenceMismatchError, match='above rtol'):
        reference.compare_modules({'m': a}, {'m': a * 1.001})


def test_fold_batch_norm_matches_conv_then_norm() -> None:
    rng = np.random.default_rng(3)
    w = rng.standard_normal((5, 3)).astype(np.float32)
    b = rng.standard_normal(5).astype(np.float32)
    gamma, beta, mean = (rng.standard_normal(5).astype(np.float32) for _ in range(3))
    var = rng.random(5).astype(np.float32) + 0.5
    x = rng.standard_normal((4, 3)).astype(np.float32)
    expected = (x @ w.T + b - mean) / np.sqrt(var + 1e-5) * gamma + beta
    fw, fb = common.fold_batch_norm(w, b, gamma, beta, mean, var, 1e-5)
    assert reference.relative_error(expected, x @ fw.T + fb) < 1e-5


def test_spec_and_task_round_trip_and_fail_closed(tmp_path: Path) -> None:
    spec = _spec(spec={'family': 'mlp', 'layers': [{'index': 0, 'from': -1}]}, task='detect')
    common.write_model(tmp_path, _tensors(), spec, SOURCE, CONVERTER)
    manifest = common.load_manifest(tmp_path)
    assert manifest.task == 'detect'
    assert manifest.spec['layers'][0]['from'] == -1
    assert common.structure_problems(tmp_path, spec) == []
    other = _spec(spec={'family': 'mlp', 'layers': []}, task='detect')
    assert any(p.startswith('spec:') for p in common.structure_problems(tmp_path, other))
    wrong_task = _spec(spec=dict(spec.spec), task='pose')
    assert any(p.startswith('task:') for p in common.structure_problems(tmp_path, wrong_task))


def test_a_task_outside_the_list_is_refused(tmp_path: Path) -> None:
    with pytest.raises(Exception, match='task'):
        common.write_model(tmp_path, _tensors(), _spec(task='segmentation'), SOURCE, CONVERTER)
