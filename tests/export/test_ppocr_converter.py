"""export/weights/ppocr.py: PP-OCRv6 medium detector and recogniser convert to verified FP32 safetensors.

The models are tiny synthetic graphs with the operators and constants of the Paddle2ONNX exports
(``ppocr_tiny``: random weights, never the real checkpoints). What is checked: the architecture and tensors are
read from the dataflow, the NumPy forward built only from the written file reproduces ONNX Runtime at every
stage, the verifier fails closed on a planted wrong tensor, a wrong shape and a missing or an extra tensor, a
form of the graph the engine does not build is refused by name (a changed GELU constant, a HardSigmoid of
another slope, a resize by another factor, an operator nothing accounts for), and the neck's three parallel
branches are folded exactly. The real ONNX files are also converted when they are on this machine
(``PPOCR_DIR`` or the export cache); without them that test skips.
"""

# ruff: noqa: E402
from __future__ import annotations

import dataclasses
import json
import os
import re
import sys
from pathlib import Path

import jsonschema_rs
import numpy as np
import onnx
import pytest
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[2]
for _dir in (ROOT / 'export', ROOT, Path(__file__).resolve().parent):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

import ppocr_tiny as tiny
from weights import common, ppocr, ppocr_numpy, reference


SCHEMA = ROOT / 'contracts' / 'json' / 'model_manifest_v1.json'
URL = 'https://example.test/tiny.onnx'
NAMES = ('<blank>', *'abcdefgh', ' ')
REAL = Path(
    os.environ.get(
        'PPOCR_DIR', ROOT / 'artifacts_local/models/model-cache/pytorch_models/paddleocr'
    )
)


def _models() -> dict[str, onnx.ModelProto]:
    return {'det': tiny.tiny_det(), 'rec': tiny.tiny_rec()}


@pytest.fixture(scope='module')
def models() -> dict[str, onnx.ModelProto]:
    return _models()


def _source(kind: str, model: onnx.ModelProto, tmp: Path) -> ppocr.Loaded:
    path = tmp / f'tiny_{kind}.onnx'
    onnx.save(model, str(path))
    return ppocr.from_model(kind, model, path, URL, NAMES if kind == 'rec' else ())


@pytest.fixture(params=['det', 'rec'])
def kind(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture
def src(kind: str, models: dict[str, onnx.ModelProto], tmp_path: Path) -> ppocr.Loaded:
    return _source(kind, models[kind], tmp_path)


def _convert_and_verify(loaded: ppocr.Loaded, folder: Path) -> common.ModelManifest:
    ppocr.convert(loaded, folder, f'tiny-{loaded.kind}', 1)
    return ppocr.verify(
        folder, loaded, f'tiny-{loaded.kind}', 1, ppocr.synthetic_inputs(loaded.kind)
    )


def test_converts_and_verifies(src: ppocr.Loaded, tmp_path: Path) -> None:
    done = _convert_and_verify(src, tmp_path / 'out')
    assert done.verification.passed
    assert done.architecture == f'ppocr_{src.kind}'
    assert done.scale == 'medium'
    assert done.input_shape == [3, 0 if src.kind == 'det' else 48, 0]
    assert set(done.tensors) == set(src.tensors)
    assert common.require_loadable(tmp_path / 'out') == done
    assert done.num_classes == (0 if src.kind == 'det' else len(NAMES))
    assert len(done.verification.outputs) == 2
    if src.kind == 'det':
        assert [b['stride'] for b in done.spec['blocks']].count([2, 2]) == 3
        assert done.spec['taps'] == [0, 2, 4, 6]
        assert done.spec['neck'] == {'inner': 16, 'width': 8, 'mid': 4, 'lk': 9, 'ks': [7, 5, 3]}
    else:
        assert done.spec['heads'] == 2
        assert len(done.spec['layers']) == 2
        assert done.spec['norm_eps'] == pytest.approx(1e-6)
        assert [b['stride'] for b in done.spec['blocks']].count([2, 1]) == 2


def test_manifest_matches_the_schema(src: ppocr.Loaded, tmp_path: Path) -> None:
    _convert_and_verify(src, tmp_path)
    text = (tmp_path / common.MANIFEST_FILE).read_text(encoding='utf-8')
    jsonschema_rs.validator_for(json.loads(SCHEMA.read_text(encoding='utf-8'))).validate(
        json.loads(text)
    )


def test_numpy_forward_reproduces_onnx_runtime_per_stage(src: ppocr.Loaded, tmp_path: Path) -> None:
    ppocr.convert(src, tmp_path, f'tiny-{src.kind}', 1)
    modules, outputs = ppocr.numeric_checks(tmp_path, src, ppocr.synthetic_inputs(src.kind))
    assert max([*modules.values(), *outputs.values()]) < reference.RTOL
    assert {'stem', 'pre', 'block0'} <= set(modules)


def test_the_three_neck_branches_are_one_convolution_exactly(
    models: dict[str, onnx.ModelProto], tmp_path: Path
) -> None:
    src = _source('det', models['det'], tmp_path)
    x = np.random.default_rng(3).standard_normal((1, 4, 9, 11)).astype(np.float32)
    main, tall, wide = (_find_conv(models['det'], 4, 4, k) for k in ((7, 7), (7, 1), (1, 7)))
    summed = (
        ppocr_numpy.conv(x, main[0], main[1], pads=(3, 3, 3, 3))
        + ppocr_numpy.conv(x, tall[0], tall[1], pads=(3, 0, 3, 0))
        + ppocr_numpy.conv(x, wide[0], wide[1], pads=(0, 3, 0, 3))
    )
    folded = ppocr_numpy.conv(
        x, src.tensors['neck.asf0.k7.weight'], src.tensors['neck.asf0.k7.bias'], pads=(3,) * 4
    )
    np.testing.assert_allclose(folded, summed, rtol=1e-5, atol=1e-5)
    # The 7 x 1 and 1 x 7 taps sit on the centre column and row of the folded kernel, nowhere else.
    centre = src.tensors['neck.asf0.k7.weight'] - main[0]
    off = [0, 1, 2, 4, 5, 6]
    np.testing.assert_array_equal(centre[:, :, off][:, :, :, off], 0)
    assert np.abs(centre[:, :, 3, :]).max() > 0
    assert np.abs(centre[:, :, :, 3]).max() > 0


def _kernel(node: onnx.NodeProto) -> tuple[int, ...]:
    return tuple(next(a for a in node.attribute if a.name == 'kernel_shape').ints)


def _find_conv(
    model: onnx.ModelProto, cout: int, cin: int, kernel: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    init = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    for n in model.graph.node:
        if n.op_type == 'Conv' and _kernel(n) == kernel:
            w = init[n.input[1]]
            if w.shape[:2] == (cout, cin):
                return w, init[n.input[2]]
    raise AssertionError(kernel)


@pytest.mark.parametrize(
    'name',
    [
        'stem.conv1.weight',
        'blocks.1.pw1.weight',
        'blocks.0.se2.bias',
        'head.conv.weight',
        'head.up2.bias',
    ],
)
def test_planted_wrong_tensor_fails_the_numeric_check_of_the_detector(
    models: dict[str, onnx.ModelProto], tmp_path: Path, name: str
) -> None:
    src = _source('det', models['det'], tmp_path)
    bad = {**src.tensors, name: src.tensors[name] * np.float32(1.5)}
    with pytest.raises(common.VerificationError, match=r'above rtol'):
        _convert_and_verify(dataclasses.replace(src, tensors=bad), tmp_path / 'out')
    assert not common.load_manifest(tmp_path / 'out').verification.passed


@pytest.mark.parametrize(
    'name',
    ['tail.a.weight', 'layers.1.qkv.weight', 'layers.0.ln2.bias', 'head.bias', 'norm.weight'],
)
def test_planted_wrong_tensor_fails_the_numeric_check_of_the_recogniser(
    models: dict[str, onnx.ModelProto], tmp_path: Path, name: str
) -> None:
    src = _source('rec', models['rec'], tmp_path)
    bad = {**src.tensors, name: src.tensors[name] * np.float32(1.5)}
    with pytest.raises(
        (common.VerificationError, reference.ReferenceMismatchError), match=r'above rtol|greedy'
    ):
        _convert_and_verify(dataclasses.replace(src, tensors=bad), tmp_path / 'out')
    assert not common.load_manifest(tmp_path / 'out').verification.passed


def test_planted_wrong_shape_fails_the_structure_check(src: ppocr.Loaded, tmp_path: Path) -> None:
    name = 'head.conv.weight' if src.kind == 'det' else 'head.weight'
    bad = {**src.tensors, name: src.tensors[name][:-1].copy()}
    with pytest.raises(common.VerificationError, match=rf'tensor {re.escape(name)}: shape'):
        _convert_and_verify(dataclasses.replace(src, tensors=bad), tmp_path)


def test_missing_and_extra_tensors_fail_the_structure_check(
    src: ppocr.Loaded, tmp_path: Path
) -> None:
    drop = 'pre.bias'
    fewer = {k: v for k, v in src.tensors.items() if k != drop}
    with pytest.raises(common.VerificationError, match=rf'tensor {drop}: missing from the file'):
        _convert_and_verify(dataclasses.replace(src, tensors=fewer), tmp_path / 'a')
    more = {**src.tensors, 'region.weight': np.zeros(1, np.float32)}
    with pytest.raises(common.VerificationError, match=r'tensor region.weight: not expected'):
        _convert_and_verify(dataclasses.replace(src, tensors=more), tmp_path / 'b')


def _with_constant(model: onnx.ModelProto, old: float, new: float, nth: int = 0) -> onnx.ModelProto:
    out = onnx.ModelProto()
    out.CopyFrom(model)
    hits = [
        t
        for t in out.graph.initializer
        if t.dims == [] and np.isclose(float(numpy_helper.to_array(t)), old)
    ]
    hits[nth].CopyFrom(numpy_helper.from_array(np.asarray(new, dtype=np.float32), hits[nth].name))
    return out


def _edit_attr(model: onnx.ModelProto, op: str, **attrs: object) -> onnx.ModelProto:
    out = onnx.ModelProto()
    out.CopyFrom(model)
    target = next(n for n in out.graph.node if n.op_type == op)
    for key, value in attrs.items():
        kept = [a for a in target.attribute if a.name != key]
        target.ClearField('attribute')
        target.attribute.extend(kept)
        target.attribute.append(onnx.helper.make_attribute(key, value))
    return out


@pytest.mark.parametrize(
    ('make', 'match'),
    [
        (lambda m: _with_constant(m, 0.5, 0.4), 'is not 0.5'),
        (lambda m: _with_constant(m, float(np.float32(2**0.5)), 1.5), 'is not 1.41'),
        (lambda m: _edit_attr(m, 'HardSigmoid', alpha=1 / 6), 'HardSigmoid'),
        (lambda m: _edit_attr(m, 'Resize', nearest_mode='ceil'), 'Resize'),
        (lambda m: _edit_attr(m, 'MaxPool', kernel_shape=[3, 3]), 'MaxPool'),
        (lambda m: _edit_attr(m, 'ConvTranspose', strides=[1, 1]), 'ConvTranspose'),
    ],
)
def test_forms_of_the_detector_the_engine_does_not_build_are_refused_by_name(
    models: dict[str, onnx.ModelProto], tmp_path: Path, make: object, match: str
) -> None:
    with pytest.raises(common.ConversionError, match=match):
        _source('det', make(models['det']), tmp_path)  # type: ignore[operator]


def test_an_operator_nothing_accounts_for_is_refused(
    models: dict[str, onnx.ModelProto], tmp_path: Path
) -> None:
    model = onnx.ModelProto()
    model.CopyFrom(models['det'])
    model.graph.node.append(onnx.helper.make_node('Neg', ['x'], ['unaccounted'], name='extra'))
    with pytest.raises(common.ConversionError, match=r'nothing converts.*Neg'):
        _source('det', model, tmp_path)


def test_a_recogniser_with_other_heads_or_scale_is_read_or_refused(
    models: dict[str, onnx.ModelProto], tmp_path: Path
) -> None:
    src = _source('rec', models['rec'], tmp_path)
    assert src.spec['heads'] == 2
    bad = _with_constant_vector(models['rec'], [(16 // 2) ** -0.5], [0.5])
    with pytest.raises(common.ConversionError, match='query scale'):
        _source('rec', bad, tmp_path)


def _with_constant_vector(
    model: onnx.ModelProto, old: list[float], new: list[float]
) -> onnx.ModelProto:
    out = onnx.ModelProto()
    out.CopyFrom(model)
    for t in out.graph.initializer:
        arr = numpy_helper.to_array(t)
        if arr.shape == (1,) and np.allclose(arr, old, rtol=1e-6):
            t.CopyFrom(numpy_helper.from_array(np.array(new, dtype=np.float32), t.name))
            return out
    raise AssertionError('no such constant')


def test_the_class_names_must_match_the_graphs_classes(
    models: dict[str, onnx.ModelProto], tmp_path: Path
) -> None:
    with pytest.raises(common.ConversionError, match='10 classes in the graph, 9 names'):
        ppocr.from_model('rec', models['rec'], tmp_path / 'x.onnx', URL, NAMES[:-1])


def test_input_constants_are_the_exporters() -> None:
    det = (ROOT / 'export' / 'export_paddleocr_det.py').read_text(encoding='utf-8')
    mean = re.search(r'UINT8_MEAN = \(([^)]*)\)', det)
    std = re.search(r'UINT8_STD = \(([^)]*)\)', det)
    assert mean
    assert std
    assert [float(v) for v in mean.group(1).split(',')] == ppocr.INPUT['det']['mean']
    assert [float(v) for v in std.group(1).split(',')] == ppocr.INPUT['det']['std']
    rec = (ROOT / 'export' / 'export_paddleocr_rec.py').read_text(encoding='utf-8')
    assert '(x / 255 - 0.5) / 0.5' in rec
    assert ppocr.INPUT['rec'] == {'mean': [0.5] * 3, 'std': [0.5] * 3}


def test_ctc_reading_merges_repeats_and_drops_blanks() -> None:
    probs = np.zeros((7, 5))
    probs[np.arange(7), [0, 2, 2, 0, 2, 3, 3]] = 1.0
    assert ppocr.ctc_text(probs) == [2, 2, 3]


@pytest.mark.skipif(
    not (REAL / 'ppocrv6_det_medium.onnx').is_file(),
    reason='the real detector is not on this machine',
)
def test_the_real_detector_converts_and_verifies(tmp_path: Path) -> None:
    model = onnx.load(str(REAL / 'ppocrv6_det_medium.onnx'), load_external_data=False)
    src = ppocr.from_model('det', model, REAL / 'ppocrv6_det_medium.onnx', URL)
    done = _convert_and_verify(src, tmp_path)
    assert done.verification.passed
    assert len(done.spec['blocks']) == 13
    assert done.spec['taps'] == [1, 4, 9, 12]


@pytest.mark.skipif(
    not (REAL / 'ppocrv6_rec_medium.onnx').is_file()
    or not (REAL / 'ppocrv6_rec_medium.inference.yml').is_file(),
    reason='the real recogniser is not on this machine',
)
def test_the_real_recogniser_converts_and_verifies(tmp_path: Path) -> None:
    model = onnx.load(str(REAL / 'ppocrv6_rec_medium.onnx'), load_external_data=False)
    names = ppocr.character_names(REAL / 'ppocrv6_rec_medium.inference.yml')
    src = ppocr.from_model('rec', model, REAL / 'ppocrv6_rec_medium.onnx', URL, names)
    done = _convert_and_verify(src, tmp_path)
    assert done.verification.passed
    assert (done.spec['heads'], len(done.spec['layers']), done.num_classes) == (8, 2, 18710)
    assert done.class_names[0] == '<blank>'
    assert done.class_names[-1] == ' '
