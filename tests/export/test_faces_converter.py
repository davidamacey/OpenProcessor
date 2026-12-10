"""export/weights/{scrfd,arcface}.py: the face detector and recogniser convert to verified FP32 safetensors.

The models are tiny synthetic graphs with the published exports' node order, operators and attributes
(``face_tiny``: random weights, never the real checkpoints). What is checked: the architecture and tensors are
read by walking the graph, the NumPy forward built only from the written file reproduces ONNX Runtime at every
stage and on every output, the folds the converters make (the box scale, the input normalisation, the batch
norms of the classifier) are exact, the verifier fails closed on a planted wrong tensor, a wrong shape and a
missing or an extra tensor, and a graph of another form is refused by name. The real graphs are also converted
when they are on this machine (``FACE_ONNX_DIR`` or the export cache); without them those tests skip.
"""

# ruff: noqa: E402
from __future__ import annotations

import dataclasses
import json
import os
import sys
from pathlib import Path
from typing import Any

import jsonschema_rs
import numpy as np
import onnx
import pytest


ROOT = Path(__file__).resolve().parents[2]
for _dir in (ROOT / 'export', ROOT, Path(__file__).resolve().parent):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

import face_tiny as tiny
from weights import arcface, arcface_numpy, common, face_onnx, reference, scrfd, scrfd_numpy


SCHEMA = ROOT / 'contracts' / 'json' / 'model_manifest_v1.json'
URL = 'https://example.test/tiny.onnx'
REAL_DIR = Path(
    os.environ.get('FACE_ONNX_DIR', ROOT / 'artifacts_local/models/model-cache/pytorch_models')
)


def _images(size: int, count: int = 2, seed: int = 4) -> dict[str, np.ndarray]:
    """Structured uint8 images (gradients and blobs), so every stage has non-trivial values."""
    rng = np.random.default_rng(seed)
    out = {}
    yy, xx = np.mgrid[0:size, 0:size]
    for i in range(count):
        planes = [
            127 + 120 * np.sin((xx + 3 * i) / (4.0 + c)) * np.cos((yy + i) / (5.0 + c))
            for c in range(3)
        ]
        noise = rng.integers(-20, 21, (3, size, size))
        out[f'img{i}'] = np.clip(np.stack(planes) + noise, 0, 255).astype(np.uint8)[None]
    return out


def _save(model: onnx.ModelProto, path: Path) -> Path:
    onnx.save(model, str(path))
    return path


@pytest.fixture(scope='module', params=[True, False], ids=['batched', 'original'])
def scrfd_model(request: pytest.FixtureRequest) -> onnx.ModelProto:
    return tiny.build_scrfd(batched=request.param)


@pytest.fixture
def scrfd_src(scrfd_model: onnx.ModelProto, tmp_path: Path) -> scrfd.Loaded:
    return scrfd.from_model(scrfd_model, _save(scrfd_model, tmp_path / 's.onnx'), URL)


@pytest.fixture(scope='module')
def arcface_model() -> onnx.ModelProto:
    return tiny.build_arcface()


@pytest.fixture
def arcface_src(arcface_model: onnx.ModelProto, tmp_path: Path) -> arcface.Loaded:
    return arcface.from_model(arcface_model, _save(arcface_model, tmp_path / 'a.onnx'), URL)


def _scrfd_run(src: scrfd.Loaded, folder: Path) -> common.ModelManifest:
    scrfd.convert(src, folder, 'tiny-scrfd', 1)
    return scrfd.verify(folder, src, 'tiny-scrfd', 1, _images(64))


def _arcface_run(src: arcface.Loaded, folder: Path) -> common.ModelManifest:
    arcface.convert(src, folder, 'tiny-arcface', 1)
    return arcface.verify(folder, src, 'tiny-arcface', 1, _images(32))


# ----------------------------------------------------------------------------------------------- SCRFD


def test_scrfd_converts_and_verifies(scrfd_src: scrfd.Loaded, tmp_path: Path) -> None:
    done = _scrfd_run(scrfd_src, tmp_path)
    assert done.verification.passed
    assert (done.architecture, done.scale, done.task) == ('scrfd', '10g-bnkps', 'detect')
    assert done.class_names == ['face']
    assert done.num_classes == 1
    assert done.input_shape == [3, 640, 640] or done.input_shape == [
        3,
        *scrfd_src.spec['input_size'],
    ]
    spec = done.spec
    assert spec['stem'] == [4, 4, 6]
    assert [(s['blocks'], s['planes'], s['stride']) for s in spec['stages']] == [
        (1, 6, 1),
        (2, 8, 2),
        (1, 8, 2),
        (1, 12, 2),
    ]
    assert spec['neck'] == {'channels': 6, 'in': [8, 8, 12]}
    assert spec['head']['anchors'] == 2
    assert spec['head']['tower'] == 2
    assert set(done.tensors) == set(scrfd_numpy.expected_shapes(spec))
    assert common.require_loadable(tmp_path) == done
    # stem, 5 blocks, 3 neck outputs; nine outputs on each of two images.
    assert len(done.verification.modules) == 9
    assert len(done.verification.outputs) == 18


def test_scrfd_manifest_offers_the_compact_read_floor(
    scrfd_src: scrfd.Loaded, tmp_path: Path
) -> None:
    done = _scrfd_run(scrfd_src, tmp_path)
    assert done.decode_score_floor == scrfd.DECODE_SCORE_FLOOR
    assert 0 < scrfd.DECODE_SCORE_FLOOR <= 0.5  # at or under the photo and video thresholds
    assert json.loads((tmp_path / common.MANIFEST_FILE).read_text())['decode_score_floor'] == (
        scrfd.DECODE_SCORE_FLOOR
    )


def test_the_recogniser_offers_no_floor(arcface_src: arcface.Loaded, tmp_path: Path) -> None:
    assert _arcface_run(arcface_src, tmp_path).decode_score_floor is None


def test_a_floor_the_architecture_does_not_define_fails_the_structure_check(
    scrfd_src: scrfd.Loaded, tmp_path: Path
) -> None:
    _scrfd_run(scrfd_src, tmp_path)
    manifest = common.load_manifest(tmp_path)
    common.store_manifest(tmp_path, manifest.model_copy(update={'decode_score_floor': 0.9}))
    problems = common.structure_problems(tmp_path, scrfd.model_spec(scrfd_src, 'tiny-scrfd', 1))
    assert any('decode_score_floor' in p for p in problems)


def test_both_forms_of_the_graph_give_the_same_file(tmp_path: Path) -> None:
    folders = []
    for batched in (True, False):
        model = tiny.build_scrfd(batched=batched)
        src = scrfd.from_model(model, _save(model, tmp_path / f'{batched}.onnx'), URL)
        folder = tmp_path / str(batched)
        _scrfd_run(src, folder)
        folders.append(folder / common.MODEL_FILE)
    assert folders[0].read_bytes() == folders[1].read_bytes()


def test_manifest_matches_the_schema(scrfd_src: scrfd.Loaded, tmp_path: Path) -> None:
    _scrfd_run(scrfd_src, tmp_path)
    text = (tmp_path / common.MANIFEST_FILE).read_text(encoding='utf-8')
    jsonschema_rs.validator_for(json.loads(SCHEMA.read_text(encoding='utf-8'))).validate(
        json.loads(text)
    )


def test_scrfd_numpy_forward_reproduces_onnx_runtime_per_stage(
    scrfd_src: scrfd.Loaded, tmp_path: Path
) -> None:
    scrfd.convert(scrfd_src, tmp_path, 'tiny-scrfd', 1)
    modules, outputs = scrfd.numeric_checks(tmp_path, scrfd_src, _images(64))
    assert max([*modules.values(), *outputs.values()]) < reference.RTOL


def test_the_box_scale_and_the_input_normalisation_are_folded_exactly(
    scrfd_model: onnx.ModelProto, scrfd_src: scrfd.Loaded
) -> None:
    net = face_onnx.Net(scrfd_model)
    inits = net.init
    scales = [float(inits[n.input[1]]) for n in scrfd_model.graph.node if n.op_type == 'Mul']
    assert scrfd_src.spec['head']['reg_scale_folded'] == pytest.approx(scales)
    first = next(n for n in scrfd_model.graph.node if n.op_type == 'Conv')
    np.testing.assert_allclose(
        scrfd_src.tensors['stem.0.weight'],
        inits[first.input[1]] * np.float32(255 / 128),
        rtol=1e-6,
    )
    assert scrfd_src.spec['normalize']['scale'] == pytest.approx(255 / 128)


@pytest.mark.parametrize(
    'name',
    [
        'stem.1.weight',
        'layer2.1.conv2.bias',
        'layer3.0.shortcut.weight',
        'neck.lateral.2.weight',
        'neck.down.1.weight',
        'head.1.tower.0.weight',
        'head.2.reg.bias',
        'head.0.kps.weight',
    ],
)
def test_planted_wrong_tensor_fails_the_numeric_check(
    scrfd_src: scrfd.Loaded, tmp_path: Path, name: str
) -> None:
    bad = {**scrfd_src.tensors, name: scrfd_src.tensors[name] * np.float32(1.5) + np.float32(0.01)}
    with pytest.raises(common.VerificationError, match='above rtol'):
        _scrfd_run(dataclasses.replace(scrfd_src, tensors=bad), tmp_path)
    assert not common.load_manifest(tmp_path).verification.passed


def test_scrfd_planted_wrong_shape_fails_the_structure_check(
    scrfd_src: scrfd.Loaded, tmp_path: Path
) -> None:
    bad = {
        **scrfd_src.tensors,
        'head.0.cls.weight': scrfd_src.tensors['head.0.cls.weight'][:1].copy(),
    }
    with pytest.raises(common.VerificationError, match=r'tensor head\.0\.cls\.weight: shape'):
        _scrfd_run(dataclasses.replace(scrfd_src, tensors=bad), tmp_path)


def test_scrfd_missing_and_extra_tensors_fail_the_structure_check(
    scrfd_src: scrfd.Loaded, tmp_path: Path
) -> None:
    fewer = {k: v for k, v in scrfd_src.tensors.items() if k != 'neck.fpn.0.bias'}
    with pytest.raises(common.VerificationError, match=r'tensor neck\.fpn\.0\.bias: missing'):
        _scrfd_run(dataclasses.replace(scrfd_src, tensors=fewer), tmp_path / 'a')
    more = {**scrfd_src.tensors, 'head.0.scale': np.zeros(1, np.float32)}
    with pytest.raises(common.VerificationError, match=r'tensor head\.0\.scale: not expected'):
        _scrfd_run(dataclasses.replace(scrfd_src, tensors=more), tmp_path / 'b')


def _edit(model: onnx.ModelProto, op: str, nth: int = 0, **attrs: Any) -> onnx.ModelProto:
    out = onnx.ModelProto()
    out.CopyFrom(model)
    target = [n for n in out.graph.node if n.op_type == op][nth]
    for key, value in attrs.items():
        kept = [a for a in target.attribute if a.name != key]
        target.ClearField('attribute')
        target.attribute.extend(kept)
        target.attribute.append(onnx.helper.make_attribute(key, value))
    return out


@pytest.mark.parametrize(
    ('op', 'nth', 'attrs', 'match'),
    [
        ('Conv', 0, {'strides': [1, 1]}, 'strides'),
        ('Conv', 3, {'pads': [0, 0, 0, 0]}, 'pads'),
        ('MaxPool', 0, {'strides': [1, 1]}, 'max pool'),
        ('AveragePool', 0, {'ceil_mode': 0}, 'average pool'),
        ('Resize', 0, {'mode': 'linear'}, 'resize'),
        ('Transpose', 0, {'perm': [0, 1, 2, 3]}, 'transpose'),
    ],
)
def test_scrfd_layers_of_another_form_are_refused_by_name(
    scrfd_model: onnx.ModelProto,
    tmp_path: Path,
    op: str,
    nth: int,
    attrs: dict[str, Any],
    match: str,
) -> None:
    edited = _edit(scrfd_model, op, nth, **attrs)
    with pytest.raises(common.ConversionError, match=match):
        scrfd.from_model(edited, _save(edited, tmp_path / 'x.onnx'), URL)


def test_scrfd_a_sum_wired_to_the_wrong_tensor_is_refused(
    scrfd_model: onnx.ModelProto, tmp_path: Path
) -> None:
    edited = onnx.ModelProto()
    edited.CopyFrom(scrfd_model)
    add = next(n for n in edited.graph.node if n.op_type == 'Add')
    add.input[0], add.input[1] = add.input[1], add.input[0]
    with pytest.raises(common.ConversionError, match='residual sum'):
        scrfd.from_model(edited, _save(edited, tmp_path / 'x.onnx'), URL)


def test_scrfd_a_weight_nothing_converts_is_refused(
    scrfd_model: onnx.ModelProto, tmp_path: Path
) -> None:
    edited = onnx.ModelProto()
    edited.CopyFrom(scrfd_model)
    edited.graph.initializer.append(onnx.numpy_helper.from_array(np.ones(8, np.float32), 'stray'))
    with pytest.raises(common.ConversionError, match='nothing converts'):
        scrfd.from_model(edited, _save(edited, tmp_path / 'x.onnx'), URL)


def test_scrfd_forward_refuses_an_input_that_is_not_a_multiple_of_32(
    scrfd_src: scrfd.Loaded,
) -> None:
    net = scrfd_numpy.ScrfdNumpy(scrfd_src.spec, scrfd_src.tensors)
    with pytest.raises(common.ConversionError, match='multiples of 32'):
        net.run(np.zeros((1, 3, 48, 64), np.uint8))


# --------------------------------------------------------------------------------------------- ArcFace


def test_arcface_converts_and_verifies(arcface_src: arcface.Loaded, tmp_path: Path) -> None:
    done = _arcface_run(arcface_src, tmp_path)
    assert done.verification.passed
    assert (done.architecture, done.scale, done.num_classes) == ('iresnet', 'r50-w600k', 0)
    assert done.class_names == []
    assert done.task is None
    assert done.input_shape == [3, 32, 32]
    spec = done.spec
    assert spec['stem'] == 4
    assert spec['embedding'] == 12
    assert spec['final_map'] == [2, 2]
    assert [(s['blocks'], s['planes']) for s in spec['stages']] == [(1, 4), (2, 6), (1, 8), (1, 10)]
    assert set(done.tensors) == set(arcface_numpy.expected_shapes(spec))
    assert common.require_loadable(tmp_path) == done
    # stem and 5 blocks; the embedding of each of two images.
    assert len(done.verification.modules) == 6
    assert len(done.verification.outputs) == 2
    assert done.tensors['fc.weight'].shape == [12, 10, 2, 2]


def test_arcface_manifest_matches_the_schema(arcface_src: arcface.Loaded, tmp_path: Path) -> None:
    _arcface_run(arcface_src, tmp_path)
    text = (tmp_path / common.MANIFEST_FILE).read_text(encoding='utf-8')
    jsonschema_rs.validator_for(json.loads(SCHEMA.read_text(encoding='utf-8'))).validate(
        json.loads(text)
    )


def test_arcface_numpy_forward_reproduces_onnx_runtime_per_stage(
    arcface_src: arcface.Loaded, tmp_path: Path
) -> None:
    arcface.convert(arcface_src, tmp_path, 'tiny-arcface', 1)
    modules, outputs = arcface.numeric_checks(tmp_path, arcface_src, _images(32))
    assert max([*modules.values(), *outputs.values()]) < reference.RTOL


def test_the_classifier_batch_norms_and_the_input_scale_are_folded_exactly(
    arcface_model: onnx.ModelProto, arcface_src: arcface.Loaded
) -> None:
    net = face_onnx.Net(arcface_model)
    first = next(n for n in arcface_model.graph.node if n.op_type == 'Conv')
    np.testing.assert_allclose(
        arcface_src.tensors['stem.weight'], net.init[first.input[1]] * np.float32(2), rtol=1e-6
    )
    # The fold is the identity of the three layers: bn2, flatten + gemm, bn on a random map.
    bns = [n for n in arcface_model.graph.node if n.op_type == 'BatchNormalization']
    gemm = next(n for n in arcface_model.graph.node if n.op_type == 'Gemm')

    def affine(node: onnx.NodeProto) -> tuple[np.ndarray, np.ndarray]:
        g, b, m, v = (net.init[i].astype(np.float64) for i in node.input[1:5])
        s = g / np.sqrt(v + 1e-5)
        return s, b - m * s

    s2, t2 = affine(bns[-2])
    sf, tf = affine(bns[-1])
    x = np.random.default_rng(1).standard_normal((10, 2, 2))
    y = (
        (x * s2[:, None, None] + t2[:, None, None]).reshape(-1)
        @ net.init[gemm.input[1]].T.astype(np.float64)
    ) + net.init[gemm.input[2]]
    want = y * sf + tf
    got = (
        np.einsum('chw,ochw->o', x, arcface_src.tensors['fc.weight'].astype(np.float64))
        + arcface_src.tensors['fc.bias']
    )
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    'name',
    [
        'stem.weight',
        'stem.prelu',
        'layer1.0.bn.scale',
        'layer2.1.bn.shift',
        'layer2.0.conv1.weight',
        'layer3.0.prelu',
        'layer4.0.shortcut.bias',
        'fc.weight',
        'fc.bias',
    ],
)
def test_arcface_planted_wrong_tensor_fails_the_numeric_check(
    arcface_src: arcface.Loaded, tmp_path: Path, name: str
) -> None:
    bad = {
        **arcface_src.tensors,
        name: arcface_src.tensors[name] * np.float32(1.5) + np.float32(0.02),
    }
    with pytest.raises(common.VerificationError, match='above rtol'):
        _arcface_run(dataclasses.replace(arcface_src, tensors=bad), tmp_path)
    assert not common.load_manifest(tmp_path).verification.passed


def test_arcface_planted_wrong_shape_fails_the_structure_check(
    arcface_src: arcface.Loaded, tmp_path: Path
) -> None:
    bad = {**arcface_src.tensors, 'fc.weight': arcface_src.tensors['fc.weight'][:, :, :1].copy()}
    with pytest.raises(common.VerificationError, match=r'tensor fc\.weight: shape'):
        _arcface_run(dataclasses.replace(arcface_src, tensors=bad), tmp_path)


def test_arcface_missing_and_extra_tensors_fail_the_structure_check(
    arcface_src: arcface.Loaded, tmp_path: Path
) -> None:
    fewer = {k: v for k, v in arcface_src.tensors.items() if k != 'stem.prelu'}
    with pytest.raises(common.VerificationError, match=r'tensor stem\.prelu: missing'):
        _arcface_run(dataclasses.replace(arcface_src, tensors=fewer), tmp_path / 'a')
    more = {**arcface_src.tensors, 'bn2.scale': np.zeros(10, np.float32)}
    with pytest.raises(common.VerificationError, match=r'tensor bn2\.scale: not expected'):
        _arcface_run(dataclasses.replace(arcface_src, tensors=more), tmp_path / 'b')


@pytest.mark.parametrize(
    ('op', 'nth', 'attrs', 'match'),
    [
        ('Conv', 1, {'strides': [2, 2]}, 'strides'),
        ('Gemm', 0, {'transB': 0}, 'plain x'),
        ('Flatten', 0, {'axis': 2}, 'flatten'),
    ],
)
def test_arcface_layers_of_another_form_are_refused_by_name(
    arcface_model: onnx.ModelProto,
    tmp_path: Path,
    op: str,
    nth: int,
    attrs: dict[str, Any],
    match: str,
) -> None:
    edited = _edit(arcface_model, op, nth, **attrs)
    with pytest.raises(common.ConversionError, match=match):
        arcface.from_model(edited, _save(edited, tmp_path / 'x.onnx'), URL)


def test_arcface_a_prelu_with_one_slope_for_all_channels_is_refused(
    arcface_model: onnx.ModelProto, tmp_path: Path
) -> None:
    edited = onnx.ModelProto()
    edited.CopyFrom(arcface_model)
    node = next(n for n in edited.graph.node if n.op_type == 'PRelu')
    for init in edited.graph.initializer:
        if init.name == node.input[1]:
            init.CopyFrom(
                onnx.numpy_helper.from_array(np.full((1, 1, 1), 0.25, np.float32), init.name)
            )
    with pytest.raises(common.ConversionError, match='one per channel'):
        arcface.from_model(edited, _save(edited, tmp_path / 'x.onnx'), URL)


def test_arcface_an_input_that_is_not_a_multiple_of_16_is_refused(tmp_path: Path) -> None:
    model = tiny.build_arcface()
    dims = model.graph.input[0].type.tensor_type.shape.dim
    dims[2].dim_value = dims[3].dim_value = 30
    with pytest.raises(common.ConversionError, match='divisible by 16'):
        arcface.from_model(model, _save(model, tmp_path / 'x.onnx'), URL)


# ----------------------------------------------------------------------------------------------- real


@pytest.mark.skipif(
    not (REAL_DIR / 'scrfd_10g_bnkps_batched.onnx').is_file(),
    reason='the real detector is not here',
)
def test_the_real_detector_converts_and_verifies(tmp_path: Path) -> None:
    src = scrfd.load_source(REAL_DIR / 'scrfd_10g_bnkps_batched.onnx', URL)
    scrfd.convert(src, tmp_path, 'scrfd_10g_bnkps', 1)
    done = scrfd.verify(tmp_path, src, 'scrfd_10g_bnkps', 1, scrfd.public_images(640))
    assert done.verification.passed
    assert len(done.tensors) == 116
    assert max([*done.verification.modules.values(), *done.verification.outputs.values()]) < 1e-5


@pytest.mark.skipif(
    not (REAL_DIR / 'arcface_w600k_r50.onnx').is_file(), reason='the real recognizer is not here'
)
def test_the_real_recogniser_converts_and_verifies(tmp_path: Path) -> None:
    src = arcface.load_source(REAL_DIR / 'arcface_w600k_r50.onnx', URL)
    arcface.convert(src, tmp_path, 'arcface_w600k_r50', 1)
    done = arcface.verify(tmp_path, src, 'arcface_w600k_r50', 1, arcface.public_faces(112))
    assert done.verification.passed
    assert len(done.tensors) == 181
    assert done.spec['stages'] == [
        {'blocks': 3, 'planes': 64, 'stride': 2},
        {'blocks': 4, 'planes': 128, 'stride': 2},
        {'blocks': 14, 'planes': 256, 'stride': 2},
        {'blocks': 3, 'planes': 512, 'stride': 2},
    ]
