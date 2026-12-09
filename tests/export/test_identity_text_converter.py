"""export/weights/identity_text.py: the identity text line reader converts to verified FP32 safetensors.

The model is a tiny synthetic graph with the Keras export's node names and layouts (``identity_text_tiny``:
random weights, never the real checkpoint). What is checked: the architecture and tensors are read from the
graph by node name, the NumPy forward built only from the written file reproduces ONNX Runtime at every
stage and the decoded text of every crop is identical, the verifier fails closed on a planted wrong tensor,
a wrong shape and a missing or an extra tensor, a form of the graph the engine does not build is refused
by name, and the one-hot patch unfolding is folded exactly. The real ``cct_s_v2_global.onnx`` is also
converted when it is on this machine (``IDENTITY_TEXT_ONNX`` or the export cache); without it that test skips.
"""

# ruff: noqa: E402
from __future__ import annotations

import dataclasses
import json
import os
import sys
from pathlib import Path

import jsonschema_rs
import numpy as np
import onnx
import pytest


ROOT = Path(__file__).resolve().parents[2]
for _dir in (ROOT / 'export', ROOT, Path(__file__).resolve().parent):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

import identity_text_tiny as tiny
from weights import common, identity_text, identity_text_numpy, reference


SCHEMA = ROOT / 'contracts' / 'json' / 'model_manifest_v1.json'
URL = 'https://example.test/tiny.onnx'
REAL = Path(
    os.environ.get(
        'IDENTITY_TEXT_ONNX',
        ROOT
        / 'artifacts_local/models/model-cache/pytorch_models/identity_text/cct_s_v2_global.onnx',
    )
)
CONFIG = Path(
    os.environ.get('IDENTITY_TEXT_CONFIG', REAL.with_name('cct_s_v2_global_plate_config.yaml'))
)


def _source(model: onnx.ModelProto, tmp: Path) -> identity_text.Loaded:
    path = tmp / 'tiny.onnx'
    onnx.save(model, str(path))
    return identity_text.from_model(model, (tiny.ALPHABET, tiny.PAD), path, URL)


def _images(src: identity_text.Loaded) -> dict[str, np.ndarray]:
    return identity_text.synthetic_plates(src.spec['input_height'], src.spec['input_width'])


@pytest.fixture(scope='module')
def model() -> onnx.ModelProto:
    return tiny.build()


@pytest.fixture
def src(model: onnx.ModelProto, tmp_path: Path) -> identity_text.Loaded:
    return _source(model, tmp_path)


def _convert_and_verify(loaded: identity_text.Loaded, folder: Path) -> common.ModelManifest:
    identity_text.convert(loaded, folder, 'tiny-reader', 1)
    return identity_text.verify(folder, loaded, 'tiny-reader', 1, _images(loaded))


def test_converts_and_verifies(src: identity_text.Loaded, tmp_path: Path) -> None:
    folder = tmp_path / 'out'
    done = _convert_and_verify(src, folder)
    assert done.verification.passed
    assert (done.architecture, done.scale, done.num_classes) == ('cct', 'cct-s-v2-global', 8)
    assert done.class_names == list(tiny.ALPHABET)
    assert done.input_shape == [3, 16, 32]
    assert (done.spec['width'], done.spec['heads'], done.spec['reducer_heads']) == (24, 2, 4)
    assert (done.spec['layers'], done.spec['post_layers'], done.spec['tokens']) == (2, 1, 32)
    assert set(done.tensors) == set(identity_text_numpy.expected_shapes(done.spec))
    assert common.require_loadable(folder) == done
    # stem, embedded, 2 blocks, reduced, 1 post block.
    assert len(done.verification.modules) == 6
    assert len(done.verification.outputs) == 6


def test_manifest_matches_the_schema(src: identity_text.Loaded, tmp_path: Path) -> None:
    _convert_and_verify(src, tmp_path)
    text = (tmp_path / common.MANIFEST_FILE).read_text(encoding='utf-8')
    jsonschema_rs.validator_for(json.loads(SCHEMA.read_text(encoding='utf-8'))).validate(
        json.loads(text)
    )


def test_numpy_forward_reproduces_onnx_runtime_per_stage(
    src: identity_text.Loaded, tmp_path: Path
) -> None:
    identity_text.convert(src, tmp_path, 'tiny-reader', 1)
    modules, outputs = identity_text.numeric_checks(tmp_path, src, _images(src))
    assert max([*modules.values(), *outputs.values()]) < reference.RTOL


def test_the_patch_unfolding_is_folded_into_the_dense_layer_exactly(
    src: identity_text.Loaded,
) -> None:
    graph = identity_text._Graph(tiny.build())
    dense = graph.input_of('mlp_1/dense_1/MatMul', 1)  # [4 * c, dim], the source's layout
    folded = src.tensors['embed.weight']  # [dim, c, 2, 2]
    c = folded.shape[1]
    for ky in range(2):
        for kx in range(2):
            for ch in range(c):
                np.testing.assert_array_equal(folded[:, ch, ky, kx], dense[(ky * 2 + kx) * c + ch])


@pytest.mark.parametrize(
    'name',
    [
        'stem.1.weight',
        'blocks.1.attn.qkv.weight',
        'blocks.0.norm2.alpha',
        'reducer.query',
        'head.bias',
    ],
)
def test_planted_wrong_tensor_fails_the_numeric_check(
    src: identity_text.Loaded, tmp_path: Path, name: str
) -> None:
    bad = {**src.tensors, name: src.tensors[name] * np.float32(1.5)}
    # Either the stage errors exceed rtol or, first, a crop reads another text: both fail closed.
    with pytest.raises(
        (common.VerificationError, reference.ReferenceMismatchError),
        match=r'above rtol|decoded text',
    ):
        _convert_and_verify(dataclasses.replace(src, tensors=bad), tmp_path)
    assert not common.load_manifest(tmp_path).verification.passed


def test_planted_wrong_shape_fails_the_structure_check(
    src: identity_text.Loaded, tmp_path: Path
) -> None:
    bad = {**src.tensors, 'head.weight': src.tensors['head.weight'][:-1].copy()}
    with pytest.raises(common.VerificationError, match=r'tensor head\.weight: shape'):
        _convert_and_verify(dataclasses.replace(src, tensors=bad), tmp_path)


def test_missing_and_extra_tensors_fail_the_structure_check(
    src: identity_text.Loaded, tmp_path: Path
) -> None:
    fewer = {k: v for k, v in src.tensors.items() if k != 'pos_embed'}
    with pytest.raises(common.VerificationError, match=r'tensor pos_embed: missing from the file'):
        _convert_and_verify(dataclasses.replace(src, tensors=fewer), tmp_path / 'a')
    more = {**src.tensors, 'region.weight': np.zeros(1, np.float32)}
    with pytest.raises(common.VerificationError, match=r'tensor region.weight: not expected'):
        _convert_and_verify(dataclasses.replace(src, tensors=more), tmp_path / 'b')


def test_a_different_text_is_a_failure_even_inside_rtol() -> None:
    probabilities = np.zeros((4, 8))
    probabilities[np.arange(4), [0, 1, 7, 2]] = 1.0
    assert identity_text.decode_text(probabilities, tiny.ALPHABET, tiny.PAD) == '012'
    probabilities[2, 7], probabilities[2, 3] = 0.0, 1.0
    assert identity_text.decode_text(probabilities, tiny.ALPHABET, tiny.PAD) == '0132'


def _edit(model: onnx.ModelProto, node: str, **attrs: object) -> onnx.ModelProto:
    out = onnx.ModelProto()
    out.CopyFrom(model)
    target = next(n for n in out.graph.node if n.name.endswith(node))
    for key, value in attrs.items():
        kept = [a for a in target.attribute if a.name != key]
        target.ClearField('attribute')
        target.attribute.extend(kept)
        target.attribute.append(onnx.helper.make_attribute(key, value))
    return out


@pytest.mark.parametrize(
    ('node', 'attrs', 'match'),
    [
        ('conv_stem_1/conv2d_1/BiasAdd', {'strides': [2, 2]}, 'strides'),
        ('max_blur_pooling2d_1/MaxPool2d', {'pads': [1, 1, 0, 0]}, 'pads'),
        ('max_blur_pooling2d_1/depthwise', {'strides': [1, 1]}, 'strides'),
        ('patch_extractor_1/convolution', {'strides': [1, 1]}, 'strides'),
    ],
)
def test_layers_of_another_form_are_refused_by_name(
    model: onnx.ModelProto, tmp_path: Path, node: str, attrs: dict[str, object], match: str
) -> None:
    with pytest.raises(common.ConversionError, match=match):
        _source(_edit(model, node, **attrs), tmp_path)


def test_a_patch_extractor_that_is_not_the_one_hot_unfolding_is_refused(
    model: onnx.ModelProto, tmp_path: Path
) -> None:
    edited = onnx.ModelProto()
    edited.CopyFrom(model)
    for init in edited.graph.initializer:
        if init.name.endswith('patch_extractor_1/convolution__395:0'):
            array = onnx.numpy_helper.to_array(init).copy()
            array[0] = array[1]
            init.CopyFrom(onnx.numpy_helper.from_array(array, init.name))
    with pytest.raises(common.ConversionError, match='one-hot'):
        _source(edited, tmp_path)


def test_an_attention_scale_that_is_not_the_head_width_is_refused(
    model: onnx.ModelProto, tmp_path: Path
) -> None:
    edited = onnx.ModelProto()
    edited.CopyFrom(model)
    for init in edited.graph.initializer:
        if init.name.endswith('transformer_block_1_1/multi_head_attention_1_1/Cast/x:0'):
            init.CopyFrom(onnx.numpy_helper.from_array(np.asarray(np.float32(0.5)), init.name))
    with pytest.raises(common.ConversionError, match='attention scale'):
        _source(edited, tmp_path)


def test_an_alphabet_that_is_not_the_head_is_refused(
    model: onnx.ModelProto, tmp_path: Path
) -> None:
    with pytest.raises(common.ConversionError, match='classes'):
        identity_text.from_model(model, ('012', '_'), tmp_path / 'x.onnx', URL)


def test_synthetic_crops_are_deterministic_planes() -> None:
    a = identity_text.synthetic_plates(64, 128)
    b = identity_text.synthetic_plates(64, 128)
    assert list(a) == list(b)
    assert len(a) >= 2
    for name, image in a.items():
        assert image.shape == (3, 64, 128)
        assert image.dtype == np.uint8
        np.testing.assert_array_equal(image, b[name])
        assert image.std() > 10  # a plate with writing, not a flat colour


@pytest.mark.skipif(
    not (REAL.is_file() and CONFIG.is_file()), reason='the real reader graph is not on this machine'
)
def test_the_real_reader_converts_and_reads_identical_text(tmp_path: Path) -> None:
    real = identity_text.load_source(REAL, CONFIG, URL)
    done = _convert_and_verify(real, tmp_path)
    assert done.verification.passed
    assert len(done.tensors) == 136
    assert done.class_names == list('0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_')
    assert max([*done.verification.modules.values(), *done.verification.outputs.values()]) < 1e-5
