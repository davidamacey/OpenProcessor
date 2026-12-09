#!/usr/bin/env python3
"""Write the synthetic fixtures of the plate reader tests (card P3.2): a tiny reader and ONNX Runtime's outputs.

    .venv/bin/python engine/crates/vit_rs/tests/fixtures/make_cct_fixtures.py

The model is a tiny graph with the node names and layouts of the Keras export of ``cct-s-v2-global-model`` (``tests/
export/identity_text_tiny.py``: random weights, never a real checkpoint): 16 x 32 input, tokens of 24 channels in 2
heads of 12, a token reducer of 4 heads of 6. The converter (``export/weights/identity_text.py``) writes
``tiny_cct/`` (``model.safetensors``, ``model.json``, verified at 1e-4 against ONNX Runtime and for identical decoded
text); ``golden.safetensors`` holds ONNX Runtime's tensors on six synthetic plate crops (every stage, the
probabilities and the per-slot indices) and single-op cases (a ``conv + SiLU``, the max-blur pool, dynamic tanh).

The folder is regenerated, not edited: the Rust tests refuse a changed file by its digest.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper
from safetensors.numpy import save_file


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
for _dir in (ROOT / 'export', ROOT, ROOT / 'tests' / 'export'):
    sys.path.insert(0, str(_dir))

import identity_text_tiny as tiny
from weights import common, identity_text


SEED = 20261208


def _run(model: onnx.ModelProto, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
    session = ort.InferenceSession(model.SerializeToString(), providers=['CPUExecutionProvider'])
    return session.run(None, feeds)


def _single(nodes: list, inputs: dict[str, np.ndarray], inits: list, out: str) -> np.ndarray:
    graph = helper.make_graph(
        nodes,
        'op',
        [
            helper.make_tensor_value_info(n, TensorProto.FLOAT, list(a.shape))
            for n, a in inputs.items()
        ],
        [helper.make_tensor_value_info(out, TensorProto.FLOAT, None)],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 15)])
    model.ir_version = 8
    return _run(model, inputs)[0]


def op_goldens() -> dict[str, np.ndarray]:
    """Single layers as ONNX Runtime computes them, on odd sizes (an odd height and width exercise the
    end padding of the pool and of the blur convolution)."""
    rng = np.random.default_rng(SEED)
    out: dict[str, np.ndarray] = {}
    x = rng.standard_normal((2, 5, 9, 11)).astype(np.float32) * 2
    w = (rng.standard_normal((6, 5, 3, 3)) * 0.3).astype(np.float32)
    b = (rng.standard_normal(6) * 0.1).astype(np.float32)
    nodes = [
        helper.make_node('Conv', ['x', 'w', 'b'], ['y'], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node('Sigmoid', ['y'], ['s']),
        helper.make_node('Mul', ['y', 's'], ['o']),
    ]
    inits = [onnx.numpy_helper.from_array(w, 'w'), onnx.numpy_helper.from_array(b, 'b')]
    out.update({'op/conv_in': x, 'op/conv_w': w, 'op/conv_b': b})
    out['op/conv_silu_out'] = _single(nodes, {'x': x}, inits, 'o')
    blur = (rng.standard_normal((5, 1, 3, 3)) * 0.4).astype(np.float32)
    nodes = [
        helper.make_node(
            'MaxPool', ['x'], ['m'], kernel_shape=[2, 2], strides=[1, 1], pads=[0, 0, 1, 1]
        ),
        helper.make_node(
            'Conv',
            ['m', 'blur'],
            ['o'],
            kernel_shape=[3, 3],
            strides=[2, 2],
            pads=[0, 0, 1, 1],
            group=5,
        ),
    ]
    out['op/blur_w'] = blur
    out['op/blur_out'] = _single(nodes, {'x': x}, [onnx.numpy_helper.from_array(blur, 'blur')], 'o')
    for h, wd in ((8, 12), (7, 5)):  # the pool at an even and an odd size
        xs = rng.standard_normal((1, 5, h, wd)).astype(np.float32)
        out[f'op/blur_in_{h}x{wd}'] = xs
        out[f'op/blur_out_{h}x{wd}'] = _single(
            nodes, {'x': xs}, [onnx.numpy_helper.from_array(blur, 'blur')], 'o'
        )
    t = (rng.standard_normal((7, 24)) * 3).astype(np.float32)
    alpha, gamma, beta = (
        np.float32(0.8),
        (1 + rng.standard_normal(24) * 0.2).astype(np.float32),
        (rng.standard_normal(24) * 0.2).astype(np.float32),
    )
    nodes = [
        helper.make_node('Mul', ['alpha', 't'], ['a']),
        helper.make_node('Tanh', ['a'], ['h']),
        helper.make_node('Mul', ['h', 'gamma'], ['g']),
        helper.make_node('Add', ['g', 'beta'], ['o']),
    ]
    inits = [
        onnx.numpy_helper.from_array(v, n)
        for n, v in (('alpha', alpha), ('gamma', gamma), ('beta', beta))
    ]
    out.update(
        {
            'op/dyt_in': t,
            'op/dyt_alpha': np.array([alpha]),
            'op/dyt_gamma': gamma,
            'op/dyt_beta': beta,
        }
    )
    out['op/dyt_out'] = _single(nodes, {'t': t}, inits, 'o')
    return out


def main() -> int:
    model = tiny.build()
    path = HERE / 'tiny_cct' / 'tiny.onnx'
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    source = identity_text.from_model(
        model, (tiny.ALPHABET, tiny.PAD), path, 'https://example.invalid/tiny-cct'
    )
    source = identity_text.Loaded(
        source.spec,
        source.tensors,
        common.SourceEntry(
            name='tiny-cct (synthetic, random weights)',
            url='https://example.invalid/tiny-cct',
            sha256=digest,
        ),
        source.onnx_path,
        source.alphabet,
        source.cuts,
    )
    images = identity_text.synthetic_plates(source.spec['input_height'], source.spec['input_width'])
    out = HERE / 'tiny_cct'
    identity_text.convert(source, out, 'tiny-reader', 1)
    done = identity_text.verify(out, source, 'tiny-reader', 1, images)
    worst = max([*done.verification.modules.values(), *done.verification.outputs.values()])
    print(f'verified: worst {worst:.3g}')
    golden: dict[str, np.ndarray] = op_goldens()
    for key, stages in identity_text._ort_stages(source, images).items():
        golden[f'{key}/image'] = images[key]
        for stage, value in stages.items():
            golden[f'{key}/{stage}'] = np.ascontiguousarray(value, dtype=np.float32)
        golden[f'{key}/indices'] = stages['plate'].argmax(axis=-1).astype(np.int32)
    save_file(golden, str(out / 'golden.safetensors'))
    path.unlink()  # the ONNX is a build input of the fixtures, not a fixture
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
