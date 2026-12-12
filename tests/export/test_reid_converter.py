"""export/weights/reid_onnx.py: any ONNX ReID network is wrapped with the manifest the frame engine's `reid` family reads.

The network is a tiny graph generated here (a convolution, a global pool and a flatten; random weights, never a
published checkpoint). What is checked: the converter keeps the file byte for byte and records its digest, the
manifest carries the input size, the normalisation and the output width found by running the graph, and a graph or
an argument that does not fit (two outputs, a rank-3 output, a wrong channel count, a size the graph contradicts, a
normalisation of the wrong length or with a zero deviation) is refused by name and leaves no folder.
"""

# ruff: noqa: E402
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[2]
for _dir in (ROOT / 'export', ROOT):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

from weights import common, reid_onnx


SIZE = (32, 16)
WIDTH = 8
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
URL = 'https://example.test/tiny_reid.onnx'


def tiny_reid(
    path: Path,
    *,
    channels: int = 3,
    dims: tuple[str | int, ...] = ('batch', 3, 'h', 'w'),
    outputs: int = 1,
    flatten: bool = True,
) -> Path:
    rng = np.random.default_rng(3)
    weight = numpy_helper.from_array(
        rng.standard_normal((WIDTH, channels, 3, 3)).astype(np.float32), 'w'
    )
    nodes = [
        helper.make_node('Conv', ['x', 'w'], ['c'], pads=[1, 1, 1, 1]),
        helper.make_node('GlobalAveragePool', ['c'], ['g']),
    ]
    last = 'g'
    if flatten:
        nodes.append(helper.make_node('Flatten', ['g'], ['f'], axis=1))
        last = 'f'
    shape: list[str | int] = ['batch', WIDTH] if flatten else ['batch', WIDTH, 1, 1]
    outs = [helper.make_tensor_value_info(last, TensorProto.FLOAT, shape)]
    if outputs == 2:
        nodes.append(helper.make_node('Identity', [last], ['again']))
        outs.append(helper.make_tensor_value_info('again', TensorProto.FLOAT, shape))
    graph = helper.make_graph(
        nodes,
        'tiny_reid',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, list(dims))],
        outs,
        [weight],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
    model.ir_version = 9
    onnx.save(model, str(path))
    return path


def convert(source: Path, out: Path, **over: Any) -> dict[str, Any]:
    args: dict[str, Any] = {'name': 'reid_tiny', 'size': SIZE, 'mean': MEAN, 'std': STD, 'url': URL}
    args.update(over)
    reid_onnx.convert(source, out, **args)
    return json.loads((out / 'model.json').read_text(encoding='utf-8'))


def test_a_tiny_network_converts_with_its_manifest(tmp_path: Path) -> None:
    source = tiny_reid(tmp_path / 'src.onnx')
    manifest = convert(source, tmp_path / 'out')
    kept = (tmp_path / 'out' / 'model.onnx').read_bytes()
    assert kept == source.read_bytes()
    assert manifest['architecture'] == 'reid'
    assert manifest['input_shape'] == [3, *SIZE]
    assert manifest['output_dim'] == WIDTH
    assert manifest['mean'] == list(MEAN)
    assert manifest['std'] == list(STD)
    assert manifest['onnx']['sha256'] == hashlib.sha256(kept).hexdigest()
    assert manifest['source']['url'] == URL
    assert manifest['verification']['passed'] is True


def test_a_static_batch_and_size_the_graph_fixes_are_read(tmp_path: Path) -> None:
    source = tiny_reid(tmp_path / 'src.onnx', dims=('batch', 3, SIZE[0], SIZE[1]))
    assert convert(source, tmp_path / 'out')['input_shape'] == [3, *SIZE]


@pytest.mark.parametrize(
    ('graph', 'over', 'why'),
    [
        ({'outputs': 2}, {}, 'output'),
        ({'flatten': False}, {}, 'rank'),
        ({'channels': 1, 'dims': ('batch', 1, 'h', 'w')}, {}, 'three channels'),
        ({'dims': ('batch', 3, 64, 64)}, {}, 'size'),
        ({}, {'mean': (0.5, 0.5)}, 'mean'),
        ({}, {'std': (0.2, 0.0, 0.2)}, 'std'),
        ({}, {'size': (0, 16)}, 'size'),
        ({}, {'name': ''}, 'name'),
    ],
)
def test_a_graph_or_argument_that_does_not_fit_is_refused_and_writes_nothing(
    tmp_path: Path, graph: dict, over: dict, why: str
) -> None:
    source = tiny_reid(tmp_path / 'src.onnx', **graph)
    with pytest.raises(common.ConversionError, match=why):
        convert(source, tmp_path / 'out', **over)
    assert not (tmp_path / 'out').exists()


def test_a_file_that_is_not_onnx_is_refused(tmp_path: Path) -> None:
    bad = tmp_path / 'bad.onnx'
    bad.write_bytes(b'not a graph')
    with pytest.raises(common.ConversionError, match='ONNX'):
        convert(bad, tmp_path / 'out')
