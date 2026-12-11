"""The graph AutoCast converts has no subgraph: the PE export reads its pooled probe without ``squeeze``.

ModelOpt 0.48 AutoCast fails with a ``KeyError`` on any graph that holds an ``If``/``Loop``/``Scan`` whose
subgraph has a node without inputs (``precisionconverter._convert_subgraph_precision`` keys ``node_is_low`` by
``id(node)`` of a protobuf wrapper that is not kept alive). The attention-pooling head of PE-Core ends in
``.squeeze(1)``, which the legacy tracer exports as ``If(shape[1] == 1) -> Constant + Squeeze | Identity`` under a
dynamic batch. A tiny head of the same shape stands in for the real tower (``perception_models`` is not needed): what
is checked is that the plain export holds the ``If`` and the export of the source has none and computes the same
numbers.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from torch import nn


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'export'))

from trt import onnx_cut
from trt.onnx_cut import CutError
from trt.sources import pe


WIDTH = 16


class _Pool(nn.Module):
    """``AttentionPooling`` of ``perception_models``: one probe queries the tokens."""

    def __init__(self, probes: int = 1) -> None:
        super().__init__()
        self.probe = nn.Parameter(torch.randn(1, probes, WIDTH))
        self.attn = nn.MultiheadAttention(WIDTH, 2, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.probe.repeat((x.shape[0], 1, 1)).to(x.dtype)
        return self.attn(q, x, x, need_weights=False)[0]


class _Tower(nn.Module):
    """The pooling of ``VisionTransformer``: ``forward`` calls ``_pool``, which squeezes the pooled probe."""

    def __init__(self, pool_type: str = 'attn', probes: int = 1) -> None:
        super().__init__()
        self.pool_type = pool_type
        self.attn_pool = _Pool(probes)

    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        return self.attn_pool(x).squeeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._pool(x)


def _export(model: nn.Module, path: Path) -> onnx.ModelProto:
    model.train(False)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (torch.zeros(2, 5, WIDTH),),
            str(path),
            opset_version=pe.OPSET,
            do_constant_folding=True,
            input_names=['x'],
            output_names=['y'],
            dynamic_axes={'x': {0: 'batch'}, 'y': {0: 'batch'}},
            dynamo=False,
        )
    return onnx.load(str(path))


def _run(path: Path, x: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    return session.run(None, {'x': x})[0]


def test_the_plain_export_of_the_pooling_head_holds_an_if(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = _export(_Tower(), tmp_path / 'plain.onnx')
    assert onnx_cut.control_flow_nodes(model) == ['If /If']


def test_the_export_of_the_source_has_no_subgraph_and_the_same_numbers(tmp_path: Path) -> None:
    torch.manual_seed(0)
    tower = _Tower()
    _export(tower, tmp_path / 'plain.onnx')
    with pe._subgraph_free_pool(tower):
        shimmed = _export(tower, tmp_path / 'shim.onnx')
    assert onnx_cut.control_flow_nodes(shimmed) == []
    x = np.random.default_rng(1).standard_normal((3, 5, WIDTH)).astype(np.float32)
    plain_out, shim_out = _run(tmp_path / 'plain.onnx', x), _run(tmp_path / 'shim.onnx', x)
    assert shim_out.shape == (3, WIDTH)
    assert np.array_equal(plain_out, shim_out)


def test_the_pool_is_put_back_after_the_export() -> None:
    tower = _Tower()
    with pe._subgraph_free_pool(tower):
        assert '_pool' in vars(tower)
    assert '_pool' not in vars(tower)
    assert tower(torch.zeros(2, 5, WIDTH)).shape == (2, WIDTH)


@pytest.mark.parametrize(('pool_type', 'probes'), [('tok', 1), ('attn', 2)])
def test_a_head_that_is_not_one_probe_of_attention_pooling_is_refused(
    pool_type: str, probes: int
) -> None:
    with (
        pytest.raises(CutError, match='one probe'),
        pe._subgraph_free_pool(_Tower(pool_type, probes)),
    ):
        pytest.fail('the shim must refuse before the block runs')
