"""export/trt/sources/mobileclip.py: the image tower exports with a dynamic batch.

The tower's squeeze-excite block pools with ``kernel_size=[h, w]`` read from ``inputs.size()``; the TorchScript
exporter turns those sizes into shape tensors with a dynamic batch and fails ("Failed to export a node onnx::Gather
... because it is not constant"), so the engine of the MobileCLIP2 tower never built. A small tower with the same
block stands in for the real one; the real one is proved against the PyTorch model on the card.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'export'))

from trt.sources import mobileclip as source


# the dynamo exporter's dependency, pinned in requirements-export.txt
pytestmark = pytest.mark.skipif(
    importlib.util.find_spec('onnxscript') is None, reason='onnxscript is not installed'
)


class _SqueezeExcite(torch.nn.Module):  # mobileclip/modules/common/mobileone.py, SEBlock.forward
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.reduce = torch.nn.Conv2d(channels, channels // 2, 1)
        self.expand = torch.nn.Conv2d(channels // 2, channels, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        _, c, h, w = inputs.size()
        x = torch.nn.functional.avg_pool2d(inputs, kernel_size=[h, w])
        x = torch.sigmoid(self.expand(torch.relu(self.reduce(x))))
        return inputs * x.view(-1, c, 1, 1)


class _Tower(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = torch.nn.Conv2d(3, 8, 8, stride=8)
        self.se = _SqueezeExcite(8)
        self.head = torch.nn.Linear(8, 4)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.se(self.stem(images)).mean(dim=(2, 3)))


def test_a_tower_with_the_squeeze_excite_block_exports_with_a_dynamic_batch(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = _Tower()
    model.train(False)
    path = tmp_path / 'tower.onnx'
    source.export_tower(model, path)
    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    assert [i.name for i in session.get_inputs()] == [source.INPUT]
    assert [o.name for o in session.get_outputs()] == [source.OUTPUT]
    for batch in (1, 3):
        x = torch.rand(batch, 3, source.SIZE, source.SIZE)
        with torch.no_grad():
            want = model(x).numpy()
        got = session.run(None, {source.INPUT: x.numpy()})[0]
        assert got.shape == want.shape
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)
