"""Writes tests/fixtures/tiny.onnx, the public network of gpu_trt's device legs (plan 09 section 9.2).

One 3x3 convolution (3 to 4 channels, padding 1) and a ReLU on a float input `images` of shape
[batch, 3, 8, 8], batch dynamic. The weights are a fixed function of their index, so the file is
reproducible byte for byte; no download and no dataset. Built with the ONNX helper API
(https://onnx.ai/onnx/api/helper.html), opset 17.

    .venv/bin/python engine/crates/gpu_trt/tests/fixtures/make_tiny_onnx.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


OUT = Path(__file__).with_name('tiny.onnx')


def build() -> onnx.ModelProto:
    weight = (np.arange(4 * 3 * 3 * 3, dtype=np.float32).reshape(4, 3, 3, 3) % 7 - 3) / 8
    bias = np.array([0.5, -0.25, 0.0, 0.125], dtype=np.float32)
    graph = helper.make_graph(
        [
            helper.make_node('Conv', ['images', 'weight', 'bias'], ['conv'], pads=[1, 1, 1, 1]),
            helper.make_node('Relu', ['conv'], ['maps']),
        ],
        'tiny',
        [helper.make_tensor_value_info('images', TensorProto.FLOAT, ['batch', 3, 8, 8])],
        [helper.make_tensor_value_info('maps', TensorProto.FLOAT, ['batch', 4, 8, 8])],
        initializer=[
            numpy_helper.from_array(weight, 'weight'),
            numpy_helper.from_array(bias, 'bias'),
        ],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid('', 17)], producer_name='gpu_trt'
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


if __name__ == '__main__':
    OUT.write_bytes(build().SerializeToString())
    print(OUT)
