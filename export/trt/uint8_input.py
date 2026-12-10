"""The ``uint8`` input of an engine: the frame kernels write planar bytes and the graph scales them.

The frame engine's ``vprep`` kernels hand the network ``uint8`` pixels (4x fewer bytes than floats), so the
engine takes that input and applies the model's own scale and mean itself, in the graph in front of the first
layer (TensorRT fuses the cast and the arithmetic into it). The graph rewrite is the one v0.7.0 used
(``src/utils/uint8_input.py``, ``git show v0.7.0:export/uint8_input.py``); this module only fixes the input name
the engine binds (``images``) and checks the result.
"""

from __future__ import annotations

import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import onnx
from onnx import TensorProto

from src.utils.uint8_input import add_uint8_input


INPUT_NAME = 'images'


def add_prefix(
    onnx_in: Path,
    onnx_out: Path,
    *,
    mean: tuple[float, float, float] | None = None,
    std: tuple[float, float, float] | None = None,
) -> Path:
    """``onnx_in`` with a ``uint8`` input named ``images``, scaled to ``v / 255`` (or ``(v / 255 - mean) / std``).

    Raises:
        ValueError: The graph does not have one float32 input, or the result has no ``uint8`` input.
    """
    done = add_uint8_input(onnx_in, onnx_out, mean=mean, std=std, input_name=INPUT_NAME)
    check_input(done)
    return done


def check_input(path: Path) -> None:
    """Refuse a graph whose only input is not ``uint8`` named ``images``."""
    graph = onnx.load(str(path), load_external_data=False).graph
    inputs = [(i.name, i.type.tensor_type.elem_type) for i in graph.input]
    if inputs != [(INPUT_NAME, TensorProto.UINT8)]:
        raise ValueError(f'{path}: expected one uint8 input named {INPUT_NAME}, got {inputs}')
