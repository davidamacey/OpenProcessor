"""Reading the insightface ONNX graphs (SCRFD detector, ArcFace recogniser) node by node.

Both graphs are straight PyTorch exports whose initialisers carry numeric names, so the weights are found
by walking the nodes in the order the architecture defines and checking, at every step, the operator, its
attributes and the tensor it reads. A node of another kind, a convolution of another geometry or a wire
that does not lead where the architecture says is a ``ConversionError``; nothing is guessed. The
shape-computing nodes an exporter leaves around ``Resize`` and ``Reshape`` carry no weights and are skipped.

Docs read: ONNX IR and operator specs ``Conv``, ``BatchNormalization``, ``PRelu``, ``MaxPool``,
``AveragePool`` (``ceil_mode``), ``Resize`` (nearest, asymmetric), ``Gemm`` (``transB``); onnx 1.21 Python API
(``numpy_helper.to_array``, ``helper.get_attribute_value``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import onnx
from onnx import numpy_helper

from weights.common import ConversionError


#: Nodes that only compute shapes for ``Resize`` and ``Reshape``; they hold no weights.
_SHAPE_NODES = frozenset({'Shape', 'Gather', 'Unsqueeze', 'Slice', 'Concat', 'Constant', 'Cast'})


@dataclass(frozen=True)
class ConvRead:
    """A convolution read from the graph: its tensors and the name of the tensor it writes."""

    weight: np.ndarray
    bias: np.ndarray
    out: str


def attribute(node: onnx.NodeProto, name: str, default: Any = None) -> Any:
    for a in node.attribute:
        if a.name == name:
            return onnx.helper.get_attribute_value(a)
    return default


def _ints(node: onnx.NodeProto, name: str, default: Sequence[int]) -> list[int]:
    value = attribute(node, name)
    return list(default) if value is None else [int(v) for v in value]


class Net:
    """A cursor over the semantic nodes of a graph, in file order, and its initialisers."""

    def __init__(self, model: onnx.ModelProto) -> None:
        graph = model.graph
        self.nodes = [n for n in graph.node if n.op_type not in _SHAPE_NODES]
        self.init = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
        self.used: set[str] = set()
        self.pos = 0
        inputs = [i for i in graph.input if i.name not in self.init]
        if len(inputs) != 1:
            raise ConversionError(f'the graph has {len(inputs)} inputs, one image is expected')
        self.input = inputs[0]
        self.outputs = [o.name for o in graph.output]

    def peek(self, ahead: int = 0) -> onnx.NodeProto | None:
        at = self.pos + ahead
        return self.nodes[at] if at < len(self.nodes) else None

    def next(self, op: str, inp: str | None = None) -> onnx.NodeProto:
        """The next node, which must be ``op`` reading ``inp`` as its first input."""
        node = self.peek()
        if node is None:
            raise ConversionError(f'the graph ends where a {op} was expected')
        if node.op_type != op:
            raise ConversionError(f'expected a {op} at node {node.name!r}, found {node.op_type}')
        if inp is not None and node.input[0] != inp:
            raise ConversionError(
                f'{node.name}: reads {node.input[0]!r} where the architecture wires {inp!r}'
            )
        self.pos += 1
        return node

    def done(self) -> None:
        if self.peek() is not None:
            raise ConversionError(f'nodes after the architecture ends: {self.peek().name!r}')  # type: ignore[union-attr]

    def tensor(self, name: str) -> np.ndarray:
        """The initialiser ``name``, FP32 only, marked as used."""
        if name not in self.init:
            raise ConversionError(f'the graph has no initialiser {name!r}')
        array = self.init[name]
        if array.dtype != np.float32:
            raise ConversionError(f'{name}: {array.dtype}, the converter reads FP32')
        self.used.add(name)
        return array

    def tensor_int(self, name: str) -> list[int]:
        """A small integer constant (a ``Reshape`` target), marked as used."""
        if name not in self.init:
            raise ConversionError(f'the graph has no constant {name!r}')
        self.used.add(name)
        return [int(v) for v in self.init[name].reshape(-1)]

    def conv(self, inp: str, *, k: int, stride: int) -> ConvRead:
        """A ``Conv`` of kernel ``k`` (padding ``k // 2``) and ``stride`` reading ``inp``, with a bias."""
        node = self.next('Conv', inp)
        want = {
            'kernel_shape': [k, k],
            'strides': [stride, stride],
            'pads': [k // 2] * 4,
            'dilations': [1, 1],
        }
        for name, expected in want.items():
            got = _ints(node, name, [1, 1] if name == 'dilations' else [0] * 4)
            if got != expected:
                raise ConversionError(f'{node.name}: {name} {got}, the architecture has {expected}')
        if int(attribute(node, 'group', 1)) != 1:
            raise ConversionError(f'{node.name}: a grouped convolution is not part of the network')
        if len(node.input) != 3:
            raise ConversionError(f'{node.name}: a convolution with no bias')
        weight, bias = self.tensor(node.input[1]), self.tensor(node.input[2])
        if weight.ndim != 4 or weight.shape[2:] != (k, k) or bias.shape != (weight.shape[0],):
            raise ConversionError(
                f'{node.name}: weight {weight.shape} and bias {bias.shape} for a {k}x{k} convolution'
            )
        return ConvRead(weight, bias, node.output[0])

    def unconverted(self, ignore: Iterable[str] = ()) -> list[str]:
        """FP32 initialisers of more than one element that no step read (a weight the file would lose)."""
        skip = set(ignore)
        return sorted(
            n
            for n, a in self.init.items()
            if n not in self.used and n not in skip and a.dtype == np.float32 and a.size > 1
        )


def fold_scale(array: np.ndarray, factor: float) -> np.ndarray:
    """``array * factor`` computed in float64 and stored as FP32 (an exact fold of a constant scale)."""
    return (array.astype(np.float64) * factor).astype(np.float32)


def centred_scale(mean: Sequence[float], std: Sequence[float]) -> float:
    """The factor that folds ``(v / 255 - mean) / std`` into a first layer that reads ``v / 255 - 0.5``.

    The engine's first layer subtracts mid-grey itself (so zero padding stays mid-grey), which fixes the
    mean at 0.5 for every channel; the standard deviation must be one value for the three channels.
    """
    if set(mean) != {0.5} or len(set(std)) != 1:
        raise ConversionError(f'the input normalisation {mean} / {std} is not a centred one')
    return 1.0 / float(std[0])
