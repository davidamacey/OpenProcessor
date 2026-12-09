"""The graph walker of the PP-OCRv6 converter: reads the PaddleOCR ONNX exports by dataflow.

The two networks (``PP-OCRv6_medium_det_onnx`` and ``..._rec_onnx``, fetched by ``export/download_paddleocr.py``)
are exported by Paddle2ONNX with anonymous initialisers, so a weight is found by the node that uses it, and a
node by what it consumes. ``Graph`` holds the nodes with the ``Identity`` copies removed, and every ``take_*``
method returns the one node the architecture expects at that point and marks it used: a node with two
candidates, a changed attribute or an operator this converter does not know is a ``ConversionError`` and,
after the walk, so is a data node nobody used. Nodes that only compute a shape (``Shape``, ``Slice`` and
``Concat`` feeding a ``Reshape``'s shape input) are glue and are not part of the architecture.

Docs read: ONNX operators (Conv, ConvTranspose, MaxPool, AveragePool, HardSigmoid, Resize, BatchNormalization,
Reshape, Transpose, Softmax, onnx 1.21), the ONNX IR initialisers; Paddle2ONNX naming is read from the
files themselves, not from its sources.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import onnx
from onnx import numpy_helper

from weights import common


HARD_SIGMOID_ALPHA = float(np.float32(0.1666667))
SQRT2 = float(np.float32(2**0.5))


def attrs(node: onnx.NodeProto) -> dict[str, Any]:
    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


def _fail(message: str) -> common.ConversionError:
    return common.ConversionError(message)


@dataclass(frozen=True)
class Conv:
    """A convolution read from the graph, bias folded when an ``Add`` of a constant follows."""

    weight: np.ndarray
    bias: np.ndarray | None
    out: str
    kernel: tuple[int, int]
    stride: tuple[int, int]
    pads: tuple[int, int, int, int]  # top, left, bottom, right
    group: int


class Graph:
    """The nodes of an ONNX graph by dataflow."""

    def __init__(self, model: onnx.ModelProto) -> None:
        graph = model.graph
        self.init = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
        alias: dict[str, str] = {}
        for node in graph.node:
            if node.op_type == 'Identity':
                alias[node.output[0]] = node.input[0]

        def resolve(name: str) -> str:
            while name in alias:
                name = alias[name]
            return name

        self.nodes = [n for n in graph.node if n.op_type != 'Identity']
        self._in = [[resolve(i) for i in n.input] for n in self.nodes]
        self.used = [False] * len(self.nodes)
        self.consumers: dict[str, list[int]] = {}
        for idx, names in enumerate(self._in):
            for name in names:
                self.consumers.setdefault(name, []).append(idx)
        self.output = resolve(graph.output[0].name)
        if len(graph.input) != 1 or len(graph.output) != 1:
            raise _fail('the graph has more than one input or output')
        self.input = graph.input[0].name
        dims = [d.dim_value or d.dim_param for d in graph.input[0].type.tensor_type.shape.dim]
        self.input_dims = dims
        self._shape_only = self._find_shape_only()

    def _find_shape_only(self) -> set[int]:
        """Nodes whose results only feed the shape input of a ``Reshape`` (or each other)."""
        shape_only: set[int] = set()
        changed = True
        while changed:
            changed = False
            for idx, node in enumerate(self.nodes):
                if idx in shape_only or node.op_type in {'Conv', 'MatMul', 'Softmax'}:
                    continue
                outs = [c for o in node.output for c in self.consumers.get(o, [])]
                if outs and all(self._uses_as_shape(c, node.output, shape_only) for c in outs):
                    shape_only.add(idx)
                    changed = True
        return shape_only

    def _uses_as_shape(self, idx: int, outputs: Any, shape_only: set[int]) -> bool:
        if idx in shape_only:
            return True
        node = self.nodes[idx]
        names = self._in[idx]
        return node.op_type == 'Reshape' and names[1] in set(outputs)

    # ------------------------------------------------------------------ lookups

    def const(self, name: str) -> np.ndarray | None:
        return self.init.get(name)

    def need(self, name: str) -> np.ndarray:
        """The constant ``name``; a computed tensor there is a refusal."""
        value = self.init.get(name)
        if value is None:
            raise _fail(f'{name!r} is computed, the architecture has a constant there')
        return value

    def data_consumers(self, tensor: str, op: str) -> list[int]:
        return [
            i
            for i in self.consumers.get(tensor, [])
            if self.nodes[i].op_type == op and i not in self._shape_only
        ]

    def take(self, tensor: str, op: str, **want: Any) -> int:
        """The one unused data consumer of ``tensor`` of type ``op`` whose attributes match ``want``."""
        found = []
        for i in self.data_consumers(tensor, op):
            have = attrs(self.nodes[i])
            if all(_norm(have.get(k)) == _norm(v) for k, v in want.items()):
                found.append(i)
        if len(found) != 1:
            raise _fail(f'expected one {op} {want or ""} reading {tensor!r}, found {len(found)}')
        if self.used[found[0]]:
            raise _fail(f'{op} reading {tensor!r} was already taken')
        self.used[found[0]] = True
        return found[0]

    def take_peek(self, tensor: str, op: str) -> int:
        """The one data consumer of ``tensor`` of type ``op``, not marked used."""
        found = self.data_consumers(tensor, op)
        if len(found) != 1:
            raise _fail(f'expected one {op} reading {tensor!r}, found {len(found)}')
        return found[0]

    def out(self, idx: int) -> str:
        return self.nodes[idx].output[0]

    def has(self, tensor: str, op: str) -> bool:
        return bool(self.data_consumers(tensor, op))

    def mark(self, idx: int) -> None:
        self.used[idx] = True

    def inputs_of(self, idx: int) -> list[str]:
        return self._in[idx]

    def unused(self) -> list[str]:
        return [
            f'{n.op_type} {n.name or n.output[0]}'
            for i, n in enumerate(self.nodes)
            if not self.used[i] and i not in self._shape_only
        ]

    # ------------------------------------------------------------------ the layers

    def _bias_add(self, tensor: str, channels: int) -> tuple[np.ndarray | None, str]:
        """A following ``Add`` of a ``[1, C, 1, 1]`` constant (Paddle2ONNX writes conv biases so)."""
        for i in self.data_consumers(tensor, 'Add'):
            others = [n for n in self._in[i] if n != tensor]
            const = self.const(others[0]) if len(others) == 1 else None
            if const is not None and const.shape == (1, channels, 1, 1) and not self.used[i]:
                if len(self.consumers.get(tensor, [])) != 1:
                    raise _fail(f'{tensor!r} feeds a bias Add and something else')
                self.used[i] = True
                return const.reshape(channels).astype(np.float32), self.nodes[i].output[0]
        return None, tensor

    def conv(
        self,
        tensor: str,
        kernel: tuple[int, int],
        *,
        stride: tuple[int, int] | None = (1, 1),
        depthwise: bool = False,
        same_upper: bool = False,
        pick: int | None = None,
    ) -> Conv:
        """The convolution of ``kernel`` reading ``tensor`` (depthwise: ``group == channels``)."""
        found = []
        for i in self.data_consumers(tensor, 'Conv'):
            a = attrs(self.nodes[i])
            if tuple(a['kernel_shape']) != kernel or self.used[i]:
                continue
            w = self.const(self._in[i][1])
            if w is None:
                raise _fail(f'convolution {i} has a computed weight')
            if (a.get('group', 1) > 1) != depthwise:
                continue
            found.append(i)
        if pick is not None and len(found) > pick:
            found = [found[pick]] if len(found) == 2 else found
        if len(found) != 1:
            raise _fail(f'expected one {kernel} convolution reading {tensor!r}, found {len(found)}')
        idx = found[0]
        self.used[idx] = True
        node, a = self.nodes[idx], attrs(self.nodes[idx])
        weight = self.need(self._in[idx][1]).astype(np.float32)
        if tuple(a.get('dilations', (1, 1))) != (1, 1):
            raise _fail(f'{node.output[0]}: dilation is not built')
        group = int(a.get('group', 1))
        if depthwise and (group != weight.shape[0] or weight.shape[1] != 1):
            raise _fail(f'{node.output[0]}: a grouped convolution that is not depthwise')
        if same_upper:
            if a.get('auto_pad') != b'SAME_UPPER' or kernel != (2, 2):
                raise _fail(f'{node.output[0]}: expected SAME_UPPER of a 2 x 2 kernel')
            pads = (0, 0, 1, 1)
        else:
            if a.get('auto_pad', b'NOTSET') != b'NOTSET':
                raise _fail(f'{node.output[0]}: auto_pad {a["auto_pad"]!r} is not built')
            p = tuple(a.get('pads', (0, 0, 0, 0)))
            pads = (p[0], p[1], p[2], p[3])
        strides = tuple(a.get('strides', (1, 1)))
        if stride is not None and strides != stride:
            raise _fail(f'{node.output[0]}: strides {strides} not {stride}')
        stride = (strides[0], strides[1])
        bias, out = None, node.output[0]
        if len(self._in[idx]) > 2:
            bias = self.const(self._in[idx][2])
            if bias is None:
                raise _fail(f'{node.output[0]}: a computed bias')
            bias = bias.astype(np.float32)
        else:
            bias, out = self._bias_add(node.output[0], weight.shape[0])
        return Conv(weight, bias, out, kernel, stride, pads, group)

    def relu(self, tensor: str) -> str:
        return self.out(self.take(tensor, 'Relu'))

    def maxpool2_same_upper(self, tensor: str) -> str:
        i = self.take(
            tensor,
            'MaxPool',
            kernel_shape=[2, 2],
            strides=[1, 1],
            auto_pad=b'SAME_UPPER',
            ceil_mode=0,
        )
        return self.out(i)

    def gelu(self, tensor: str) -> str:
        """``x * 0.5 * (1 + erf(x / sqrt 2))`` as Paddle2ONNX writes it: Div, Erf, Add, Mul, Mul."""
        div = self.take(tensor, 'Div')
        self.const_input(div, 1, SQRT2)
        erf = self.take(self.out(div), 'Erf')
        add = self.take(self.out(erf), 'Add')
        self.const_input(add, 1, 1.0)
        mul = self.take(self.out(add), 'Mul')
        if tensor not in self._in[mul]:
            raise _fail(f'the GELU at {tensor!r} does not multiply its own input')
        half = self.take(self.out(mul), 'Mul')
        self.const_input(half, 1, 0.5)
        return self.out(half)

    def const_input(self, idx: int, pos: int, value: float) -> None:
        c = self.const(self._in[idx][pos])
        if c is None or c.size != 1 or not np.isclose(float(c.reshape(-1)[0]), value, rtol=1e-6):
            raise _fail(f'{self.nodes[idx].output[0]}: constant {pos} is not {value}')

    def swish(self, tensor: str) -> str:
        """``x * sigmoid(x)``."""
        sig = self.take(tensor, 'Sigmoid')
        mul = self.take(self.out(sig), 'Mul')
        if tensor not in self._in[mul]:
            raise _fail(f'the swish at {tensor!r} does not multiply its own input')
        return self.out(mul)

    def hard_sigmoid(self, tensor: str) -> str:
        i = self.take(tensor, 'HardSigmoid')
        a = attrs(self.nodes[i])
        if not (np.isclose(a['alpha'], HARD_SIGMOID_ALPHA, rtol=1e-7) and a['beta'] == 0.5):
            raise _fail(f"HardSigmoid alpha {a['alpha']} beta {a['beta']} is not the exporter's")
        return self.out(i)

    def global_mean(self, tensor: str) -> str:
        i = self.take(tensor, 'ReduceMean')
        a = attrs(self.nodes[i])
        if sorted(a.get('axes', [])) != [2, 3] or a.get('keepdims', 1) != 1:
            raise _fail('a ReduceMean that is not the global spatial mean')
        return self.out(i)

    def nearest_up(self, tensor: str, factor: int) -> str:
        i = self.take(
            tensor,
            'Resize',
            mode=b'nearest',
            coordinate_transformation_mode=b'asymmetric',
            nearest_mode=b'floor',
        )
        scales = self.const(self._in[i][2])
        if scales is None or scales.tolist() != [1.0, 1.0, float(factor), float(factor)]:
            raise _fail(f'{self.nodes[i].output[0]}: scales {scales} are not x{factor}')
        return self.out(i)

    def try_binary(self, op: str, a: str, b: str) -> str | None:
        """The ``Add`` or ``Mul`` of exactly the tensors ``a`` and ``b``, or ``None``."""
        for i in self.data_consumers(a, op):
            if sorted(self._in[i]) == sorted([a, b]) and not self.used[i]:
                self.used[i] = True
                return self.out(i)
        return None

    def add_of(self, a: str, b: str) -> str:
        """The ``Add`` of exactly the tensors ``a`` and ``b``."""
        out = self.try_binary('Add', a, b)
        if out is None:
            raise _fail(f'no Add of {a!r} and {b!r}')
        return out

    def mul_of(self, a: str, b: str) -> str:
        out = self.try_binary('Mul', a, b)
        if out is None:
            raise _fail(f'no Mul of {a!r} and {b!r}')
        return out

    def conv_transpose(self, tensor: str) -> Conv:
        """``ConvTranspose`` 2 x 2 at stride 2 (non-overlapping), bias from a following constant Add."""
        i = self.take(tensor, 'ConvTranspose', kernel_shape=[2, 2], strides=[2, 2], group=1)
        a = attrs(self.nodes[i])
        if list(a.get('pads', [0, 0, 0, 0])) != [0, 0, 0, 0] or list(
            a.get('dilations', [1, 1])
        ) != [1, 1]:
            raise _fail(f'{self.out(i)}: padded or dilated ConvTranspose is not built')
        weight = self.need(self._in[i][1]).astype(np.float32)
        if len(self._in[i]) > 2:
            raise _fail(f'{self.out(i)}: a ConvTranspose with its own bias is not built')
        bias, out = self._bias_add(self.out(i), weight.shape[1])
        return Conv(weight, bias, out, (2, 2), (2, 2), (0, 0, 0, 0), 1)

    def concat_of(self, parts: list[str]) -> str:
        for i in self.data_consumers(parts[0], 'Concat'):
            if self._in[i] == parts and attrs(self.nodes[i]).get('axis') == 1 and not self.used[i]:
                self.used[i] = True
                return self.out(i)
        raise _fail(f'no channel Concat of {parts}')


def _norm(value: Any) -> Any:
    if isinstance(value, list | tuple):
        return list(value)
    return value
