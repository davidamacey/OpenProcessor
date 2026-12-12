"""Read a float TFLite model into the operator list a NumPy forward and the engine run, and its FP32 weights.

The flatbuffer is read with LiteRT's own generated reader of the TFLite schema (``ai_edge_litert.
schema_py_generated``, object API ``ModelT``); nothing here parses flatbuffer bytes by hand. One subgraph is
read in execution order. Each operator becomes ``{'op', 'inputs', 'outputs', 'options'}``: its builtin name,
its float inputs as references (``x<n>`` an activation, ``n`` the source tensor index; ``w:<name>`` a weight),
its one output, and its builtin options and integer operands (paddings, shapes, axes, permutations, slice
bounds) in canonical form. A weight is named ``op<k>.<slot>`` at its first reader, so a shared constant is one
weight. Float16 constants are widened to FP32 and their ``DEQUANTIZE`` operators folded away.

Refused, by name: a custom operator, a builtin operator outside the caller's set, a quantized or sparse tensor, a
tensor type other than FLOAT32, FLOAT16 and INT32, data kept outside the flatbuffer, an optional input left out,
a fused activation or an option the NumPy forward does not run, an input or output name other than the caller's,
and a float constant that nothing reads.

Docs read: the TFLite schema ``tensorflow/compiler/mlir/lite/schema/schema.fbs`` (file identifier ``TFL3``;
``Model``, ``SubGraph``, ``Tensor``, ``Buffer``, ``Operator``, ``OperatorCode`` with ``builtin_code`` and
``deprecated_builtin_code``, ``BuiltinOperator``, ``Padding``, ``ActivationFunctionType``, the option tables)
through ``ai_edge_litert`` 2.4.1's ``schema_py_generated`` (https://pypi.org/project/ai-edge-litert/).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from weights import common
from weights.face_landmarker_numpy import ACTIVATIONS, WEIGHT


INT_SLOTS = frozenset({'paddings', 'shape', 'perm', 'axes', 'begin', 'end', 'strides'})
_BINARY = ('ADD', 'SUB', 'MUL', 'DIV', 'SQUARED_DIFFERENCE')
_UNARY = ('NEG', 'SQRT', 'RSQRT', 'LOGISTIC')
SLOTS: dict[str, tuple[str, ...]] = {
    'CONV_2D': ('input', 'filter', 'bias'),
    'DEPTHWISE_CONV_2D': ('input', 'filter', 'bias'),
    'PRELU': ('input', 'alpha'),
    'MAX_POOL_2D': ('input',),
    'PAD': ('input', 'paddings'),
    'RESHAPE': ('input', 'shape'),
    'TRANSPOSE': ('input', 'perm'),
    'MEAN': ('input', 'axes'),
    'SUM': ('input', 'axes'),
    'STRIDED_SLICE': ('input', 'begin', 'end', 'strides'),
    **dict.fromkeys(_BINARY, ('x', 'y')),
    **dict.fromkeys(_UNARY, ('input',)),
}  # CONCATENATION reads in0, in1, ...


@dataclass(frozen=True)
class Interface:
    """What the caller holds the graph's ends to: the source tensor names and the names we give them."""

    input_tensor: str
    input_name: str
    outputs: tuple[tuple[str, str], ...]  # (source tensor name, our name), in the graph's order
    # source outputs that must be there and are cut away, with every operator only they need
    dropped: tuple[str, ...] = ()


def schema() -> Any:
    from ai_edge_litert import schema_py_generated

    return schema_py_generated


def _names(enum: type) -> dict[int, str]:
    return {v: k for k, v in vars(enum).items() if not k.startswith('_')}


def _shape(tensor: Any) -> list[int]:
    return [] if tensor.shape is None else [int(v) for v in tensor.shape]


def _text(value: bytes | str | None) -> str:
    return value.decode() if isinstance(value, bytes) else (value or '')


@dataclass
class _Reader:
    """Walks one subgraph: constants by tensor index, weights named at first use."""

    schema: Any
    model: Any
    label: str
    weights: dict[str, np.ndarray] = field(default_factory=dict)
    named: dict[int, str] = field(default_factory=dict)  # tensor index -> weight name
    floats: dict[int, np.ndarray] = field(default_factory=dict)  # constant float tensors, FP32
    ints: dict[int, np.ndarray] = field(default_factory=dict)  # constant int32 tensors

    @property
    def graph(self) -> Any:
        return self.model.subgraphs[0]

    def refuse(self, why: str) -> common.ConversionError:
        return common.ConversionError(f'{self.label}: {why}')

    def buffer(self, tensor: Any) -> bytes | None:
        buf = self.model.buffers[tensor.buffer]
        if buf.offset and buf.offset > 1:
            raise self.refuse(
                f'tensor {_text(tensor.name)!r} keeps its data outside the flatbuffer'
            )
        if buf.data is None or len(buf.data) == 0:
            return None
        return bytes(np.asarray(buf.data, dtype=np.uint8))

    def tensors(self) -> None:
        """Every tensor's type and constant data; quantized, sparse and other types are refused."""
        t = self.schema.TensorType
        kinds = {t.FLOAT32: np.float32, t.FLOAT16: np.float16, t.INT32: np.int32}
        type_names = _names(t)
        for i, tensor in enumerate(self.graph.tensors):
            name = _text(tensor.name)
            if tensor.type not in kinds:
                raise self.refuse(
                    f'tensor {name!r}: type {type_names.get(tensor.type)} is not read'
                )
            q = tensor.quantization
            if q is not None and ((q.scale is not None and len(q.scale)) or q.details is not None):
                raise self.refuse(f'tensor {name!r} is quantized')
            if tensor.sparsity is not None:
                raise self.refuse(f'tensor {name!r} is sparse')
            data = self.buffer(tensor)
            if data is None:
                continue
            array = np.frombuffer(data, dtype=np.dtype(kinds[tensor.type]).newbyteorder('<'))
            array = array.reshape(_shape(tensor))
            if tensor.type == t.INT32:
                self.ints[i] = array.astype(np.int64)
            elif tensor.type == t.FLOAT32:
                self.floats[i] = array.astype(np.float32)
            # a float16 constant counts once its DEQUANTIZE is folded (``dequantize``)

    def dequantize(self, op: Any) -> None:
        (src,) = op.inputs
        (dst,) = op.outputs
        tensor = self.graph.tensors[src]
        data = self.buffer(tensor)
        if tensor.type != self.schema.TensorType.FLOAT16 or data is None:
            raise self.refuse('a DEQUANTIZE that does not read a float16 constant')
        half = np.frombuffer(data, dtype=np.dtype(np.float16).newbyteorder('<'))
        self.floats[dst] = half.reshape(_shape(tensor)).astype(np.float32)

    def weight(self, index: int, name: str) -> str:
        if index not in self.named:
            self.named[index] = name
            # a scalar is stored as [1] (write_model keeps at least one axis); it broadcasts the same way
            self.weights[name] = self.floats[index].reshape(self.floats[index].shape or (1,))
        return WEIGHT + self.named[index]

    def activation(self, opts: Any) -> str:
        name = _names(self.schema.ActivationFunctionType)[opts.fusedActivationFunction]
        if name not in ACTIVATIONS:
            raise self.refuse(f'fused activation {name} is not read')
        return name

    def padding(self, opts: Any) -> str:
        return _names(self.schema.Padding)[opts.padding]


# One builder per operator with options: (reader, builtin options, integer operands, input shapes).
_Build = Callable[[_Reader, Any, dict[str, np.ndarray], list[list[int]]], dict[str, Any]]


def _conv(
    r: _Reader, o: Any, ints: dict[str, np.ndarray], shapes: list[list[int]]
) -> dict[str, Any]:
    return {
        'padding': r.padding(o),
        'stride': [o.strideH, o.strideW],
        'dilation': [o.dilationHFactor, o.dilationWFactor],
        'activation': r.activation(o),
    }


def _depthwise(
    r: _Reader, o: Any, ints: dict[str, np.ndarray], shapes: list[list[int]]
) -> dict[str, Any]:
    channels, filters = shapes[0][-1], shapes[1][-1]
    if filters % channels:
        raise r.refuse(f'depthwise filter of {filters} for {channels} channels')
    return {**_conv(r, o, ints, shapes), 'depth_multiplier': filters // channels}


def _pool(
    r: _Reader, o: Any, ints: dict[str, np.ndarray], shapes: list[list[int]]
) -> dict[str, Any]:
    return {
        'padding': r.padding(o),
        'stride': [o.strideH, o.strideW],
        'filter': [o.filterHeight, o.filterWidth],
        'activation': r.activation(o),
    }


def _fused(
    r: _Reader, o: Any, ints: dict[str, np.ndarray], shapes: list[list[int]]
) -> dict[str, Any]:
    return {'activation': r.activation(o)}


def _concat(
    r: _Reader, o: Any, ints: dict[str, np.ndarray], shapes: list[list[int]]
) -> dict[str, Any]:
    return {'axis': int(o.axis), 'activation': r.activation(o)}


def _reduce(
    r: _Reader, o: Any, ints: dict[str, np.ndarray], shapes: list[list[int]]
) -> dict[str, Any]:
    return {'axes': ints['axes'].reshape(-1).tolist(), 'keep_dims': bool(o.keepDims)}


def _reshape(
    r: _Reader, o: Any, ints: dict[str, np.ndarray], shapes: list[list[int]]
) -> dict[str, Any]:
    shape = ints['shape'] if 'shape' in ints else np.asarray(o.newShape)
    return {'shape': shape.reshape(-1).tolist()}


def _transpose(
    r: _Reader, o: Any, ints: dict[str, np.ndarray], shapes: list[list[int]]
) -> dict[str, Any]:
    return {'perm': ints['perm'].reshape(-1).tolist()}


def _pad(
    r: _Reader, o: Any, ints: dict[str, np.ndarray], shapes: list[list[int]]
) -> dict[str, Any]:
    return {'paddings': ints['paddings'].reshape(-1, 2).tolist()}


def _slice(
    r: _Reader, o: Any, ints: dict[str, np.ndarray], shapes: list[list[int]]
) -> dict[str, Any]:
    if o.ellipsisMask or o.newAxisMask or o.offset:
        raise r.refuse('a STRIDED_SLICE with an ellipsis, a new axis or an offset')
    return {
        'begin': ints['begin'].reshape(-1).tolist(),
        'end': ints['end'].reshape(-1).tolist(),
        'strides': ints['strides'].reshape(-1).tolist(),
        'begin_mask': int(o.beginMask),
        'end_mask': int(o.endMask),
        'shrink_axis_mask': int(o.shrinkAxisMask),
    }


_OPTIONS: dict[str, _Build] = {
    'CONV_2D': _conv,
    'DEPTHWISE_CONV_2D': _depthwise,
    'MAX_POOL_2D': _pool,
    **dict.fromkeys(('ADD', 'SUB', 'MUL', 'DIV'), _fused),
    'CONCATENATION': _concat,
    'MEAN': _reduce,
    'SUM': _reduce,
    'RESHAPE': _reshape,
    'TRANSPOSE': _transpose,
    'PAD': _pad,
    'STRIDED_SLICE': _slice,
}


def _operator_names(reader: _Reader, ops: frozenset[str]) -> list[str]:
    """The builtin name of each operator code; a custom or unknown operator is refused by name."""
    builtins = _names(reader.schema.BuiltinOperator)
    names = []
    for code in reader.model.operatorCodes:
        if code.customCode:
            raise reader.refuse(f'custom operator {_text(code.customCode)!r} is not read')
        number = max(code.builtinCode, code.deprecatedBuiltinCode)
        if number not in builtins:
            raise reader.refuse(f'builtin operator code {number} is not in the TFLite schema')
        names.append(builtins[number])
    used = {names[op.opcodeIndex] for op in reader.graph.operators}
    unknown = sorted(used - ops - {'DEQUANTIZE'})
    if unknown:
        raise reader.refuse(f'operators this reader does not know: {unknown}')
    return names


def _op_entry(reader: _Reader, name: str, op: Any, k: int) -> dict[str, Any]:
    inputs = [int(i) for i in (op.inputs if op.inputs is not None else [])]
    slots = SLOTS.get(name) or tuple(f'in{j}' for j in range(len(inputs)))
    if len(op.outputs) != 1 or (name != 'RESHAPE' and len(inputs) != len(slots)):
        raise reader.refuse(
            f'operator {k} ({name}): {len(inputs)} inputs, {len(op.outputs)} outputs'
        )
    refs: list[str] = []
    ints: dict[str, np.ndarray] = {}
    for slot, index in zip(slots, inputs, strict=False):
        if index < 0:
            raise reader.refuse(f'operator {k} ({name}): optional input {slot} left out')
        if slot in INT_SLOTS:
            if index not in reader.ints:
                raise reader.refuse(f'operator {k} ({name}): {slot} is not an int32 constant')
            ints[slot] = reader.ints[index]
        elif index in reader.floats:
            refs.append(reader.weight(index, f'op{k:03d}.{slot}'))
        elif index in reader.ints:
            raise reader.refuse(f'operator {k} ({name}): an int32 constant as {slot}')
        else:
            refs.append(f'x{index}')
    shapes = [_shape(reader.graph.tensors[i]) for i in inputs]
    build = _OPTIONS.get(name)
    return {
        'op': name,
        'inputs': refs,
        'outputs': [f'x{int(op.outputs[0])}'],
        'options': {} if build is None else build(reader, op.builtinOptions, ints, shapes),
    }


def _ends(reader: _Reader, ends: Interface) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    tensors = reader.graph.tensors
    ins = [int(i) for i in reader.graph.inputs]
    if [_text(tensors[i].name) for i in ins] != [ends.input_tensor]:
        raise reader.refuse(
            f'inputs {[_text(tensors[i].name) for i in ins]}, expected [{ends.input_tensor!r}]'
        )
    outs = [int(i) for i in reader.graph.outputs]
    got = [_text(tensors[i].name) for i in outs]
    want = [tensor for tensor, _ in ends.outputs] + list(ends.dropped)
    if sorted(got) != sorted(want):
        missing = [n for n in want if n not in got]
        extra = [n for n in got if n not in want]
        raise reader.refuse(f'outputs {got}: missing {missing}, not expected {extra}')
    graph_input = {'name': ends.input_name, 'ref': f'x{ins[0]}', 'shape': _shape(tensors[ins[0]])}
    index = {_text(tensors[i].name): i for i in outs}
    outputs = [
        {'name': ours, 'ref': f'x{index[source]}', 'shape': _shape(tensors[index[source]])}
        for source, ours in ends.outputs
    ]
    return graph_input, outputs


def _needed(graph: Any, outputs: list[dict[str, Any]]) -> set[int]:
    """The operators the kept outputs depend on (a backward walk over the source wiring)."""
    want = {int(o['ref'][1:]) for o in outputs}
    needed: set[int] = set()
    for k in range(len(graph.operators) - 1, -1, -1):
        op = graph.operators[k]
        if want & {int(i) for i in op.outputs}:
            needed.add(k)
            want |= {int(i) for i in (op.inputs if op.inputs is not None else []) if i >= 0}
    return needed


def read_tflite(
    data: bytes, label: str, ops: frozenset[str], ends: Interface
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """``(graph, weights)``: ``graph`` holds ``input``, ``outputs`` and ``ops``; ``weights`` are FP32 by name."""
    s = schema()
    if not s.Model.ModelBufferHasIdentifier(data, 0):
        raise common.ConversionError(f'{label}: not a TFLite flatbuffer (identifier TFL3)')
    reader = _Reader(s, s.ModelT.InitFromPackedBuf(data, 0), label)
    if len(reader.model.subgraphs or []) != 1:
        raise reader.refuse(f'{len(reader.model.subgraphs or [])} subgraphs, expected 1')
    names = _operator_names(reader, ops)
    reader.tensors()
    graph_input, outputs = _ends(reader, ends)
    needed = _needed(reader.graph, outputs)
    entries: list[dict[str, Any]] = []
    cut: set[int] = set()  # what only the cut operators read
    for k, op in enumerate(reader.graph.operators):
        name = names[op.opcodeIndex]
        if k not in needed:
            cut |= {int(i) for i in (op.inputs if op.inputs is not None else [])}
        elif name == 'DEQUANTIZE':
            reader.dequantize(op)
        else:
            entries.append(_op_entry(reader, name, op, len(entries)))
    unread = sorted(
        _text(reader.graph.tensors[i].name) for i in set(reader.floats) - set(reader.named) - cut
    )
    if unread:
        raise reader.refuse(f'constants that nothing reads: {unread[:6]}')
    produced = {graph_input['ref']}
    dangling = []
    for e in entries:  # in execution order: an activation is read only after its operator ran
        dangling += [r for r in e['inputs'] if not r.startswith(WEIGHT) and r not in produced]
        produced.add(e['outputs'][0])
    dangling += [o['ref'] for o in outputs if o['ref'] not in produced]
    if dangling:
        raise reader.refuse(f'activations read before any operator produces them: {dangling}')
    return {'input': graph_input, 'outputs': outputs, 'ops': entries}, dict(reader.weights)
