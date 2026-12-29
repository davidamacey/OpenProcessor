"""Cut an ONNX graph where the network ends and the engine's own kernels begin.

The frame engine decodes boxes and runs NMS in its own kernels (plan 09 section 3.2), so the TensorRT engine
holds only the network: the graph from the input to the *cut tensors* the tail reads (for a detector the
per-level box and class maps of the head's last convolutions). ``extract_cut`` keeps exactly that sub-graph with
the ONNX library's documented extractor; ``tensors_leaving`` finds the one tensor that leaves a named module of
an exported graph, which is how a family names its cut (``sources/<family>.py``).

Docs read: ONNX 1.21 Python API ``onnx.utils.extract_model(input_path, output_path, input_names, output_names,
check_model, infer_shapes)`` and ``onnx.helper.tensor_dtype_to_np_dtype``; the ONNX IR spec for node and graph
output names.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import onnx
from onnx import helper, numpy_helper


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

#: Operators that belong to the tail (row selection); a cut graph that still holds one was cut too late.
TAIL_OPERATORS = frozenset({'TopK', 'NonMaxSuppression'})


class CutError(Exception):
    """The graph cannot be cut as asked: a tensor is absent or ambiguous, or a tail operator is left in."""


@dataclass(frozen=True)
class CutTensor:
    """One tensor the trunk hands to the tail: the ONNX tensor, the tail buffer it fills, shape (``-1`` where
    the graph leaves an axis free), dtype name and layout of the axes; ``role``, ``levels`` (strides, in row order) and
    ``sources`` say which buffer it is."""

    tensor: str
    buffer: str
    shape: tuple[int, ...]
    dtype: str
    layout: str = 'nchw'
    role: str = ''
    levels: tuple[int, ...] = ()
    sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class Prepared:
    """A model ready for the build: the float-input cut graph, its input's name, the tensors it ends in, the
    graph's SHA-256, the side the FP16 calibration photos are laid out at and the per-channel ``mean`` and ``std`` the
    ``uint8`` prefix applies to ``v / 255`` (``None``: nothing beyond the division). ``calibrate`` makes the AutoCast
    calibration data in the graph's own input domain, mean and std applied (``None``: the family's
    ``calibration_input``, planes of ``v / 255`` that the build then scales by ``mean`` and ``std``)."""

    onnx_path: Path
    input_name: str
    cut: tuple[CutTensor, ...]
    onnx_sha256: str
    size: int
    mean: tuple[float, float, float] | None = None
    std: tuple[float, float, float] | None = None
    calibrate: Callable[[Sequence[np.ndarray], int], np.ndarray] | None = None


def _producers_and_consumers(
    model: onnx.ModelProto,
) -> tuple[dict[str, str], dict[str, list[str]]]:
    producers: dict[str, str] = {}
    consumers: dict[str, list[str]] = {}
    for node in model.graph.node:
        if (
            node.op_type != 'Constant'
        ):  # a shared constant is not a module's output, wherever it is named
            for out in node.output:
                producers[out] = node.name
        for name in node.input:
            consumers.setdefault(name, []).append(node.name)
    return producers, consumers


def control_flow_nodes(model: onnx.ModelProto) -> list[str]:
    """``<op> <name>`` of every node of the graph that holds a subgraph (``If``, ``Loop``, ``Scan``), in graph order."""
    graph_kinds = (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
    return [
        f'{node.op_type} {node.name}'
        for node in model.graph.node
        if any(attr.type in graph_kinds for attr in node.attribute)
    ]


def tensors_leaving(model: onnx.ModelProto, prefix: str) -> list[str]:
    """The tensors produced by a node whose name starts with ``prefix`` and consumed outside it (or that are
    graph outputs), sorted by name."""
    producers, consumers = _producers_and_consumers(model)
    outputs = {o.name for o in model.graph.output}
    return sorted(
        tensor
        for tensor, producer in producers.items()
        if producer.startswith(prefix)
        and (tensor in outputs or any(not c.startswith(prefix) for c in consumers.get(tensor, [])))
    )


def the_tensor_leaving(model: onnx.ModelProto, prefix: str) -> str:
    """:func:`tensors_leaving` when it is exactly one tensor; anything else is refused."""
    found = tensors_leaving(model, prefix)
    if len(found) != 1:
        raise CutError(f'{len(found)} tensors leave {prefix}, expected one: {found}')
    return found[0]


def extract_cut(
    onnx_in: Path, onnx_out: Path, input_name: str, tensors: Sequence[str]
) -> onnx.ModelProto:
    """Write ``onnx_out``: ``onnx_in`` from ``input_name`` to ``tensors`` (its new outputs), and return it."""
    if len(set(tensors)) != len(tensors):
        raise CutError(f'a cut tensor is named twice: {list(tensors)}')
    try:
        onnx.utils.extract_model(
            str(onnx_in), str(onnx_out), [input_name], list(tensors), check_model=True
        )
    except Exception as exc:
        raise CutError(f'{onnx_in}: cannot cut at {list(tensors)}: {exc}') from exc
    cut = onnx.load(str(onnx_out))
    left = sorted({n.op_type for n in cut.graph.node} & TAIL_OPERATORS)
    if left:
        raise CutError(f'{onnx_out}: the cut graph still holds {left}')
    return cut


def _map_rows(model: onnx.ModelProto, name: str, members: Sequence[CutTensor], joined: str) -> int:
    """Append the nodes that turn the ``nchw`` maps of one role into ``joined``, ``[batch, cells, C]`` with the
    levels' rows one after another, and return ``C``."""
    channels = {m.shape[1] for m in members}
    if len(channels) != 1:
        raise CutError(f'the {members[0].role} maps differ in channels: {sorted(channels)}')
    (width,) = channels
    shape = numpy_helper.from_array(np.array([0, -1, width], dtype=np.int64), f'{name}/shape')
    model.graph.initializer.append(shape)
    parts = []
    for member in members:
        nhwc = f'{member.tensor}/nhwc'
        flat = f'{member.tensor}/rows'
        model.graph.node.append(
            helper.make_node(
                'Transpose',
                [member.tensor],
                [nhwc],
                name=f'{nhwc}/Transpose',
                perm=[0, 2, 3, 1],
            )
        )
        model.graph.node.append(
            helper.make_node('Reshape', [nhwc, shape.name], [flat], name=f'{flat}/Reshape')
        )
        parts.append(flat)
    model.graph.node.append(
        helper.make_node('Concat', parts, [joined], name=f'{name}/Concat', axis=1)
    )
    return width


def _one_row(
    model: onnx.ModelProto,
    name: str,
    members: Sequence[CutTensor],
    padded: tuple[int, float] | None,
) -> int:
    """Append the nodes that turn a ``[batch, C]`` output into ``name``, ``[batch, 1, width]``: ``C`` padded with a
    value to ``width`` (``padded``), then one row for each image. Returns ``width``."""
    member = members[0]
    if len(members) != 1 or padded is None or padded[0] < member.shape[1]:
        raise CutError(
            f'the {member.role} output is one row: one output of its role and a width of at least '
            f'{member.shape[1]} in row_padding, not {padded}'
        )
    width, value = padded
    for suffix, array in (
        ('pads', np.array([0, 0, 0, width - member.shape[1]], dtype=np.int64)),
        ('value', np.array(value, dtype=np.float32)),
        ('shape', np.array([0, 1, width], dtype=np.int64)),
    ):
        model.graph.initializer.append(numpy_helper.from_array(array, f'{name}/{suffix}'))
    model.graph.node.append(
        helper.make_node(
            'Pad',
            [member.tensor, f'{name}/pads', f'{name}/value'],
            [f'{name}/padded'],
            name=f'{name}/Pad',
        )
    )
    model.graph.node.append(
        helper.make_node(
            'Reshape', [f'{name}/padded', f'{name}/shape'], [name], name=f'{name}/Reshape'
        )
    )
    return width


def outputs_to_rows(
    onnx_in: Path,
    onnx_out: Path,
    maps: Sequence[CutTensor],
    *,
    sigmoid_roles: frozenset[str] = frozenset(),
    row_padding: Mapping[str, tuple[int, float]] | None = None,
) -> list[CutTensor]:
    """Write ``onnx_out``: ``onnx_in`` with its per-level maps turned into the flat anchor buffers the lowered tail
    reads (``yolors`` ``heads/branches.rs``: ``[anchors][channels]``, levels one after another, ``y * W + x`` within
    a level): per level ``Transpose`` (``perm`` 0, 2, 3, 1) and ``Reshape`` to ``[batch][H * W][C]``, then one
    ``Concat`` over the levels (axis 1, in the order ``maps`` lists them) per role. A role in ``sigmoid_roles`` ends in
    a ``Sigmoid``: the class branch's last convolution carries it in the lowered program, so the buffer holds
    probabilities.

    Each map is a four-dimensional ``nchw`` ``CutTensor`` whose ``role`` names the buffer, whose ``levels`` is its
    one stride and whose ``shape[1]`` is its channels. A two-dimensional ``nc`` output (a classifier's logits) is
    the one output of its role: ``row_padding`` gives that role its width and the value that fills it, and the
    buffer is one row, ``[batch, 1, width]``. Returns one ``CutTensor`` per role, in the order roles first
    appear: ``tensor`` ``<role>_rows``, ``layout`` ``nrc``, ``shape`` ``[-1, -1, C]`` (``[-1, 1, C]`` for one row),
    ``levels`` the strides in row order, ``sources`` the map tensors in the same order.

    Raises:
        CutError: A map is not a four-dimensional ``nchw`` or a two-dimensional ``nc`` output of the graph, has no
            role, a role's maps differ in channels, or an ``nc`` output has no width in ``row_padding`` that holds it.
    """
    model = onnx.load(str(onnx_in))
    by_name = {o.name: o for o in model.graph.output}
    groups: dict[str, list[CutTensor]] = {}
    for cut in maps:
        dims = {'nchw': 4, 'nc': 2}.get(cut.layout)
        if len(cut.shape) != dims or cut.tensor not in by_name or not cut.role:
            raise CutError(f'{cut.tensor}: not a four-dimensional nchw or nc output of {onnx_in}')
        groups.setdefault(cut.role, []).append(cut)
    outputs = []
    rows = []
    for role, members in groups.items():
        name = f'{role}_rows'
        joined = f'{name}/concat' if role in sigmoid_roles else name
        one_row = members[0].layout == 'nc'
        if one_row:
            width = _one_row(model, name, members, (row_padding or {}).get(role))
        else:
            width = _map_rows(model, name, members, joined)
        if role in sigmoid_roles:
            model.graph.node.append(
                helper.make_node('Sigmoid', [joined], [name], name=f'{name}/Sigmoid')
            )
        elem_type = by_name[members[0].tensor].type.tensor_type.elem_type
        outputs.append(
            helper.make_tensor_value_info(name, elem_type, [None, 1 if one_row else None, width])
        )
        rows.append(
            CutTensor(
                name,
                role,
                (-1, 1 if one_row else -1, width),
                members[0].dtype,
                layout='nrc',
                role=role,
                levels=tuple(lv for m in members for lv in m.levels),
                sources=tuple(m.tensor for m in members),
            )
        )
    del model.graph.output[:]
    model.graph.output.extend(outputs)
    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_out))
    return rows


def with_sigmoid_inputs(
    onnx_path: Path, cuts: Sequence[CutTensor]
) -> tuple[onnx.ModelProto, dict[str, str]]:
    """The graph of ``onnx_path`` with the raw values under each sigmoid row buffer of ``cuts`` as extra outputs, and
    the raw tensor of each such buffer (a buffer no ``Sigmoid`` node makes is not in it)."""
    model = onnx.load(str(onnx_path))
    wanted = {c.tensor for c in cuts}
    raw = {
        node.output[0]: node.input[0]
        for node in model.graph.node
        if node.op_type == 'Sigmoid' and node.output[0] in wanted
    }
    kinds = {o.name: o.type.tensor_type.elem_type for o in model.graph.output}
    model.graph.output.extend(
        helper.make_tensor_value_info(source, kinds[buffer], None) for buffer, source in raw.items()
    )
    return model, raw


def output_description(model: onnx.ModelProto, tensor: str) -> tuple[str, tuple[int, ...]]:
    """The dtype name and shape of a graph output (``-1`` for an axis without a fixed size)."""
    for out in model.graph.output:
        if out.name == tensor:
            kind = out.type.tensor_type
            dims = tuple(d.dim_value if d.HasField('dim_value') else -1 for d in kind.shape.dim)
            return str(helper.tensor_dtype_to_np_dtype(kind.elem_type)), dims
    raise CutError(f'{tensor} is not an output of the cut graph')
