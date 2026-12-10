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

import onnx
from onnx import helper


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

#: Operators that belong to the tail (row selection); a cut graph that still holds one was cut too late.
TAIL_OPERATORS = frozenset({'TopK', 'NonMaxSuppression'})


class CutError(Exception):
    """The graph cannot be cut as asked: a tensor is absent or ambiguous, or a tail operator is left in."""


@dataclass(frozen=True)
class CutTensor:
    """One tensor the trunk hands to the tail: the ONNX tensor, the tail buffer it fills, shape (``-1`` where
    the graph leaves an axis free) and dtype name."""

    tensor: str
    buffer: str
    shape: tuple[int, ...]
    dtype: str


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


def output_description(model: onnx.ModelProto, tensor: str) -> tuple[str, tuple[int, ...]]:
    """The dtype name and shape of a graph output (``-1`` for an axis without a fixed size)."""
    for out in model.graph.output:
        if out.name == tensor:
            kind = out.type.tensor_type
            dims = tuple(d.dim_value if d.HasField('dim_value') else -1 for d in kind.shape.dim)
            return str(helper.tensor_dtype_to_np_dtype(kind.elem_type)), dims
    raise CutError(f'{tensor} is not an output of the cut graph')
